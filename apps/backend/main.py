"""Loopback-only isolated-sign recording and offline speech."""
import asyncio
import json
import logging
import os
import subprocess
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Response, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from apps.backend import connect_capture
from apps.backend.grammar import correct
from sign_language.models.connect import ConnectEngine, load_connect
from apps.backend.calibration import calibrate
from sign_language.config import ARTIFACT_ROOT, DATA_ROOT, load_settings
from sign_language.inference.feature_processor import FeatureProcessor, FeatureNormalizer
from sign_language.inference.model_loader import load_best_model, load_label_map, statistics_path, bundle_directory
from sign_language.inference.prediction_engine import PredictionEngine
from sign_language.labels import word
from sign_language.preprocessing.video_preprocessor import resize_and_pad, temporal_resample, extract_frames

log = logging.getLogger(__name__)
ORIGINS = [f"http://{host}:{port}" for host in ("localhost", "127.0.0.1") for port in (5173, 5174, 5175, 5176, 5177, 5178, 5179, 5180, 5181, 5182)]
MAX_FRAME_BYTES = 2_000_000
MAX_FRAMES = 90


def load_engine():
    pilot = os.environ.get("ISL_CONNECT_DIR")
    if pilot:
        engine = load_connect(Path(pilot).expanduser())
        demo = set()
        if os.getenv("ISL_CAMERA"):
            from apps.backend.pilot import prompts
            demo = set(prompts(engine))
        return engine, demo
    model, name, device = load_best_model()
    bundle = bundle_directory()
    if bundle:
        manifest = json.loads((bundle / "manifest.json").read_text())
        selection = manifest.get("selection", {})
        config = json.loads((bundle / "inference_config.json").read_text())
        if any(config[k] != load_settings()[k] for k in ("preprocessing", "mediapipe")):
            raise ValueError("Configure matching preprocessing and MediaPipe settings")
    else:
        selection = json.loads((ARTIFACT_ROOT / "reports/best_model.json").read_text())
    schema = (bundle or DATA_ROOT / "features/engineered") / "feature_schema.json"
    version = json.loads(schema.read_text())["version"]
    if version not in (1, 2):
        raise ValueError("Unsupported feature version")
    labels = load_label_map()
    motion = None
    if bundle and manifest.get("secondary"):
        from sign_language.inference.consensus import load_motion
        if version != 2 or name != "transformer":
            raise ValueError("Consensus requires a schema 2 Transformer")
        motion = load_motion(bundle, labels, device)
    engine = PredictionEngine(model, labels, device, FeatureNormalizer(statistics_path(), version), motion)
    engine.threshold = .70 if bundle else calibrate(engine, name)
    return engine, set(selection.get("demo_signs", []))


@asynccontextmanager
async def lifespan(app):
    app.state.engine = None
    app.state.left_engine = None
    app.state.busy = asyncio.Lock()
    try:
        app.state.engine, app.state.demo = load_engine()
        if os.getenv("ISL_FULL_MODEL"):
            alternate = Path(os.environ["ISL_CONNECT_DIR"]).parent/"full_hands"
            if Path(os.environ["ISL_CONNECT_DIR"]).name == "full_recovered" and (alternate/"metrics.json").exists():
                left = load_connect(alternate)
                if left.label_map == app.state.engine.label_map:
                    app.state.left_engine = left
    except Exception:
        log.exception("Model initialization failed")
    yield


app = FastAPI(title="Local ISL Recognition", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"],
                   allow_headers=["Content-Type"])


@app.get("/health")
def health(response: Response):
    ready = app.state.engine is not None
    if not ready:
        response.status_code = 503
    return {"ready": ready, "error": None if ready else "Model unavailable. Check the local server log."}


@app.get("/vocabulary")
def vocabulary():
    if not app.state.engine:
        raise HTTPException(503, "Model unavailable")
    return [{"id": key, "word": word(key), "demo": key in app.state.demo}
            for key in app.state.engine.label_map.values()]


class Sentence(BaseModel):
    signs: list[str] = Field(min_length=1, max_length=40)


@app.post("/sentence")
def sentence(body: Sentence):
    if not app.state.engine:
        raise HTTPException(503, "Model unavailable")
    if not set(body.signs) <= set(app.state.engine.label_map.values()):
        raise HTTPException(422, "Unrecognized sign")
    return correct(body.signs)


class Speech(BaseModel):
    text: str = Field(min_length=1, max_length=500)


@app.post("/speech")
async def speech(body: Speech):
    if app.state.busy.locked():
        raise HTTPException(429, "Busy")
    async with app.state.busy:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "voice.wav"
            try:
                await asyncio.to_thread(subprocess.run,
                    ["/usr/bin/say", "-v", "Daniel", "-o", str(path), "--file-format=WAVE",
                     "--data-format=LEI16@22050"], input=body.text.encode(), check=True, timeout=15)
                return Response(path.read_bytes(), media_type="audio/wav")
            except (OSError, subprocess.SubprocessError):
                raise HTTPException(503, "Local Daniel voice unavailable")


def classify(engine, frames):
    if isinstance(engine, ConnectEngine):
        return connect_capture.classify_connect(engine, frames)
    # A new tracker for each explicit sign boundary, as in training.
    if len(frames) < load_settings()["preprocessing"]["min_frames"]:
        return {"prediction": None, "reason": "too_short"}
    processor = FeatureProcessor()
    try:
        for frame in temporal_resample(np.asarray(frames)):
            processor.process_frame(frame)
        sequence = processor.get_sequence()
        visible = 0 if sequence is None else float((sequence[:, -4:-2].max(axis=1) > 0).mean())
        result = {"prediction": None, "handVisibility": visible, "threshold": engine.threshold}
        if visible < .25:
            return {**result, "reason": "hands"}
        prediction = engine.predict(sequence)
        candidates = [dict(item, word=word(item["id"])) for item in prediction["candidates"]]
        if not prediction["agreed"] or prediction["confidence"] < engine.threshold:
            return {**result, "reason": "uncertain", "candidates": candidates}
        return {**result, "prediction": candidates[0]}
    finally:
        processor.close()


MAX_UPLOAD = 100 * 1024 * 1024


def classify_file(engine, path):
    video = cv2.VideoCapture(str(path))
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        count = video.get(cv2.CAP_PROP_FRAME_COUNT)
        if not video.isOpened() or not (0 < fps <= 240):
            raise HTTPException(422, "Cannot read this clip. Try a short MP4 or MOV.")
        if isinstance(engine, ConnectEngine):
            return classify(engine, connect_capture.read_video(video, fps, count))
        if not np.isfinite(count) or count <= 0 or count > 3600:
            # Some browser recordings have no duration in their container.
            frames = []
            stride = max(1, round(fps / 15))
            for index in range(int(fps * 15) + 1):
                ok, frame = video.read()
                if not ok:
                    break
                if index == int(fps * 15):
                    raise HTTPException(422, "Trim the clip to 15 seconds or less.")
                if index % stride == 0:
                    frames.append(resize_and_pad(frame))
            return classify(engine, frames)
        if count / fps > 15:
            raise HTTPException(422, "Choose a single sign lasting at most 15 seconds.")
    finally:
        video.release()
    try:
        rgb, _ = extract_frames(path)
    except (RuntimeError, ValueError, cv2.error):
        raise HTTPException(422, "Clip too short or damaged. Try a clear 1–15 second video.")
    return classify(engine, rgb[:, :, :, ::-1])


def recognition_engine(connection):
    if connection.query_params.get("left") == "1" and app.state.left_engine is not None:
        return app.state.left_engine
    return app.state.engine


@app.post("/recognize/video")
async def upload_video(request: Request):
    if request.headers.get("origin") not in ORIGINS:
        raise HTTPException(403, "Use the local app")
    if not app.state.engine:
        raise HTTPException(503, "Model unavailable")
    if app.state.busy.locked():
        raise HTTPException(429, "Finish the current recording first.")
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Expected a video file")
    async with app.state.busy:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            size = 0
            with path.open("wb") as output:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "Choose a video under 100 MB.")
                    output.write(chunk)
            if not size:
                raise HTTPException(422, "The video is empty.")
            return await asyncio.to_thread(classify_file, recognition_engine(request), path)


@app.websocket("/ws/recognize")
async def recognize(socket: WebSocket):
    if socket.headers.get("origin") not in ORIGINS:
        await socket.close(code=1008)
        return
    await socket.accept()
    if not app.state.engine or app.state.busy.locked():
        await socket.send_json({"error": "Model unavailable or busy"})
        await socket.close(code=1013)
        return
    streaming = hasattr(app.state.engine, "context_net")
    frames = connect_capture.LiveFrames() if streaming else []
    try:
        async with app.state.busy:
            async with asyncio.timeout(30):
                while True:
                    msg = await socket.receive()
                    if msg["type"] == "websocket.disconnect":
                        return
                    if msg.get("text") == "finish":
                        break
                    data = msg.get("bytes")
                    if not data or len(data) > MAX_FRAME_BYTES or len(frames) >= MAX_FRAMES:
                        await socket.close(code=1009)
                        return
                    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if frame is None or frame.shape[0] > 1080 or frame.shape[1] > 1920:
                        await socket.send_json({"error": "Invalid frame"})
                        await socket.close(code=1003)
                        return
                    if streaming:
                        await asyncio.to_thread(frames.append, connect_capture.resize(frame))
                    elif isinstance(app.state.engine, ConnectEngine):
                        frames.append(connect_capture.resize(frame))
                    else:
                        frames.append(resize_and_pad(frame))
                    await socket.send_json({"frames": len(frames)})
            if os.getenv("ISL_CONNECT_DIR") and "participant" in socket.query_params:
                await pilot.score(socket, app.state.engine, frames, classify)
            else:
                result = await asyncio.to_thread(classify, recognition_engine(socket), frames)
                await socket.send_json(result)
            await socket.close()
    except (WebSocketDisconnect, TimeoutError):
        return
    except Exception:
        log.exception("Recognition session failed")
        try:
            await socket.close(code=1011)
        except RuntimeError:
            pass
    finally:
        if streaming:
            await asyncio.to_thread(frames.close)


if os.getenv("ISL_CONNECT_DIR"):
    from apps.backend import pilot
    app.include_router(pilot.router)

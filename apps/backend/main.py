"""Local ISL recognition API. Run with uvicorn apps.backend.main:app."""
import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
import logging
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from sign_language.config import PROJECT_ROOT
from sign_language.inference.feature_processor import FeatureProcessor, FeatureNormalizer
from sign_language.inference.model_loader import load_best_model, load_label_map
from sign_language.inference.prediction_engine import PredictionEngine
from sign_language.inference.prediction_smoother import PredictionSmoother

log = logging.getLogger(__name__)
ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
MAX_FRAME_BYTES = 2_000_000


@asynccontextmanager
async def lifespan(app):
    # A missing export is reported through health and the socket handshake.
    app.state.engine = None
    app.state.error = None
    try:
        model, _, device = load_best_model()
        normalizer = FeatureNormalizer(
            PROJECT_ROOT / "data/features/normalized/normalization_statistics.json"
        )
        app.state.engine = PredictionEngine(model, load_label_map(), device, normalizer)
    except Exception as exc:
        log.exception("Model initialization failed")
        app.state.error = str(exc)
    yield


app = FastAPI(title="Local ISL Recognition", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"ready": app.state.engine is not None, "error": app.state.error}


@app.websocket("/ws/recognize")
async def recognize(socket: WebSocket):
    if socket.headers.get("origin") not in ORIGINS:
        await socket.close(code=1008)
        return
    await socket.accept()
    engine = app.state.engine
    if engine is None:
        await socket.send_json({"error": "Model unavailable. Check /health and export artifacts."})
        await socket.close(code=1011)
        return
    processor = FeatureProcessor()
    smoother = PredictionSmoother()
    last = None
    try:
        while True:
            data = await socket.receive_bytes()
            if len(data) > MAX_FRAME_BYTES:
                await socket.close(code=1009)
                break
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[0] > 1080 or frame.shape[1] > 1920:
                await socket.send_json({"error": "Invalid frame"})
                continue
            # One frame at a time per connection, keeping MediaPipe state ordered.
            await asyncio.to_thread(processor.process_frame, frame)
            sequence = processor.get_sequence()
            result = None
            if sequence is not None:
                prediction = await asyncio.to_thread(engine.predict, sequence)
                stable = smoother.update(prediction["class_id"], prediction["confidence"])
                if stable is not None and stable != last:
                    result = {"sign": engine.label_map.get(stable, "Unknown"),
                              "confidence": prediction["confidence"]}
                    last = stable
                elif stable is None and prediction["confidence"] < smoother.confidence_threshold:
                    last = None
            await socket.send_json({"prediction": result})
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("Recognition session failed")
        try:
            await socket.close(code=1011)
        except RuntimeError:
            pass
    finally:
        processor.close()


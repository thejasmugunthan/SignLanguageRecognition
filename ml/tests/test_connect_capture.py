from types import SimpleNamespace

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

from apps.backend import main, connect_capture as capture
from sign_language.models.connect import ConnectEngine


def test_handedness_unmirrored():
    landmarks = SimpleNamespace(landmark=[SimpleNamespace(x=.75, y=.6, z=.1)] * 21)
    handedness = SimpleNamespace(classification=[SimpleNamespace(label="Right", score=.95)])
    frame = capture.hand_frame(SimpleNamespace(multi_hand_landmarks=[landmarks],
                                              multi_handedness=[handedness]))
    np.testing.assert_allclose(frame[0, 0], [.75, .6, .1])
    assert not frame[1].any()


def test_pilot_upload_and_webcam(monkeypatch, tmp_path):
    engine = ConnectEngine(torch.nn.Identity(), ["hello"], .8, "test-model")
    monkeypatch.setenv("ISL_CONNECT_DIR", str(tmp_path))
    monkeypatch.setattr(main, "load_connect", lambda folder: engine if folder == tmp_path else None)
    def tracked(frames):
        assert frames[0].shape[:2] == (80, 120)
        raw = np.zeros((len(frames), 2, 21, 3), np.float32)
        raw[:, 0, 9, 0] = .1
        return raw
    monkeypatch.setattr(capture, "extract_hands", tracked)
    monkeypatch.setattr(engine, "predict", lambda raw: {
        "sign": "hello", "confidence": .9, "accepted": True, "candidates": []})
    frame = np.zeros((80, 120, 3), np.uint8)
    video = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 15, (120, 80))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(frame)
    writer.release()
    origin = {"origin": "http://localhost:5174"}
    with TestClient(main.app) as client:
        assert main.app.state.engine is engine
        assert client.get("/vocabulary", headers=origin).json()[0]["id"] == "hello"
        response = client.post("/recognize/video", headers={**origin, "content-type": "application/octet-stream"},
                               content=video.read_bytes())
        assert response.headers["access-control-allow-origin"] == origin["origin"]
        assert response.json()["prediction"]["word"] == "hello"
        with client.websocket_connect("/ws/recognize", headers=origin) as ws:
            for i in range(10):
                ws.send_bytes(cv2.imencode(".jpg", frame)[1].tobytes())
                assert ws.receive_json()["frames"] == i + 1
            ws.send_text("finish")
            assert ws.receive_json() == response.json()


def test_pilot_fail_closed(monkeypatch):
    engine = SimpleNamespace(threshold=.9, predict=lambda _: {
        "accepted": False, "sign": "hello", "confidence": .8,
        "candidates": [{"id": "hello", "confidence": .8}]})
    raw = np.zeros((12, 2, 21, 3), np.float32)
    monkeypatch.setattr(capture, "extract_hands", lambda _: raw)
    assert capture.classify_connect(engine, raw)["reason"] == "hands"
    raw[:, 1, 9, 0] = .1
    result = capture.classify_connect(engine, raw)
    assert result["prediction"] is None and result["reason"] == "uncertain"
    assert result["candidates"][0]["word"] == "hello"

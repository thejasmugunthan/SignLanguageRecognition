import shutil
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from apps.backend import main
from apps.backend.grammar import correct

ORIGIN = {"origin": "http://localhost:5173"}
WORDS = ["Pronouns/40. I", "Adjectives/3. happy", "Jobs/84. Teacher"]


def test_offline_correction():
    assert correct(WORDS[:2])["text"] == "I am happy."
    assert correct(["she", "not", WORDS[1]])["text"] == "She is not happy."
    assert correct(["you", WORDS[2]])["text"] == "You are a teacher."
    assert correct(["I", "food", "not", "want"])["text"] == "I do not want food."
    assert correct(["Asha", "42", "not"]) == {"text": "Asha 42 not", "corrected": False}


def test_unavailable(monkeypatch):
    def fail():
        raise ValueError("private path")
    monkeypatch.setattr(main, "load_engine", fail)
    with TestClient(main.app) as client:
        response = client.get("/health")
        assert response.status_code == 503 and "private" not in response.text
        with client.websocket_connect("/ws/recognize", headers=ORIGIN) as ws:
            assert "error" in ws.receive_json()


def test_session(monkeypatch):
    engine = SimpleNamespace(label_map=dict(enumerate(WORDS)))
    monkeypatch.setattr(main, "load_engine", lambda: (engine, {WORDS[1]}))
    with TestClient(main.app) as client:
        assert client.get("/health").json()["ready"]
        assert client.get("/vocabulary").json()[1]["demo"]
        assert client.post("/sentence", json={"signs": WORDS[:2]}).json()["text"] == "I am happy."
        assert client.post("/sentence", json={"signs": ["unknown"]}).status_code == 422
        with pytest.raises(main.WebSocketDisconnect):
            with client.websocket_connect("/ws/recognize"):
                pass
        with client.websocket_connect("/ws/recognize", headers=ORIGIN) as ws:
            ws.send_bytes(b"broken")
            assert ws.receive_json()["error"] == "Invalid frame"
        with client.websocket_connect("/ws/recognize", headers=ORIGIN) as ws:
            ws.send_bytes(cv2.imencode(".jpg", np.zeros((90, 120, 3), np.uint8))[1].tobytes())
            assert ws.receive_json()["frames"] == 1
            ws.send_text("finish")
            assert ws.receive_json()["prediction"] is None
        if shutil.which("say"):
            response = client.post("/speech", json={"text": "I am happy."})
            assert response.content.startswith(b"RIFF") and len(response.content) > 1000


def test_confidence_threshold():
    from apps.backend.calibration import choose_threshold
    scores = np.array([.3] * 20 + [.8] * 35)
    result = choose_threshold(scores, scores > .5)
    assert result["accepted"] == 35 and .3 < result["threshold"] <= .8
    assert choose_threshold(scores[:10], scores[:10] > .5)["source"] == "fallback"


def test_video_upload(monkeypatch):
    engine = SimpleNamespace(label_map=dict(enumerate(WORDS)))
    monkeypatch.setattr(main, "load_engine", lambda: (engine, set()))
    headers = {**ORIGIN, "Content-Type": "application/octet-stream"}
    path_seen = []
    def fake_classify(model, path):
        assert model is engine and path.read_bytes() == b"test clip"
        path_seen.append(path)
        return {"prediction": {"id": WORDS[0], "word": "I", "confidence": .95}}
    monkeypatch.setattr(main, "classify_file", fake_classify)
    with TestClient(main.app) as client:
        route = "/recognize/video"
        assert client.post(route, content=b"video").status_code == 403
        assert client.post(route, headers=headers, content=b"").status_code == 422
        response = client.post(route, headers=headers, content=b"test clip")
        assert response.json()["prediction"]["word"] == "I"
        assert not path_seen[0].exists()
        monkeypatch.setattr(main, "MAX_UPLOAD", 2)
        assert client.post(route, headers=headers, content=b"abc").status_code == 413

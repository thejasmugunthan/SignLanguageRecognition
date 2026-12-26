import asyncio
from types import SimpleNamespace
from scripts import connect_control
from apps.backend import pilot


def test_first_attempt_saved_and_cannot_be_repeated(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot, 'PILOT', tmp_path)
    engine = SimpleNamespace(model_id='frozen', label_map={0: 'Book', 1: 'Car'})
    responses = []

    async def send_json(data):
        responses.append(data)

    async def receive_json():
        return 2000.1

    ws = SimpleNamespace(query_params=dict(participant='1', model='frozen', target='Book'),
                         send_json=send_json, receive_json=receive_json)
    for _ in range(2):
        asyncio.run(pilot.score(ws, engine, [], lambda *_: dict(prediction=None)))
    assert responses[1] == {'saved': True}
    assert 'error' in responses[2]
    assert pilot.session(engine, '1')[1]['trials'] == [
        dict(target='Book', prediction=None, ms=2000.1)]


def test_gate_launch(monkeypatch, tmp_path):
    launches = []
    monkeypatch.setattr(connect_control, "FULL", tmp_path)
    monkeypatch.setattr(connect_control.subprocess, "Popen", lambda args, **kw: launches.append(args))
    for passed in (False, True):
        monkeypatch.setattr(connect_control, "status", lambda: {"passed": passed})
        connect_control.maybe_start()
        assert len(launches) == int(passed)
    assert launches[0][-1] == '--worker'


def test_full_model_never_launches_retraining(monkeypatch):
    monkeypatch.setattr(connect_control, "status", lambda: {"passed":True,"full_model":True})
    def unexpected(*args, **kwargs):
        raise AssertionError("Full model evidence should not launch training")
    monkeypatch.setattr(connect_control.subprocess,"Popen",unexpected)
    assert connect_control.maybe_start()["passed"]


def test_camera_prompts_match_30_signs():
    import json
    labels=json.loads((connect_control.ROOT/"ml/configs/connect_pilot.json").read_text())
    engine=SimpleNamespace(label_map=dict(enumerate(labels+["Extra"])))
    assert pilot.prompts(engine)==sorted(labels)

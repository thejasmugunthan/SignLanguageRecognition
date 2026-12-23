from workflows import automatic_workflow
import workflows


def test_auto_routes_to_colab(monkeypatch):
    monkeypatch.setattr(workflows, "in_colab", lambda: True)
    monkeypatch.setattr(workflows, "colab_workflow", lambda stage, model, resume: (model, resume))
    assert automatic_workflow(None, "gru", True) == ("gru", True)


def test_auto_routes_to_local(monkeypatch):
    monkeypatch.setattr(workflows, "in_colab", lambda: False)
    monkeypatch.setattr(workflows, "local_training_workflow", lambda stage, model, resume: 42)
    assert automatic_workflow(None) == 42

def test_local_training_order(tmp_path, monkeypatch):
    dataset = tmp_path / "include"
    dataset.mkdir()
    (dataset / "sample.mp4").touch()
    monkeypatch.setenv("ISL_DATASET_ROOT", str(dataset))
    monkeypatch.setenv("ISL_DATA_ROOT", str(tmp_path / "data"))
    calls = []
    def stage(number, model, resume):
        calls.append((number, model, resume))
        return 0
    assert workflows.local_training_workflow(stage, "lstm", True) == 0
    assert [call[0] for call in calls] == ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12"]
    assert [call for call in calls if call[2]] == [("9", "lstm", True)]


def test_local_training_stops_on_failure(tmp_path, monkeypatch):
    dataset = tmp_path / "include"
    dataset.mkdir()
    (dataset / "sample.mp4").touch()
    monkeypatch.setenv("ISL_DATASET_ROOT", str(dataset))
    monkeypatch.setenv("ISL_DATA_ROOT", str(tmp_path / "data"))
    calls = []
    def stage(number, model, resume):
        calls.append(number)
        return 7 if number == "5" else 0
    assert workflows.local_training_workflow(stage) == 7
    assert calls == ["1", "2", "3", "4", "5"]

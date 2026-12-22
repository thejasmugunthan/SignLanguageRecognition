from workflows import automatic_workflow
import workflows


def test_auto_routes_to_colab(monkeypatch):
    monkeypatch.setattr(workflows, "in_colab", lambda: True)
    monkeypatch.setattr(workflows, "colab_workflow", lambda stage, model, resume: (model, resume))
    assert automatic_workflow(None, "gru", True) == ("gru", True)


def test_auto_routes_to_local(monkeypatch):
    monkeypatch.setattr(workflows, "in_colab", lambda: False)
    monkeypatch.setattr(workflows, "local_workflow", lambda stage: 42)
    assert automatic_workflow(None) == 42

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from sign_language.features.feature_normalizer import fit_normalizer, fit_streaming, normalize_features
from sign_language.models.model_factory import create_model
from sign_language.pipeline import run as pipeline
from sign_language.utils.persistence import atomic_array, atomic_write


def test_atomic_write_preserves_previous_file(tmp_path):
    target = tmp_path / "state.json"
    target.write_bytes(b"old")

    def fail(stream):
        stream.write(b"partial")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        atomic_write(target, fail)
    assert target.read_bytes() == b"old"
    with atomic_array(tmp_path / "array.npy", (3, 2), np.float32) as array:
        array[:] = 4
    np.testing.assert_array_equal(np.load(tmp_path / "array.npy"), np.full((3, 2), 4))


def test_resume_revalidates_outputs_and_invalidates_downstream(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "dataset_identity", lambda _: "dataset")
    monkeypatch.setattr(pipeline, "code_identity", lambda: "code")
    monkeypatch.setattr(pipeline, "git_commit", lambda: "commit")
    monkeypatch.setattr(pipeline, "storage_report", lambda: None)
    calls = []
    valid = set()
    fail = {"stage": "split"}

    def execute(stage, version, signature, **kwargs):
        calls.append(stage)
        if stage == fail["stage"]:
            raise RuntimeError("interrupted")
        valid.add(stage)
        summaries = {"validate": "validation_summary.json", "preprocess": "preprocessing_summary.json",
                     "landmarks": "landmark_extraction_summary.json"}
        if stage in summaries:
            folder = tmp_path / "reports"
            folder.mkdir(exist_ok=True)
            (folder / summaries[stage]).write_text("{}")

    monkeypatch.setattr(pipeline, "execute", execute)
    monkeypatch.setattr(pipeline, "valid_outputs", lambda stage, version, model="all": stage in valid)
    monkeypatch.setattr(pipeline, "output_paths", lambda stage, version, model="all": [tmp_path / stage])
    with pytest.raises(RuntimeError):
        pipeline.run(resume=True)
    assert calls == ["inspect", "validate", "split"]
    fail["stage"] = None
    calls.clear()
    pipeline.run(resume=True)
    assert calls == list(pipeline.STAGES[2:])
    valid.remove("validate")
    calls.clear()
    pipeline.run(resume=True)
    assert calls == list(pipeline.STAGES[1:])
    state = json.loads((tmp_path / "manifests/pipeline_state.json").read_text())
    assert all(item["status"] == "completed" for item in state["stages"].values())


def test_streaming_normalization_matches_training_only():
    rng = np.random.default_rng(7)
    # 2 hands, pose, one face landmark, and four detection masks.
    x = rng.normal(size=(5, 4, 232)).astype(np.float32)
    x[:, :, -4:] = rng.integers(0, 2, size=(5, 4, 4))
    expected, _ = fit_normalizer(x)
    actual = fit_streaming(x, batch_size=2)
    for name in expected:
        np.testing.assert_allclose(actual[name]["mean"], expected[name]["mean"], atol=1e-6)
        np.testing.assert_allclose(actual[name]["std"], expected[name]["std"], atol=1e-6)
    transformed = normalize_features(x, actual)
    np.testing.assert_array_equal(transformed[:, :, -4:], x[:, :, -4:])
    assert np.isfinite(transformed).all()


@pytest.mark.parametrize("name,architecture", [
    ("lstm", {"hidden_size": 8, "num_layers": 1, "dropout": 0.1}),
    ("gru", {"hidden_size": 8, "num_layers": 1, "dropout": 0.1}),
    ("transformer", {"d_model": 8, "num_heads": 2, "num_layers": 1, "dropout": 0.1}),
])
def test_model_forward(name, architecture):
    model = create_model(name, 12, 3, architecture)
    assert model(torch.zeros(2, 4, 12)).shape == (2, 3)


def test_colab_notebook_cells_compile():
    path = Path(__file__).resolve().parents[1] / "notebooks/isl_colab_workflow.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code) >= 18
    for index, source in enumerate(code):
        compile(source, f"cell-{index}", "exec")

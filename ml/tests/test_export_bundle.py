import json
import sys
import torch
import numpy as np
from sign_language.tools import export_model
from sign_language.inference import model_loader
from sign_language.models.model_factory import create_model
from sign_language.inference.prediction_engine import PredictionEngine
from sign_language.inference.feature_processor import FeatureNormalizer
from sign_language.features.feature_normalizer import fit_normalizer


def test_export_and_load_bundle(tmp_path, monkeypatch):
    data, artifacts = tmp_path / "data", tmp_path / "artifacts"
    engineered = data / "features/engineered"
    normalized = data / "features/normalized"
    reports, checkpoints = artifacts / "reports", artifacts / "checkpoints"
    for folder in (engineered, normalized, reports, checkpoints):
        folder.mkdir(parents=True)
    (engineered / "label_map.json").write_text(json.dumps({"a": 0, "b": 1}))
    (normalized / "normalization_statistics.json").write_text("{}")
    (reports / "best_model.json").write_text(json.dumps({"best_model": "gru"}))
    model = create_model("gru", 12, 2)
    torch.save({"model_state_dict": model.state_dict(), "input_size": 12}, checkpoints / "gru_best.pth")
    monkeypatch.setattr(export_model, "DATA_ROOT", data)
    monkeypatch.setattr(export_model, "ARTIFACT_ROOT", artifacts)
    monkeypatch.setattr(sys, "argv", ["export", "--version", "v1"])
    export_model.main()
    bundle = artifacts / "exports/v1"
    monkeypatch.setenv("ISL_BUNDLE_DIR", str(bundle))
    loaded, name, _ = model_loader.load_best_model()
    assert name == "gru"
    assert model_loader.load_label_map() == {0: "a", 1: "b"}
    assert loaded(torch.zeros(1, 4, 12)).shape == (1, 2)
    (bundle / "label_map.json").write_text("{}")
    try:
        model_loader.load_best_model()
    except ValueError as exc:
        assert "checksum" in str(exc)
    else:
        raise AssertionError("Tampered bundle was accepted")


def test_bundle_predicts_with_saved_normalization(tmp_path, monkeypatch):
    data, artifacts = tmp_path / "data", tmp_path / "artifacts"
    engineered, normalized = data / "features/engineered", data / "features/normalized"
    reports, checkpoints = artifacts / "reports", artifacts / "checkpoints"
    for folder in (engineered, normalized, reports, checkpoints):
        folder.mkdir(parents=True)
    (engineered / "label_map.json").write_text(json.dumps({"a": 0, "b": 1}))
    (reports / "best_model.json").write_text(json.dumps({"best_model": "lstm"}))
    sequence = np.random.default_rng(4).normal(size=(2, 4, 1633)).astype(np.float32)
    sequence[:, :, -4:] = 1
    stats, _ = fit_normalizer(sequence)
    serial = {k: {**v, "mean": v["mean"].tolist(), "std": v["std"].tolist()} for k, v in stats.items()}
    (normalized / "normalization_statistics.json").write_text(json.dumps(serial))
    architecture = {"hidden_size": 8, "num_layers": 1, "dropout": 0.0}
    model = create_model("lstm", 1633, 2, architecture)
    torch.save({"model_state_dict": model.state_dict(), "input_size": 1633,
                "architecture": architecture}, checkpoints / "lstm_best.pth")
    monkeypatch.setattr(export_model, "DATA_ROOT", data)
    monkeypatch.setattr(export_model, "ARTIFACT_ROOT", artifacts)
    monkeypatch.setattr(sys, "argv", ["export", "--version", "portable"])
    export_model.main()
    bundle = artifacts / "exports/portable"
    monkeypatch.setenv("ISL_BUNDLE_DIR", str(bundle))
    loaded, _, device = model_loader.load_best_model()
    engine = PredictionEngine(loaded, model_loader.load_label_map(), device,
                              FeatureNormalizer(bundle / "normalization_statistics.json"))
    result = engine.predict(sequence[0])
    assert result["sign"] in {"a", "b"}
    assert 0 <= result["confidence"] <= 1


"""Shared paths. Set ISL_DATA_ROOT and ISL_ARTIFACT_ROOT before starting Python."""
import os
import json
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("ISL_PROJECT_ROOT", Path(__file__).resolve().parents[2])).expanduser().resolve()
DATA_ROOT = Path(os.environ.get("ISL_DATA_ROOT", PROJECT_ROOT / "data")).expanduser().resolve()
ARTIFACT_ROOT = Path(os.environ.get("ISL_ARTIFACT_ROOT", PROJECT_ROOT / "artifacts")).expanduser().resolve()
DATASET_ROOT = Path(os.environ.get("ISL_DATASET_ROOT", DATA_ROOT / "raw" / "INCLUDE_Dataset")).expanduser().resolve()
REPORTS_DIR = ARTIFACT_ROOT / "reports"
SPLITS_DIR = DATA_ROOT / "splits"
PROCESSED_DIR = DATA_ROOT / "processed"
INTERIM_DIR = DATA_ROOT / "interim"


def load_settings(path=None):
    """Load the shared ML settings. Paths are controlled by environment variables."""
    path = Path(path or os.environ.get("ISL_CONFIG", PROJECT_ROOT / "ml/configs/default.json"))
    settings = json.loads(path.read_text(encoding="utf-8"))
    pre = settings["preprocessing"]
    if any(pre[key] <= 0 for key in ("frames", "width", "height", "fps", "min_frames")):
        raise ValueError("Preprocessing values must be positive")
    split = settings["split"]
    if any(split[key] <= 0 for key in ("train", "validation", "test")) or abs(
        sum(split[key] for key in ("train", "validation", "test")) - 1
    ) > 1e-8:
        raise ValueError("Split ratios must be positive and sum to one")
    training = settings["training"]
    if training["epochs"] < 1 or training["batch_size"] < 1 or training["workers"] < 0 or training.get("checkpoint_frequency", 0) < 0:
        raise ValueError("Invalid training settings")
    if settings["evaluation"]["selection_metric"] not in {"macro_f1", "accuracy", "weighted_f1"}:
        raise ValueError("Unsupported selection metric")
    return settings

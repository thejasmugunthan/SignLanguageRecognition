from sign_language.config import DATA_ROOT, ARTIFACT_ROOT
import os
import json
import logging
import torch

from pathlib import Path

from sign_language.config import PROJECT_ROOT
from sign_language.models.model_factory import create_model


logger = logging.getLogger(__name__)

CHECKPOINT_DIR = ARTIFACT_ROOT / "checkpoints"
FEATURE_DIR = DATA_ROOT / "features" / "engineered"
REPORTS_DIR = ARTIFACT_ROOT / "reports"

DEVICE = torch.device(os.environ.get("ISL_INFERENCE_DEVICE", "cpu"))


def bundle_directory():
    value = os.environ.get("ISL_BUNDLE_DIR")
    return Path(value).resolve() if value else None


def statistics_path():
    bundle = bundle_directory()
    return bundle / "normalization_statistics.json" if bundle else DATA_ROOT / "features/normalized/normalization_statistics.json"


def verify_bundle(bundle):
    from sign_language.tools.export_model import digest
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    for name in ("model.pth", "label_map.json", "normalization_statistics.json"):
        if digest(bundle / name) != manifest["sha256"][name]:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    if manifest["model"] not in {"lstm", "gru", "transformer"}:
        raise ValueError("Invalid bundle model")
    return manifest


def load_label_map():

    path = (bundle_directory() or FEATURE_DIR) / "label_map.json"

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as file:
        label_map = json.load(file)

    return {
        int(index): str(label)
        for label, index in label_map.items()
    }


def load_best_model():

    bundle = bundle_directory()
    if bundle:
        manifest = verify_bundle(bundle)
        model_name = manifest["model"]
        checkpoint_path = bundle / "model.pth"
    else:
        config_path = REPORTS_DIR / "best_model.json"
        if not config_path.exists():
            raise FileNotFoundError(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_name = config["best_model"]
        checkpoint_path = CHECKPOINT_DIR / f"{model_name}_best.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint)
    )

    input_dim = int(checkpoint.get("input_size", 1633))

    num_classes = len(load_label_map())

    model = create_model(
        model_name=model_name,
        input_size=input_dim,
        num_classes=num_classes
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    logger.info("Loaded model: %s", model_name)

    return model, model_name, DEVICE
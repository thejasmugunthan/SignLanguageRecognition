import os
import json
import logging
import torch

from pathlib import Path

from sign_language.config import PROJECT_ROOT
from sign_language.models.model_factory import create_model


logger = logging.getLogger(__name__)

CHECKPOINT_DIR = PROJECT_ROOT / "artifacts" / "checkpoints"
FEATURE_DIR = PROJECT_ROOT / "data" / "features" / "engineered"
REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"

DEVICE = torch.device(os.environ.get("ISL_INFERENCE_DEVICE", "cpu"))


def load_label_map():

    path = FEATURE_DIR / "label_map.json"

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as file:
        label_map = json.load(file)

    return {
        int(index): str(label)
        for label, index in label_map.items()
    }


def load_best_model():

    config_path = REPORTS_DIR / "best_model.json"

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    model_name = config["best_model"]

    checkpoint_path = (
        CHECKPOINT_DIR / f"{model_name}_best.pth"
    )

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

    input_dim = 1633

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
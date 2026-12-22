from sign_language.config import DATA_ROOT, ARTIFACT_ROOT
import json
import random
import logging

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from tqdm import tqdm

from sign_language.config import PROJECT_ROOT

from sign_language.training.dataset import SignLanguageDataset

from sign_language.models.model_factory import create_model


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATA_DIR = (
    DATA_ROOT
    / "features"
    / "normalized"
)

ENGINEERED_DIR = (
    DATA_ROOT
    / "features"
    / "engineered"
)

CHECKPOINT_DIR = (
    ARTIFACT_ROOT
    / "checkpoints"
)

REPORT_DIR = (
    ARTIFACT_ROOT
    / "reports"
)

MODELS = [
    "lstm",
    "gru",
    "transformer"
]

BATCH_SIZE = 32

EPOCHS = 50

LEARNING_RATE = 0.0005

WEIGHT_DECAY = 0.0001

PATIENCE = 8

RANDOM_SEED = 42


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# Device
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# Directories
# --------------------------------------------------

def create_directories():

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# --------------------------------------------------
# Load label mapping
# --------------------------------------------------

def load_label_map():

    path = ENGINEERED_DIR / "label_map.json"

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# --------------------------------------------------
# Accuracy
# --------------------------------------------------

def calculate_accuracy(outputs, labels):

    predictions = outputs.argmax(dim=1)

    correct = (predictions == labels).sum().item()

    return correct / labels.size(0)


# --------------------------------------------------
# Training epoch
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0

    total_correct = 0

    total_samples = 0

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for features, labels in progress:

        features = features.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(features)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

        progress.set_postfix(
            loss=loss.item()
        )

    return (
        total_loss / total_samples,
        total_correct / total_samples
    )


# --------------------------------------------------
# Validation epoch
# --------------------------------------------------

@torch.no_grad()
def validate_one_epoch(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    total_correct = 0

    total_samples = 0

    for features, labels in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        features = features.to(DEVICE)

        labels = labels.to(DEVICE)

        outputs = model(features)

        loss = criterion(
            outputs,
            labels
        )

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    return (
        total_loss / total_samples,
        total_correct / total_samples
    )


# --------------------------------------------------
# Train one model
# --------------------------------------------------

def train_model(
    model_name,
    train_loader,
    validation_loader,
    input_size,
    num_classes,
    label_map,
    resume=False
):

    logger.info(
        "Starting %s training",
        model_name
    )

    model = create_model(
        model_name=model_name,
        input_size=input_size,
        num_classes=num_classes
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    best_val_loss = float("inf")

    epochs_without_improvement = 0

    history = []

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"{model_name}_best.pth"
    )

    latest_path = CHECKPOINT_DIR / f"{model_name}_latest.pth"
    start_epoch = 1
    if resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"Resume checkpoint missing: {latest_path}")
        # Resume only checkpoints generated by this project and trusted by you.
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if (state["model_name"], state["input_size"], state["label_map"]) != (model_name, input_size, label_map):
            raise ValueError("Resume checkpoint does not match the current model or labels")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        best_val_loss = state["best_val_loss"]
        epochs_without_improvement = state["epochs_without_improvement"]
        history = state["history"]
        start_epoch = state["epoch"] + 1
        random.setstate(state["random_state"])
        np.random.set_state(state["numpy_state"])
        torch.set_rng_state(state["torch_state"])
        if torch.cuda.is_available() and state["cuda_states"]:
            torch.cuda.set_rng_state_all(state["cuda_states"])
        logger.info("Resuming %s at epoch %s", model_name, start_epoch)

    for epoch in range(start_epoch, EPOCHS + 1):

        logger.info(
            "%s | Epoch %s/%s",
            model_name,
            epoch,
            EPOCHS
        )

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_accuracy = validate_one_epoch(
            model,
            validation_loader,
            criterion
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(
            "Train Loss: %.4f | Train Accuracy: %.4f | "
            "Val Loss: %.4f | Val Accuracy: %.4f",
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
            "learning_rate": current_lr
        })

        # Save the best model.
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "input_size": input_size,
                    "num_classes": num_classes,
                    "label_map": label_map,
                    "epoch": epoch,
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy
                },
                checkpoint_path
            )

            logger.info(
                "Saved best checkpoint: %s",
                checkpoint_path
            )

        else:

            epochs_without_improvement += 1

        # Replace atomically after each completed epoch.
        state = {
            "model_name": model_name, "input_size": input_size, "label_map": label_map,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch,
            "best_val_loss": best_val_loss, "epochs_without_improvement": epochs_without_improvement,
            "history": history, "random_state": random.getstate(), "numpy_state": np.random.get_state(),
            "torch_state": torch.get_rng_state(),
            "cuda_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        temporary = latest_path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(latest_path)

        if epochs_without_improvement >= PATIENCE:

            logger.info(
                "Early stopping triggered for %s.",
                model_name
            )

            break

    # Save training history.
    history_df = pd.DataFrame(history)

    history_df.to_csv(
        REPORT_DIR / f"{model_name}_training_history.csv",
        index=False
    )

    return {
        "model": model_name,
        "best_validation_loss": best_val_loss,
        "checkpoint": str(checkpoint_path)
    }


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train selected sign language models")
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--resume", action="store_true", help="Resume trusted latest checkpoints")
    args = parser.parse_args()

    set_seed(RANDOM_SEED)

    create_directories()

    logger.info("Device: %s", DEVICE)

    if torch.cuda.is_available():

        logger.info(
            "GPU: %s",
            torch.cuda.get_device_name(0)
        )

    # Load datasets.
    train_dataset = SignLanguageDataset(
        DATA_DIR / "train_X.npy",
        ENGINEERED_DIR / "train_y.npy"
    )

    validation_dataset = SignLanguageDataset(
        DATA_DIR / "validation_X.npy",
        ENGINEERED_DIR / "validation_y.npy"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    input_size = train_dataset.X.shape[2]

    with open(
        ENGINEERED_DIR / "label_map.json",
        "r",
        encoding="utf-8"
    ) as file:

        label_map = json.load(file)

    num_classes = len(label_map)

    logger.info("Input features: %s", input_size)

    logger.info("Number of classes: %s", num_classes)

    logger.info("Training videos: %s", len(train_dataset))

    logger.info("Validation videos: %s", len(validation_dataset))

    results = []

    for model_name in (MODELS if args.model == "all" else [args.model]):

        result = train_model(
            model_name=model_name,
            train_loader=train_loader,
            validation_loader=validation_loader,
            input_size=input_size,
            num_classes=num_classes,
            label_map=label_map,
            resume=args.resume
        )

        results.append(result)

    pd.DataFrame(results).to_csv(
        REPORT_DIR / "model_training_summary.csv",
        index=False
    )

    logger.info("All model training completed.")


if __name__ == "__main__":

    main()
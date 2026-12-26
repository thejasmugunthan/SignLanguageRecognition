import os
import time
import shutil
import pickle
from sign_language.config import DATA_ROOT, ARTIFACT_ROOT, load_settings
from sign_language.utils.persistence import atomic_write, fingerprint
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

SETTINGS = load_settings()
TRAIN = SETTINGS["training"]
BATCH_SIZE = TRAIN["batch_size"]
EPOCHS = TRAIN["epochs"]
LEARNING_RATE = TRAIN["learning_rate"]
WEIGHT_DECAY = TRAIN["weight_decay"]
PATIENCE = TRAIN["patience"]
RANDOM_SEED = TRAIN["seed"]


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
    optimizer,
    scaler=None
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

        with torch.autocast(device_type=DEVICE.type, enabled=scaler is not None and scaler.is_enabled()):
            outputs = model(features)
            loss = criterion(outputs, labels)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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

    from sklearn.metrics import f1_score
    truth, guesses = [], []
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

        truth.extend(labels.cpu().tolist())
        guesses.extend(predictions.cpu().tolist())
        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    return (
        total_loss / total_samples,
        total_correct / total_samples,
        float(f1_score(truth, guesses, labels=sorted(set(truth)), average="macro", zero_division=0))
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
    resume=False,
    dataset_signature=None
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

    architecture = SETTINGS["models"][model_name]
    signature = fingerprint([model_name, architecture, input_size, label_map,
                             os.environ.get("ISL_RUN_SIGNATURE"), dataset_signature, LEARNING_RATE, WEIGHT_DECAY])
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" and TRAIN["mixed_precision"] else None
    weights = None
    if TRAIN.get("balanced_loss") and hasattr(train_loader.dataset, "y"):
        counts = np.bincount(train_loader.dataset.y, minlength=num_classes)
        weights = torch.as_tensor(1 / np.sqrt(counts.clip(min=1)), dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)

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
    best_snapshot = None

    epochs_without_improvement = 0

    history = []

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"{model_name}_best.pth"
    )

    latest_path = CHECKPOINT_DIR / f"{model_name}_latest.pth"
    previous_path = CHECKPOINT_DIR / f"{model_name}_previous.pth"
    start_epoch = 1
    if resume == "best":
        latest_path = CHECKPOINT_DIR / f"{model_name}_best_training.pth"
        resume = True
    if resume and not latest_path.exists() and previous_path.exists() and latest_path.name.endswith("_latest.pth"):
        logger.warning("Latest checkpoint missing. Restoring previous epoch.")
        latest_path = previous_path
    if resume == "available":
        resume = latest_path.exists()
        if resume:
            try:
                candidate = torch.load(latest_path, map_location="cpu", weights_only=False)
            except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError):
                if not previous_path.exists():
                    raise
                logger.warning("Latest checkpoint is invalid. Trying previous checkpoint.")
                latest_path = previous_path
                candidate = torch.load(latest_path, map_location="cpu", weights_only=False)
            if candidate.get("signature") != signature:
                logger.warning("Starting %s with a new configuration", model_name)
                resume = False
            del candidate
    if resume:
        if not latest_path.exists():
            raise FileNotFoundError(f"Resume checkpoint missing: {latest_path}")
        # Resume only checkpoints generated by this project and trusted by you.
        state = torch.load(latest_path, map_location="cpu", weights_only=False)
        if (state["model_name"], state["input_size"], state["label_map"]) != (model_name, input_size, label_map):
            raise ValueError("Resume checkpoint does not match the current model or labels")
        if state.get("signature") != signature:
            raise ValueError("Checkpoint configuration or dataset signature mismatch")
        model.load_state_dict(state["model_state_dict"])
        if scaler is not None and state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        best_val_loss = state["best_val_loss"]
        epochs_without_improvement = state["epochs_without_improvement"]
        history = state["history"]
        best_snapshot = state.get("best_snapshot")
        start_epoch = state["epoch"] + 1
        random.setstate(state["random_state"])
        np.random.set_state(state["numpy_state"])
        torch.set_rng_state(state["torch_state"])
        if torch.cuda.is_available() and state["cuda_states"]:
            torch.cuda.set_rng_state_all(state["cuda_states"])
        if best_snapshot is not None:
            # Restore the best weights from this exact recovery point.
            atomic_write(checkpoint_path, lambda stream: torch.save(best_snapshot, stream))
        try:
            saved_best = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            best_valid = saved_best.get("signature") == signature and "model_state_dict" in saved_best
        except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError):
            best_valid = False
        if not best_valid:
            best_training = CHECKPOINT_DIR / f"{model_name}_best_training.pth"
            recovered = torch.load(best_training, map_location="cpu", weights_only=False)
            if recovered.get("signature") != signature:
                raise ValueError("Best training checkpoint has an incompatible signature")
            best_state = {"model_name": model_name, "model_state_dict": recovered["model_state_dict"],
                          "input_size": input_size,
                    "feature_schema_version": SETTINGS["feature_schema_version"], "num_classes": num_classes, "label_map": label_map,
                          "epoch": recovered["epoch"], "validation_loss": recovered["best_val_loss"],
                          "validation_accuracy": recovered["history"][-1]["validation_accuracy"],
                          "architecture": architecture, "signature": signature,
                          "run_signature": os.environ.get("ISL_RUN_SIGNATURE"),
                          "dataset_fingerprint": os.environ.get("ISL_DATASET_FINGERPRINT"),
                          "training_config": TRAIN}
            atomic_write(checkpoint_path, lambda stream: torch.save(best_state, stream))
        logger.info("Resuming %s at epoch %s", model_name, start_epoch)

    for epoch in range(start_epoch, EPOCHS + 1):
        if epochs_without_improvement >= PATIENCE:
            break

        logger.info(
            "%s | Epoch %s/%s",
            model_name,
            epoch,
            EPOCHS
        )

        epoch_started = time.monotonic()
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )

        val_loss, val_accuracy, val_f1 = validate_one_epoch(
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
            "validation_macro_f1": val_f1,
            "epoch_duration_seconds": time.monotonic() - epoch_started,
            "learning_rate": current_lr
        })

        # Save the best model.
        best_f1 = max((row.get("validation_macro_f1", -1) for row in history[:-1]), default=-1)
        improved = val_f1 > best_f1 or (val_f1 == best_f1 and val_loss < best_val_loss)
        logger.info("%s %.1f%% | validation macro F1 %.4f | ETA %.0fs to epoch limit",
                    model_name, 100 * epoch / EPOCHS, val_f1,
                    (EPOCHS - epoch) * history[-1]["epoch_duration_seconds"])
        if improved:

            best_val_loss = val_loss

            epochs_without_improvement = 0

            best_state = {
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "input_size": input_size,
                    "feature_schema_version": SETTINGS["feature_schema_version"],
                    "num_classes": num_classes,
                    "label_map": label_map,
                    "epoch": epoch,
                    "validation_loss": val_loss,
                    "validation_accuracy": val_accuracy,
                    "validation_macro_f1": val_f1,
                    "architecture": architecture, "signature": signature,
                    "run_signature": os.environ.get("ISL_RUN_SIGNATURE"),
                    "dataset_fingerprint": os.environ.get("ISL_DATASET_FINGERPRINT"), "training_config": TRAIN
                }
            best_snapshot = {**best_state, "model_state_dict": {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }}
            atomic_write(checkpoint_path, lambda stream: torch.save(best_state, stream))

            logger.info(
                "Saved best checkpoint: %s",
                checkpoint_path
            )

        else:

            epochs_without_improvement += 1

        # Replace atomically after each completed epoch.
        state = {
            "model_name": model_name, "input_size": input_size, "label_map": label_map,
            "architecture": architecture, "signature": signature, "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "run_signature": os.environ.get("ISL_RUN_SIGNATURE"),
            "best_snapshot": best_snapshot,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch,
            "best_val_loss": best_val_loss, "epochs_without_improvement": epochs_without_improvement,
            "history": history, "random_state": random.getstate(), "numpy_state": np.random.get_state(),
            "torch_state": torch.get_rng_state(),
            "cuda_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        latest_path = CHECKPOINT_DIR / f"{model_name}_latest.pth"
        if latest_path.exists():
            try:
                torch.load(latest_path, map_location="cpu", weights_only=False)
            except Exception:
                logger.warning("Keeping previous checkpoint because latest is invalid")
            else:
                def copy_previous(stream):
                    with latest_path.open("rb") as source:
                        shutil.copyfileobj(source, stream)
                atomic_write(previous_path, copy_previous)
        atomic_write(latest_path, lambda stream: torch.save(state, stream))
        frequency = TRAIN.get("checkpoint_frequency", 0)
        if frequency and epoch % frequency == 0:
            archive = CHECKPOINT_DIR / f"{model_name}_epoch_{epoch:04d}.pth"
            if not archive.exists():
                atomic_write(archive, lambda stream: torch.save(state, stream))
        if improved:
            atomic_write(CHECKPOINT_DIR / f"{model_name}_best_training.pth", lambda stream: torch.save(state, stream))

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
    parser.add_argument("--resume-available", action="store_true", help="Resume each available compatible checkpoint")
    parser.add_argument("--resume-best", action="store_true", help="Resume the best completed training epoch")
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
        ENGINEERED_DIR / "train_y.npy", augment=TRAIN.get("augment", False)
    )

    validation_dataset = SignLanguageDataset(
        DATA_DIR / "validation_X.npy",
        ENGINEERED_DIR / "validation_y.npy"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=TRAIN["workers"],
        pin_memory=torch.cuda.is_available()
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=TRAIN["workers"],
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
    dataset_files = [DATA_DIR / "train_X.npy", DATA_DIR / "validation_X.npy",
                     ENGINEERED_DIR / "train_y.npy", ENGINEERED_DIR / "validation_y.npy"]
    dataset_signature = fingerprint([(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in dataset_files])

    for model_name in (MODELS if args.model == "all" else [args.model]):

        set_seed(TRAIN["seed"])
        result = train_model(
            model_name=model_name,
            train_loader=train_loader,
            validation_loader=validation_loader,
            input_size=input_size,
            num_classes=num_classes,
            label_map=label_map,
            resume="best" if args.resume_best else (True if args.resume else ("available" if args.resume_available else False)),
            dataset_signature=dataset_signature
        )

        results.append(result)

    pd.DataFrame(results).to_csv(
        REPORT_DIR / "model_training_summary.csv",
        index=False
    )

    logger.info("All model training completed.")


if __name__ == "__main__":

    main()

from sign_language.config import DATA_ROOT, ARTIFACT_ROOT, load_settings
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

from sign_language.config import PROJECT_ROOT
from sign_language.training.dataset import SignLanguageDataset
from sign_language.models.model_factory import create_model


# ============================================================
# CONFIGURATION
# ============================================================

CHECKPOINT_DIR = ARTIFACT_ROOT / "checkpoints"
REPORTS_DIR = ARTIFACT_ROOT / "reports"

FEATURE_DIR = DATA_ROOT / "features" / "engineered"
NORMALIZED_DIR = DATA_ROOT / "features" / "normalized"

BATCH_SIZE = 32

MODEL_NAMES = [
    "lstm",
    "gru",
    "transformer"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# LOAD LABEL MAP
# ============================================================

def load_label_map():

    label_map_path = FEATURE_DIR / "label_map.json"

    if not label_map_path.exists():
        raise FileNotFoundError(
            f"Label map not found: {label_map_path}"
        )

    with open(label_map_path, "r", encoding="utf-8") as file:
        label_map = json.load(file)

    # Expected format:
    # {"hello": 0, "thanks": 1, ...}

    return label_map


# ============================================================
# LOAD DATASET
# ============================================================

def load_validation_dataset():

    dataset = SignLanguageDataset(
        features_path=NORMALIZED_DIR / "validation_X.npy",
        labels_path=FEATURE_DIR / "validation_y.npy"
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


def load_test_dataset():

    dataset = SignLanguageDataset(
        features_path=NORMALIZED_DIR / "test_X.npy",
        labels_path=FEATURE_DIR / "test_y.npy"
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )


# ============================================================
# LOAD MODEL CHECKPOINT
# ============================================================

def load_model(model_name, input_dim, num_classes):

    checkpoint_path = (
        CHECKPOINT_DIR / f"{model_name}_best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )
    if os.environ.get("ISL_RUN_SIGNATURE") and checkpoint.get("run_signature") != os.environ["ISL_RUN_SIGNATURE"]:
        raise ValueError(f"Checkpoint for {model_name} belongs to a different run")

    model = create_model(
        model_name=model_name,
        input_size=input_dim,
        num_classes=num_classes,
        architecture=checkpoint.get("architecture")
    )

    # Supports either a raw state_dict or a checkpoint dictionary.
    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint)
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# ============================================================
# MODEL PREDICTIONS
# ============================================================

@torch.inference_mode()
def predict(model, dataloader):

    all_predictions = []
    all_labels = []

    for features, labels in dataloader:

        features = features.to(
            DEVICE,
            dtype=torch.float32,
            non_blocking=True
        )

        outputs = model(features)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

    return (
        np.asarray(all_labels),
        np.asarray(all_predictions)
    )


# ============================================================
# CALCULATE METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=np.unique(y_true), average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_f1": float(precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0)[2])
    }


def save_training_curves(model_name):
    history = REPORTS_DIR / f"{model_name}_training_history.csv"
    if not history.exists():
        return
    data = pd.read_csv(history)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        ax.plot(data["epoch"], data[f"train_{metric}"], label="Train")
        ax.plot(data["epoch"], data[f"validation_{metric}"], label="Validation")
        ax.set(xlabel="Epoch", ylabel=metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"{model_name}_training_curves.png")
    plt.close(fig)


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

def save_classification_report(
    y_true,
    y_pred,
    label_map,
    model_name,
    split_name
):

    class_names = [
        name
        for name, index in sorted(
            label_map.items(),
            key=lambda item: item[1]
        )
    ]

    labels = list(range(len(class_names)))

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    output_path = (
        REPORTS_DIR /
        f"{model_name}_{split_name}_classification_report.csv"
    )

    report_df.to_csv(output_path)

    logger.info("Saved classification report: %s", output_path)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    label_map,
    model_name,
    split_name
):

    class_names = [
        name
        for name, index in sorted(
            label_map.items(),
            key=lambda item: item[1]
        )
    ]

    labels = list(range(len(class_names)))

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    # Large datasets may have too many classes for readable labels.
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        REPORTS_DIR / f"{model_name}_{split_name}_confusion_matrix.csv")
    figure_size = min(24, max(10, len(class_names) * 0.45))

    plt.figure(
        figsize=(figure_size, figure_size)
    )

    sns.heatmap(
        matrix,
        cmap="Blues",
        xticklabels=class_names if len(class_names) < 80 else False,
        yticklabels=class_names if len(class_names) < 80 else False
    )

    plt.title(
        f"{model_name.upper()} - {split_name.title()} Confusion Matrix"
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.xticks(rotation=90)
    plt.yticks(rotation=0)

    plt.tight_layout()

    output_path = (
        REPORTS_DIR /
        f"{model_name}_{split_name}_confusion_matrix.png"
    )

    plt.savefig(
        output_path,
        dpi=200
    )

    plt.close()

    logger.info("Saved confusion matrix: %s", output_path)


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(model_name, dataloader, label_map, split_name):

    logger.info("Evaluating %s on %s data", model_name, split_name)

    sample_features, _ = next(iter(dataloader))

    input_dim = sample_features.shape[-1]
    num_classes = len(label_map)

    model = load_model(
        model_name,
        input_dim,
        num_classes
    )

    y_true, y_pred = predict(
        model,
        dataloader
    )

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    save_classification_report(
        y_true,
        y_pred,
        label_map,
        model_name,
        split_name
    )

    save_confusion_matrix(
        y_true,
        y_pred,
        label_map,
        model_name,
        split_name
    )

    metrics["model"] = model_name
    metrics["evaluated_classes"] = len(np.unique(y_true))
    metrics["total_classes"] = len(label_map)
    if split_name == "test":
        selection = json.loads((REPORTS_DIR / "best_model.json").read_text())
        subset = [label_map[key] for key in selection.get("demo_signs", [])]
        chosen = np.isin(y_true, subset)
        metrics["demo_trials"] = int(chosen.sum())
        if chosen.any():
            metrics["demo_accuracy"] = float((y_true[chosen] == y_pred[chosen]).mean())

    logger.info(
        "%s | Accuracy: %.4f | Macro F1: %.4f",
        model_name,
        metrics["accuracy"],
        metrics["macro_f1"]
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Compare models on validation and optionally test the winner")
    parser.add_argument("--validation-only", action="store_true", help="Compare on validation (default)")
    parser.add_argument("--final-test", action="store_true", help="Evaluate the previously selected model on test")
    parser.add_argument("--model", choices=["all", *MODEL_NAMES], default="all")
    args = parser.parse_args()

    logger.info("Starting Phase 7 evaluation")
    logger.info("Device: %s", DEVICE)

    label_map = load_label_map()
    if args.final_test:
        selection = json.loads((REPORTS_DIR / "best_model.json").read_text(encoding="utf-8"))
        metrics = evaluate_model(selection["best_model"], load_test_dataset(), label_map, "test")
        pd.DataFrame([metrics]).to_csv(REPORTS_DIR / "final_test_results.csv", index=False)
        return

    validation_loader = load_validation_dataset()

    validation_results = []

    # --------------------------------------------------------
    # 1. Evaluate all models on validation data
    # --------------------------------------------------------

    models = MODEL_NAMES if args.model == "all" else [args.model]
    for model_name in models:

        try:

            metrics = evaluate_model(
                model_name,
                validation_loader,
                label_map,
                "validation"
            )

            validation_results.append(metrics)
            save_training_curves(model_name)

        except FileNotFoundError as error:

            logger.warning("%s", error)

    if len(validation_results) != len(models):
        raise RuntimeError(
            "All model checkpoints are required for comparison. Check your checkpoints."
        )

    validation_df = pd.DataFrame(validation_results)

    metric = load_settings()["evaluation"]["selection_metric"]
    validation_df = validation_df.sort_values(
        by=metric,
        ascending=False
    )

    validation_path = (
        REPORTS_DIR / "validation_model_comparison.csv"
    )

    validation_df.to_csv(
        validation_path,
        index=False
    )

    # --------------------------------------------------------
    # 2. Select best model using validation macro F1
    # --------------------------------------------------------

    best_model = validation_df.iloc[0]["model"]
    report = pd.read_csv(REPORTS_DIR / f"{best_model}_validation_classification_report.csv", index_col=0)
    # Candidates only. Live trials are required before claiming reliability.
    demo = [key for key in label_map if report.loc[key, "support"] >= 2
            and report.loc[key, "precision"] >= .8 and report.loc[key, "recall"] >= .8]

    logger.info(
        "Best model based on validation macro F1: %s",
        best_model
    )

    with open(
        REPORTS_DIR / "best_model.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "best_model": best_model, "demo_signs": demo,
                "selection_metric": "validation_" + metric,
                "selection_value": float(validation_df.iloc[0][metric]),
                "metrics": {key: float(value) for key, value in validation_df.iloc[0].items()
                            if key != "model"},
                "validation_macro_f1": float(
                    validation_df.iloc[0]["macro_f1"]
                )
            },
            file,
            indent=4
        )

    logger.info("Validation comparison completed")


if __name__ == "__main__":
    main()

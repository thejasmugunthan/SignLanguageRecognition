"""
Feature Builder
---------------
Combines extracted MediaPipe landmarks into temporal feature sequences.

Input:
    data/features/{train,validation,test}/*.npz

Output:
    data/features/engineered/
        train_X.npy
        train_y.npy
        validation_X.npy
        validation_y.npy
        test_X.npy
        test_y.npy
        label_map.json
        feature_manifest.csv
        feature_summary.json
"""
from sign_language.config import DATA_ROOT, ARTIFACT_ROOT

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sign_language.config import PROJECT_ROOT


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_DIR = DATA_ROOT / "features"

OUTPUT_DIR = DATA_ROOT / "features" / "engineered"

REPORTS_DIR = ARTIFACT_ROOT / "reports"

SPLITS = ["train", "validation", "test"]

EXPECTED_FRAMES = 64

LANDMARK_COMPONENTS = [
    "left_hand",
    "right_hand",
    "pose",
    "face",
]

MASK_COMPONENTS = [
    "left_hand_mask",
    "right_hand_mask",
    "pose_mask",
    "face_mask",
]


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Directory setup
# --------------------------------------------------

def create_directories():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load a landmark file
# --------------------------------------------------

def load_landmark_file(file_path: Path):

    try:

        with np.load(file_path, allow_pickle=False) as data:

            required_keys = LANDMARK_COMPONENTS + MASK_COMPONENTS

            missing_keys = [
                key for key in required_keys
                if key not in data.files
            ]

            if missing_keys:
                raise ValueError(
                    f"Missing keys: {missing_keys}"
                )

            landmarks = {
                key: np.asarray(data[key], dtype=np.float32)
                for key in LANDMARK_COMPONENTS
            }

            masks = {
                key: np.asarray(data[key], dtype=np.float32)
                for key in MASK_COMPONENTS
            }

        return landmarks, masks

    except Exception as exc:

        raise RuntimeError(
            f"Unable to load {file_path.name}: {exc}"
        ) from exc


# --------------------------------------------------
# Validate landmark shapes
# --------------------------------------------------

def validate_landmarks(landmarks, masks):

    for component in LANDMARK_COMPONENTS:

        values = landmarks[component]

        if values.ndim != 3:
            raise ValueError(
                f"{component} must have 3 dimensions. "
                f"Received {values.shape}"
            )

        if values.shape[0] != EXPECTED_FRAMES:
            raise ValueError(
                f"{component} must contain "
                f"{EXPECTED_FRAMES} frames."
            )

        if values.shape[2] != 3:
            raise ValueError(
                f"{component} must contain x, y, z coordinates."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {component}"
            )

    for mask_name in MASK_COMPONENTS:

        mask = masks[mask_name]

        if mask.shape != (EXPECTED_FRAMES,):
            raise ValueError(
                f"{mask_name} must have shape "
                f"({EXPECTED_FRAMES},)"
            )

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                f"{mask_name} must contain only 0 or 1."
            )


# --------------------------------------------------
# Build frame-level feature sequence
# --------------------------------------------------

def build_feature_sequence(landmarks, masks):

    feature_parts = []

    for component in LANDMARK_COMPONENTS:

        values = landmarks[component]

        # Flatten landmark coordinates.
        # Example: (64, 21, 3) -> (64, 63)
        flattened = values.reshape(
            EXPECTED_FRAMES,
            -1
        )

        mask_name = f"{component}_mask"

        detection_mask = masks[mask_name]

        # Replace missing detections with zeros.
        flattened = flattened.copy()

        flattened[detection_mask == 0] = 0.0

        feature_parts.append(flattened)

    # Append detection masks separately.
    mask_features = np.column_stack([
        masks[name] for name in MASK_COMPONENTS
    ]).astype(np.float32)

    feature_parts.append(mask_features)

    # Combine all components.
    sequence = np.concatenate(
        feature_parts,
        axis=1
    ).astype(np.float32)

    if sequence.shape[0] != EXPECTED_FRAMES:
        raise ValueError("Unexpected temporal sequence length.")

    return sequence


# --------------------------------------------------
# Process one split
# --------------------------------------------------

def process_split(split_name, label_map=None):

    split_dir = INPUT_DIR / split_name

    if not split_dir.exists():

        raise FileNotFoundError(
            f"Feature directory not found: {split_dir}"
        )

    files = sorted(split_dir.glob("*.npz"))

    if not files:

        raise RuntimeError(
            f"No landmark files found in {split_dir}"
        )

    sequences = []
    labels = []
    manifest = []

    for index, file_path in enumerate(files, start=1):

        try:

            landmarks, masks = load_landmark_file(file_path)

            validate_landmarks(landmarks, masks)

            sequence = build_feature_sequence(
                landmarks,
                masks
            )

            # Labels are stored in the landmark archive by the extractor.
            with np.load(file_path, allow_pickle=False) as archive:
                class_name = str(archive["label"].item())

            if not class_name:
                raise ValueError("Unable to determine class name.")

            if label_map is not None:

                if class_name not in label_map:

                    raise ValueError(
                        f"Unknown validation/test label: {class_name}"
                    )

                label_id = label_map[class_name]

            else:

                label_id = None

            sequences.append(sequence)

            if label_id is not None:
                labels.append(label_id)

            manifest.append({
                "file": file_path.name,
                "class_name": class_name,
                "label_id": label_id,
                "status": "success",
                "feature_shape": str(sequence.shape),
            })

            if index % 100 == 0:

                logger.info(
                    "%s: processed %s/%s files",
                    split_name,
                    index,
                    len(files)
                )

        except Exception as exc:

            logger.exception(
                "Failed processing %s",
                file_path
            )

            manifest.append({
                "file": file_path.name,
                "class_name": "",
                "label_id": None,
                "status": "failed",
                "feature_shape": "",
                "error": str(exc),
            })

    if not sequences:

        raise RuntimeError(
            f"No valid sequences generated for {split_name}"
        )

    X = np.stack(sequences).astype(np.float32)

    if label_map is not None:

        y = np.asarray(labels, dtype=np.int64)

    else:

        y = None

    return X, y, manifest


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    create_directories()

    logger.info("Starting feature engineering.")

    # --------------------------------------------------
    # 1. Process training data first
    # --------------------------------------------------

    train_dir = INPUT_DIR / "train"

    train_files = sorted(train_dir.glob("*.npz"))

    if not train_files:
        raise RuntimeError("No training landmark files found.")

    class_names = set()
    for file in train_files:
        with np.load(file, allow_pickle=False) as archive:
            class_names.add(str(archive["label"].item()))
    class_names = sorted(class_names)

    label_map = {
        class_name: index
        for index, class_name in enumerate(class_names)
    }

    logger.info(
        "Number of training classes: %s",
        len(label_map)
    )

    # Save label mapping.
    with open(
        OUTPUT_DIR / "label_map.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            label_map,
            file,
            indent=4
        )

    all_manifest = []

    # --------------------------------------------------
    # 2. Process each split
    # --------------------------------------------------

    feature_dimension = None

    for split_name in SPLITS:

        logger.info("Processing split: %s", split_name)

        if split_name == "train":

            X, y, manifest = process_split(
                split_name,
                label_map
            )

        else:

            X, y, manifest = process_split(
                split_name,
                label_map
            )

        if feature_dimension is None:

            feature_dimension = X.shape[2]

        elif X.shape[2] != feature_dimension:

            raise ValueError(
                "Feature dimensions differ between splits."
            )

        np.save(
            OUTPUT_DIR / f"{split_name}_X.npy",
            X
        )

        np.save(
            OUTPUT_DIR / f"{split_name}_y.npy",
            y
        )

        logger.info(
            "%s shape: %s",
            split_name,
            X.shape
        )

        all_manifest.extend([
            {
                **row,
                "split": split_name
            }
            for row in manifest
        ])

    # --------------------------------------------------
    # 3. Save manifest
    # --------------------------------------------------

    manifest_df = pd.DataFrame(all_manifest)

    manifest_df.to_csv(
        OUTPUT_DIR / "feature_manifest.csv",
        index=False
    )

    # --------------------------------------------------
    # 4. Save summary
    # --------------------------------------------------

    summary = {
        "number_of_classes": len(label_map),
        "feature_dimension": feature_dimension,
        "sequence_length": EXPECTED_FRAMES,
        "label_map": label_map,
    }

    with open(
        OUTPUT_DIR / "feature_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("Feature engineering completed.")


if __name__ == "__main__":

    main()
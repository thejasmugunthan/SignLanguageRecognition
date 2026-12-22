"""
Feature Normalizer
------------------
Fits normalization statistics using training data only.

Applies the same statistics to:
    train
    validation
    test

Detection masks are never normalized.
Missing landmarks remain zero.
"""
from sign_language.config import DATA_ROOT, ARTIFACT_ROOT

import json
import logging
from pathlib import Path

import numpy as np

from sign_language.config import PROJECT_ROOT


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_DIR = (
    DATA_ROOT
    / "features"
    / "engineered"
)

OUTPUT_DIR = (
    DATA_ROOT
    / "features"
    / "normalized"
)

SPLITS = [
    "train",
    "validation",
    "test",
]

# Number of coordinate features in each component.
# The face dimension is determined from the actual data.
LEFT_HAND_COORDS = 21 * 3
RIGHT_HAND_COORDS = 21 * 3
POSE_COORDS = 33 * 3

NUMBER_OF_MASKS = 4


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

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


# --------------------------------------------------
# Load training features
# --------------------------------------------------

def load_features(split_name):

    file_path = INPUT_DIR / f"{split_name}_X.npy"

    if not file_path.exists():

        raise FileNotFoundError(
            f"Missing feature file: {file_path}"
        )

    X = np.load(
        file_path,
        mmap_mode="r"
    )

    if X.ndim != 3:

        raise ValueError(
            f"Expected 3D array, received {X.shape}"
        )

    if not np.isfinite(X).all():

        raise ValueError(
            f"Non-finite values found in {file_path}"
        )

    return X


# --------------------------------------------------
# Determine feature component boundaries
# --------------------------------------------------

def get_component_ranges(X):

    feature_dimension = X.shape[2]

    # Last four columns are detection masks.
    coordinate_dimension = feature_dimension - NUMBER_OF_MASKS

    if coordinate_dimension <= 0:
        raise ValueError("Invalid feature dimension.")

    # Face dimension is determined dynamically.
    face_dimension = (
        coordinate_dimension
        - LEFT_HAND_COORDS
        - RIGHT_HAND_COORDS
        - POSE_COORDS
    )

    if face_dimension <= 0 or face_dimension % 3 != 0:

        raise ValueError(
            "Unexpected feature dimension. "
            "Check the feature builder output."
        )

    ranges = {}

    start = 0

    ranges["left_hand"] = (
        start,
        start + LEFT_HAND_COORDS
    )

    start += LEFT_HAND_COORDS

    ranges["right_hand"] = (
        start,
        start + RIGHT_HAND_COORDS
    )

    start += RIGHT_HAND_COORDS

    ranges["pose"] = (
        start,
        start + POSE_COORDS
    )

    start += POSE_COORDS

    ranges["face"] = (
        start,
        start + face_dimension
    )

    return ranges


# --------------------------------------------------
# Detection mask positions
# --------------------------------------------------

MASK_INDEX = {
    "left_hand": 0,
    "right_hand": 1,
    "pose": 2,
    "face": 3,
}


# --------------------------------------------------
# Fit normalization statistics
# --------------------------------------------------

def fit_normalizer(X_train):

    ranges = get_component_ranges(X_train)

    statistics = {}

    logger.info("Fitting normalization on training data.")

    for component, (start, end) in ranges.items():

        mask_position = MASK_INDEX[component]

        # Extract coordinates.
        values = X_train[:, :, start:end]

        # Extract corresponding detection masks.
        masks = X_train[:, :, -NUMBER_OF_MASKS:]

        valid_frames = masks[:, :, mask_position] == 1

        # Select only detected frames.
        valid_values = values[valid_frames]

        if valid_values.size == 0:

            raise ValueError(
                f"No valid detections for {component} "
                "in training data."
            )

        mean = np.mean(
            valid_values,
            axis=0
        )

        std = np.std(
            valid_values,
            axis=0
        )

        # Prevent division by zero.
        std = np.where(
            std < 1e-6,
            1.0,
            std
        )

        statistics[component] = {
            "mean": mean.astype(np.float32),
            "std": std.astype(np.float32),
            "start": start,
            "end": end,
        }

        logger.info(
            "%s normalization fitted.",
            component
        )

    return statistics, ranges


# --------------------------------------------------
# Apply normalization
# --------------------------------------------------

def normalize_features(X, statistics):

    X_normalized = np.array(
        X,
        dtype=np.float32,
        copy=True
    )

    for component, values in statistics.items():

        start = values["start"]
        end = values["end"]

        mean = values["mean"]
        std = values["std"]

        mask_position = MASK_INDEX[component]

        component_values = X_normalized[:, :, start:end]

        masks = X_normalized[:, :, -NUMBER_OF_MASKS:]

        valid_frames = masks[:, :, mask_position] == 1

        # Normalize only detected frames.
        component_values[valid_frames] = (
            component_values[valid_frames] - mean
        ) / std

        # Keep missing detections as zero.
        component_values[~valid_frames] = 0.0

        X_normalized[:, :, start:end] = component_values

    return X_normalized


# --------------------------------------------------
# Save statistics
# --------------------------------------------------

def save_statistics(statistics):

    serializable = {}

    for component, values in statistics.items():

        serializable[component] = {
            "mean": values["mean"].tolist(),
            "std": values["std"].tolist(),
            "start": values["start"],
            "end": values["end"],
        }

    output_file = OUTPUT_DIR / "normalization_statistics.json"

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            serializable,
            file,
            indent=4
        )

    logger.info(
        "Saved normalization statistics: %s",
        output_file
    )


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    create_directories()

    # --------------------------------------------------
    # 1. Load training data
    # --------------------------------------------------

    X_train = load_features("train")

    logger.info(
        "Training feature shape: %s",
        X_train.shape
    )

    # --------------------------------------------------
    # 2. Fit using training data only
    # --------------------------------------------------

    statistics, ranges = fit_normalizer(X_train)

    # --------------------------------------------------
    # 3. Save statistics
    # --------------------------------------------------

    save_statistics(statistics)

    # --------------------------------------------------
    # 4. Normalize all splits
    # --------------------------------------------------

    for split_name in SPLITS:

        logger.info(
            "Normalizing %s data.",
            split_name
        )

        X = load_features(split_name)

        if X.shape[2] != X_train.shape[2]:

            raise ValueError(
                f"Feature dimension mismatch in {split_name}"
            )

        X_normalized = normalize_features(
            X,
            statistics
        )

        output_file = (
            OUTPUT_DIR
            / f"{split_name}_X.npy"
        )

        np.save(
            output_file,
            X_normalized
        )

        logger.info(
            "%s normalized shape: %s",
            split_name,
            X_normalized.shape
        )

        del X_normalized

    logger.info("Feature normalization completed.")


if __name__ == "__main__":

    main()
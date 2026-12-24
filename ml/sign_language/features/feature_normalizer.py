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

    if any(not np.isfinite(X[i:i + 32]).all() for i in range(0, len(X), 32)):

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

def fit_streaming(X, batch_size=32):
    """Combine detected-frame moments without loading the whole training set."""
    ranges = get_component_ranges(X)
    totals = {name: [0, None, None] for name in ranges}
    for offset in range(0, len(X), batch_size):
        batch = X[offset:offset + batch_size]
        if not np.isfinite(batch).all():
            raise ValueError("Non-finite training features")
        for name, (start, end) in ranges.items():
            values = batch[:, :, start:end][batch[:, :, -NUMBER_OF_MASKS + MASK_INDEX[name]] == 1].astype(np.float64)
            if not len(values):
                continue
            count, mean, m2 = totals[name]
            n = len(values)
            local_mean = values.mean(axis=0)
            local_m2 = ((values - local_mean) ** 2).sum(axis=0)
            if count:
                delta = local_mean - mean
                totals[name] = [count + n, mean + delta * n / (count + n),
                                m2 + local_m2 + delta ** 2 * count * n / (count + n)]
            else:
                totals[name] = [n, local_mean, local_m2]
    statistics = {}
    for name, (count, mean, m2) in totals.items():
        if not count:
            raise ValueError(f"No training detections for {name}")
        start, end = ranges[name]
        std = np.sqrt(m2 / count)
        statistics[name] = {"mean": mean.astype(np.float32), "std": np.where(std < 1e-6, 1, std).astype(np.float32),
                            "start": start, "end": end}
    return statistics


def main():
    from sign_language.utils.persistence import atomic_array, fingerprint, write_json
    create_directories()
    train = np.load(INPUT_DIR / "train_X.npy", mmap_mode="r", allow_pickle=False)
    stat = (INPUT_DIR / "train_X.npy").stat()
    signature = fingerprint([stat.st_size, stat.st_mtime_ns, train.shape])
    metadata = OUTPUT_DIR / "normalization_metadata.json"
    statistics = None
    if metadata.exists() and (OUTPUT_DIR / "normalization_statistics.json").exists():
        if json.loads(metadata.read_text())["training_fingerprint"] == signature:
            saved = json.loads((OUTPUT_DIR / "normalization_statistics.json").read_text())
            statistics = {name: {**entry, "mean": np.asarray(entry["mean"], dtype=np.float32),
                                  "std": np.asarray(entry["std"], dtype=np.float32)} for name, entry in saved.items()}
    if statistics is None:
        statistics = fit_streaming(train)
        save_statistics(statistics)
        write_json(metadata, {"training_fingerprint": signature, "schema_version": 1})
    for split in SPLITS:
        X = np.load(INPUT_DIR / f"{split}_X.npy", mmap_mode="r", allow_pickle=False)
        if X.shape[1:] != train.shape[1:]:
            raise ValueError(f"Feature dimensions differ: {split}")
        with atomic_array(OUTPUT_DIR / f"{split}_X.npy", X.shape, np.float32) as output:
            for offset in range(0, len(X), 32):
                batch = X[offset:offset + 32]
                if not np.isfinite(batch).all():
                    raise ValueError(f"Non-finite features: {split}")
                output[offset:offset + len(batch)] = normalize_features(batch, statistics)
        logger.info("Normalized %s", split)


if __name__ == "__main__":

    main()
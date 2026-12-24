import json
import logging
import os

from pathlib import Path

import pandas as pd
from sign_language.config import load_settings

from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit
)

from sign_language.config import (
    SPLITS_DIR,
    DATASET_ROOT,
    REPORTS_DIR
)


# ============================================================
# CONFIGURATION
# ============================================================

METADATA_FILE = REPORTS_DIR / "unique_valid_videos.csv"

OUTPUT_DIR = SPLITS_DIR

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

_split = load_settings()["split"]
RANDOM_STATE = _split["seed"]
TRAIN_RATIO = _split["train"]
VALIDATION_RATIO = _split["validation"]
TEST_RATIO = _split["test"]

# Change only if your metadata actually contains signer IDs.
SIGNER_COLUMN = "signer_id"

# Use signer-aware splitting when signer IDs are available.
USE_SIGNER_AWARE_SPLIT = True


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("dataset_splitter")
logger.setLevel(logging.INFO)
logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

logger.addHandler(console_handler)


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_configuration():

    total = (
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
    )

    if abs(total - 1.0) > 1e-9:
        raise ValueError(
            "Split ratios must add up to 1.0"
        )

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_ROOT}"
        )


# ============================================================
# LOAD DATASET METADATA
# ============================================================

def load_metadata():

    df = pd.read_csv(METADATA_FILE)
    signer_file = os.environ.get("ISL_SIGNER_METADATA")
    if signer_file:
        signers = pd.read_csv(signer_file, dtype=str)
        if not {"video", SIGNER_COLUMN}.issubset(signers.columns) or signers["video"].duplicated().any():
            raise ValueError("Signer metadata must contain unique video and signer_id columns")
        df = df.drop(columns=[SIGNER_COLUMN], errors="ignore").merge(
            signers[["video", SIGNER_COLUMN]], on="video", how="left", validate="one_to_one")

    required_columns = {
        "video",
        "class_name",
        "is_duplicate"
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    df = df.dropna(
        subset=["video", "class_name"]
    ).copy()

    df["video"] = df["video"].astype(str)

    df["class_name"] = df["class_name"].astype(str)

    # Exclude exact duplicates.

    df["is_duplicate"] = (
        df["is_duplicate"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False
        })
    )

    if df["is_duplicate"].isna().any():
        raise ValueError(
            "Invalid duplicate flags found in metadata"
        )

    df = df[
        df["is_duplicate"] == False
    ].copy()

    # Confirm file paths exist.

    resolved_paths = []

    for relative_path in df["video"]:

        full_path = DATASET_ROOT / relative_path

        if not full_path.is_file():

            raise FileNotFoundError(
                f"Video missing from dataset: {full_path}"
            )

        resolved_paths.append(
            str(relative_path)
        )

    df["video"] = resolved_paths

    if df.empty:
        raise ValueError(
            "No unique valid videos available for splitting"
        )

    if df["video"].duplicated().any():
        raise ValueError(
            "Duplicate video paths found in metadata"
        )

    return df


# ============================================================
# STRATIFIED SPLITTING
# ============================================================

def stratified_split(df):

    logger.info(
        "Using stratified video-level splitting"
    )

    class_counts = df["class_name"].value_counts()

    insufficient = class_counts[
        class_counts < 3
    ]

    if not insufficient.empty:

        raise ValueError(
            "Every class needs at least 3 unique videos "
            "for three-way splitting. "
            f"Insufficient classes: {insufficient.to_dict()}"
        )

    train_df, temporary_df = train_test_split(

        df,

        test_size=(
            VALIDATION_RATIO + TEST_RATIO
        ),

        random_state=RANDOM_STATE,

        stratify=df["class_name"]

    )

    relative_test_ratio = (
        TEST_RATIO
        / (VALIDATION_RATIO + TEST_RATIO)
    )

    temporary_counts = temporary_df["class_name"].value_counts()

    if (temporary_counts < 2).any():

        raise ValueError(
            "The temporary split has fewer than two samples "
            "in one or more classes. More samples are needed "
            "for reliable stratification."
        )

    validation_df, test_df = train_test_split(

        temporary_df,

        test_size=relative_test_ratio,

        random_state=RANDOM_STATE,

        stratify=temporary_df["class_name"]

    )

    return (
        train_df.copy(),
        validation_df.copy(),
        test_df.copy()
    )


# ============================================================
# SIGNER-AWARE SPLITTING
# ============================================================

def signer_aware_split(df, seed=RANDOM_STATE):

    if SIGNER_COLUMN not in df.columns:

        raise ValueError(
            f"Signer column '{SIGNER_COLUMN}' not found. "
            "Use stratified splitting or provide genuine signer IDs."
        )

    if df[SIGNER_COLUMN].isna().any():

        raise ValueError(
            "Missing signer IDs detected"
        )

    signer_counts = df.groupby(
        SIGNER_COLUMN
    )["class_name"].nunique()

    logger.info(
        "Performing signer-aware splitting"
    )

    # Split complete signers rather than individual videos.

    first_split = GroupShuffleSplit(

        n_splits=1,

        test_size=(
            VALIDATION_RATIO + TEST_RATIO
        ),

        random_state=seed

    )

    train_indices, temporary_indices = next(

        first_split.split(
            df,
            groups=df[SIGNER_COLUMN]
        )

    )

    train_df = df.iloc[
        train_indices
    ].copy()

    temporary_df = df.iloc[
        temporary_indices
    ].copy()

    second_split = GroupShuffleSplit(

        n_splits=1,

        test_size=(
            TEST_RATIO
            / (VALIDATION_RATIO + TEST_RATIO)
        ),

        random_state=seed

    )

    validation_indices, test_indices = next(

        second_split.split(
            temporary_df,
            groups=temporary_df[SIGNER_COLUMN]
        )

    )

    validation_df = temporary_df.iloc[
        validation_indices
    ].copy()

    test_df = temporary_df.iloc[
        test_indices
    ].copy()

    return train_df, validation_df, test_df


# ============================================================
# SPLIT INTEGRITY CHECK
# ============================================================

def check_split_integrity(
    train_df,
    validation_df,
    test_df,
    signer_aware=True
):

    splits = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df
    }

    for name, dataframe in splits.items():

        if dataframe.empty:
            raise ValueError(
                f"{name} dataset is empty"
            )

    train_paths = set(train_df["video"])

    validation_paths = set(validation_df["video"])

    test_paths = set(test_df["video"])

    if train_paths & validation_paths:
        raise RuntimeError(
            "Training-validation overlap detected"
        )

    if train_paths & test_paths:
        raise RuntimeError(
            "Training-testing overlap detected"
        )

    if validation_paths & test_paths:
        raise RuntimeError(
            "Validation-testing overlap detected"
        )

    if len(
        train_paths | validation_paths | test_paths
    ) != (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    ):
        raise RuntimeError(
            "Duplicate video assignments detected"
        )

    # Signer leakage check.

    if signer_aware and SIGNER_COLUMN in train_df.columns:

        train_signers = set(
            train_df[SIGNER_COLUMN].dropna()
        )

        validation_signers = set(
            validation_df[SIGNER_COLUMN].dropna()
        )

        test_signers = set(
            test_df[SIGNER_COLUMN].dropna()
        )

        if train_signers & validation_signers:
            raise RuntimeError(
                "Signer leakage between training and validation"
            )

        if train_signers & test_signers:
            raise RuntimeError(
                "Signer leakage between training and testing"
            )

        if validation_signers & test_signers:
            raise RuntimeError(
                "Signer leakage between validation and testing"
            )

    logger.info(
        "Split integrity verification successful"
    )


# ============================================================
# SAVE SPLITS
# ============================================================

def save_splits(
    train_df,
    validation_df,
    test_df,
    signer_aware
):

    train_df.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False
    )

    validation_df.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False
    )

    summary = {

        "generated_at": pd.Timestamp.now(
            tz="UTC"
        ).isoformat(),

        "random_state": RANDOM_STATE,

        "signer_aware": signer_aware,

        "split_ratios": {

            "train": TRAIN_RATIO,
            "validation": VALIDATION_RATIO,
            "test": TEST_RATIO

        },

        "counts": {

            "train": len(train_df),
            "validation": len(validation_df),
            "test": len(test_df),
            "total": (
                len(train_df)
                + len(validation_df)
                + len(test_df)
            )

        },

        "class_distribution": {

            "train": train_df[
                "class_name"
            ].value_counts().to_dict(),

            "validation": validation_df[
                "class_name"
            ].value_counts().to_dict(),

            "test": test_df[
                "class_name"
            ].value_counts().to_dict()

        }

    }

    with open(
        OUTPUT_DIR / "split_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("Dataset splits saved successfully")


# ============================================================
# MAIN
# ============================================================

def main():

    validate_configuration()

    logger.info("=" * 60)
    logger.info("STARTING DATASET SPLITTING")
    logger.info("=" * 60)

    df = load_metadata()

    logger.info(
        "Unique videos available: %d",
        len(df)
    )

    signer_aware = (
        USE_SIGNER_AWARE_SPLIT
        and SIGNER_COLUMN in df.columns
        and df[SIGNER_COLUMN].notna().all()
    )

    if signer_aware:
        classes = set(df["class_name"])
        for seed in range(RANDOM_STATE, RANDOM_STATE + 64):
            try:
                candidate = signer_aware_split(df, seed)
            except ValueError:
                continue
            if all(set(part["class_name"]) == classes for part in candidate):
                train_df, validation_df, test_df = candidate
                break
        else:
            logger.warning("Signer grouping could not preserve class coverage. Using video stratification.")
            signer_aware = False

    if not signer_aware:
        logger.warning(
            "Signer metadata unavailable. "
            "Using video-level stratified splitting. "
            "This does not establish signer-independent evaluation."
        )

        train_df, validation_df, test_df = (
            stratified_split(df)
        )

    check_split_integrity(
        train_df,
        validation_df,
        test_df,
        signer_aware=signer_aware
    )

    save_splits(
        train_df,
        validation_df,
        test_df,
        signer_aware
    )

    logger.info("=" * 60)
    logger.info("DATASET SPLITTING COMPLETED")
    logger.info("Training videos: %d", len(train_df))
    logger.info("Validation videos: %d", len(validation_df))
    logger.info("Testing videos: %d", len(test_df))
    logger.info("Output: %s", OUTPUT_DIR)
    logger.info("=" * 60)


if __name__ == "__main__":

    try:

        main()

    except Exception:

        logger.exception("DATASET SPLITTING FAILED")
        raise

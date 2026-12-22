"""Shared paths for the sign language pipeline."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Override with SIGN_LANGUAGE_DATASET_ROOT on other machines.
DATASET_ROOT = Path(os.environ.get(
    "SIGN_LANGUAGE_DATASET_ROOT",
    str(Path.home() / "OneDrive" / "Desktop" / "databset" / "INCLUDE_Dataset"),
)).expanduser()

REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
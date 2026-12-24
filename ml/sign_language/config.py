"""Shared paths. Set ISL_DATA_ROOT and ISL_ARTIFACT_ROOT before starting Python."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("ISL_DATA_ROOT", PROJECT_ROOT / "data")).expanduser().resolve()
ARTIFACT_ROOT = Path(os.environ.get("ISL_ARTIFACT_ROOT", PROJECT_ROOT / "artifacts")).expanduser().resolve()
DATASET_ROOT = Path(os.environ.get("ISL_DATASET_ROOT", DATA_ROOT / "raw" / "INCLUDE_Dataset")).expanduser().resolve()
REPORTS_DIR = ARTIFACT_ROOT / "reports"
SPLITS_DIR = DATA_ROOT / "splits"
PROCESSED_DIR = DATA_ROOT / "processed"
INTERIM_DIR = DATA_ROOT / "interim"

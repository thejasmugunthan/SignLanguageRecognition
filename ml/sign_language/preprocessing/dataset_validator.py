import cv2
import csv
import json
import hashlib
import logging

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

from tqdm import tqdm

from sign_language.config import (
    PROJECT_ROOT,
    DATASET_ROOT,
    REPORTS_DIR,
    PROCESSED_DIR,
    INTERIM_DIR
)


# ============================================================
# CONFIGURATION
# ============================================================

VIDEO_FORMATS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm"
}

MIN_WIDTH = 64
MIN_HEIGHT = 64

MAX_VIDEO_SIZE_MB = 2048

HASH_CHUNK_SIZE = 1024 * 1024

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
INTERIM_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger("dataset_validator")
logger.setLevel(logging.INFO)
logger.handlers.clear()

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)

file_handler = logging.FileHandler(
    REPORTS_DIR / "dataset_validation.log",
    encoding="utf-8"
)

file_handler.setFormatter(formatter)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)


# ============================================================
# DATASET CONFIGURATION VALIDATION
# ============================================================

def validate_configuration():

    logger.info("Validating configuration")

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_ROOT}"
        )

    if not DATASET_ROOT.is_dir():
        raise NotADirectoryError(
            f"Invalid dataset directory: {DATASET_ROOT}"
        )

    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Dataset root: %s", DATASET_ROOT)
    logger.info("Reports directory: %s", REPORTS_DIR)


# ============================================================
# FIND VIDEOS
# ============================================================

def find_videos():

    videos = []

    for path in DATASET_ROOT.rglob("*"):

        if path.is_file() and path.suffix.lower() in VIDEO_FORMATS:
            videos.append(path)

    return sorted(videos)


# ============================================================
# IDENTIFY CLASS
# ============================================================

def identify_class(video_path):

    relative_path = video_path.relative_to(DATASET_ROOT)

    if len(relative_path.parts) < 2:
        return None

    return relative_path.parts[0]


# ============================================================
# SHA256 HASH
# ============================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(HASH_CHUNK_SIZE),
            b""
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# VIDEO METADATA
# ============================================================

def extract_video_metadata(video_path):

    cap = cv2.VideoCapture(str(video_path))

    try:

        if not cap.isOpened():
            return None, "Unable to open video"

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        fps = float(
            cap.get(cv2.CAP_PROP_FPS)
        )

        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if width <= 0 or height <= 0:
            return None, "Invalid resolution"

        if fps <= 0:
            return None, "Invalid FPS"

        if frame_count <= 0:
            return None, "Invalid frame count"

        if width < MIN_WIDTH or height < MIN_HEIGHT:
            return None, "Resolution below minimum threshold"

        duration = frame_count / fps

        # Verify initial frame decoding.

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        success, frame = cap.read()

        if not success or frame is None:
            return None, "Unable to decode first frame"

        return {

            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "duration_seconds": round(duration, 3),

            "file_size_mb": round(
                video_path.stat().st_size / (1024 * 1024),
                3
            )

        }, None

    except Exception as error:

        return None, str(error)

    finally:

        cap.release()


# ============================================================
# SAVE CSV
# ============================================================

def save_csv(filename, records, fieldnames=None):

    output_path = REPORTS_DIR / filename

    if fieldnames is None:

        fieldnames = (
            list(records[0].keys())
            if records else []
        )

    if not fieldnames:
        logger.warning("No columns available for %s", filename)
        return

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(records)

    logger.info("Generated report: %s", filename)


# ============================================================
# EMPTY DIRECTORIES
# ============================================================

def find_empty_directories():

    records = []

    for directory in DATASET_ROOT.rglob("*"):

        if not directory.is_dir():
            continue

        try:

            if not any(directory.iterdir()):

                records.append({

                    "directory": str(
                        directory.relative_to(DATASET_ROOT)
                    )

                })

        except PermissionError:

            logger.warning(
                "Permission denied: %s",
                directory
            )

    return records


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset():

    validate_configuration()

    logger.info("=" * 60)
    logger.info("STARTING DATASET VALIDATION")
    logger.info("=" * 60)

    videos = find_videos()

    if not videos:
        raise RuntimeError(
            "No supported video files found"
        )

    logger.info("Total discovered videos: %d", len(videos))

    metadata_records = []
    unreadable_records = []
    duplicate_records = []
    uncategorized_records = []

    hash_registry = {}

    class_counter = Counter()
    extension_counter = Counter()
    resolution_counter = Counter()

    total_size = 0
    total_frames = 0
    total_duration = 0

    for video_path in tqdm(
        videos,
        desc="Validating videos",
        unit="video"
    ):

        try:

            relative_path = str(
                video_path.relative_to(DATASET_ROOT)
            )

            sign_class = identify_class(video_path)

            file_size = video_path.stat().st_size

            total_size += file_size

            extension_counter[
                video_path.suffix.lower()
            ] += 1

            if sign_class is None:

                uncategorized_records.append({

                    "video": relative_path,
                    "reason": "Missing class directory"

                })

                continue

            if file_size == 0:

                unreadable_records.append({

                    "video": relative_path,
                    "reason": "Empty file"

                })

                continue

            metadata, error = extract_video_metadata(
                video_path
            )

            if error:

                unreadable_records.append({

                    "video": relative_path,
                    "reason": error

                })

                continue

            file_hash = calculate_sha256(video_path)

            is_duplicate = file_hash in hash_registry

            duplicate_of = hash_registry.get(file_hash)

            if is_duplicate:

                duplicate_records.append({

                    "video": relative_path,
                    "duplicate_of": duplicate_of,
                    "sha256": file_hash

                })

            else:

                hash_registry[file_hash] = relative_path

            record = {

                "video": relative_path,
                "class_name": sign_class,
                "sha256": file_hash,
                "is_duplicate": is_duplicate,
                "duplicate_of": duplicate_of,
                **metadata

            }

            metadata_records.append(record)

            if not is_duplicate:

                class_counter[sign_class] += 1

                resolution = (
                    f"{metadata['width']}x{metadata['height']}"
                )

                resolution_counter[resolution] += 1

                total_frames += metadata["frame_count"]

                total_duration += metadata["duration_seconds"]

        except Exception as error:

            logger.exception(
                "Failed processing: %s",
                video_path
            )

            unreadable_records.append({

                "video": str(video_path),
                "reason": str(error)

            })

    # ========================================================
    # ADDITIONAL REPORTS
    # ========================================================

    empty_directories = find_empty_directories()

    class_distribution = [

        {
            "class_name": name,
            "video_count": count
        }

        for name, count in sorted(class_counter.items())

    ]

    extension_distribution = [

        {
            "extension": name,
            "video_count": count
        }

        for name, count in extension_counter.items()

    ]

    resolution_distribution = [

        {
            "resolution": name,
            "video_count": count
        }

        for name, count in resolution_counter.items()

    ]

    # Only unique, readable videos are eligible for splitting.

    unique_valid_records = [

        record
        for record in metadata_records
        if not record["is_duplicate"]

    ]

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_root": str(DATASET_ROOT),

        "total_videos": len(videos),

        "valid_videos_including_duplicates": len(metadata_records),

        "unique_valid_videos": len(unique_valid_records),

        "unreadable_videos": len(unreadable_records),

        "duplicate_videos": len(duplicate_records),

        "uncategorized_videos": len(uncategorized_records),

        "empty_directories": len(empty_directories),

        "total_classes": len(class_counter),

        "total_frames": total_frames,

        "total_duration_seconds": round(
            total_duration,
            2
        ),

        "total_size_gb": round(
            total_size / (1024 ** 3),
            3
        ),

        "class_distribution": dict(class_counter),

        "extension_distribution": dict(extension_counter),

        "resolution_distribution": dict(resolution_counter)

    }

    # ========================================================
    # SAVE REPORTS
    # ========================================================

    save_csv(
        "validated_video_metadata.csv",
        metadata_records
    )

    save_csv(
        "unique_valid_videos.csv",
        unique_valid_records
    )

    save_csv(
        "validation_unreadable_videos.csv",
        unreadable_records,
        ["video", "reason"]
    )

    save_csv(
        "validation_duplicates.csv",
        duplicate_records,
        ["video", "duplicate_of", "sha256"]
    )

    save_csv(
        "validation_uncategorized.csv",
        uncategorized_records,
        ["video", "reason"]
    )

    save_csv(
        "validation_empty_directories.csv",
        empty_directories,
        ["directory"]
    )

    save_csv(
        "validation_class_distribution.csv",
        class_distribution
    )

    save_csv(
        "validation_extension_distribution.csv",
        extension_distribution
    )

    save_csv(
        "validation_resolution_distribution.csv",
        resolution_distribution
    )

    with open(
        REPORTS_DIR / "validation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    logger.info("=" * 60)
    logger.info("DATASET VALIDATION COMPLETED")
    logger.info("Total videos: %d", len(videos))
    logger.info("Unique valid videos: %d", len(unique_valid_records))
    logger.info("Unreadable videos: %d", len(unreadable_records))
    logger.info("Duplicates: %d", len(duplicate_records))
    logger.info("Classes: %d", len(class_counter))
    logger.info("Reports: %s", REPORTS_DIR)
    logger.info("=" * 60)

    return summary


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        validate_dataset()

    except Exception:

        logger.exception("DATASET VALIDATION FAILED")
        raise
import cv2
import csv
import json
import hashlib
import logging

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
from tqdm import tqdm


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[4]

# Actual INCLUDE dataset location
DATASET_ROOT = Path(
    r"C:\Users\thejas\OneDrive\Desktop\databset\INCLUDE_Dataset"
)

REPORTS_DIR = PROJECT_ROOT / "artifacts" / "reports"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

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

for directory in [
    REPORTS_DIR,
    PROCESSED_DIR,
    INTERIM_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOGGING CONFIGURATION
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
# 3. DATASET CONFIGURATION VALIDATION
# ============================================================

def validate_configuration():

    logger.info("Checking dataset configuration")

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_ROOT}"
        )

    if not DATASET_ROOT.is_dir():
        raise NotADirectoryError(
            f"Dataset path is not a directory: {DATASET_ROOT}"
        )

    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Dataset root: %s", DATASET_ROOT)
    logger.info("Reports directory: %s", REPORTS_DIR)


# ============================================================
# 4. FIND ALL VIDEOS
# ============================================================

def find_videos():

    videos = []

    for path in DATASET_ROOT.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() in VIDEO_FORMATS:
            videos.append(path)

    return sorted(videos)


# ============================================================
# 5. IDENTIFY SIGN CLASS
# ============================================================

def identify_class(video_path):

    relative_path = video_path.relative_to(DATASET_ROOT)

    # Expected structure:
    # INCLUDE_Dataset/
    #     class_name/
    #         video.mp4

    if len(relative_path.parts) < 2:
        return None

    return relative_path.parts[0]


# ============================================================
# 6. CALCULATE SHA256 HASH
# ============================================================

def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        while True:

            chunk = file.read(HASH_CHUNK_SIZE)

            if not chunk:
                break

            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# 7. EXTRACT VIDEO METADATA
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
            return None, "Invalid video resolution"

        if fps <= 0:
            return None, "Invalid FPS"

        if frame_count <= 0:
            return None, "Invalid frame count"

        duration = frame_count / fps

        # Verify that at least one frame can be decoded.
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        success, frame = cap.read()

        if not success or frame is None:
            return None, "Unable to decode first frame"

        metadata = {

            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "duration_seconds": round(duration, 3),
            "file_size_mb": round(
                video_path.stat().st_size / (1024 * 1024),
                3
            )

        }

        return metadata, None

    except Exception as error:

        return None, str(error)

    finally:

        cap.release()


# ============================================================
# 8. CSV REPORT GENERATION
# ============================================================

def save_csv(filename, records, fieldnames=None):

    output_path = REPORTS_DIR / filename

    if fieldnames is None:

        if records:
            fieldnames = list(records[0].keys())
        else:
            fieldnames = []

    if not fieldnames:

        logger.warning(
            "No columns available for report: %s",
            filename
        )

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

    logger.info("Report generated: %s", output_path.name)


# ============================================================
# 9. EMPTY DIRECTORY DETECTION
# ============================================================

def find_empty_directories():

    empty_directories = []

    for directory in DATASET_ROOT.rglob("*"):

        if not directory.is_dir():
            continue

        try:

            if not any(directory.iterdir()):

                empty_directories.append({
                    "directory": str(
                        directory.relative_to(DATASET_ROOT)
                    )
                })

        except PermissionError:

            logger.warning(
                "Permission denied: %s",
                directory
            )

    return empty_directories


# ============================================================
# 10. DATASET VALIDATION
# ============================================================

def validate_dataset():

    validate_configuration()

    logger.info("=" * 60)
    logger.info("STARTING DATASET VALIDATION")
    logger.info("=" * 60)

    videos = find_videos()

    logger.info(
        "Total discovered videos: %s",
        len(videos)
    )

    if not videos:

        raise RuntimeError(
            "No supported video files found in dataset"
        )

    metadata_records = []
    unreadable_records = []
    duplicate_records = []
    uncategorized_records = []

    hash_registry = {}

    class_counter = Counter()
    extension_counter = Counter()
    resolution_counter = Counter()

    total_size = 0
    total_duration = 0
    total_frames = 0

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

            if (
                metadata["width"] < MIN_WIDTH
                or metadata["height"] < MIN_HEIGHT
            ):

                unreadable_records.append({

                    "video": relative_path,
                    "reason": "Resolution below minimum threshold"

                })

                continue

            file_hash = calculate_sha256(video_path)

            is_duplicate = file_hash in hash_registry

            duplicate_of = (
                hash_registry[file_hash]
                if is_duplicate
                else None
            )

            if not is_duplicate:
                hash_registry[file_hash] = relative_path

            if sign_class is not None:
                class_counter[sign_class] += 1

            resolution = (
                f"{metadata['width']}x{metadata['height']}"
            )

            resolution_counter[resolution] += 1

            total_duration += metadata["duration_seconds"]
            total_frames += metadata["frame_count"]

            metadata_records.append({

                "video": relative_path,
                "class_name": sign_class,
                "sha256": file_hash,
                "is_duplicate": is_duplicate,
                "duplicate_of": duplicate_of,
                **metadata

            })

        except Exception as error:

            logger.exception(
                "Failed to process video: %s",
                video_path
            )

            unreadable_records.append({

                "video": str(video_path),
                "reason": str(error)

            })

    # ========================================================
    # 11. ADDITIONAL REPORTS
    # ========================================================

    empty_directories = find_empty_directories()

    class_distribution = [

        {
            "class_name": class_name,
            "video_count": count
        }

        for class_name, count in sorted(
            class_counter.items()
        )

    ]

    extension_distribution = [

        {
            "extension": extension,
            "video_count": count
        }

        for extension, count in extension_counter.items()

    ]

    resolution_distribution = [

        {
            "resolution": resolution,
            "video_count": count
        }

        for resolution, count in resolution_counter.items()

    ]

    duplicate_count = len(duplicate_records)

    # Duplicate records are generated from metadata.
    duplicate_records = [

        {
            "video": record["video"],
            "duplicate_of": record["duplicate_of"],
            "sha256": record["sha256"]
        }

        for record in metadata_records
        if record["is_duplicate"]

    ]

    # ========================================================
    # 12. DATASET SUMMARY
    # ========================================================

    summary = {

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_root": str(DATASET_ROOT),

        "total_videos": len(videos),

        "valid_videos": len(metadata_records),

        "unreadable_videos": len(unreadable_records),

        "duplicate_videos": duplicate_count,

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
    # 13. SAVE ALL REPORTS
    # ========================================================

    save_csv(
        "validated_video_metadata.csv",
        metadata_records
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

    summary_path = (
        REPORTS_DIR / "validation_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # ========================================================
    # 14. FINAL LOGGING
    # ========================================================

    logger.info("=" * 60)
    logger.info("DATASET VALIDATION COMPLETED")
    logger.info("=" * 60)

    logger.info("Total videos: %s", len(videos))

    logger.info(
        "Valid videos: %s",
        len(metadata_records)
    )

    logger.info(
        "Unreadable videos: %s",
        len(unreadable_records)
    )

    logger.info(
        "Duplicate videos: %s",
        duplicate_count
    )

    logger.info(
        "Total classes: %s",
        len(class_counter)
    )

    logger.info(
        "Total size: %.3f GB",
        total_size / (1024 ** 3)
    )

    logger.info(
        "Reports saved in: %s",
        REPORTS_DIR
    )

    return summary


# ============================================================
# 15. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        validate_dataset()

    except Exception:

        logger.exception(
            "DATASET VALIDATION FAILED"
        )

        raise
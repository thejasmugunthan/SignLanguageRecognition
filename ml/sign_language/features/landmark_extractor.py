import os
import json
import logging
import argparse
import hashlib
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from tqdm.auto import tqdm

from sign_language.config import load_settings
from sign_language.utils.persistence import fingerprint
from sign_language.config import (
    DATA_ROOT,
    REPORTS_DIR,
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_REPORT = REPORTS_DIR / "preprocessing_report.csv"

OUTPUT_DIR = DATA_ROOT / "features"

SPLITS = [
    "train",
    "validation",
    "test",
]

_settings = load_settings()
_mp = _settings["mediapipe"]
MODEL_COMPLEXITY = _mp["model_complexity"]
MIN_DETECTION_CONFIDENCE = _mp["detection_confidence"]
MIN_TRACKING_CONFIDENCE = _mp["tracking_confidence"]
EXPECTED_FRAMES = _settings["preprocessing"]["frames"]
EXPECTED_HEIGHT = _settings["preprocessing"]["height"]
EXPECTED_WIDTH = _settings["preprocessing"]["width"]

HAND_LANDMARKS = 21
POSE_LANDMARKS = 33
FACE_LANDMARKS = 468

COORDINATES = 3

EXTRACTOR_VERSION = 2

CHECKPOINT_REPORT = (
    REPORTS_DIR / "landmark_extraction_report.csv"
)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("landmark_extractor")


# ============================================================
# DIRECTORY SETUP
# ============================================================

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

for split in SPLITS:
    (OUTPUT_DIR / split).mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# 1. LOAD PREPROCESSING REPORT
# ============================================================

def load_preprocessing_report():

    if not INPUT_REPORT.exists():
        raise FileNotFoundError(
            f"Preprocessing report not found: {INPUT_REPORT}"
        )

    df = pd.read_csv(INPUT_REPORT)

    required = {
        "video_id",
        "processed_path",
        "split",
        "label",
        "status",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in preprocessing report: {missing}"
        )

    df = df[df["status"] == "success"].copy()

    if df.empty:
        raise ValueError(
            "No successfully preprocessed videos found."
        )

    df["video_id"] = df["video_id"].astype(str)
    df["split"] = df["split"].astype(str)
    df["label"] = df["label"].astype(str)

    df["processed_path"] = df[
        "processed_path"
    ].apply(lambda x: Path(x))

    invalid_splits = set(df["split"]) - set(SPLITS)

    if invalid_splits:
        raise ValueError(
            f"Unexpected dataset splits: {invalid_splits}"
        )

    if df["video_id"].duplicated().any():
        raise ValueError(
            "Duplicate video_id values found. "
            "Each video must have a unique ID."
        )

    return df


# ============================================================
# 2. LOAD PREPROCESSED VIDEO
# ============================================================

def load_video_array(video_path):

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    frames = np.load(
        video_path,
        allow_pickle=False,
    )

    expected_shape = (
        EXPECTED_FRAMES,
        EXPECTED_HEIGHT,
        EXPECTED_WIDTH,
        3,
    )

    if frames.shape != expected_shape:
        raise ValueError(
            f"Invalid shape: {frames.shape}; "
            f"expected {expected_shape}"
        )

    if frames.dtype == np.uint8:
        return frames

    if not np.isfinite(frames).all():
        raise ValueError(
            "Video contains invalid values."
        )

    if frames.min() < 0 or frames.max() > 1:
        raise ValueError(
            "Pixel values must be between 0 and 1."
        )

    return np.clip(
        frames * 255.0,
        0,
        255,
    ).astype(np.uint8)


# ============================================================
# 3. CREATE EMPTY FEATURES
# ============================================================

def create_empty_features(frame_count):

    return {

        "left_hand": np.zeros(
            (frame_count, HAND_LANDMARKS, COORDINATES),
            dtype=np.float32,
        ),

        "right_hand": np.zeros(
            (frame_count, HAND_LANDMARKS, COORDINATES),
            dtype=np.float32,
        ),

        "pose": np.zeros(
            (frame_count, POSE_LANDMARKS, COORDINATES),
            dtype=np.float32,
        ),

        "face": np.zeros(
            (frame_count, FACE_LANDMARKS, COORDINATES),
            dtype=np.float32,
        ),

        "left_hand_mask": np.zeros(
            frame_count,
            dtype=np.uint8,
        ),

        "right_hand_mask": np.zeros(
            frame_count,
            dtype=np.uint8,
        ),

        "pose_mask": np.zeros(
            frame_count,
            dtype=np.uint8,
        ),

        "face_mask": np.zeros(
            frame_count,
            dtype=np.uint8,
        ),

    }


# ============================================================
# 4. CONVERT MEDIAPIPE LANDMARKS
# ============================================================

def convert_landmarks(
    landmark_list,
    expected_count,
):

    coordinates = np.zeros(
        (expected_count, COORDINATES),
        dtype=np.float32,
    )

    if landmark_list is None:
        return coordinates, False

    if len(landmark_list.landmark) != expected_count:
        return coordinates, False

    for index, landmark in enumerate(
        landmark_list.landmark
    ):

        coordinates[index] = [
            landmark.x,
            landmark.y,
            landmark.z,
        ]

    if not np.isfinite(coordinates).all():
        return np.zeros_like(coordinates), False

    return coordinates, True


# ============================================================
# 5. EXTRACT ONE FRAME
# ============================================================

def extract_frame_landmarks(
    frame,
    holistic,
):

    results = holistic.process(frame)

    frame_features = {}
    masks = {}

    components = {
        "left_hand": (
            results.left_hand_landmarks,
            HAND_LANDMARKS,
        ),

        "right_hand": (
            results.right_hand_landmarks,
            HAND_LANDMARKS,
        ),

        "pose": (
            results.pose_landmarks,
            POSE_LANDMARKS,
        ),

        "face": (
            results.face_landmarks,
            FACE_LANDMARKS,
        ),
    }

    for name, (landmark_list, count) in components.items():

        coordinates, detected = convert_landmarks(
            landmark_list,
            count,
        )

        frame_features[name] = coordinates
        masks[f"{name}_mask"] = int(detected)

    return frame_features, masks


# ============================================================
# 6. EXTRACT COMPLETE VIDEO
# ============================================================

def extract_video_landmarks(video_path):

    frames = load_video_array(video_path)

    frame_count = len(frames)

    features = create_empty_features(frame_count)

    detection_counts = {
        "left_hand": 0,
        "right_hand": 0,
        "pose": 0,
        "face": 0,
    }

    mp_holistic = mp.solutions.holistic

    with mp_holistic.Holistic(

        static_image_mode=False,

        model_complexity=MODEL_COMPLEXITY,

        smooth_landmarks=True,

        enable_segmentation=False,

        refine_face_landmarks=False,

        min_detection_confidence=MIN_DETECTION_CONFIDENCE,

        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,

    ) as holistic:

        for frame_index, frame in enumerate(frames):

            frame_features, masks = (
                extract_frame_landmarks(
                    frame,
                    holistic,
                )
            )

            for component in [
                "left_hand",
                "right_hand",
                "pose",
                "face",
            ]:

                features[component][frame_index] = (
                    frame_features[component]
                )

                mask_name = f"{component}_mask"

                features[mask_name][frame_index] = (
                    masks[mask_name]
                )

                detection_counts[component] += (
                    masks[mask_name]
                )

    detection_rates = {}

    for component, count in detection_counts.items():

        detection_rates[component] = round(
            (count / frame_count) * 100,
            2,
        )

    return features, detection_rates


# ============================================================
# 7. OUTPUT PATH
# ============================================================

def get_output_path(video_id, split):

    return (
        OUTPUT_DIR
        / split
        / f"{video_id}.npz"
    )


# ============================================================
# 8. VALIDATE EXISTING OUTPUT
# ============================================================

def is_valid_existing_output(
    output_path,
    video_id,
    label,
    source_fingerprint=None,
):

    if not output_path.exists():
        return False

    required_keys = [
        "left_hand",
        "right_hand",
        "pose",
        "face",
        "left_hand_mask",
        "right_hand_mask",
        "pose_mask",
        "face_mask",
        "label",
        "video_id",
    ]

    try:

        with np.load(
            output_path,
            allow_pickle=False,
        ) as data:

            if not all(
                key in data.files
                for key in required_keys
            ):
                return False

            expected_shapes = {
                "left_hand": (EXPECTED_FRAMES, 21, 3),
                "right_hand": (EXPECTED_FRAMES, 21, 3),
                "pose": (EXPECTED_FRAMES, 33, 3),
                "face": (EXPECTED_FRAMES, 468, 3),
                "left_hand_mask": (EXPECTED_FRAMES,),
                "right_hand_mask": (EXPECTED_FRAMES,),
                "pose_mask": (EXPECTED_FRAMES,),
                "face_mask": (EXPECTED_FRAMES,),
            }

            for key, expected_shape in expected_shapes.items():

                if data[key].shape != expected_shape:
                    return False

                if not np.isfinite(data[key]).all():
                    return False

            if str(data["video_id"].item()) != video_id:
                return False

            if str(data["label"].item()) != label:
                return False

            if source_fingerprint is not None:
                if "source_fingerprint" not in data.files or str(data["source_fingerprint"].item()) != source_fingerprint:
                    return False

            # Legacy files made with refined landmarks can have an empty face mask.
            if "extractor_version" not in data.files and not np.any(data["face_mask"]):
                return False

        return True

    except Exception:

        logger.warning(
            "Invalid existing output: %s",
            output_path,
        )

        return False


# ============================================================
# 9. ATOMIC SAVE
# ============================================================

def save_features(
    features,
    video_id,
    split,
    label,
    source_fingerprint="",
):

    output_path = get_output_path(
        video_id,
        split,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save to a temporary file first.
    # Rename only after the complete save succeeds.

    fd, temporary_path = tempfile.mkstemp(
        suffix=".npz",
        dir=output_path.parent,
    )

    os.close(fd)

    try:

        np.savez_compressed(

            temporary_path,

            left_hand=features["left_hand"],

            right_hand=features["right_hand"],

            pose=features["pose"],

            face=features["face"],

            left_hand_mask=features["left_hand_mask"],

            right_hand_mask=features["right_hand_mask"],

            pose_mask=features["pose_mask"],

            face_mask=features["face_mask"],

            label=np.asarray(label),

            video_id=np.asarray(video_id),

            extractor_version=np.asarray(EXTRACTOR_VERSION),
            source_fingerprint=np.asarray(source_fingerprint),

        )

        os.replace(
            temporary_path,
            output_path,
        )

    finally:

        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    return output_path


# ============================================================
# 10. SAVE CHECKPOINT REPORT
# ============================================================

def save_checkpoint_report(results):

    if not results:
        return

    df = pd.DataFrame(results)

    CHECKPOINT_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = CHECKPOINT_REPORT.with_suffix(
        ".tmp.csv"
    )

    df.to_csv(
        temporary_path,
        index=False,
    )

    os.replace(
        temporary_path,
        CHECKPOINT_REPORT,
    )


# ============================================================
# 11. PROCESS ONE VIDEO
# ============================================================

def process_video(row):

    video_id = str(row["video_id"])
    split = str(row["split"])
    label = str(row["label"])

    video_path = Path(row["processed_path"])

    output_path = get_output_path(
        video_id,
        split,
    )

    stat = video_path.stat()
    source_fingerprint = fingerprint([stat.st_size, stat.st_mtime_ns, _settings["mediapipe"],
                                      _settings["preprocessing"], EXTRACTOR_VERSION])
    # Skip already completed and valid outputs.

    if is_valid_existing_output(
        output_path,
        video_id,
        label,
        source_fingerprint,
    ) and os.environ.get("ISL_REBUILD") != "1":

        return {

            "video_id": video_id,
            "original_path": str(video_path),
            "feature_path": str(output_path),
            "split": split,
            "label": label,
            "status": "success",
            "result": "skipped_existing",
            "error": None,

        }

    # Extract landmarks.

    features, detection_rates = (
        extract_video_landmarks(video_path)
    )

    # Save immediately after this video finishes.

    output_path = save_features(
        features,
        video_id,
        split,
        label,
        source_fingerprint,
    )

    return {

        "video_id": video_id,
        "original_path": str(video_path),
        "feature_path": str(output_path),
        "split": split,
        "label": label,
        "status": "success",
        "result": "extracted",

        "left_hand_detection_rate": (
            detection_rates["left_hand"]
        ),

        "right_hand_detection_rate": (
            detection_rates["right_hand"]
        ),

        "pose_detection_rate": (
            detection_rates["pose"]
        ),

        "face_detection_rate": (
            detection_rates["face"]
        ),

        "error": None,

    }


# ============================================================
# 12. RESUMABLE DATASET EXTRACTION
# ============================================================

def process_dataset(
    limit=None,
    retry_failed=True,
):

    dataframe = load_preprocessing_report()

    total_videos = len(dataframe)

    # Load the previous checkpoint report.

    previous_results = {}

    if CHECKPOINT_REPORT.exists():

        try:

            previous_df = pd.read_csv(
                CHECKPOINT_REPORT
            )

            for record in previous_df.to_dict(
                orient="records"
            ):

                previous_results[
                    str(record["video_id"])
                ] = record

        except Exception:

            logger.warning(
                "Previous checkpoint report could not be read. "
                "Rebuilding it."
            )

    results = []

    successful = 0
    skipped = 0
    failed = 0

    logger.info(
        "Total videos in preprocessing report: %d",
        total_videos,
    )

    # Use all videos, not only unprocessed videos,
    # so progress percentage reflects the complete dataset.

    if limit is not None:
        dataframe = dataframe.head(limit)

    progress = tqdm(
        dataframe.to_dict(orient="records"),
        desc="Landmark extraction",
        unit="video",
    )

    for row in progress:

        video_id = str(row["video_id"])

        try:

            result = process_video(row)

            if result["result"] == "skipped_existing":
                skipped += 1
            else:
                successful += 1

        except Exception as error:

            logger.exception(
                "Failed video: %s",
                video_id,
            )

            failed += 1

            result = {

                "video_id": video_id,
                "original_path": str(
                    row["processed_path"]
                ),
                "feature_path": None,
                "split": row["split"],
                "label": row["label"],
                "status": "failed",
                "result": "failed",
                "error": str(error),

            }

        results.append(result)

        # Save checkpoint after EVERY video.

        previous_results[video_id] = result

        save_checkpoint_report(
            list(previous_results.values())
        )

        progress.set_postfix(
            completed=successful,
            skipped=skipped,
            failed=failed,
        )

    logger.info("=" * 60)
    logger.info("LANDMARK EXTRACTION SESSION COMPLETED")
    logger.info("Newly extracted: %d", successful)
    logger.info("Skipped existing: %d", skipped)
    logger.info("Failed: %d", failed)
    logger.info("=" * 60)

    return results


# ============================================================
# 13. FINAL REPORT
# ============================================================

def save_final_report(results):

    df = pd.DataFrame(results)

    df.to_csv(
        CHECKPOINT_REPORT,
        index=False,
    )

    summary = {

        "total_videos": int(len(df)),

        "successful_videos": int(
            (df["status"] == "success").sum()
        ),

        "failed_videos": int(
            (df["status"] == "failed").sum()
        ),

        "extractor_version": EXTRACTOR_VERSION,

        "landmark_configuration": {

            "left_hand": 21,
            "right_hand": 21,
            "pose": 33,
            "face": 468,
            "coordinates": 3,

        },

        "splits": {},

    }

    for split in SPLITS:

        split_df = df[df["split"] == split]

        summary["splits"][split] = {

            "total": int(len(split_df)),

            "successful": int(
                (split_df["status"] == "success").sum()
            ),

            "failed": int(
                (split_df["status"] == "failed").sum()
            ),

        }

    summary_path = (
        REPORTS_DIR
        / "landmark_extraction_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    logger.info(
        "Final report saved: %s",
        CHECKPOINT_REPORT,
    )

    logger.info(
        "Summary saved: %s",
        summary_path,
    )


# ============================================================
# 14. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for testing.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    logger.info("=" * 60)
    logger.info("RESUMABLE MEDIAPIPE LANDMARK EXTRACTION")
    logger.info("=" * 60)

    results = process_dataset(
        limit=args.limit,
    )

    save_final_report(results)

    logger.info(
        "LANDMARK EXTRACTION FINISHED"
    )


if __name__ == "__main__":
    main()

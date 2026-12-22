from sign_language.config import DATA_ROOT, ARTIFACT_ROOT
import json
import logging

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from tqdm import tqdm

from sign_language.config import (
    PROJECT_ROOT,
    REPORTS_DIR,
    PROCESSED_DIR,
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

# MediaPipe configuration

MODEL_COMPLEXITY = 1

MIN_DETECTION_CONFIDENCE = 0.5

MIN_TRACKING_CONFIDENCE = 0.5

# Expected preprocessed video shape

EXPECTED_FRAMES = 64

EXPECTED_HEIGHT = 256

EXPECTED_WIDTH = 256

# Number of landmarks

HAND_LANDMARKS = 21

POSE_LANDMARKS = 33

FACE_LANDMARKS = 468

COORDINATES = 3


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

for split in SPLITS:

    (OUTPUT_DIR / split).mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# MEDIAPIPE INITIALIZATION
# ============================================================

mp_holistic = mp.solutions.holistic

mp_drawing = mp.solutions.drawing_utils


# ============================================================
# 1. LOAD PREPROCESSING REPORT
# ============================================================

def load_preprocessing_report():

    if not INPUT_REPORT.exists():

        raise FileNotFoundError(
            f"Preprocessing report not found: {INPUT_REPORT}"
        )

    dataframe = pd.read_csv(INPUT_REPORT)

    required_columns = {
        "video_id",
        "processed_path",
        "split",
        "label",
        "status",
    }

    missing_columns = (
        required_columns - set(dataframe.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    dataframe = dataframe[
        dataframe["status"] == "success"
    ].copy()

    if dataframe.empty:

        raise ValueError(
            "No successfully preprocessed videos found."
        )

    dataframe["processed_path"] = dataframe[
        "processed_path"
    ].apply(
        lambda path: Path(path)
    )

    return dataframe


# ============================================================
# 2. VALIDATE PREPROCESSED VIDEO
# ============================================================

def load_video_array(video_path):

    if not video_path.exists():

        raise FileNotFoundError(
            f"Processed video not found: {video_path}"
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
            f"Unexpected video shape: {frames.shape}. "
            f"Expected: {expected_shape}"
        )

    if not np.isfinite(frames).all():

        raise ValueError(
            "Video contains NaN or infinite pixel values."
        )

    if frames.min() < 0 or frames.max() > 1:

        raise ValueError(
            "Pixel values must be between 0 and 1."
        )

    # Convert normalized RGB float values to uint8.
    # MediaPipe expects an RGB image.

    frames = np.clip(
        frames * 255.0,
        0,
        255,
    ).astype(np.uint8)

    return frames


# ============================================================
# 3. INITIALIZE EMPTY LANDMARK ARRAYS
# ============================================================

def create_empty_features(number_of_frames):

    features = {

        "left_hand": np.zeros(
            (
                number_of_frames,
                HAND_LANDMARKS,
                COORDINATES,
            ),
            dtype=np.float32,
        ),

        "right_hand": np.zeros(
            (
                number_of_frames,
                HAND_LANDMARKS,
                COORDINATES,
            ),
            dtype=np.float32,
        ),

        "pose": np.zeros(
            (
                number_of_frames,
                POSE_LANDMARKS,
                COORDINATES,
            ),
            dtype=np.float32,
        ),

        "face": np.zeros(
            (
                number_of_frames,
                FACE_LANDMARKS,
                COORDINATES,
            ),
            dtype=np.float32,
        ),

        # Detection masks: 1 = detected, 0 = missing.

        "left_hand_mask": np.zeros(
            number_of_frames,
            dtype=np.uint8,
        ),

        "right_hand_mask": np.zeros(
            number_of_frames,
            dtype=np.uint8,
        ),

        "pose_mask": np.zeros(
            number_of_frames,
            dtype=np.uint8,
        ),

        "face_mask": np.zeros(
            number_of_frames,
            dtype=np.uint8,
        ),

    }

    return features


# ============================================================
# 4. CONVERT MEDIAPIPE LANDMARKS TO NUMPY
# ============================================================

def convert_landmarks(
    landmark_list,
    expected_count,
):

    coordinates = np.zeros(
        (
            expected_count,
            COORDINATES,
        ),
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

        return (
            np.zeros_like(coordinates),
            False,
        )

    return coordinates, True


# ============================================================
# 5. EXTRACT LANDMARKS FROM ONE FRAME
# ============================================================

def extract_frame_landmarks(
    frame,
    holistic,
):

    rgb_frame = frame.copy()

    results = holistic.process(rgb_frame)

    frame_features = {

        "left_hand": np.zeros(
            (HAND_LANDMARKS, 3),
            dtype=np.float32,
        ),

        "right_hand": np.zeros(
            (HAND_LANDMARKS, 3),
            dtype=np.float32,
        ),

        "pose": np.zeros(
            (POSE_LANDMARKS, 3),
            dtype=np.float32,
        ),

        "face": np.zeros(
            (FACE_LANDMARKS, 3),
            dtype=np.float32,
        ),

    }

    masks = {

        "left_hand_mask": 0,

        "right_hand_mask": 0,

        "pose_mask": 0,

        "face_mask": 0,

    }

    # Left hand

    coordinates, detected = convert_landmarks(
        results.left_hand_landmarks,
        HAND_LANDMARKS,
    )

    frame_features["left_hand"] = coordinates

    masks["left_hand_mask"] = int(detected)

    # Right hand

    coordinates, detected = convert_landmarks(
        results.right_hand_landmarks,
        HAND_LANDMARKS,
    )

    frame_features["right_hand"] = coordinates

    masks["right_hand_mask"] = int(detected)

    # Body pose

    coordinates, detected = convert_landmarks(
        results.pose_landmarks,
        POSE_LANDMARKS,
    )

    frame_features["pose"] = coordinates

    masks["pose_mask"] = int(detected)

    # Face

    coordinates, detected = convert_landmarks(
        results.face_landmarks,
        FACE_LANDMARKS,
    )

    frame_features["face"] = coordinates

    masks["face_mask"] = int(detected)

    return frame_features, masks, results


# ============================================================
# 6. EXTRACT LANDMARKS FROM COMPLETE VIDEO
# ============================================================

def extract_video_landmarks(
    video_path,
    visualize=False,
):

    frames = load_video_array(video_path)

    number_of_frames = len(frames)

    features = create_empty_features(
        number_of_frames
    )

    detection_counts = {
        "left_hand": 0,
        "right_hand": 0,
        "pose": 0,
        "face": 0,
    }

    with mp_holistic.Holistic(

        static_image_mode=False,

        model_complexity=MODEL_COMPLEXITY,

        smooth_landmarks=True,

        enable_segmentation=False,

        refine_face_landmarks=True,

        min_detection_confidence=MIN_DETECTION_CONFIDENCE,

        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,

    ) as holistic:

        for frame_index, frame in enumerate(frames):

            frame_features, masks, results = (
                extract_frame_landmarks(
                    frame,
                    holistic,
                )
            )

            # Store landmarks.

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

            # Optional visual verification.

            if visualize:

                display_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_RGB2BGR,
                )

                if results.pose_landmarks:

                    mp_drawing.draw_landmarks(

                        display_frame,

                        results.pose_landmarks,

                        mp_holistic.POSE_CONNECTIONS,

                    )

                if results.left_hand_landmarks:

                    mp_drawing.draw_landmarks(

                        display_frame,

                        results.left_hand_landmarks,

                        mp_holistic.HAND_CONNECTIONS,

                    )

                if results.right_hand_landmarks:

                    mp_drawing.draw_landmarks(

                        display_frame,

                        results.right_hand_landmarks,

                        mp_holistic.HAND_CONNECTIONS,

                    )

                if results.face_landmarks:

                    mp_drawing.draw_landmarks(

                        display_frame,

                        results.face_landmarks,

                        mp_holistic.FACEMESH_CONTOURS,

                    )

                cv2.imshow(
                    "ISL Landmark Extraction",
                    display_frame,
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):

                    visualize = False

                    cv2.destroyAllWindows()

    cv2.destroyAllWindows()

    # Detection percentages.

    detection_rates = {}

    for component, count in detection_counts.items():

        detection_rates[component] = round(
            (count / number_of_frames) * 100,
            2,
        )

    return features, detection_rates


# ============================================================
# 7. SAVE EXTRACTED FEATURES
# ============================================================

def save_features(
    features,
    video_id,
    split,
    label,
):

    output_path = (
        OUTPUT_DIR
        / split
        / f"{video_id}.npz"
    )

    np.savez_compressed(

        output_path,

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

    )

    return output_path


# ============================================================
# 8. PROCESS ONE VIDEO
# ============================================================

def process_video(
    row,
    visualize=False,
):

    video_path = row["processed_path"]

    video_id = str(row["video_id"])

    split = str(row["split"])

    label = str(row["label"])

    if split not in SPLITS:

        raise ValueError(
            f"Invalid dataset split: {split}"
        )

    features, detection_rates = (
        extract_video_landmarks(
            video_path,
            visualize=visualize,
        )
    )

    output_path = save_features(
        features,
        video_id,
        split,
        label,
    )

    return {

        "video_id": video_id,

        "original_path": str(video_path),

        "feature_path": str(output_path),

        "split": split,

        "label": label,

        "status": "success",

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
# 9. PROCESS DATASET
# ============================================================

def process_dataset(
    max_videos=None,
    visualize_first=False,
):

    dataframe = load_preprocessing_report()

    results = []

    if max_videos is not None:

        dataframe = dataframe.head(max_videos)

    logger.info(
        "Videos selected for landmark extraction: %d",
        len(dataframe),
    )

    for index, row in enumerate(

        tqdm(
            dataframe.to_dict(orient="records"),

            desc="Extracting landmarks",

        )

    ):

        try:

            result = process_video(

                row,

                visualize=(
                    visualize_first and index == 0
                ),

            )

        except Exception as error:

            logger.exception(
                "Failed processing video %s",
                row["video_id"],
            )

            result = {

                "video_id": row["video_id"],

                "original_path": str(
                    row["processed_path"]
                ),

                "feature_path": None,

                "split": row["split"],

                "label": row["label"],

                "status": "failed",

                "left_hand_detection_rate": None,

                "right_hand_detection_rate": None,

                "pose_detection_rate": None,

                "face_detection_rate": None,

                "error": str(error),

            }

        results.append(result)

    return results


# ============================================================
# 10. SAVE EXTRACTION REPORT
# ============================================================

def save_report(results):

    report_df = pd.DataFrame(results)

    report_path = (
        REPORTS_DIR
        / "landmark_extraction_report.csv"
    )

    report_df.to_csv(
        report_path,
        index=False,
    )

    summary = {

        "total_videos": int(len(report_df)),

        "successful_videos": int(
            (report_df["status"] == "success").sum()
        ),

        "failed_videos": int(
            (report_df["status"] == "failed").sum()
        ),

        "landmark_configuration": {

            "left_hand": 21,

            "right_hand": 21,

            "pose": 33,

            "face": 468,

            "coordinates_per_landmark": 3,

        },

        "splits": {},

    }

    for split in SPLITS:

        split_df = report_df[
            report_df["split"] == split
        ]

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
        "Landmark extraction report saved: %s",
        report_path,
    )

    logger.info(
        "Landmark extraction summary saved: %s",
        summary_path,
    )


# ============================================================
# 11. MAIN
# ============================================================

def main():

    logger.info("=" * 60)

    logger.info(
        "STARTING MEDIAPIPE LANDMARK EXTRACTION"
    )

    logger.info("=" * 60)

    import argparse
    parser = argparse.ArgumentParser(description="Extract landmarks")
    parser.add_argument("--limit", type=int, default=None, help="Limit videos for a smoke test")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    # Limit videos only for a smoke test.
    # Set max_videos=None after validating the results.

    results = process_dataset(

        max_videos=args.limit,

        visualize_first=False,

    )

    save_report(results)

    logger.info("=" * 60)

    logger.info(
        "LANDMARK EXTRACTION FINISHED"
    )

    logger.info("=" * 60)


if __name__ == "__main__":

    main()

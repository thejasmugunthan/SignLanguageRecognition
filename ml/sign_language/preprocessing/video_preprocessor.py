import os
import json
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

from sign_language.config import (
    DATASET_ROOT,
    SPLITS_DIR,
    REPORTS_DIR,
    PROCESSED_DIR,
)


# ============================================================
# CONFIGURATION
# ============================================================

SPLIT_DIR = SPLITS_DIR

OUTPUT_DIR = PROCESSED_DIR

SPLITS = ["train", "validation", "test"]

# Initial preprocessing configuration.
# Review these values after inspecting your dataset statistics.

TARGET_FPS = 15
TARGET_FRAMES = 64

FRAME_WIDTH = 256
FRAME_HEIGHT = 256

MIN_FRAMES = 8

SUPPORTED_FORMATS = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
)


# ============================================================
# DIRECTORY SETUP
# ============================================================

for split in SPLITS:
    (OUTPUT_DIR / split).mkdir(
        parents=True,
        exist_ok=True,
    )

REPORTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 1. READ VIDEO SPLIT CSV
# ============================================================

def load_split(split_name):

    csv_path = SPLIT_DIR / f"{split_name}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Split CSV not found: {csv_path}"
        )

    dataframe = pd.read_csv(csv_path)

    if dataframe.empty:
        raise ValueError(
            f"{split_name}.csv contains no records."
        )

    if not {"video", "class_name"}.issubset(dataframe.columns):
        raise ValueError(
            f"Required columns 'video' and 'class_name' missing in {csv_path}"
        )

    return dataframe


# ============================================================
# 2. RESIZE FRAME WITH ASPECT RATIO PRESERVATION
# ============================================================

def resize_and_pad(frame):

    height, width = frame.shape[:2]

    if height <= 0 or width <= 0:
        raise ValueError("Invalid frame dimensions.")

    scale = min(
        FRAME_WIDTH / width,
        FRAME_HEIGHT / height,
    )

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    resized = cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )

    canvas = np.zeros(
        (FRAME_HEIGHT, FRAME_WIDTH, 3),
        dtype=np.uint8,
    )

    x_offset = (FRAME_WIDTH - new_width) // 2
    y_offset = (FRAME_HEIGHT - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width,
    ] = resized

    return canvas


# ============================================================
# 3. SAMPLE VIDEO FRAMES
# ============================================================

def extract_frames(video_path):

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(source_fps) or source_fps <= 0:
            raise RuntimeError(
                "Invalid or unavailable video FPS."
            )

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total_frames <= 0:
            raise RuntimeError(
                "Video contains no readable frames."
            )

        duration = total_frames / source_fps

        # Sample approximately TARGET_FPS frames per second.
        sample_interval = max(
            1,
            int(round(source_fps / TARGET_FPS)),
        )

        frames = []

        frame_index = 0

        while True:

            success, frame = capture.read()

            if not success:
                break

            if frame_index % sample_interval == 0:

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                frame = resize_and_pad(frame)

                frames.append(frame)

            frame_index += 1

        if len(frames) < MIN_FRAMES:
            raise RuntimeError(
                f"Insufficient readable sampled frames: "
                f"{len(frames)}"
            )

        return np.asarray(frames, dtype=np.uint8), {
            "source_fps": float(source_fps),
            "source_frames": total_frames,
            "source_duration": float(duration),
            "sampled_frames": len(frames),
        }

    finally:
        capture.release()


# ============================================================
# 4. TEMPORAL RESAMPLING
# ============================================================

def temporal_resample(frames):

    current_frames = len(frames)

    if current_frames < MIN_FRAMES:
        raise ValueError(
            "Not enough frames for temporal resampling."
        )

    if current_frames == TARGET_FRAMES:
        return frames

    # Select evenly distributed frames.
    indices = np.linspace(
        0,
        current_frames - 1,
        TARGET_FRAMES,
    )

    indices = np.round(indices).astype(np.int32)

    return frames[indices]


# ============================================================
# 5. NORMALIZATION
# ============================================================

def normalize_frames(frames):

    frames = frames.astype(np.float32)

    frames /= 255.0

    return frames


# ============================================================
# 6. PROCESS INDIVIDUAL VIDEO
# ============================================================

def process_video(row, split_name, index):

    video_path = DATASET_ROOT / Path(row["video"])

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if video_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported video format: {video_path.suffix}"
        )

    video_id = f"{index:07d}_{video_path.stem}"
    output_path = OUTPUT_DIR / split_name / f"{video_id}.npy"
    sidecar = output_path.with_suffix(".json")
    stat = video_path.stat()
    fingerprint = {
        "source": str(video_path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "settings": [TARGET_FPS, TARGET_FRAMES, FRAME_WIDTH, FRAME_HEIGHT, MIN_FRAMES],
        "version": 1,
    }
    if output_path.exists() and sidecar.exists() and os.environ.get("ISL_REBUILD") != "1":
        try:
            cached = json.loads(sidecar.read_text(encoding="utf-8"))
            array = np.load(output_path, mmap_mode="r", allow_pickle=False)
            valid = array.shape == (TARGET_FRAMES, FRAME_HEIGHT, FRAME_WIDTH, 3) and array.dtype == np.float32
            del array
            if valid and cached["fingerprint"] == fingerprint:
                return cached["result"]
        except (OSError, ValueError, KeyError):
            pass

    frames, metadata = extract_frames(video_path)

    frames = temporal_resample(frames)

    frames = normalize_frames(frames)

    # Use a unique filename to prevent overwriting videos
    # with identical filenames in different class folders.
    video_id = f"{index:07d}_{video_path.stem}"

    output_path = (
        OUTPUT_DIR
        / split_name
        / f"{video_id}.npy"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary = output_path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, frames, allow_pickle=False)
    temporary.replace(output_path)

    label = row["class_name"]

    result = {
        "video_id": video_id,
        "original_path": str(video_path),
        "processed_path": str(output_path),
        "split": split_name,
        "label": label,
        "status": "success",
        "output_shape": str(frames.shape),
        "source_fps": metadata["source_fps"],
        "source_frames": metadata["source_frames"],
        "source_duration": metadata["source_duration"],
        "sampled_frames": metadata["sampled_frames"],
        "error": None,
    }

    sidecar.write_text(json.dumps({"fingerprint": fingerprint, "result": result}), encoding="utf-8")
    return result


# ============================================================
# 7. PROCESS COMPLETE DATASET SPLIT
# ============================================================

def process_split(split_name):

    print("\n" + "=" * 60)
    print(f"PROCESSING: {split_name.upper()}")
    print("=" * 60)

    dataframe = load_split(split_name)

    results = []

    success_count = 0
    failed_count = 0

    for index, row in enumerate(
        tqdm(
            dataframe.to_dict(orient="records"),
            desc=f"Processing {split_name}",
        )
    ):

        try:

            result = process_video(
                row,
                split_name,
                index,
            )

            success_count += 1

        except Exception as error:

            result = {
                "video_id": None,
                "original_path": str(row.get("video")),
                "processed_path": None,
                "split": split_name,
                "label": row.get("class_name"),
                "status": "failed",
                "output_shape": None,
                "source_fps": None,
                "source_frames": None,
                "source_duration": None,
                "sampled_frames": None,
                "error": str(error),
            }

            failed_count += 1

        results.append(result)

    print(f"\nTotal videos: {len(dataframe)}")
    print(f"Successfully processed: {success_count}")
    print(f"Failed: {failed_count}")

    return results


# ============================================================
# 8. SAVE REPORTS
# ============================================================

def save_reports(results):

    report_df = pd.DataFrame(results)

    report_path = (
        REPORTS_DIR / "preprocessing_report.csv"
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
        "target_fps": TARGET_FPS,
        "target_frames": TARGET_FRAMES,
        "frame_width": FRAME_WIDTH,
        "frame_height": FRAME_HEIGHT,
        "normalization": "pixel_values / 255.0",
        "splits": {},
    }

    for split_name in SPLITS:

        split_df = report_df[
            report_df["split"] == split_name
        ]

        summary["splits"][split_name] = {
            "total": int(len(split_df)),
            "successful": int(
                (split_df["status"] == "success").sum()
            ),
            "failed": int(
                (split_df["status"] == "failed").sum()
            ),
        }

    summary_path = (
        REPORTS_DIR / "preprocessing_summary.json"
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

    print("\nReports saved:")
    print(report_path)
    print(summary_path)


# ============================================================
# 9. MAIN
# ============================================================

def main():

    all_results = []

    for split_name in SPLITS:

        results = process_split(split_name)

        all_results.extend(results)

    save_reports(all_results)

    print("\n" + "=" * 60)
    print("VIDEO PREPROCESSING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()

import time
import os
import cv2
import csv
import hashlib

from collections import Counter, defaultdict

from sign_language.config import DATASET_ROOT, REPORTS_DIR


# ==================================================
# 1. CONFIGURATION
# ==================================================

VIDEO_FORMATS = (
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".mpeg",
    ".mpg"
)

HASH_CHUNK_SIZE = 1024 * 1024


# ==================================================
# 2. FIND ALL VIDEO FILES
# ==================================================

def find_videos():

    videos = []

    print("Searching for video files...")

    for root, folders, files in os.walk(DATASET_ROOT):

        for file in files:

            if file.lower().endswith(VIDEO_FORMATS):

                video_path = os.path.join(root, file)

                videos.append(video_path)

    videos.sort()

    print(f"Found {len(videos)} videos.")

    return videos


# ==================================================
# 3. INSPECT VIDEO INFORMATION
# ==================================================

def get_video_information(video_path):

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():

        return {
            "readable": False,
            "fps": None,
            "frames": None,
            "duration": None,
            "width": None,
            "height": None
        }

    # Get video properties

    fps = video.get(cv2.CAP_PROP_FPS)

    total_frames = video.get(cv2.CAP_PROP_FRAME_COUNT)

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))

    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Check whether the first frame can be decoded

    success, frame = video.read()

    video.release()

    # Calculate duration

    duration = None

    if fps > 0 and total_frames > 0:

        duration = round(total_frames / fps, 2)

    return {
        "readable": bool(success),
        "fps": round(fps, 2) if fps > 0 else None,
        "frames": int(total_frames) if total_frames > 0 else None,
        "duration": duration,
        "width": width if width > 0 else None,
        "height": height if height > 0 else None
    }


# ==================================================
# 4. IDENTIFY CATEGORY AND SIGN LABEL
# ==================================================

def get_sign_label(video_path):

    relative_path = os.path.relpath(
        video_path,
        DATASET_ROOT
    )

    from sign_language.labels import sign_key
    key = sign_key(relative_path)
    if not key:
        return "Unknown", "Unknown"
    return tuple(key.split("/", 1)) if "/" in key else ("Flat", key)


# ==================================================
# 5. CALCULATE SHA-256 HASH
# ==================================================

def calculate_video_hash(video_path):

    sha256 = hashlib.sha256()

    with open(video_path, "rb") as video:

        while True:

            chunk = video.read(HASH_CHUNK_SIZE)

            if not chunk:

                break

            sha256.update(chunk)

    return sha256.hexdigest()


# ==================================================
# 6. FIND DUPLICATE VIDEOS
# ==================================================

def find_duplicate_videos(videos):

    print("\nChecking duplicate videos...")

    # First group videos by file size

    size_groups = defaultdict(list)

    for video_path in videos:

        file_size = os.path.getsize(video_path)

        size_groups[file_size].append(video_path)

    # Only compare files having the same size

    duplicate_groups = []

    possible_duplicates = [
        files
        for files in size_groups.values()
        if len(files) > 1
    ]

    total_to_check = sum(
        len(files)
        for files in possible_duplicates
    )

    checked = 0

    for files in possible_duplicates:

        hash_groups = defaultdict(list)

        for video_path in files:

            video_hash = calculate_video_hash(video_path)

            hash_groups[video_hash].append(video_path)

            checked += 1

            if checked % 100 == 0 or checked == total_to_check:

                print(
                    f"Duplicate check: {checked}/{total_to_check}"
                )

        # Same hash means exact duplicate files

        for video_hash, matching_files in hash_groups.items():

            if len(matching_files) > 1:

                duplicate_groups.append({
                    "hash": video_hash,
                    "files": matching_files
                })

    print("Duplicate checking completed.")

    return duplicate_groups


# ==================================================
# 7. SAVE CSV REPORT
# ==================================================

def save_csv(filename, headers, rows):

    os.makedirs(REPORTS_DIR, exist_ok=True)

    file_path = os.path.join(
        REPORTS_DIR,
        filename
    )

    with open(
        file_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow(headers)

        writer.writerows(rows)

    print(f"Saved: {filename}")


# ==================================================
# 8. MAIN DATASET INSPECTION
# ==================================================

def inspect_dataset():

    print("\n====================================")
    print("SIGN LANGUAGE DATASET INSPECTION")
    print("====================================\n")

    # Check dataset directory

    if not os.path.isdir(DATASET_ROOT):

        print("ERROR: Dataset folder not found.")

        return

    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Find all videos

    videos = find_videos()

    if not videos:

        print("No videos found.")

        return

    # Store results

    video_report = []

    class_counts = Counter()

    unreadable_videos = []

    resolution_counts = Counter()

    # Inspect each video

    print("\nStarting video inspection...\n")

    total_videos = len(videos)

    started = time.monotonic()
    for number, video_path in enumerate(videos, start=1):

        # Identify category and sign

        category, sign_label = get_sign_label(video_path)

        # Read video information

        information = get_video_information(video_path)

        # Get relative path

        relative_path = os.path.relpath(
            video_path,
            DATASET_ROOT
        )

        # Count videos per sign

        class_counts[(category, sign_label)] += 1

        # Track unreadable videos

        if not information["readable"]:

            unreadable_videos.append(relative_path)

        # Count video resolutions

        if information["width"] and information["height"]:

            resolution = (
                f"{information['width']}x{information['height']}"
            )

            resolution_counts[resolution] += 1

        # Store video information

        video_report.append([
            relative_path,
            category,
            sign_label,
            information["readable"],
            information["fps"],
            information["frames"],
            information["duration"],
            information["width"],
            information["height"]
        ])

        # Display progress

        if number == 1 or number % 10 == 0 or number == total_videos:

            percentage = (number / total_videos) * 100

            print(
                f"Video inspection: {number}/{total_videos} "
                f"({percentage:.1f}%) | inspection ETA {(time.monotonic()-started)*(total_videos-number)/number/60:.1f} min"
            )

    # ==================================================
    # 9. CLASS DISTRIBUTION REPORT
    # ==================================================

    class_report = []

    for (category, sign), count in sorted(class_counts.items()):

        class_report.append([
            category,
            sign,
            count
        ])

    # ==================================================
    # 10. DUPLICATE DETECTION
    # ==================================================

    duplicate_groups = find_duplicate_videos(videos)

    duplicate_report = []

    for group_number, group in enumerate(
        duplicate_groups,
        start=1
    ):

        for file_path in group["files"]:

            duplicate_report.append([
                group_number,
                group["hash"],
                os.path.relpath(file_path, DATASET_ROOT),
                len(group["files"])
            ])

    # ==================================================
    # 11. UNREADABLE VIDEO REPORT
    # ==================================================

    unreadable_report = [
        [video]
        for video in unreadable_videos
    ]

    # ==================================================
    # 12. RESOLUTION REPORT
    # ==================================================

    resolution_report = []

    for resolution, count in sorted(resolution_counts.items()):

        resolution_report.append([
            resolution,
            count
        ])

    # ==================================================
    # 13. SAVE ALL REPORTS
    # ==================================================

    save_csv(
        "video_metadata.csv",
        [
            "video_path",
            "category",
            "sign_label",
            "readable",
            "fps",
            "total_frames",
            "duration_seconds",
            "width",
            "height"
        ],
        video_report
    )

    save_csv(
        "class_distribution.csv",
        [
            "category",
            "sign_label",
            "video_count"
        ],
        class_report
    )

    save_csv(
        "duplicate_videos.csv",
        [
            "group_id",
            "sha256",
            "video_path",
            "duplicate_count"
        ],
        duplicate_report
    )

    save_csv(
        "unreadable_videos.csv",
        [
            "video_path"
        ],
        unreadable_report
    )

    save_csv(
        "resolution_distribution.csv",
        [
            "resolution",
            "video_count"
        ],
        resolution_report
    )

    # ==================================================
    # 14. DISPLAY FINAL SUMMARY
    # ==================================================

    print("\n====================================")
    print("DATASET INSPECTION SUMMARY")
    print("====================================")

    print("Total videos:", total_videos)

    print("Total sign classes:", len(class_counts))

    print("Unreadable videos:", len(unreadable_videos))

    print("Duplicate groups:", len(duplicate_groups))

    print("\nResolution distribution:")

    for resolution, count in sorted(resolution_counts.items()):

        print(f"{resolution}: {count} videos")

    print("\nReports saved in:", REPORTS_DIR)

    print("\nDataset inspection completed successfully!")


# ==================================================
# 15. EXECUTE PROGRAM
# ==================================================

if __name__ == "__main__":

    inspect_dataset()

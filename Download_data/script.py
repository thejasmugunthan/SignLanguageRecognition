
import requests
import os
import zipfile
import shutil
from tqdm import tqdm

# =====================================================
# CONFIGURATION
# =====================================================

BASE_URL = "https://zenodo.org/api/records/4010759"

OUTPUT_DIR = os.path.abspath("INCLUDE_Dataset")

CHUNK_SIZE = 1024 * 1024  # 1 MB

SAFETY_BUFFER_GB = 5

TIMEOUT = (30, 120)


# =====================================================
# UTILITY FUNCTIONS
# =====================================================

def gb(size):
    return size / (1024 ** 3)


def calculate_folder_size(folder):

    total_size = 0

    for root, dirs, files in os.walk(folder):

        for filename in files:

            path = os.path.join(root, filename)

            try:
                total_size += os.path.getsize(path)

            except OSError:
                pass

    return total_size


# =====================================================
# FETCH DATASET INFORMATION
# =====================================================

def fetch_dataset_info():

    print("\nFetching dataset information...")

    response = requests.get(
        BASE_URL,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    files = data["files"]

    total_size = sum(
        file["size"] for file in files
    )

    return files, total_size


# =====================================================
# STORAGE CHECK
# =====================================================

def check_storage(required_bytes):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    disk = shutil.disk_usage(OUTPUT_DIR)

    available = disk.free

    required = required_bytes + (
        SAFETY_BUFFER_GB * 1024 ** 3
    )

    print("\n" + "=" * 65)

    print("STORAGE INFORMATION")

    print("=" * 65)

    print(f"Total disk space       : {gb(disk.total):.2f} GB")

    print(f"Used disk space        : {gb(disk.used):.2f} GB")

    print(f"Available disk space   : {gb(available):.2f} GB")

    print(f"Dataset download size  : {gb(required_bytes):.2f} GB")

    print(f"Safety buffer          : {SAFETY_BUFFER_GB} GB")

    print(f"Minimum required       : {gb(required):.2f} GB")

    print("=" * 65)

    if available < required:

        print("\nERROR: Insufficient disk space!")

        print(
            f"Additional space needed: "
            f"{gb(required - available):.2f} GB"
        )

        return False

    print("\nStorage check PASSED!")

    return True


# =====================================================
# DOWNLOAD FILE WITH RESUME SUPPORT
# =====================================================

def download_file(file_info, overall):

    filename = file_info["key"]

    download_url = file_info["links"]["self"]

    file_size = file_info["size"]

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    print("\n" + "-" * 65)

    print(f"Downloading: {filename}")

    print(f"File size: {gb(file_size):.2f} GB")

    print("-" * 65)

    # Check whether the file already exists

    existing_size = 0

    if os.path.exists(output_path):

        existing_size = os.path.getsize(output_path)

        if existing_size == file_size:

            print("File already downloaded. Skipping.")

            overall.update(file_size)

            return

        if existing_size > file_size:

            os.remove(output_path)

            existing_size = 0

    headers = {}

    if existing_size > 0:

        headers["Range"] = f"bytes={existing_size}-"

    with requests.get(
        download_url,
        headers=headers,
        stream=True,
        timeout=TIMEOUT
    ) as response:

        response.raise_for_status()

        # Check whether server supports range requests

        if existing_size > 0 and response.status_code == 206:

            mode = "ab"

            downloaded = existing_size

        else:

            mode = "wb"

            downloaded = 0

            if existing_size > 0:

                print("Server does not support resume. Restarting file.")

        with open(output_path, mode) as file:

            with tqdm(
                total=file_size,
                initial=downloaded,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc="DOWNLOAD",
                ncols=110
            ) as progress:

                for chunk in response.iter_content(
                    chunk_size=CHUNK_SIZE
                ):

                    if chunk:

                        file.write(chunk)

                        progress.update(len(chunk))

                        overall.update(len(chunk))

    # Verify download

    actual_size = os.path.getsize(output_path)

    if actual_size != file_size:

        raise RuntimeError(
            f"Download incomplete: {filename}\n"
            f"Expected: {file_size} bytes\n"
            f"Received: {actual_size} bytes"
        )

    print(f"\nDownload verified: {filename}")

    # Extract archive

    if filename.lower().endswith(".zip"):

        extract_zip(output_path)


# =====================================================
# EXTRACT ZIP WITH PROGRESS
# =====================================================

def extract_zip(zip_path):

    print("\nExtracting:", os.path.basename(zip_path))

    with zipfile.ZipFile(zip_path, "r") as archive:

        members = archive.infolist()

        total_files = len(members)

        total_uncompressed = sum(
            member.file_size for member in members
        )

        disk = shutil.disk_usage(OUTPUT_DIR)

        print(
            f"Uncompressed size: "
            f"{gb(total_uncompressed):.2f} GB"
        )

        print(
            f"Available space: "
            f"{gb(disk.free):.2f} GB"
        )

        if disk.free < total_uncompressed + (
            SAFETY_BUFFER_GB * 1024 ** 3
        ):

            raise RuntimeError(
                "Insufficient disk space for extraction."
            )

        with tqdm(
            total=total_files,
            desc="EXTRACTION",
            unit="files",
            ncols=110
        ) as progress:

            for member in members:

                archive.extract(member, OUTPUT_DIR)

                progress.update(1)

    print("\nExtraction completed successfully!")


# =====================================================
# FINAL STORAGE REPORT
# =====================================================

def final_report():

    disk = shutil.disk_usage(OUTPUT_DIR)

    folder_size = calculate_folder_size(OUTPUT_DIR)

    print("\n" + "=" * 65)

    print("FINAL DATASET STORAGE REPORT")

    print("=" * 65)

    print(f"Dataset location       : {OUTPUT_DIR}")

    print(f"Dataset folder size    : {gb(folder_size):.2f} GB")

    print(f"Remaining disk space   : {gb(disk.free):.2f} GB")

    print(f"Total disk capacity    : {gb(disk.total):.2f} GB")

    print("=" * 65)


# =====================================================
# MAIN
# =====================================================

def main():

    print("\n")

    print("=" * 65)

    print("       INCLUDE INDIAN SIGN LANGUAGE DATASET")

    print("              DOWNLOAD MANAGER")

    print("=" * 65)

    try:

        # Step 1: Fetch dataset information

        files, total_size = fetch_dataset_info()

        print(f"\nTotal files: {len(files)}")

        print(
            f"Total download size: "
            f"{gb(total_size):.2f} GB"
        )

        # Step 2: Check storage

        if not check_storage(total_size):

            print("\nDownload cancelled.")

            return

        # Step 3: Download all files

        print("\nStarting dataset download...\n")

        with tqdm(
            total=total_size,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="OVERALL DOWNLOAD",
            ncols=110
        ) as overall:

            for index, file_info in enumerate(
                files,
                start=1
            ):

                print(
                    f"\nFILE {index}/{len(files)}"
                )

                download_file(
                    file_info,
                    overall
                )

        # Step 4: Final report

        print("\nALL DATASET FILES DOWNLOADED SUCCESSFULLY!")

        final_report()

    except requests.exceptions.RequestException as error:

        print("\nNETWORK ERROR:", error)

        print(
            "\nRun the script again to retry. "
            "Existing partial files may resume if supported by Zenodo."
        )

    except Exception as error:

        print("\nERROR:", error)

        print(
            "\nCheck your disk space and downloaded files."
        )


# =====================================================
# ENTRY POINT
# =====================================================

if __name__ == "__main__":

    main()

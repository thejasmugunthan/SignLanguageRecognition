"""Automatic workflows for local development and Colab training."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def in_colab():
    if os.environ.get("ISL_RUNTIME") == "colab" or os.environ.get("COLAB_RELEASE_TAG"):
        return True
    if sys.platform != "linux" or not Path("/content").exists():
        return False
    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


def colab_workflow(run_stage, model="all", resume=False):
    drive = Path("/content/drive/MyDrive")
    if not drive.is_dir():
        print("Mount Drive in a Colab cell with drive.mount('/content/drive') first.")
        return 1
    base = drive / "SignLanguageRecognition"
    data = Path(os.environ.get("ISL_DATA_ROOT", base / "data"))
    dataset = Path(os.environ.get("ISL_DATASET_ROOT", data / "raw/INCLUDE_Dataset"))
    if not dataset.is_dir():
        print(f"Dataset folder not found: {dataset}")
        return 1
    os.environ["ISL_DATA_ROOT"] = str(data)
    os.environ.setdefault("ISL_ARTIFACT_ROOT", str(base / "artifacts"))
    print("Colab workflow: inspect, validate, split, preprocess, extract, build, normalize, train, validate.", flush=True)
    print("Data:", data, "| Artifacts:", os.environ["ISL_ARTIFACT_ROOT"], flush=True)
    for stage in ("2", "3", "4", "5", "6", "7", "8", "9", "10"):
        code = run_stage(stage, model, resume if stage == "9" else False)
        if code:
            print(f"Stopped at stage {stage} (exit {code}).")
            return code
    print("Validation complete. Use stage 12 for the final test.")
    return 0


def local_training_workflow(run_stage, model="all", resume=False):
    """Run the complete ML pipeline on this computer."""
    data = Path(os.environ.get("ISL_DATA_ROOT", ROOT / "data")).expanduser().resolve()
    dataset = Path(os.environ.get("ISL_DATASET_ROOT", data / "raw/INCLUDE_Dataset")).expanduser().resolve()
    if not dataset.is_dir():
        print(f"Dataset folder not found: {dataset}")
        print("Set ISL_DATASET_ROOT to the local folder containing your INCLUDE videos.")
        return 1
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
    if not any(path.suffix.lower() in extensions for path in dataset.rglob("*") if path.is_file()):
        print(f"No videos found under {dataset}. Extract the dataset first.")
        return 1
    os.environ["ISL_DATA_ROOT"] = str(data)
    os.environ["ISL_DATASET_ROOT"] = str(dataset)
    print(f"Local training: dataset={dataset}, model={model}", flush=True)
    print("Running inspection, validation, splitting, preprocessing, features, training and evaluation.", flush=True)
    for stage in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12"):
        code = run_stage(stage, model, resume if stage == "9" else False)
        if code:
            print(f"Stopped at stage {stage} (exit {code}).")
            return code
    print("Training and evaluation completed.")
    return 0


def local_workflow(run_stage):
    frontend = ROOT / "apps/frontend"
    vite = frontend / "node_modules/vite/bin/vite.js"
    node = shutil.which("node")
    if not node or not vite.is_file():
        print("Install Node.js and run npm ci in apps/frontend first.")
        return 1
    bundle = os.environ.get("ISL_BUNDLE_DIR")
    artifacts = Path(os.environ.get("ISL_ARTIFACT_ROOT", ROOT / "artifacts"))
    if bundle:
        required = [Path(bundle) / name for name in
                    ("manifest.json", "model.pth", "label_map.json", "normalization_statistics.json")]
    else:
        data = Path(os.environ.get("ISL_DATA_ROOT", ROOT / "data"))
        required = [artifacts / "reports/best_model.json",
                    data / "features/engineered/label_map.json",
                    data / "features/normalized/normalization_statistics.json"]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        print("Missing model files. Export a trained bundle and set ISL_BUNDLE_DIR.")
        print("\n".join(missing))
        return 1
    code = run_stage("1")
    if code:
        return code
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "ml") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("ISL_INFERENCE_DEVICE", "cpu")
    commands = [
        ([sys.executable, "-m", "uvicorn", "apps.backend.main:app", "--host", "127.0.0.1", "--port", "8000"], ROOT),
        ([node, str(vite), "--host", "127.0.0.1", "--port", "5173", "--strictPort"], frontend),
    ]
    processes = []
    try:
        for command, cwd in commands:
            processes.append(subprocess.Popen(command, cwd=cwd, env=env))
        print("Open http://127.0.0.1:5173 for webcam and speech. Press Ctrl+C to stop.", flush=True)
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
        return next((process.returncode or 1 for process in processes if process.poll() is not None), 1)
    except KeyboardInterrupt:
        return 0
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def automatic_workflow(run_stage, model="all", resume=False):
    if in_colab():
        print("Detected Google Colab.")
        return colab_workflow(run_stage, model, resume)
    print("Detected local environment.")
    return local_training_workflow(run_stage, model, resume)

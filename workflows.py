"""Compatibility entry points for the shared pipeline and local application."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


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


def automatic_workflow(run_stage=None, model="all", resume=False):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "ml") + os.pathsep + env.get("PYTHONPATH", "")
    command = [sys.executable, "-m", "sign_language.pipeline.run", "--workflow", "auto", "--model", model]
    if resume:
        command.append("--resume")
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode

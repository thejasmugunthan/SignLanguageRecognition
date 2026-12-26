"""Run the pilot locally alongside the existing app."""
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
variants = {
    "": ("pilot", 8010, 5174),
    "--mixed": ("mixed", 8011, 5175),
    "--context": ("full_context", 8016, 5180),
    "--demo": ("demo50", 8018, 5182),
    "--expanded": ("full_context_v2", 8017, 5181),
    "--amrita": ("full_amrita", 8015, 5179),
    "--camera": ("full_camera", 8014, 5178),
    "--adapt": ("full_adapt", 8013, 5177),
    "--full": ("full_recovered", 8012, 5176),
}
option = " ".join(sys.argv[1:])
if option not in variants:
    sys.exit("Usage: python scripts/run_pilot.py [--mixed | --full | --adapt | --camera | --amrita | --context | --expanded | --demo]")
folder, backend, frontend = variants[option]
dist = ROOT/"artifacts/connect"/f"{folder}-ui" if option else ROOT/"apps/frontend/dist"
if option in ("--camera", "--amrita", "--context", "--expanded", "--demo"):
    os.environ["ISL_CAMERA"] = "1"
if option in ("--full", "--adapt", "--camera", "--amrita", "--context", "--expanded", "--demo"):
    os.environ["ISL_FULL_MODEL"] = "1"
os.environ.update(PYTHONPATH=os.pathsep.join(map(str, (ROOT/"ml", ROOT))),
                  ISL_CONNECT_DIR=str(ROOT/"artifacts/connect"/folder), OMP_NUM_THREADS="3")
if not (Path(os.environ["ISL_CONNECT_DIR"])/"metrics.json").exists():
    sys.exit("Selected model is unavailable.")
subprocess.run(["npm", "run", "build", "--", "--outDir", str(dist)], cwd=ROOT/"apps/frontend", check=True)
processes = []
try:
    processes.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "apps.backend.main:app",
                                       "--host", "127.0.0.1", "--port", str(backend)]))
    processes.append(subprocess.Popen([sys.executable, "-m", "http.server", str(frontend),
                                       "--bind", "127.0.0.1"], cwd=dist))
    while all(p.poll() is None for p in processes):
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    for p in processes:
        if p.poll() is None:
            p.terminate()
    for p in processes:
        p.wait()

"""Local pilot evidence and automatic gated full run."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from sign_language.models.connect import sha256
from sign_language.pipeline.pilot_gate import evaluate_gate

ROOT = Path(__file__).resolve().parents[1]
PILOT = Path(os.environ.get("ISL_CONNECT_DIR", ROOT / "artifacts/connect/pilot")).resolve()
FULL = PILOT.parent / "full"


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def status():
    model = sha256(PILOT / "best.pt")
    labels = read(ROOT / "ml/configs/connect_pilot.json")
    live = [read(p) for p in sorted((PILOT/model).glob("live-*.json"))]
    vocabulary = list(read(PILOT/"label_map.json", {}))
    full = len(vocabulary) > 30
    unseen = read(PILOT/("fresh.json" if full else "unseen.json"))
    if full and (not unseen or not all(unseen.get(k) is True for k in ("independent","reviewed","new_signers"))):
        unseen = None
    report = evaluate_gate(model, labels, unseen, read(PILOT/"external.json"), live,
                           prediction_labels=vocabulary)
    report["full_model"] = full
    return report


def maybe_start():
    report = status()
    if report["passed"] and not report.get("full_model"):
        FULL.mkdir(parents=True, exist_ok=True)
        with (FULL/"workflow.log").open("a") as log:
            subprocess.Popen([sys.executable, "-u", "-m", "scripts.connect_control", "--worker"],
                             cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                             env=dict(os.environ, PYTHONPATH=str(ROOT/"ml")+os.pathsep+str(ROOT)),
                             stderr=subprocess.STDOUT, start_new_session=True)
    return report


def worker():
    from scripts.download_connect import download
    with (FULL/"workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        gate = status()
        if gate["full_model"] or (FULL/"metrics.json").exists() or not gate["passed"]:
            return
        download(full=True)
        subprocess.run([sys.executable, "-u", "scripts/train_connect.py", "--full",
                        "--output", str(FULL), *(["--resume"] if (FULL/"latest.pt").exists() else [])], cwd=ROOT, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        print(json.dumps(maybe_start(), indent=2))

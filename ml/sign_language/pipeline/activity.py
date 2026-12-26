"""One writer per artifact root on Mac/Linux. Heartbeats survive quiet stages."""
import json
import os
import threading
import time
from contextlib import contextmanager

from sign_language.utils.persistence import write_json


@contextmanager
def activity(root):
    path = root / "manifests/activity.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        if os.name == "posix":
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("A pipeline is already running. Use --status.") from exc
        stop = threading.Event()

        def publish(status):
            write_json(path, {"pid": os.getpid(), "heartbeat": time.time(), "status": status})

        def pulse():
            while not stop.wait(10):
                publish("running")

        publish("running")
        thread = threading.Thread(target=pulse, daemon=True)
        thread.start()
        result = "interrupted"
        try:
            yield
            result = "completed"
        finally:
            stop.set()
            thread.join()
            publish(result)


def status(root):
    folder = root / "manifests"
    def read(name):
        path = folder / name
        return json.loads(path.read_text()) if path.exists() else {}
    state = read("pipeline_state.json")
    info = read("activity.json")
    phase = state.get("current_stage")
    if info.get("status") == "running":
        try:
            os.kill(info["pid"], 0)
            if time.time() - info["heartbeat"] > 60:
                info["status"] = "heartbeat overdue"
        except ProcessLookupError:
            info["status"] = "interrupted"
    print(info.get("status", "no active run recorded"), phase or "", state.get("run_id", ""))
    if phase:
        log = root / "logs" / (phase + ".log")
        if log.exists():
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 2048))
                print(f.read().decode(errors="replace").strip()[-500:])

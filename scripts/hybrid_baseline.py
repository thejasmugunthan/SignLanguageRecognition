"""Replay exactly the paired test videos through the frozen demo recognizer."""
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
import requests
import torch
from fastapi import HTTPException

from apps.backend.connect_capture import classify_connect, read_video
from scripts.hybrid_data import ROOT, SOURCE, REV
from scripts.train_hybrid import SPLITS, partition
from sign_language.models.connect import load_connect


def replay(engine, path):
    name = path.relative_to(ROOT).with_suffix(".mp4")
    with np.load(path) as f:
        expected = str(f["sha256"])
    cached = ROOT/"replay"/name
    with tempfile.TemporaryDirectory() as folder:
        clip = Path(folder)/name.name
        if cached.exists() and hashlib.sha256(cached.read_bytes()).hexdigest() == expected:
            clip = cached
        else:
            r = requests.get(f"{SOURCE}/resolve/{REV}/{name}", timeout=90)
            r.raise_for_status()
            if hashlib.sha256(r.content).hexdigest() != expected:
                raise ValueError(f"Video mismatch for {name}")
            clip.write_bytes(r.content)
        cap = cv2.VideoCapture(str(clip))
        try:
            if not cap.isOpened():
                raise ValueError(f"Unreadable {name}")
            frames = read_video(cap, cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT))
            result = classify_connect(engine, frames)
        except HTTPException as error:
            if error.status_code != 422:
                raise
            result = {"reason": error.detail}
        finally:
            cap.release()
    pred = (result.get("prediction") or {}).get("id")
    return dict(source=str(name), sha256=expected, prediction=pred, reason=result.get("reason"),
                correct=pred == name.name.split("__")[0], model=engine.model_id)


def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    engine = load_connect("artifacts/connect/demo50")
    output = ROOT/"baseline"/engine.model_id
    for user, split in partition(SPLITS).items():
        if split != "test":
            continue
        for path in sorted((ROOT/user).glob("*.npz")):
            dest = output/user/path.with_suffix(".json").name
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            result = replay(engine, path)
            dest.with_suffix(".part").write_text(json.dumps(result))
            dest.with_suffix(".part").replace(dest)
            print(path.name, flush=True)


if __name__ == "__main__":
    main()

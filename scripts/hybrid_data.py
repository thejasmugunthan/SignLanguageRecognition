"""Build synchronized ISL-Connect RGB and hand samples from pinned videos."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import requests

ROOT = Path("data/hybrid")
REV = "004aadb655f58090ba60656bf57762d5954f107f"
SOURCE = "https://huggingface.co/datasets/bsenselab/ISL-Connect-videos"
LOCAL = threading.local()
PILOT = ["Hello", "Mother", "Book", "Happy", "Thankyou"]


def sample(path):
    import mediapipe as mp
    if not hasattr(LOCAL, "hands"):
        LOCAL.hands = mp.solutions.hands.Hands(static_image_mode=True, model_complexity=0,
                                              min_detection_confidence=.35)
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        while cap.grab():
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError("Decode error")
            frames.append(cv2.resize(frame, (384, 216))[:, :, ::-1].copy())
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError("Short video")
    rgb = []
    xyz = np.zeros((12, 2, 21, 3), np.float32)
    for t, i in enumerate(np.linspace(0, len(frames)-1, 12).round().astype(int)):
        frame = frames[i]
        rgb.append(cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA))
        result = LOCAL.hands.process(frame)
        for hand, side in zip(result.multi_hand_landmarks or [], result.multi_handedness or []):
            # MediaPipe assumes mirrored input. These recordings are unmirrored.
            j = int(side.classification[0].label == "Left")
            if xyz[t, j].any():
                j = 1-j
            xyz[t, j] = [(p.x, p.y, p.z) for p in hand.landmark]
    return np.stack(rgb), xyz


def fetch(name):
    dest = ROOT / name.with_suffix(".npz")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        return
    tmp = dest.with_suffix(".mp4")
    for attempt in range(3):
        try:
            with requests.get(f"{SOURCE}/resolve/{REV}/{name}", stream=True, timeout=45) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for block in r.iter_content(262144):
                        f.write(block)
            digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
            rgb, xyz = sample(tmp)
            with dest.with_suffix(".part").open("wb") as f:
                np.savez(f, rgb=rgb, xyz=xyz, sha256=digest)
            dest.with_suffix(".part").replace(dest)
            print(name, xyz.any(axis=(1,2,3)).sum(), flush=True)
            return
        except Exception as exc:
            print(name, exc, flush=True)
            if attempt == 2:
                raise
            time.sleep(3)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--takes", type=int, default=1)
    args = parser.parse_args()
    if args.takes < 1:
        parser.error("Use a positive take count")
    ROOT.mkdir(parents=True, exist_ok=True)
    catalog = ROOT / "catalog.json"
    if not catalog.exists():
        r = requests.get(SOURCE.replace("/datasets/", "/api/datasets/") + "/revision/" + REV, timeout=60)
        r.raise_for_status()
        catalog.write_bytes(r.content)
    meta = json.loads(catalog.read_text())
    if meta["sha"] != REV:
        raise ValueError("Unexpected revision")
    labels = json.loads(Path("artifacts/connect/demo50/label_map.json").read_text()) if args.full else PILOT
    files = sorted(Path(item["rfilename"]) for item in meta["siblings"])
    index = {}
    for p in files:
        if p.suffix == ".mp4":
            index.setdefault((str(p.parent), p.name.split("__")[0]), []).append(p)
    jobs = []
    for label in labels:
        for i in range(1, 16):
            matches = index.get((f"user{i:03}", label))
            if not matches:
                raise ValueError((label, i))
            jobs.extend(matches[:args.takes])
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))


if __name__ == "__main__":
    main()

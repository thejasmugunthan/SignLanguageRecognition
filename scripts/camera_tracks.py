"""Build development hand tracks via the same tracker used for video uploads."""
import csv
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from apps.backend import connect_capture as capture
from sign_language.config import DATASET_ROOT
from sign_language.labels import word
from sign_language.models.connect import sha256

work = Path("artifacts/connect/camera_work")
labels = json.loads(Path("ml/configs/connect_pilot.json").read_text())


def inventory():
    seen = set()
    rows = []
    for split in ("test", "validation", "train"):
        with open(f"data/splits/{split}.csv", encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
        keys = {r["sha256"] for r in data}
        if seen & keys:
            raise ValueError("Overlapping INCLUDE splits")
        seen |= keys
        if split == "test":
            continue
        for sign in labels:
            matches = [r for r in data if word(r["class_name"]).replace(" ","").lower()==sign.lower()]
            count = 1 if split=="validation" else 2
            if len(matches)<count:
                raise ValueError(sign)
            for r in sorted(matches,key=lambda r:r["sha256"])[:count]:
                rows.append(dict(split=split, target=sign, video=r["video"], digest=r["sha256"]))
    return rows


def extract(row):
    cv2.setNumThreads(1)
    path = DATASET_ROOT/row["video"]
    if sha256(path)!=row["digest"]:
        raise ValueError(path)
    output = work/(row["digest"]+".npy")
    if output.exists():
        return
    video = cv2.VideoCapture(str(path))
    try:
        frames = capture.read_video(video,video.get(cv2.CAP_PROP_FPS),video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()
    raw = capture.extract_hands(frames)
    tmp = output.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.save(stream,raw)
    tmp.replace(output)


if __name__=="__main__":
    work.mkdir(exist_ok=True)
    rows = inventory()
    (work/"tracks.json").write_text(json.dumps(rows,indent=2))
    with ProcessPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(extract,rows),1):
            print(f"Extracted {i}/{len(rows)}",flush=True)

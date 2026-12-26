"""Compare two checkpoints on identical INCLUDE hand tracks, diagnostic only."""
from pathlib import Path
import argparse
import json
from sign_language.models.connect import sha256
import time

import cv2
import numpy as np
from scripts.external_connect import diagnostic_rows, load_connect, write_json
from apps.backend import connect_capture as capture

root = Path("artifacts/connect")


def main():
    labels = json.loads(Path("data/isl_connect/pilot.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--outside", type=Path, help="Folder with previously checked demo videos")
    parser.add_argument("--models", nargs="+", default=["pilot", "expanded"])
    args = parser.parse_args()
    if args.outside:
        labels = list(json.loads((root/args.models[0]/"label_map.json").read_text()))
    rows = diagnostic_rows(labels) if not args.outside else []
    if args.outside:
        for path in sorted(args.outside.glob("*.mp4")):
            key = path.stem.split("-")[-1].replace("_", "").casefold()
            sign = next((s for s in labels if s.casefold()==key), None)
            if sign:
                rows.append(dict(path=path, sign=sign, sha256=sha256(path)))
    if not rows:
        raise ValueError("No matching clips")
    tracks = []
    for row in rows:
        video = cv2.VideoCapture(str(row["path"]))
        try:
            frames = capture.read_video(video, video.get(cv2.CAP_PROP_FPS),
                                        video.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            video.release()
        raw = capture.extract_hands(frames)
        count = (np.linalg.norm(raw[:, :, 9] - raw[:, :, 0], axis=-1) > 1e-5).any(axis=1).sum()
        tracks.append((row, raw if len(raw)>=capture.MIN_STEPS and count>=max(4,len(raw)*.25) else None))
        print(f"Tracked {len(tracks)}/{len(rows)}", flush=True)
    for name in args.models:
        folder = root / name
        start = time.monotonic()
        while not (folder / "metrics.json").exists():
            if time.monotonic()-start>900:
                raise TimeoutError(folder)
            time.sleep(3)
        engine = load_connect(folder)
        trials = []
        for row, raw in tracks:
            result = engine.predict(raw) if raw is not None else None
            pred = result["sign"] if result and result["accepted"] else None
            trials.append(dict(target=row["sign"], prediction=pred, sha256=row["sha256"]))
        report = dict(model_id=engine.model_id, reviewed=False, independent=False,
                      correct=sum(t["target"]==t["prediction"] for t in trials),
                      rejected=sum(t["prediction"] is None for t in trials), total=len(trials))
        print(name, report, flush=True)
        group = args.outside.name if args.outside else "comparison"
        write_json(root / f"{name}_{group}.json", dict(**report,trials=trials))


if __name__ == "__main__":
    main()

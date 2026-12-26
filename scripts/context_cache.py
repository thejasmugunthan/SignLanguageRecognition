from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import json
from apps.backend.connect_capture import read_video
from sign_language.features.context_tracks import holistic

folder=Path("artifacts/connect/fusion_work")


def process(item):
    path,variation=item
    output=folder/f"{path.stem}_{variation}.npy"
    if output.exists():
        return
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(path))
    try:
        frames=read_video(cap,cap.get(cv2.CAP_PROP_FPS),cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    raw=holistic(frames,variation)
    with output.with_suffix(".tmp").open("wb") as stream:
        np.save(stream,raw)
    output.with_suffix(".tmp").replace(output)


if __name__=="__main__":
    folder.mkdir(exist_ok=True,parents=True)
    tasks=[]
    for row in json.loads(Path("data/amrita/split.json").read_text()):
        if row["split"]=="test":
            continue
        path=Path("data/amrita")/(row["sha256"]+".mp4")
        tasks.append((path,0))
        if row["split"]=="train":
            tasks.append((path,1+int(row["sha256"][0],16)%2))
    with ProcessPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(process,tasks),1):
            print(f"Cached {i}/{len(tasks)}",flush=True)

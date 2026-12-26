"""Replay labeled videos through the webcam socket. Never creates live pilot evidence."""
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import requests
from websockets.sync.client import connect

origin = "http://127.0.0.1:5177"
api = "http://127.0.0.1:8013"


def replay(path):
    video = cv2.VideoCapture(str(path))
    try:
        total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        count = min(total,90,round(15*total/fps))
        selected = set(np.linspace(0,total-1,count).round().astype(int))
        with connect(api.replace("http://","ws://")+"/ws/recognize",origin=origin) as ws:
            for i in range(total):
                if not video.grab():
                    raise ValueError(path)
                if i not in selected:
                    continue
                ok, frame = video.retrieve()
                if not ok:
                    raise ValueError(path)
                height,width = frame.shape[:2]
                scale = min(640/width,480/height)
                frame = cv2.resize(frame, (round(width*scale),round(height*scale)))
                ws.send(cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tobytes())
                if "frames" not in json.loads(ws.recv(timeout=10)):
                    raise RuntimeError("Missing frame acknowledgment")
            start=perf_counter()
            ws.send("finish")
            response=json.loads(ws.recv(timeout=30))
            ms=(perf_counter()-start)*1000
            return (response["prediction"] or {}).get("id"),ms
    finally:
        video.release()


if __name__=="__main__":
    vocab=requests.get(api+"/vocabulary",timeout=5).json()
    names={s["id"].lower():s["id"] for s in vocab}
    rows=[]
    for path in sorted(Path("data/cislr_check").glob("*.mp4")):
        target=names[path.stem.replace("_","")]
        prediction,ms=replay(path)
        rows.append(dict(target=target,prediction=prediction,ms=ms))
        print(target,prediction,round(ms),flush=True)
    report=dict(simulated=True,trials=rows,correct=sum(r["target"]==r["prediction"] for r in rows),
                fast=sum(r["ms"]<2000 for r in rows), total=len(rows))
    Path("artifacts/connect/adapt/replay.json").write_text(json.dumps(report,indent=2))
    print(report["correct"],report["fast"],report["total"])

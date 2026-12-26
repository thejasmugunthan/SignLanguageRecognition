"""Extra CISLR research clips with deterministic source-level holdout."""
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests
import cv2
import numpy as np
from apps.backend import connect_capture

folder=Path("data/diversity")
url="https://huggingface.co/datasets/vidit031/isl-isolated-40words/resolve/255ce7fd10da5d05bc30d59668ba256e5f02531c/"
prior=Path("data/cislr_check/sources.json")


def inventory():
    labels={s.lower():s for s in json.loads(Path("artifacts/connect/full_camera/label_map.json").read_text())}
    used={Path(r["source"]).name for r in json.loads(prior.read_text())}
    blocked={s.split("__",3)[-1][:11] for s in used}
    blocked.update(["UDcg2skGRXM","Gm2HCSz7Jqg","Qu5KH6X5dd8","0t5NaJwemgI","BXw0xmFB8pQ","Rj6pX9wzxqA"])
    grouped=defaultdict(list)
    metadata=folder/"metadata.csv"
    if not metadata.exists():
        res=requests.get(url+"metadata.csv",timeout=30)
        res.raise_for_status()
        metadata.write_bytes(res.content)
    with metadata.open() as stream:
        for row in csv.DictReader(stream):
            sign=labels.get(row["normalized_word"].replace(" ",""))
            key=row["original_filename"][:11]
            if (not sign or row["dataset"]!="CISLR" or row["review_status"]!="accepted"
                    or row["duplicate_status"]!="unique" or key in blocked):
                continue
            blocked.add(key)
            grouped[sign].append(dict(target=sign,source=key,path=row["video_path"],sha256=row["sha256"]))
    rows=[]
    for sign, clips in sorted(grouped.items()):
        for i,clip in enumerate(sorted(clips,key=lambda r:r["sha256"])):
            rows.append(dict(**clip, split="holdout" if len(clips)>1 and i==0 else "train"))
    return rows


def download(row):
    path=folder/(row["sha256"]+".mp4")
    if not path.exists():
        res=requests.get(url+row["path"],timeout=45)
        res.raise_for_status()
        if hashlib.sha256(res.content).hexdigest()!=row["sha256"]:
            raise ValueError("Source checksum mismatch")
        path.write_bytes(res.content)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row["sha256"]:
        raise ValueError(path)
    return path


def main():
    folder.mkdir(exist_ok=True)
    rows=inventory()
    excluded={r["sha256"] for r in json.loads(prior.read_text())}
    for name in ("train","test","validation"):
        with open("data/splits/"+name+".csv") as f:
            excluded.update(r["sha256"] for r in csv.DictReader(f))
    for row in rows:
        if row["sha256"] in excluded:
            raise ValueError("Duplicate")
        excluded.add(row["sha256"])
    print(len(rows),"new clips",sum(r["split"]=="train" for r in rows),"train")
    (folder/"split.json").write_text(json.dumps(rows,indent=2))
    with ThreadPoolExecutor(5) as pool:
        for i,path in enumerate(pool.map(download,rows),1):
            if not path.with_suffix(".npy").exists():
                video=cv2.VideoCapture(str(path))
                try:
                    frames=connect_capture.read_video(video,video.get(cv2.CAP_PROP_FPS),video.get(cv2.CAP_PROP_FRAME_COUNT))
                finally:
                    video.release()
                np.save(path.with_suffix(".npy"),connect_capture.extract_hands(frames))
            print("Tracked",i,len(rows),flush=True)


if __name__=="__main__":
    main()

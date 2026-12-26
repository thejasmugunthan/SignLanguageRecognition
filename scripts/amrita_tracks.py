"""Amrita SLR V1, DOI 10.17632/dtg9s785v8.1. Keep filename groups separate."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import re
import zipfile
import cv2
import numpy as np
from apps.backend import connect_capture as capture
from scripts.download_amrita import digest, folder

source=Path("artifacts/connect/full_camera")


def group(name,label):
    stem=Path(name).stem.lower()
    if stem.startswith("krishnaraj"):
        return "validation"
    if stem.startswith("manideep"):
        return "test"
    if re.fullmatch(r'\d{4}(\(\d+\))?',stem):
        return "numeric"
    for suffix,key in [(r'\s*-\d+', "dash"),(r'_\d+',"underscore"),(r'\d+',"number")]:
        if re.fullmatch(re.escape(label.lower())+suffix,stem):
            return key
    return None


def prepare():
    labels={k.lower():k for k in json.loads((source/"label_map.json").read_text())}
    archive=folder/"clips.zip"
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("Unverified dataset")
    used=set()
    for split in ("train","validation","test"):
        with open(f"data/splits/{split}.csv") as f:
            used.update(r["sha256"] for r in csv.DictReader(f))
    for path in [Path("data/diversity/split.json"),Path("data/cislr_check/sources.json")]:
        used.update(r["sha256"] for r in json.loads(path.read_text()))
    groups={}
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            path=Path(name)
            if path.suffix.lower() not in (".mp4",".mov",".avi"):
                continue
            key=re.sub(r'^\d+\.', '',path.parent.name).strip().lower().replace(" ","")
            if key not in labels:
                continue
            g=group(name,labels[key])
            if g:
                groups.setdefault(labels[key],{}).setdefault(g,[]).append(name)
        rows=[]
        for sign,collection in sorted(groups.items()):
            if not {"validation","test"}<=collection.keys() or len(collection)<4:
                continue
            for g,files in sorted(collection.items()):
                name=min(files,key=lambda s:hashlib.sha256(s.encode()).digest())
                data=z.read(name)
                sha=hashlib.sha256(data).hexdigest()
                if sha in used:
                    raise ValueError("Duplicate across sources")
                used.add(sha)
                (folder/(sha+".mp4")).write_bytes(data)
                rows.append(dict(target=sign,sha256=sha,member=name,group=g,
                                 split=g if g in ("validation","test") else "train"))
    if not rows:
        raise ValueError("No matching groups")
    (folder/"split.json").write_text(json.dumps(rows,indent=2))
    print("Clips",len(rows),"labels",sorted({r["target"] for r in rows}),flush=True)
    return rows


def extract(row):
    cv2.setNumThreads(1)
    path=folder/(row["sha256"]+".mp4")
    if path.with_suffix(".npy").exists():
        return
    video=cv2.VideoCapture(str(path))
    try:
        frames=capture.read_video(video,video.get(cv2.CAP_PROP_FPS),video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()
    raw=capture.extract_hands(frames)
    with path.with_suffix(".tmp").open("wb") as f:
        np.save(f,raw)
    path.with_suffix(".tmp").replace(path.with_suffix(".npy"))


if __name__=="__main__":
    rows=prepare()
    with ProcessPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(extract,rows),1):
            print("Tracked",i,len(rows),flush=True)

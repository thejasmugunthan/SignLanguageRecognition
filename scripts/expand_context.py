"""Extend existing training groups only. Lock unused test takes for a final diagnostic."""
from pathlib import Path
import csv
import hashlib
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from scripts.amrita_tracks import group, folder, digest
from scripts.context_cache import process

work=Path("artifacts/connect/context_more")


def prepare():
    work.mkdir(exist_ok=True,parents=True)
    archive=folder/"clips.zip"
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("Archive failed verification")
    rows=json.loads((folder/"split.json").read_text())
    used={r["sha256"] for r in rows}
    for split in ("train","validation","test"):
        with open(f"data/splits/{split}.csv") as f:
            used.update(r["sha256"] for r in csv.DictReader(f))
    for path in ("data/diversity/split.json","data/cislr_check/sources.json"):
        used.update(r["sha256"] for r in json.loads(Path(path).read_text()))
    groups={(Path(r["member"]).parent,r["group"]):r for r in rows}
    extra=[]
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            path=Path(name)
            if path.suffix.lower() not in (".mp4",".mov",".avi"):
                continue
            sign=next((r["target"] for r in rows if Path(r["member"]).parent==path.parent),None)
            if not sign:
                continue
            source=groups.get((path.parent,group(name,sign)))
            if not source or source["split"]=="validation" or source["member"]==name:
                continue
            blob=z.read(name)
            sha=hashlib.sha256(blob).hexdigest()
            if sha in used:
                continue
            used.add(sha)
            extra.append({**source,"member":name,"sha256":sha})
            (folder/(sha+".mp4")).write_bytes(blob)
    (work/"extra.json").write_text(json.dumps(extra,indent=2))
    return extra


if __name__=="__main__":
    rows=prepare()
    train=[(folder/(r["sha256"]+".mp4"),0) for r in rows if r["split"]=="train"]
    print("Extra training clips",len(train),"held out",len(rows)-len(train),flush=True)
    with ProcessPoolExecutor(2) as pool:
        for i,_ in enumerate(pool.map(process,train),1):
            print(f"Processed {i}/{len(train)}",flush=True)

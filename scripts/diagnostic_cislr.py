"""Download unseen source files for a local, unreviewed cross-dataset diagnostic."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

REPO = "bhavana2504-cse/SignBridge-Mission-26"
REV = "fbb040622483bc006618e6ea168c100c8da20db4"
folder = Path("data/cislr_check")


def fetch(item):
    name = Path(item["path"]).name.split("__")[0]
    dest = folder/(name+".mp4")
    if not dest.exists():
        r = requests.get(f'https://raw.githubusercontent.com/{REPO}/{REV}/{item["path"]}', timeout=45)
        r.raise_for_status()
        content = r.content
    else:
        content = dest.read_bytes()
    if hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()!=item["sha"]:
        raise ValueError(item["path"])
    digest = hashlib.sha256(content).hexdigest()
    if digest in excluded:
        raise ValueError("Duplicate clip")
    dest.write_bytes(content)
    return dict(source=item["path"], file=dest.name, sha256=digest)


if __name__ == "__main__":
    folder.mkdir(exist_ok=True)
    catalog = folder/"tree.json"
    if not catalog.exists():
        r = requests.get(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1",timeout=30)
        r.raise_for_status()
        catalog.write_bytes(r.content)
    tree=json.loads(catalog.read_text())
    assert tree["sha"]==REV
    excluded=set()
    for path in Path("data/splits").glob("*.csv"):
        with path.open() as stream:
            excluded.update(r["sha256"] for r in csv.DictReader(stream) if "sha256" in r)
    labels = {k.lower() for k in json.loads(Path("artifacts/connect/full_v1/label_map.json").read_text())}
    items = [r for r in tree["tree"] if r["path"].startswith("Videos/") and "__CISLR__" in r["path"]
             and r["path"].endswith(".mp4") and (name:=Path(r["path"]).name.split("__")[0]) not in
             {"brother","father","he","mother","she","sister"} and name.replace("_","") in labels]
    with ThreadPoolExecutor(4) as pool:
        records=list(pool.map(fetch,items))
    assert records and len({r["sha256"] for r in records})==len(records)
    (folder/"sources.json").write_text(json.dumps(records,indent=2))
    print(len(records),"clips")

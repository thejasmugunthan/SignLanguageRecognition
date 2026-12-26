"""Download only the pinned ISL-Connect MediaPipe files needed for a run."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import quote

import h5py
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/isl_connect"
SOURCE = "bsenselab/ISL-Connect-landmarks"
REV = "8cd8b9c35ddd249130d5b6f60b362d0b1dbadfae"
local = threading.local()


def paths(catalog, labels, full):
    groups = defaultdict(list)
    for item in catalog['siblings']:
        p = Path(item['rfilename'])
        if len(p.parts)!=3 or p.parts[0]!='Mediapipe' or p.suffix!='.h5':
            continue
        user = p.parts[1]
        sign = p.stem.split('__')[0].split('_')[-1]
        if user not in {f'user{i:03}' for i in range(1,16 if full else 14)}:
            continue
        if full or sign in labels:
            groups[user,sign].append(p)
    if not full:
        missing = [(i,s) for i in range(1,14) for s in labels if not groups[f'user{i:03}',s]]
        if missing:
            raise ValueError(f'Missing pilot groups: {missing}')
    for key in sorted(groups, key=lambda k: (k[1],k[0])):
        ordered = sorted(groups[key], key=lambda p: hashlib.sha256(str(p).encode()).digest())
        yield from (ordered if full else ordered[:5])


def fetch(path):
    out = DATA / path
    if out.exists() and h5py.is_hdf5(out):
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(local, 'http'):
        local.http = requests.Session()
    url = f'https://huggingface.co/datasets/{SOURCE}/resolve/{REV}/{quote(str(path))}'
    for n in range(4):
        try:
            response = local.http.get(url, timeout=(12,45))
            if response.status_code == 429:
                time.sleep(int(response.headers.get("Retry-After","60"))+1)
                continue
            response.raise_for_status()
            blob = response.content
            checksum = next((r.headers.get('X-Linked-Etag','').strip('"') for r in response.history
                             if r.headers.get('X-Linked-Etag')), '')
            if len(checksum)==64 and hashlib.sha256(blob).hexdigest()!=checksum:
                raise ValueError("Checksum failed")
            temp = out.with_suffix('.part')
            temp.write_bytes(blob)
            with h5py.File(temp,'r') as f:
                if not len(f):
                    raise ValueError("Empty HDF5")
            os.replace(temp,out)
            return True
        except (OSError, ValueError, requests.RequestException) as error:
            if n==3:
                print(path, type(error).__name__, str(error)[:95],flush=True)
                return False
            time.sleep(2**n)
    return False


def download(full=False):
    DATA.mkdir(parents=True,exist_ok=True)
    catalog_path = DATA/'catalog.json'
    if not catalog_path.exists():
        r = requests.get(f'https://huggingface.co/api/datasets/{SOURCE}/revision/{REV}', timeout=90)
        r.raise_for_status()
        catalog_path.write_bytes(r.content)
    catalog = json.loads(catalog_path.read_text())
    if catalog['sha']!=REV:
        raise ValueError('Unexpected dataset revision')
    labels = json.loads((ROOT/'ml/configs/connect_pilot.json').read_text())
    if not full:
        (DATA/'pilot.json').write_text(json.dumps(labels))
    tasks = list(paths(catalog,labels,full))
    print('Files:',len(tasks),flush=True)
    start=time.monotonic()
    failures=0
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i,ok in enumerate(pool.map(fetch,tasks),1):
            failures+=not ok
            if i%50==0 or i==len(tasks):
                print(f"{i}/{len(tasks)} ({i/len(tasks):.1%}) {failures} failed, ETA {(time.monotonic()-start)*(len(tasks)-i)/i:.0f}s",flush=True)
    if failures or not tasks:
        raise RuntimeError("Incomplete download. Rerun to recover missing files.")


if __name__=='__main__':
    download()

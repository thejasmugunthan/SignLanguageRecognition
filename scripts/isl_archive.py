"""ISL-Connect archive for the demo vocabulary. verify_local never uses the network."""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import time
from urllib.parse import quote
from uuid import uuid4

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/isl50"
LABELS = tuple("""
Bad Black Blue Book Boy Bus Camera Car Cat Chair Cold Computer Court Cow Doctor
Dog Door Eat Evening Father Fish Friend Girl Good Goodafternoon Goodmorning
Goodnight Grey Happy Hello Help Hot Location Market Monsoon Mother Night Nose
Red Ring School Short Sit Student Teacher Thankyou Today Tomorrow Work Yesterday
""".split())
REVISION = "004aadb655f58090ba60656bf57762d5954f107f"
SOURCE = "bsenselab/ISL-Connect-videos"
CATALOG = f"https://huggingface.co/api/datasets/{SOURCE}/revision/{REVISION}?blobs=true"
BASE = f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/"
# Hash of sorted (repository path, byte size, LFS SHA-256) triples for this revision.
INDEX_SHA = "525d9c4c6bb13b3f89c89e72b0649b62964ee7da784eacd497f2cc4d70fb3aed"
WEIGHT_URL = "https://download.pytorch.org/models/r3d_18-b3b3357e.pth"
WEIGHT_SHA = "b3b3357ead25631ec9c57362ff2128a92d0427e01e2cd184951a44380c3f2e9d"
RESERVE = 5 * 1024**3


@dataclass(frozen=True)
class Asset:
    path: Path
    size: int
    sha256: str
    url: str

    @property
    def partial(self):
        return self.path.with_name(self.path.name + ".part")


def _label(name):
    # Some user004 filenames start with e.g. Clips_User004_R2_Black.
    return Path(name).stem.split("__")[0].split("_")[-1]


def _canonical(rows):
    return json.dumps(rows, separators=(",", ":")).encode()


def _validate(rows):
    if hashlib.sha256(_canonical(rows)).hexdigest() != INDEX_SHA:
        raise ValueError("Inventory is incomplete or differs from the pinned ISL-Connect revision.")
    return rows


def _remote_index():
    with requests.get(CATALOG, timeout=(15, 100)) as response:
        response.raise_for_status()
        meta = response.json()
    if meta["sha"] != REVISION:
        raise ValueError("Unexpected ISL-Connect revision")
    rows = sorted((item["rfilename"], item["size"], item["lfs"]["sha256"])
                  for item in meta["siblings"]
                  if item["rfilename"].endswith(".mp4") and _label(item["rfilename"]) in LABELS)
    return _validate(rows)


def _retry(operation):
    for attempt in range(4):
        try:
            return operation()
        except (requests.RequestException, ValueError) as exc:
            if attempt == 3:
                raise
            response = getattr(exc, "response", None)
            delay = response.headers.get("Retry-After", "") if response is not None else ""
            time.sleep(min(300, int(delay)) if delay.isdigit() else 2**attempt)


def _assets(online=False, dry_run=False):
    index = DATA / "inventory.json"
    try:
        rows = _validate(json.loads(index.read_bytes()))
    except (OSError, ValueError) as exc:
        if not online:
            raise ValueError(f"Missing or invalid {index}. Run python download_all.py first.") from exc
        rows = _retry(_remote_index)
        if not dry_run:
            temp = index.with_suffix(".part")
            temp.write_bytes(_canonical(rows))
            temp.replace(index)
    weights = Asset(DATA / "r3d_18.pth", 133546016, WEIGHT_SHA, WEIGHT_URL)
    videos = [Asset(DATA / "videos" / name, size, digest, BASE + quote(name))
              for name, size, digest in rows]
    return [weights, *videos]


def _verified(asset, path):
    if not path.is_file() or path.stat().st_size != asset.size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == asset.sha256


def _missing(assets):
    missing = []
    for i, item in enumerate(assets, 1):
        if not _verified(item, item.path):
            missing.append(item)
        if i % 500 == 0:
            print(f"Checked {i}/{len(assets)} files, {len(missing)} missing or invalid", flush=True)
    return missing


def verify_local():
    """Return the verified originals only. Never fetch missing files during auto."""
    try:
        assets = _assets()
        missing = _missing(assets)
    except OSError as exc:
        raise ValueError(f"Cannot verify the local archive: {exc}. Check file access.") from exc
    if missing:
        sample = ", ".join(str(a.path.relative_to(DATA)) for a in missing[:5])
        raise ValueError(f"{len(missing)} missing or corrupt files including {sample}. "
                         "Run python download_all.py to repair the archive.")
    return [dict(path=a.path, sha256=a.sha256, user=a.path.parent.name, label=_label(a.path))
            for a in assets[1:]]


def _free_space(required):
    free = shutil.disk_usage(DATA if DATA.exists() else ROOT).free
    if free < required + RESERVE:
        raise ValueError(f"Need {(required + RESERVE)/1e9:.2f} GB free including safety space, "
                         f"found {free/1e9:.2f} GB. Free space and rerun python download_all.py.")


def _transfer(item):
    partial = item.partial
    item.path.parent.mkdir(parents=True, exist_ok=True)
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > item.size:
        partial.unlink()
        offset = 0
    if offset < item.size:
        _free_space(item.size - offset)
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with requests.get(item.url, headers=headers, timeout=(15, 90), stream=True) as r:
            r.raise_for_status()
            if r.status_code == 206:
                if not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError(f"Unexpected resume offset for {item.path.name}")
                mode = "ab"
            elif r.status_code == 200:
                # Server did not honor Range. Restart only this partial download.
                mode = "wb"
            else:
                raise ValueError(f"Unexpected HTTP {r.status_code} for {item.path.name}")
            with partial.open(mode) as stream:
                for chunk in r.iter_content(1024 * 1024):
                    stream.write(chunk)
                    if stream.tell() > item.size:
                        raise ValueError(f"Oversized response for {item.path.name}")
    if partial.stat().st_size < item.size:
        raise ValueError(f"Incomplete transfer for {item.path.name}")
    if not _verified(item, partial):
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch for {item.path.name}")
    # Keep any pre-existing unverified original for manual inspection.
    if item.path.exists():
        item.path.rename(item.path.with_name(f"{item.path.name}.unverified-{uuid4().hex}"))
    partial.replace(item.path)


def _review(videos):
    path = DATA / "review.csv"
    if path.exists():
        return  # Never overwrite a reviewer's work.
    temp = path.with_suffix(".part")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "sha256", "signer", "label", "decision", "reviewer", "notes"])
        for video in videos:
            writer.writerow([video.path.relative_to(DATA), video.sha256, video.path.parent.name,
                             _label(video.path), "pending", "", ""])
    temp.replace(path)


def download(workers=4, dry_run=False):
    if not dry_run:
        DATA.mkdir(parents=True, exist_ok=True)
    assets = _assets(online=True, dry_run=dry_run)
    missing = _missing(assets)
    size = sum(a.size for a in missing)
    print(f"{len(assets)-1} videos and one R3D-18 model. {len(missing)} files need downloading "
          f"({size/1e9:.3f} GB before resuming partial files).", flush=True)
    _free_space(size)
    if dry_run:
        return
    # Bounded batches avoid queueing thousands of retries after a network outage.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(missing), workers * 4):
            batch = missing[start:start+workers * 4]
            results = [pool.submit(_retry, lambda item=item: _transfer(item)) for item in batch]
            for task in results:
                task.result()
            print(f"Downloaded and verified {start + len(batch)}/{len(missing)}", flush=True)
    _review(assets[1:])
    print(f"Archive ready in {DATA}. Expert review sheet: {DATA / 'review.csv'}")

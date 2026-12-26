"""Download Amrita SLR version 1 from the publisher and verify its archive."""
import hashlib
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

folder=Path("data/amrita")
url="https://data.mendeley.com/public-api/zip/dtg9s785v8/download/1"
digest="663997e687fd0beccfe3102fa93864df1e18ac4109c74b4ee71de601eb135f53"


def main():
    folder.mkdir(exist_ok=True)
    bundle=folder/"bundle.zip"
    with requests.get(url,headers={"Range":"bytes=0-0"},stream=True,timeout=30) as r:
        r.raise_for_status()
        size=int(r.headers["Content-Range"].split("/")[-1])
        download=r.url
    start=bundle.stat().st_size if bundle.exists() else 0
    chunk=16*1024*1024
    def fetch(pos):
        end=min(pos+chunk,size)-1
        for trial in range(4):
            try:
                res=requests.get(download,headers={"Range":f"bytes={pos}-{end}"},timeout=60)
                res.raise_for_status()
                if res.headers.get("Content-Range")!=f"bytes {pos}-{end}/{size}" or len(res.content)!=end-pos+1:
                    raise ValueError("Invalid byte range")
                return res.content
            except (requests.RequestException, ValueError):
                if trial==3:
                    raise
    with bundle.open("ab") as f,ThreadPoolExecutor(5) as pool:
        for block in pool.map(fetch,range(start,size,chunk)):
            f.write(block)
            print(f"{f.tell()/size:.1%}",flush=True)
    tmp=folder/"clips.tmp"
    with zipfile.ZipFile(bundle) as z, z.open(next(n for n in z.namelist() if n.endswith(".zip"))) as src,tmp.open("wb") as dst:
        shutil.copyfileobj(src,dst)
    with tmp.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("Archive checksum mismatch")
    os.replace(tmp,folder/"clips.zip")
    print("Archive verified")


if __name__=="__main__":
    main()

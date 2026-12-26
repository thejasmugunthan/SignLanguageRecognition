"""Generate a review sheet from the completed HTTP and webcam replays."""
import csv
import json
from pathlib import Path
import numpy as np
from scripts.train_amrita import work, target, folder


def main():
    results=json.loads((work/"transport_8015.json").read_text())
    split={r["sha256"]:r for r in json.loads((folder/"split.json").read_text()) if r["split"]=="test"}
    if set(split)!={t["sha256"] for t in results["trials"]} or len(split)!=len(results["trials"]):
        raise ValueError("Incomplete replay")
    with (work/"review.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["Expected sign","Upload","Webcam replay","Response ms","Hands visible in upload (%)","Clip SHA-256"])
        for t in results["trials"]:
            raw=np.load(folder/(t["sha256"]+".npy"))
            visible=(np.linalg.norm(raw[:,:,9]-raw[:,:,0],axis=-1)>1e-5).any(1).mean()
            writer.writerow([t["target"],t["upload"] or "Rejected",t["replay"] or "Rejected",
                             round(t["ms"]),round(visible*100,1),t["sha256"]])
    print("95th percentile latency",round(np.percentile([t["ms"] for t in results["trials"]],95)))


if __name__=="__main__":
    main()

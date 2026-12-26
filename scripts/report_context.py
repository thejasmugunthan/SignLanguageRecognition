"""Compare completed transport benchmarks by clip, preserving rejections."""
import csv
import json
from pathlib import Path

import numpy as np

root=Path("artifacts/connect")


def paired(a,b):
    def by_digest(report):
        items={r["sha256"]:r for r in report["trials"]}
        if not items or len(items)!=report["total"]:
            raise ValueError("Missing or repeated clip")
        return items
    old,new=map(by_digest,(a,b))
    if old.keys()!=new.keys() or any(old[k]["target"]!=new[k]["target"] for k in old):
        raise ValueError("Benchmark clips do not match")
    return [(old[k],new[k]) for k in old]


def main(expanded=False):
    ports=(8016,8017) if expanded else (8015,8016)
    old_name,new_name=("Context","Expanded") if expanded else ("Hands","Context")
    reports=[json.loads((root/f"amrita_work/transport_{port}.json").read_text()) for port in ports]
    rows=paired(*reports)
    out=root/("full_context_v2" if expanded else "full_context")
    with (out/"video_comparison.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["Sign",f"{old_name} upload",f"{new_name} upload",f"{old_name} replay",f"{new_name} replay",
                    f"{old_name} finish ms",f"{new_name} finish ms",f"{new_name} replay wall ms","File SHA-256"])
        for old,new in rows:
            w.writerow([new["target"],old["upload"] or "Rejected",new["upload"] or "Rejected",
                        old["replay"] or "Rejected",new["replay"] or "Rejected",
                        round(old["ms"]),round(new["ms"]),round(new["wall_ms"]),new["sha256"]])
    for r in reports:
        print({k:v for k,v in r.items() if k!="trials"})
        print("Response p95",np.percentile([t["ms"] for t in r["trials"]],95))
    print("Median full replay",np.median([r["wall_ms"] for _,r in rows]))


if __name__=="__main__":
    import sys
    main("--expanded" in sys.argv)

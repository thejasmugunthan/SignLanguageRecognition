"""Summarize local first attempts without viewing video or starting training."""
import hashlib
import json
from pathlib import Path


def summarize(rows):
    total=len(rows)
    correct=sum(row["prediction"]==row["target"] for row in rows)
    fast=sum(row.get("ms") is not None and row["ms"]<2000 for row in rows)
    return dict(total=total,correct=correct,under_two_seconds=fast,
                accuracy=correct/total if total else None,passed=total==30 and correct>=26)


def main():
    root=Path(__file__).resolve().parents[1]/"artifacts/connect/full_camera"
    model=hashlib.sha256((root/"best.pt").read_bytes()).hexdigest()
    scores=[]
    for i in range(1,4):
        path=root/model/f"live-{i}.json"
        rows=[]
        if path.exists():
            report=json.loads(path.read_text())
            if report["model_id"]!=model or report["participant"]!=str(i):
                raise ValueError("Participant report mismatch")
            rows=report["trials"]
        stats=summarize(rows)
        scores.append(stats)
        print(f"Participant {i}   {stats['total']}/30 attempted   {stats['correct']} correct   {stats['under_two_seconds']} under 2 seconds")
    total=sum(s["total"] for s in scores)
    if total==90:
        print("Live targets passed" if all(s["passed"] for s in scores) and
              sum(s["under_two_seconds"] for s in scores)>=86 else "Live targets missed")
    else:
        print(f"Waiting for {90-total} first attempts")


if __name__=="__main__":
    main()

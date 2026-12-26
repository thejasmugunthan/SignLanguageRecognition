"""Exercise a frozen local bundle on labeled videos, with no training or fitting."""
import argparse
import csv
import json
import os
import time
from pathlib import Path

from sign_language.config import DATA_ROOT
from sign_language.tools.export_model import digest
from sign_language.utils.persistence import write_json


def check_inputs(manifest, labels, splits):
    known = set()
    for name in ("train", "validation", "test"):
        with (splits / f"{name}.csv").open(encoding="utf-8-sig") as f:
            known.update(row["sha256"] for row in csv.DictReader(f))
    with manifest.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No external videos supplied")
    for row in rows:
        if row["sign"] not in labels and row["sign"] != "__idle__":
            raise ValueError("Unknown label: " + row["sign"])
        path = manifest.parent / row["video"]
        key = digest(path)
        if key in known:
            raise ValueError(f"Duplicate or previously used video: {path.name}")
        known.add(key)
        row.update(path=path, sha256=key)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ["ISL_BUNDLE_DIR"] = str(args.bundle.resolve())
    from apps.backend.main import load_engine, classify_file
    engine, _ = load_engine()
    rows = check_inputs(args.manifest, set(engine.label_map.values()), DATA_ROOT / "splits")
    records = []
    for row in rows:
        start = time.monotonic()
        result = classify_file(engine, row["path"])
        prediction = result["prediction"]
        ranked = prediction or next(iter(result.get("candidates", [])), {})
        record = dict(sha256=row["sha256"], expected=row["sign"], top1=ranked.get("id"),
                      accepted=prediction["id"] if prediction else None,
                      reason=result.get("reason"), hand_visibility=result.get("handVisibility"),
                      seconds=round(time.monotonic()-start, 3))
        records.append(record)
        print(len(records), row["sign"], record["accepted"] or record["reason"], flush=True)
    trials = [r for r in records if r["expected"] != "__idle__"]
    idle = [r for r in records if r["expected"] == "__idle__"]
    correct = sum(r["accepted"] == r["expected"] for r in trials)
    missed = sum(r["accepted"] is None for r in trials)
    write_json(args.output, dict(bundle_hash=digest(args.bundle / "manifest.json"),
               trials=len(trials), classes=len({r["expected"] for r in trials}),
               correct=correct, rejected=missed, incorrect=len(trials)-correct-missed,
               idle=len(idle), idle_false_accepts=sum(r["accepted"] is not None for r in idle),
               signer_independence="unverified", records=records))


if __name__ == "__main__":
    main()

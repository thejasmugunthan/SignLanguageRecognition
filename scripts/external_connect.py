"""Evaluate a frozen pilot via the local video-upload path.

--diagnostic uses unreviewed INCLUDE test clips and cannot authorize training.
--manifest takes a CSV with video,sign,reviewed,independent. A reviewer must
verify the exact sign and confirm fresh, independent clips before setting both
flags to true on every row. These attestations cannot be inferred from hashes.
"""
import argparse
import csv
import json
import fcntl
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "ml"), str(ROOT)]
from scripts.check_external import check_inputs
from sign_language.config import DATASET_ROOT, SPLITS_DIR
from sign_language.labels import word
from sign_language.models.connect import load_connect, sha256
from sign_language.utils.persistence import write_json


def diagnostic_rows(labels):
    """Freeze one clip per matching sign before examining predictions."""
    by_name = {}
    with (SPLITS_DIR / "test.csv").open(encoding="utf-8-sig") as stream:
        for row in sorted(csv.DictReader(stream), key=lambda r: r["video"]):
            key = word(row["class_name"]).replace(" ", "").casefold()
            by_name.setdefault(key, row)
    clips = []
    for sign in labels:
        row = by_name.get(sign.replace(" ", "").casefold())
        if row is None:
            raise ValueError(f"No matching INCLUDE test clip for {sign}")
        path = DATASET_ROOT / row["video"]
        if sha256(path) != row["sha256"]:
            raise ValueError(f"INCLUDE test clip changed: {path.name}")
        clips.append(dict(path=path, sha256=row["sha256"], sign=sign))
    return clips


def reviewed_rows(manifest, labels):
    rows = check_inputs(manifest, set(labels), SPLITS_DIR)
    if {r["sign"] for r in rows} != set(labels):
        raise ValueError("Provide fresh clips covering exactly the 30 pilot signs.")
    for row in rows:
        if not all((row.get(k) or "").strip().casefold() == "true"
                   for k in ("reviewed", "independent")):
            raise ValueError("Each clip needs reviewed=true and independent=true.")
    return rows


def evaluate(engine, rows, classify_file, reviewed):
    trials = []
    for i, row in enumerate(rows, 1):
        result = classify_file(engine, row["path"])
        prediction = result["prediction"]
        trial = dict(target=row["sign"], sha256=row["sha256"],
                     prediction=prediction["id"] if prediction else None,
                     reason=result.get("reason"))
        trials.append(trial)
        print(f"{i}/{len(rows)} {trial['target']} -> {trial['prediction'] or trial['reason']}", flush=True)
    correct = sum(r["prediction"] == r["target"] for r in trials)
    rejected = sum(r["prediction"] is None for r in trials)
    return dict(model_id=engine.model_id, reviewed=reviewed, independent=reviewed,
                source="reviewed external" if reviewed else "INCLUDE diagnostic only",
                trials=trials, total=len(trials), correct=correct, rejected=rejected,
                wrong=len(trials) - correct - rejected, accuracy=correct / len(trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--diagnostic", action="store_true")
    group.add_argument("--manifest", type=Path)
    parser.add_argument("--fresh-signers", action="store_true", help="Require new_signers=true on every reviewed row")
    args = parser.parse_args()
    from scripts.connect_control import PILOT as pilot, maybe_start
    os.environ["ISL_CONNECT_DIR"] = str(pilot)
    engine = load_connect(pilot)
    labels = list(engine.label_map.values())
    full = len(labels) > 30
    if full:
        labels = json.loads((ROOT/"ml/configs/connect_pilot.json").read_text())
        if not set(labels) <= set(engine.label_map.values()):
            raise ValueError("Missing test prompts")
    if args.fresh_signers and (not full or not args.manifest):
        parser.error("Use --fresh-signers with a full model and a reviewed manifest")
    if len(set(labels)) != 30:
        raise ValueError("Expected the frozen 30-sign model")
    output = pilot / ("diagnostic.json" if args.diagnostic else "external.json")
    if args.fresh_signers:
        output = pilot/"fresh.json"
    with (pilot / ".external.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(f"Refusing to replace frozen results: {output}")
        rows = diagnostic_rows(labels) if args.diagnostic else reviewed_rows(args.manifest, labels)
        if full and not args.diagnostic:
            if args.fresh_signers and not all(r.get("new_signers","").lower()=="true" for r in rows):
                raise ValueError("Confirm previously unseen signers on every row")
            used = set()
            for split in (ROOT/"data/diversity/split.json", ROOT/"data/amrita/split.json",
                          ROOT/"artifacts/connect/context_more/extra.json"):
                if split.exists():
                    used.update(r["sha256"] for r in json.loads(split.read_text()))
            for path in [pilot/"fresh.json", pilot/"external.json",pilot/"diagnostic.json",
                         *pilot.parent.glob("*_cislr_check.json")]:
                if path.exists():
                    used.update(r["sha256"] for r in json.loads(path.read_text())["trials"])
            if any(r["sha256"] in used for r in rows):
                raise ValueError("Previously evaluated video")
        from apps.backend.main import classify_file
        report = evaluate(engine, rows, classify_file, not args.diagnostic)
        report["new_signers"] = args.fresh_signers
        write_json(output, report)
        print(output, {k: v for k, v in report.items() if k != "trials"}, flush=True)
    if not args.diagnostic:
        print("Pilot gate", maybe_start(), flush=True)


if __name__ == "__main__":
    main()

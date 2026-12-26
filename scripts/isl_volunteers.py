"""Evaluate one frozen candidate and the live demo on consented first attempts."""
import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import torch

from scripts.isl_archive import LABELS, WEIGHT_SHA
from scripts.isl_offline import (DATA, benchmark_pass, device_name, infer, load, predict,
                                 sha, summary, write_json, fingerprint)


def template(path):
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["participant", "label", "video", "consent", "fresh", "first_attempt"])
        for i in range(1, 4):
            for label in LABELS:
                writer.writerow([f"v{i}", label, f"v{i}/{label}.mp4", "", "", ""])


def validate(path, known):
    trials, prompts, participants = [], set(), set()
    seen = set(known)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            user, label = row["participant"].strip().casefold(), row["label"]
            if not user or user.startswith("user") or label not in LABELS or (user, label) in prompts:
                raise ValueError(f"Invalid or repeated prompt: {user} {label}")
            if not all(row[k].strip().lower() == "yes" for k in ("consent", "fresh", "first_attempt")):
                raise ValueError("Confirm consent, fresh participant and first attempt on every row")
            clip = path.parent/row["video"]
            digest = sha(clip)
            if digest in seen:
                raise ValueError(f"Duplicate or development clip: {clip}")
            seen.add(digest)
            prompts.add((user, label))
            participants.add(user)
            trials.append(dict(user=user, label=label, path=clip, sha256=digest))
    if len(participants) != 3 or len(prompts) != 150:
        raise ValueError("Pending: need three fresh signers, each with all 50 first attempts")
    return trials


def score(model, extractor, policy, device, clip):
    start = time.perf_counter()
    rgb, points = extractor.extract(clip)
    data = (torch.from_numpy(rgb[None]), torch.from_numpy(points[None]))
    pred, conf = predict(infer(model, data, device), data[1], policy)
    idx = pred.item()
    return dict(prediction=LABELS[idx] if idx >= 0 else None,
                confidence=conf.item(), seconds=time.perf_counter()-start)


def demo_score(engine, clip):
    from apps.backend.connect_capture import classify_connect, read_video
    from fastapi import HTTPException
    cap = cv2.VideoCapture(str(clip))
    try:
        frames = read_video(cap, cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return (classify_connect(engine, frames).get("prediction") or {}).get("id")
    except HTTPException as exc:
        if exc.status_code != 422:
            raise
        return None
    finally:
        cap.release()


def results(rows, fixed):
    candidate = summary(rows)
    passed = candidate["clips"] == 150 and candidate["correct"] >= 128
    return dict(candidate=candidate, demo=summary(rows, "demo"), volunteer_passed=passed,
                expansion_allowed=passed and benchmark_pass(fixed), deployed=False,
                by_signer={u: summary([r for r in rows if r["user"] == u])
                           for u in sorted({r["user"] for r in rows})}, trials=rows)


def run(out, manifest):
    from scripts.isl_features import Extractor
    from sign_language.models.isl50 import Model
    from sign_language.models.connect import load_connect
    report = json.loads((out/"report.json").read_text())
    candidate = out/"candidate.pt"
    dest = out/"volunteers.json"
    if dest.exists():
        raise ValueError(f"Volunteer results already frozen at {dest}")
    if sha(candidate) != report["candidate_sha256"] or sha(DATA/"r3d_18.pth") != WEIGHT_SHA:
        raise ValueError("Changed candidate or encoder")
    known = json.loads((out/"sources.json").read_text())
    trials = validate(manifest, {r["sha256"] for group in known.values() for r in group})
    saved = load(candidate)
    if saved["labels"] != list(LABELS) or saved["feature_key"] != fingerprint(
            [sha(Path("scripts/isl_features.py")), WEIGHT_SHA]):
        raise ValueError("Feature or vocabulary mismatch")
    device = device_name()
    torch.set_num_threads(4)
    model = Model().to(device)
    model.load_state_dict(saved["weights"])
    extractor = Extractor(device)
    demo = load_connect("artifacts/connect/demo50")
    if demo.model_id != report["demo_sha256"]:
        raise ValueError("Demo has changed since the benchmark")
    for i, row in enumerate(trials, 1):
        clip = row.pop("path")
        row.update(score(model, extractor, saved["policy"], device, clip))
        row["demo"] = demo_score(demo, clip)
        print(f"Scored {i}/150", flush=True)
    result = results(trials, report["fixed_100"])
    result["candidate_sha256"] = report["candidate_sha256"]
    write_json(dest, result)
    print(dest, result["candidate"], "Expansion allowed:", result["expansion_allowed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--template", action="store_true")
    mode.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    try:
        if args.template:
            template(args.manifest)
        else:
            run(args.candidate, args.manifest)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))

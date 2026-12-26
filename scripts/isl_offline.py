"""Offline 50-sign candidate. Never writes to exports or the active demo."""
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from sign_language.utils.persistence import atomic_write, fingerprint, write_json

DATA = Path("data/isl50")
OUT = Path("artifacts/candidates/isl50")
BENCH = Path("ml/configs/isl50_benchmark.json")
TRIALS = ((.0006, .20), (.00025, .35))
BATCH = 16


def device_name():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def partition(rows, labels, benchmark):
    splits = {s: [] for s in ("train", "selection", "calibration", "test")}
    groups = {f"user{i:03}": ("train" if i <= 11 else "selection" if i == 12
                              else "calibration" if i == 13 else "test") for i in range(1, 16)}
    seen = set()
    for r in sorted(rows, key=lambda x: x["sha256"]):
        h = r["sha256"]
        if h in seen or r["user"] not in groups or r["label"] not in labels:
            raise ValueError(f"Duplicate or invalid source: {r['path']}")
        seen.add(h)
        splits[groups[r["user"]]].append(r)
    for user, group in groups.items():
        if {r["label"] for r in splits[group] if r["user"] == user} != set(labels):
            raise ValueError(f"Incomplete signer coverage: {user}")
    fixed = benchmark["clips"]
    actual = {r["sha256"]: [r["user"], r["label"]] for r in splits["test"]}
    if len(fixed) != 100 or any(actual.get(h) != item[:2] for h, item in fixed.items()):
        raise ValueError("The frozen 100-clip benchmark does not match the local test set")
    return splits


def checked_features(rgb, points):
    if (rgb.shape != (4, 512) or points.shape != (32, 67, 4) or
            not np.isfinite(rgb).all() or not np.isfinite(points).all()):
        raise ValueError("Invalid RGB or landmark features")
    return np.asarray(rgb, dtype=np.float32), np.asarray(points, dtype=np.float32)


def cache_one(extractor, cache, row, aug):
    path = cache / (row["sha256"] + ("-aug" if aug else "") + ".npy")
    if path.exists():
        try:
            flat = np.load(path, allow_pickle=False)
            return checked_features(flat[:2048].reshape(4, 512), flat[2048:].reshape(32, 67, 4))
        except (ValueError, OSError, EOFError):
            print("Rebuilding damaged features", path)
    rgb, points = checked_features(*extractor.extract(row["path"], augment=aug))
    flat = np.concatenate([rgb.ravel(), points.ravel()])
    atomic_write(path, lambda f: np.save(f, flat, allow_pickle=False))
    return rgb, points


def prepare(extractor, cache, splits):
    for split, rows in splits.items():
        for i, r in enumerate(rows):
            if i % 25 == 0:
                print(f"{split}: {i}/{len(rows)} sources checked")
            for aug in range(2 if split == "train" else 1):
                try:
                    cache_one(extractor, cache, r, bool(aug))
                except Exception as exc:
                    raise RuntimeError(f"Failed to process {r['path']}: {exc}") from exc


def tensors(cache, rows, labels, train=False):
    samples = [(r, bool(a)) for r in rows for a in range(2 if train else 1)]
    rgb = torch.empty(len(samples), 4, 512)
    pts = torch.empty(len(samples), 32, 67, 4)
    for i, (row, aug) in enumerate(samples):
        x, y = cache_one(None, cache, row, aug)
        rgb[i].copy_(torch.from_numpy(x))
        pts[i].copy_(torch.from_numpy(y))
    return rgb, pts, torch.tensor([labels.index(r["label"]) for r, _ in samples])


@torch.inference_mode()
def infer(model, data, device):
    model.eval()
    scores = torch.cat([model(x.to(device), p.to(device)).cpu()
                        for x, p in zip(data[0].split(BATCH), data[1].split(BATCH))])
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite predictions")
    return scores


def save(path, obj):
    atomic_write(path, lambda f: torch.save(obj, f))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fit(model, train, val, device, path, rate, epochs=30, patience=5):
    """Resume trusted local epoch state, including optimizer, scheduler and best weights."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.015)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=1, factor=.5)
    state = dict(history=[], best_loss=math.inf, stale=0)
    if path.exists():
        state = load(path)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
    y = train[2]
    weights = torch.bincount(y).float().rsqrt().to(device)
    while len(state["history"]) < epochs and state["stale"] < patience:
        epoch = len(state["history"])
        torch.manual_seed(131+epoch)
        model.train()
        for ids in torch.randperm(len(y)).split(BATCH):
            x, p, target = [v[ids].to(device) for v in train]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, p), target, weight=weights, label_smoothing=.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        logits = infer(model, val, device)
        loss = F.cross_entropy(logits, val[2]).item()
        acc = (logits.argmax(1) == val[2]).float().mean().item()
        sched.step(loss)
        state["history"].append(dict(epoch=epoch+1, loss=loss, accuracy=acc, lr=opt.param_groups[0]["lr"]))
        if loss < state["best_loss"]:
            state.update(best_loss=loss, stale=0, best_epoch=epoch+1,
                         best={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            state["stale"] += 1
        state.update(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict())
        save(path, state)
        print(path.name, state["history"][-1])
    return {k: state[k] for k in ("best_loss", "best_epoch", "history")}


def visible(points):
    return (points[:, :, 9:51, 3].amax(-1) > .1).sum(1) >= 2


def calibrate(logits, data):
    # Only signer 013 informs temperature and rejection. No test labels here.
    y = data[2]
    temp = min(np.geomspace(.25, 5, 41).tolist(),
               key=lambda t: F.cross_entropy(logits/t, y).item())
    score, pred = (logits/temp).softmax(1).max(1)
    # Low evidence for every class can indicate an unfamiliar sign even
    # when softmax favors one class. Calibrate the lower tail on known signs.
    evidence = torch.logsumexp(logits/temp, dim=1)
    floor = torch.quantile(evidence, .02).item()
    eligible = visible(data[1]) & (evidence >= floor)
    # Maximize correct accepts under the benchmark's wrong-word budget.
    def utility(threshold):
        accepted = eligible & (score >= threshold)
        wrong = int((accepted & (pred != y)).sum())
        correct = int((accepted & (pred == y)).sum())
        return (wrong <= .29*len(y), correct, -wrong, threshold)
    threshold = max([0., *score.tolist(), 1.000001], key=utility)
    return dict(temperature=temp, threshold=threshold, evidence_floor=floor,
                calibration_loss=F.cross_entropy(logits/temp, y).item())


def predict(logits, points, policy):
    score, pred = (logits/policy["temperature"]).softmax(1).max(1)
    evidence = torch.logsumexp(logits/policy["temperature"], dim=1)
    accepted = visible(points) & (score >= policy["threshold"]) & (evidence >= policy["evidence_floor"])
    return pred.masked_fill(~accepted, -1), score


def summary(rows, field="prediction"):
    n = len(rows)
    correct = sum(r[field] == r["label"] for r in rows)
    rejected = sum(r[field] is None for r in rows)
    return dict(clips=n, correct=correct, wrong=n-correct-rejected, rejected=rejected,
                accuracy=correct/n)


def benchmark_pass(result):
    return result["clips"] == 100 and result["correct"] >= 39 and result["wrong"] <= 29


def evaluate(model, data, rows, labels, device, policy, benchmark, out):
    logits = infer(model, data, device)
    pred, scores = predict(logits, data[1], policy)
    trials, fixed = [], []
    for r, idx, score in zip(rows, pred.tolist(), scores.tolist()):
        item = dict(user=r["user"], label=r["label"], sha256=r["sha256"],
                    prediction=labels[idx] if idx >= 0 else None, confidence=score)
        trials.append(item)
        if r["sha256"] in benchmark["clips"]:
            item["demo"] = benchmark["clips"][r["sha256"]][2]
            fixed.append(item)
    write_json(out/"test_predictions.json", trials)
    result = summary(fixed)
    return dict(test=summary(trials), by_signer={
        user: summary([r for r in trials if r["user"] == user]) for user in ("user014", "user015")},
        by_sign={label: summary([r for r in trials if r["label"] == label]) for label in labels},
        fixed_100=result, demo_fixed_100=summary(fixed, "demo"), demo_sha256=benchmark["demo"],
        benchmark_passed=benchmark_pass(result), volunteers="pending", expansion_allowed=False,
        deployed=False)


def reviewed_rows(rows, sheet, fixed):
    """Allow a human to exclude mislabeled sources without rewriting the archive."""
    if not sheet.exists():
        return rows, {"pending": len(rows)}
    by_hash = {r["sha256"]: r for r in rows}
    counts = dict(pending=0, approved=0, rejected=0)
    rejected = set()
    with sheet.open(newline="", encoding="utf-8-sig") as stream:
        for entry in csv.DictReader(stream):
            h = entry["sha256"]
            row = by_hash.pop(h, None)
            decision = entry["decision"].strip().lower()
            if (not row or row["label"] != entry["label"] or row["user"] != entry["signer"]
                    or decision not in counts or (decision != "pending" and not entry["reviewer"].strip())):
                raise ValueError("Invalid review row for " + h)
            counts[decision] += 1
            if decision == "rejected":
                rejected.add(h)
    if by_hash or rejected.intersection(fixed):
        raise ValueError("Incomplete review sheet or disputed benchmark. Resolve before scoring.")
    return [r for r in rows if r["sha256"] not in rejected], counts


def runner():
    from scripts.isl_archive import verify_local, LABELS
    print("Offline preflight: verifying local videos and weights")
    rows = verify_local()
    labels = list(LABELS)
    benchmark = json.loads(BENCH.read_text())
    rows, review = reviewed_rows(rows, DATA/"review.csv", benchmark["clips"])
    splits = partition(rows, labels, benchmark)
    cv2.setNumThreads(1)
    sources = [Path("scripts/isl_features.py"), Path("ml/sign_language/models/isl50.py"),
               Path(__file__), BENCH]
    feature_key = fingerprint([sha(sources[0]), sha(DATA/"r3d_18.pth")])
    cache = DATA/"cache"/feature_key
    run_id = fingerprint([feature_key, [sha(p) for p in sources], splits, labels, TRIALS, review])
    out = OUT/run_id
    out.mkdir(parents=True, exist_ok=True)
    report = out/"report.json"
    if report.exists() and (out/"candidate.pt").exists():
        if sha(out/"candidate.pt") == json.loads(report.read_text())["candidate_sha256"]:
            print("Already evaluated:", report)
            return
        raise ValueError("Candidate checksum mismatch")
    required = (len(rows)+len(splits["train"]))*45000 + 2*1024**3
    if shutil.disk_usage(DATA).free < required:
        raise ValueError(f"Need {required/1e9:.1f} GB free for features and training")
    write_json(out/"sources.json", splits)
    from scripts.isl_features import Extractor
    from sign_language.models.isl50 import Model
    device = device_name()
    torch.set_num_threads(4)
    print("Candidate:", out, "device:", device)
    extractor = Extractor(device)
    prepare(extractor, cache, splits)
    del extractor
    train = tensors(cache, splits["train"], labels, True)
    val = tensors(cache, splits["selection"], labels)
    history = []
    for i, (lr, dropout) in enumerate(TRIALS):
        torch.manual_seed(131)
        model = Model(classes=len(labels), dropout=dropout)
        history.append(fit(model, train, val, device, out/f"trial-{i}.pt", lr))
        write_json(out/"training.json", history)
    del train, val
    best = min(range(len(history)), key=lambda i: history[i]["best_loss"])
    weights = load(out/f"trial-{best}.pt")["best"]
    model.load_state_dict(weights)
    calibration = tensors(cache, splits["calibration"], labels)
    policy = calibrate(infer(model, calibration, device), calibration)
    candidate = out/"candidate.pt"
    save(candidate, dict(weights=weights, labels=labels, policy=policy, feature_key=feature_key))
    test = tensors(cache, splits["test"], labels)
    result = evaluate(model, test, splits["test"], labels, device, policy, benchmark, out)
    # Warm, end-to-end single-clip latency including decode and feature extraction.
    extractor = Extractor(device)
    timings = []
    for r in splits["test"][:11]:
        start = time.perf_counter()
        x, p = checked_features(*extractor.extract(r["path"]))
        pair = (torch.from_numpy(x[None]), torch.from_numpy(p[None]))
        predict(infer(model, pair, device), pair[1], policy)
        timings.append(time.perf_counter()-start)
    result.update(review=review, candidate_sha256=sha(candidate), trial=best, policy=policy, device=device,
                  latency_seconds=timings[1:], p95_seconds=float(np.percentile(timings[1:], 95)))
    write_json(report, result)
    print(report, result["fixed_100"], "benchmark passed:", result["benchmark_passed"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("An ISL-50 workflow is already running.", file=sys.stderr)
            return 1
        try:
            runner()
        except (ValueError, OSError, RuntimeError, ImportError, KeyError, cv2.error) as exc:
            print("Offline workflow stopped:", exc, file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

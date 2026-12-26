"""Train ISL-Connect with fixed signer partitions, retaining two final signers."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from sign_language.features.isl_connect import DIM, STEPS, encode, load_h5
from sign_language.models import connect
from sign_language.utils.persistence import atomic_write, fingerprint, write_json

THRESHOLD = .50
BATCH = 64


def inventory(args):
    n = 11 if args.full else 9
    groups = {"train": range(1, n+1), "validation": range(n+1, n+3),
              "unseen": range(n+3, n+5)}
    users = {k: [f"user{i:03}" for i in numbers] for k, numbers in groups.items()}
    records = {}
    for split, names in users.items():
        records[split] = [(user, path.stem.split("__")[0].split("_")[-1], path)
                          for user in names for path in sorted((args.root / user).rglob("*.h5"))]
    coverage = {k: {s for _, s, _ in rows} for k, rows in records.items()}
    if args.labels:
        labels = json.loads(args.labels.read_text())
    elif args.full:
        labels = sorted(set.intersection(*coverage.values()))
    else:
        raise ValueError("Provide --labels with the 30 pilot signs")
    if not (isinstance(labels, list) and all(isinstance(s, str) and s.strip() for s in labels)
            and len(labels) == len(set(labels)) and len(labels) >= 2
            and (args.full or len(labels) == 30)):
        raise ValueError("Expected unique sign names (exactly 30 for pilot)")
    mapping = {s: i for i, s in enumerate(labels)}
    for split, rows in records.items():
        missing = set(labels) - coverage[split]
        if missing:
            raise ValueError(f"{split} missing labels: {sorted(missing)}")
        records[split] = [(u, s, p) for u, s, p in rows if s in mapping]
        absent = set(users[split]) - {u for u, _, _ in records[split]}
        if absent:
            raise ValueError(f"Missing signers: {sorted(absent)}")
    return records, mapping, users, sorted(set.union(*coverage.values()) - set(mapping))


def features(rows, mapping, split):
    x = np.zeros((len(rows), STEPS, DIM), dtype=np.float32)
    y = torch.tensor([mapping[s] for _, s, _ in rows])
    valid = torch.zeros(len(rows), dtype=torch.bool)
    for i, (_, _, path) in enumerate(rows):
        try:
            sample = encode(load_h5(path))
            if np.isfinite(sample).all():
                x[i] = sample
                valid[i] = True
        except ValueError as exc:
            if i < 5:
                print(path, exc, flush=True)
        if (i+1) % 500 == 0 or i+1 == len(rows):
            print(f"{split} {(i+1)/len(rows):.1%} | invalid {int((~valid[:i+1]).sum())}", flush=True)
    return torch.from_numpy(x), y, valid


@torch.inference_mode()
def evaluate(model, dataset, classes):
    x, y, valid = dataset
    model.eval()
    scores = torch.cat([model(batch).softmax(1) for batch in x.split(BATCH)])
    if not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite model outputs")
    confidence, pred = scores.max(1)
    accepted = valid & (confidence >= THRESHOLD)
    correct = accepted & (pred == y)
    tp = torch.bincount(y[correct], minlength=classes)
    # A partial vocabulary (INCLUDE) must use the same supported classes
    # across epochs, regardless of which out-of-vocabulary predictions occur.
    support = torch.bincount(y, minlength=classes)
    mask = support > 0
    denom = support + torch.bincount(pred[accepted], minlength=classes)
    metrics = dict(total=len(y), rejected=int((~accepted).sum()), invalid=int((~valid).sum()),
                   accuracy=int(correct.sum()) / len(y), supported=int(mask.sum()), macro_f1=float((2 * tp[mask] / denom[mask]).mean()))
    return metrics, pred.masked_fill(~accepted, -1).tolist()


def validation_score(metrics):
    scores = [metrics["macro_f1"]]
    if "include" in metrics:
        scores.append(metrics["include"]["macro_f1"])
    if not all(np.isfinite(scores)):
        raise ValueError("Non-finite validation score, refusing checkpoint selection")
    return sum(scores)/len(scores)


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = args.output
    latest = out / "latest.pt"
    if not args.resume and any((out / s).exists() for s in ("latest.pt", "best.pt", "metrics.json")):
        raise FileExistsError("Use --resume or choose a fresh --output directory")
    records, mapping, users, excluded = inventory(args)
    labels = list(mapping)
    signature = fingerprint([mapping, args.epochs, args.seed, args.threads, connect.encoder_id(),
                             connect.sha256(__file__), connect.sha256(connect.__file__),
                             [(str(p.relative_to(args.root)), p.stat().st_size, p.stat().st_mtime_ns)
                              for rows in records.values() for _, _, p in rows]])
    if args.include:
        from sign_language.features.include_hands import read_split
        extra, train_ids = read_split(mapping, "train")
        dev, dev_ids = read_split(mapping, "validation")
        if set(train_ids) & set(dev_ids):
            raise ValueError("Duplicate INCLUDE clips across splits")
        signature = fingerprint([signature, train_ids, dev_ids, connect.sha256(sys.modules[read_split.__module__].__file__)])
        print("INCLUDE train and validation", len(train_ids), len(dev_ids), flush=True)
    model = connect.ConnectNet(len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=.0025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00005)
    history, best = [], None
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Dataset, settings, or implementation changed since checkpoint")
        if (out / "metrics.json").exists():
            connect.load_connect(out)
            print("Run already complete")
            return
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng"])
        history, best = state["history"], state["best"]
    write_json(out / "label_map.json", mapping)
    x, y, valid = features(records["train"], mapping, "train")
    indices = torch.where(valid)[0]
    if y[indices].unique().numel() != len(labels):
        raise ValueError("At least one sign has no usable training clips")
    validation = features(records["validation"], mapping, "validation")
    if args.include:
        offset = len(y)
        x, y = torch.cat([x, extra[0]]), torch.cat([y, extra[1]])
    start, initial = time.monotonic(), len(history)
    for epoch in range(initial+1, args.epochs+1):
        model.train()
        total_loss, hits = 0., 0
        samples = indices
        if args.include:
            # Roughly one INCLUDE example for every three Connect examples.
            samples = torch.cat([indices, torch.randint(offset, len(y), (len(indices)//3,))])
        for idx in samples[torch.randperm(len(samples))].split(BATCH):
            opt.zero_grad(set_to_none=True)
            logits = model(connect.augment(x[idx]))
            loss = torch.nn.functional.cross_entropy(logits, y[idx], label_smoothing=.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            total_loss += loss.item() * len(idx)
            hits += int((logits.argmax(1) == y[idx]).sum())
        schedule.step()
        metrics, _ = evaluate(model, validation, len(labels))
        history.append(dict(epoch=epoch, loss=total_loss/len(samples), accuracy=hits/len(samples),
                            validation=metrics))
        if args.include:
            metrics["include"], _ = evaluate(model, dev, len(labels))
        score = validation_score(metrics)
        if best is None or score > validation_score(best["validation"]):
            best = dict(score=score, weights=copy.deepcopy(model.state_dict()), validation=metrics, epoch=epoch,
                        labels=labels, threshold=THRESHOLD, architecture="connect-v1",
                        encoder_id=connect.encoder_id())
        state = dict(signature=signature, weights=model.state_dict(), optimizer=opt.state_dict(),
                     scheduler=schedule.state_dict(), rng=torch.get_rng_state(), best=best, history=history)
        atomic_write(latest, lambda f: torch.save(state, f))
        eta = (time.monotonic()-start) * (args.epochs-epoch) / (epoch-initial)
        print(f"Epoch {epoch}/{args.epochs} {epoch/args.epochs:.1%} train {hits/len(samples):.2%} "
              f"validation {metrics['accuracy']:.2%} F1 {metrics['macro_f1']:.4f} selection {score:.4f} best epoch {best['epoch']} ETA {eta:.0f}s", flush=True)
    model.load_state_dict(best["weights"])
    atomic_write(out / "best.pt", lambda f: torch.save(best, f))
    model_id = connect.sha256(out / "best.pt")
    unseen = features(records["unseen"], mapping, "unseen")
    metrics, predictions = evaluate(model, unseen, len(labels))
    trials = [dict(target=s, prediction=labels[pred] if pred >= 0 else None, signer=user,
                   video=str(path.relative_to(args.root)))
              for (user, s, path), pred in zip(records["unseen"], predictions)]
    write_json(out / "unseen.json", dict(model_id=model_id, trials=trials))
    write_json(out / "history.json", history)
    write_json(out / "metrics.json", dict(model_id=model_id, signature=signature, signers=users,
               labels=labels, excluded_labels=excluded, threshold=THRESHOLD, best_epoch=best["epoch"],
               train_total=len(y), train_valid=len(indices)+(len(train_ids) if args.include else 0), validation=best["validation"],
               unseen=metrics, unseen_accuracy=metrics["accuracy"]))
    print("Unseen", metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/isl_connect/Mediapipe"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include", action="store_true")
    parser.add_argument("--full", action="store_true")
    options = parser.parse_args()
    if min(options.epochs, options.threads) < 1:
        parser.error("Epochs and threads must be positive")
    options.output.mkdir(exist_ok=True, parents=True)
    with (options.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(options)

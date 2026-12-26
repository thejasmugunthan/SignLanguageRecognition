"""Recover the best surviving checkpoint without overwriting training evidence."""
from pathlib import Path
from types import SimpleNamespace
import json
import torch
from scripts import train_connect as train
from sign_language.features.include_hands import read_split
from sign_language.models import connect
from sign_language.utils.persistence import atomic_write, write_json

base = Path("artifacts/connect")
source = base/"full_v1"
out = base/"recovery"
root = Path("data/isl_connect/Mediapipe")


def inputs():
    records, mapping, users, excluded = train.inventory(SimpleNamespace(root=root, full=True, labels=None))
    old = json.loads((source/"metrics.json").read_text())
    if (old["labels"] != list(mapping) or old["signers"] != users or
            json.loads((source/"label_map.json").read_text()) != mapping):
        raise ValueError("Dataset or label order changed")
    return records, mapping, old


def cache():
    records, mapping, _ = inputs()
    for split in ("validation", "unseen"):
        data = train.features(records[split], mapping, split)
        atomic_write(out/f"{split}.pt", lambda f: torch.save(data, f))


def recover():
    results = base/"full_recovered"
    if (results/"metrics.json").exists():
        raise FileExistsError(results)
    records, mapping, old = inputs()
    state = torch.load(source/"latest.pt", weights_only=True, map_location="cpu")
    if state["signature"] != old["signature"] or state["best"]["encoder_id"] != connect.encoder_id():
        raise ValueError("Checkpoint or encoder mismatch")
    validation = torch.load(out/"validation.pt", weights_only=True)
    dev, _ = read_split(mapping, "validation")
    model = connect.ConnectNet(len(mapping))
    candidates = []
    for row, weights in [(state["best"], state["best"]["weights"]),
                         (state["history"][-1], state["weights"])]:
        model.load_state_dict(weights)
        for radius in (0, 1, 2):
            net = connect.TemporalAverage(model, radius) if radius else model
            metrics, _ = train.evaluate(net, validation, len(mapping))
            metrics["include"], _ = train.evaluate(net, dev, len(mapping))
            if not radius and metrics["accuracy"] != row["validation"]["accuracy"]:
                raise ValueError("Failed to reproduce recorded validation accuracy")
            score = train.validation_score(metrics)
            candidate = dict(epoch=row["epoch"], temporal_radius=radius, score=score, validation=metrics)
            candidates.append(candidate)
            print(candidate, flush=True)
    best = max(candidates, key=lambda c: c["score"])
    results.mkdir(exist_ok=True)
    write_json(results/"selection.json", candidates)
    chosen = state["best"]["weights"] if best["epoch"] == state["best"]["epoch"] else state["weights"]
    model.load_state_dict(chosen)
    if best["temporal_radius"]:
        model = connect.TemporalAverage(model, best["temporal_radius"])
    saved = dict(state["best"], **best, weights=chosen)
    atomic_write(results/"best.pt", lambda f: torch.save(saved, f))
    model_id = connect.sha256(results/"best.pt")
    write_json(results/"label_map.json", mapping)
    unseen = torch.load(out/"unseen.pt", weights_only=True)
    rows = records["unseen"]
    assert unseen[1].tolist() == [mapping[s] for _, s, _ in rows]
    metrics, predictions = train.evaluate(model, unseen, len(mapping))
    labels = list(mapping)
    trials = [dict(target=s, prediction=labels[p] if p>=0 else None, signer=u,
                   video=str(path.relative_to(root))) for (u,s,path),p in zip(rows,predictions)]
    write_json(results/"unseen.json", dict(model_id=model_id, trials=trials))
    manifest = dict(old, model_id=model_id, best_epoch=best["epoch"], validation=best["validation"],
                    temporal_radius=best["temporal_radius"], unseen=metrics, unseen_accuracy=metrics["accuracy"])
    json.dumps(manifest, allow_nan=False)
    write_json(results/"metrics.json", manifest)
    loaded = connect.load_connect(results)
    assert train.evaluate(loaded.model, unseen, len(labels))[1] == predictions
    print("Verified", best, metrics, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    out.mkdir(exist_ok=True)
    cache()
    recover()

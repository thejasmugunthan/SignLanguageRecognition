"""Fine-tune the frozen 500-sign network on balanced training-only examples."""
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch
from scripts import train_connect as train
from scripts.recover_connect import inputs, base, out, root
from sign_language.features.include_hands import read_split
from sign_language.models import connect
from sign_language.utils.persistence import atomic_write, write_json

dest = base/"adapt"


def prepare():
    records, mapping, _ = inputs()
    grouped = defaultdict(list)
    for row in records["train"]:
        grouped[row[1]].append(row)
    def rank(row):
        return hashlib.sha256(str(row[2]).encode()).digest()
    rows = [r for label in mapping for r in sorted(grouped[label], key=rank)[:14]]
    data = train.features(rows, mapping, "balanced")
    extra, ids = read_split(mapping, "train")
    dev, other = read_split(mapping, "validation")
    if set(ids) & set(other):
        raise ValueError("Overlapping INCLUDE clips")
    write_json(dest/"sample.json", dict(train=[str(r[2]) for r in rows], include=ids))
    atomic_write(dest/"inputs.pt", lambda f: torch.save((data,extra,dev),f))


def load(file):
    return torch.load(file, weights_only=True, map_location="cpu")


def fit():
    torch.manual_seed(37)
    saved = load(base/"full_recovered/best.pt")
    model = connect.ConnectNet(len(saved["labels"]))
    model.load_state_dict(saved["weights"])
    (x,y,valid), (ex,ey,_), dev = load(dest/"inputs.pt")
    x, y = torch.cat((x[valid],ex)), torch.cat((y[valid],ey))
    assert len(y.unique()) == 500
    val = load(out/"validation.pt")
    # Fixed, evenly spaced validation subset for choosing a fine-tuning epoch.
    subset = tuple(t[::5] for t in val)
    opt = torch.optim.AdamW(model.parameters(),lr=.00018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,6,eta_min=.00002)
    best = -1
    history = []
    for epoch in range(1,7):
        model.train()
        for idx in torch.randperm(len(x)).split(64):
            batch = connect.augment(x[idx])
            batch = torch.where(torch.rand(len(idx),1,1)<.35, connect.reflect(batch), batch)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(batch),y[idx],label_smoothing=.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
        schedule.step()
        net = connect.DualView(model)
        metrics,_ = train.evaluate(net, subset, 500)
        metrics["include"],_ = train.evaluate(net, dev, 500)
        score = train.validation_score(metrics)
        print(f"Epoch {epoch}/6 {epoch/6:.0%} validation {metrics['accuracy']:.2%} INCLUDE {metrics['include']['accuracy']:.2%} score {score:.4f}",flush=True)
        history.append(dict(epoch=epoch, validation=metrics, score=score))
        write_json(dest/"history.json",history)
        if score>best:
            best=score
            candidate=dict(saved, weights=model.state_dict(), epoch=epoch, dual_view=True,
                           temporal_radius=0, score=score, validation=metrics)
            atomic_write(dest/"tuned.pt",lambda f:torch.save(candidate,f))


if __name__ == "__main__":
    torch.set_num_threads(3)
    dest.mkdir(exist_ok=True)
    if not (dest/"inputs.pt").exists():
        prepare()
    fit()

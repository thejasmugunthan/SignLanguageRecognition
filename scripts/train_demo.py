"""Train a separate, restricted-vocabulary demonstration model."""
import copy
import json
from pathlib import Path
import torch
import numpy as np
from scripts import train_context as c
from sign_language.models.demo import MotionNet, probabilities, visible
from sign_language.models.context import ContextNet, augment
from sign_language.utils.persistence import write_json, atomic_write
from sign_language.models.connect import sha256

out = c.full.parent / "demo50"


def data():
    x, y, _ = c.cached("train")
    extra = json.loads((c.full.parent/"context_more/extra.json").read_text())
    original = [r for r in c.rows if r["split"] == "train"]
    groups = {(r["group"], r["target"]) for r in original}
    added = [r for r in extra if r["split"] == "train"]
    seen = {r["sha256"] for r in c.rows}
    for r in added:
        if r["sha256"] in seen or (r["group"], r["target"]) not in groups:
            raise ValueError("Invalid training split")
        seen.add(r["sha256"])
    labels = {r["target"] for r in original}
    priority = json.loads(Path("ml/configs/connect_pilot.json").read_text())
    counts = torch.bincount(y, minlength=len(c.names))
    for name in priority + [c.names[i] for i in counts.argsort(descending=True)]:
        if len(labels) == 50:
            break
        if name in c.mapping and counts[c.mapping[name]] >= 8:
            labels.add(name)
    labels = sorted(labels)
    assert len(labels) == 50
    remap = torch.tensor([labels.index(n) if n in labels else 50 for n in c.names])
    ax, ay, _ = c.amrita("train", True)
    more = [c.features(c.relative_features(np.load(c.work/(r["sha256"]+"_0.npy")))) for r in added]
    train = torch.cat([x, ax, torch.from_numpy(np.stack(more))])
    target = remap[torch.cat([y, ay, torch.tensor([c.mapping[r["target"]] for r in added])])]
    valid = visible(train)
    dev = []
    for a, b, _ in (c.cached("validation"), c.amrita("validation")):
        dev.append((a, remap[b]))
    return labels, train[valid], target[valid], dev


def metrics(probs, dev, threshold):
    result = []
    for p, (x, y) in zip(probs, dev):
        conf, idx = p.max(1)
        use = (conf >= threshold) & (idx != 50) & visible(x)
        known = y != 50
        result.append(dict(total=int(known.sum()), correct=int(((idx == y) & use).sum()),
                           wrong=int(((idx != y) & use & known).sum()),
                           unknown=int((~known).sum()), false=int((use & ~known).sum())))
    score = sum((r["correct"]-r["wrong"])/r["total"]-r["false"]/max(1,r["unknown"]) for r in result)
    return score, result


def run():
    torch.set_num_threads(3)
    labels, x, y, dev = data()
    print(labels, len(x), flush=True)
    weights = torch.bincount(y).float().reciprocal()
    weights[-1] *= 12
    nets = []
    for seed, cls in enumerate([MotionNet, ContextNet, MotionNet]):
        torch.manual_seed(417+seed)
        net = cls(51)
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 35)
        best = -float("inf")
        for epoch in range(35):
            net.train()
            for i in torch.multinomial(weights[y], 1152, replacement=True).split(64):
                z = augment(x[i])
                drop = torch.rand(len(i), 16) < .08
                z[:, :, :126][drop] = 0
                z[:, :, -4:-2][drop] = 0
                loss = torch.nn.functional.cross_entropy(net(z), y[i], label_smoothing=.03)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                p = [probabilities([net], a) for a, _ in dev]
                score = metrics(p, dev, .4)[0]
                if score > best:
                    best, saved = score, copy.deepcopy(net)
            if epoch % 5 == 4:
                print(seed, epoch+1, best, flush=True)
        nets.append(saved)
    with torch.no_grad():
        p = [probabilities(nets, a) for a, _ in dev]
        score, threshold, result = max((s,t,r) for t in (.25,.35,.45,.55,.65,.75)
                                      for s,r in [metrics(p,dev,t)])
    print(threshold, result)
    out.mkdir(exist_ok=False)
    package = dict(labels=labels, threshold=threshold, architecture="demo-v1",
                   weights=[net.state_dict() for net in nets])
    atomic_write(out/"best.pt", lambda f: torch.save(package,f))
    write_json(out/"label_map.json", dict(zip(labels, range(50))))
    write_json(out/"metrics.json", dict(model_id=sha256(out/"best.pt"),validation=result,threshold=threshold))


if __name__ == "__main__":
    run()

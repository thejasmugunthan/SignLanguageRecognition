"""Train a separate candidate without changing the deployed ISL model."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from sign_language.config import DATA_ROOT, ARTIFACT_ROOT
from sign_language.models.motion import MotionNet, motion_input, augment
from sign_language.utils.persistence import atomic_write, write_json
from sign_language.tools.export_model import digest


def dataset(folder, split):
    x = np.load(folder / f"{split}_X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(folder / f"{split}_y.npy", allow_pickle=False)
    if len(x) != len(y) or not len(y):
        raise ValueError("Mismatched features and labels")
    return torch.from_numpy(np.stack([motion_input(a) for a in x])), torch.tensor(y, dtype=torch.long)


def train(output, epochs, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    folder = DATA_ROOT / "features/engineered"
    if json.loads((folder / "feature_schema.json").read_text())["version"] != 2:
        raise ValueError("Rebuild features using schema 2")
    labels = json.loads((folder / "label_map.json").read_text())
    x, y = dataset(folder, "train")
    vx, vy = dataset(folder, "validation")
    if set(y.tolist()) != set(range(len(labels))):
        raise ValueError("Not all classes have training examples")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "label_map.json", labels)
    model = MotionNet(len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    best = -1
    history = []
    for epoch in range(1, epochs+1):
        model.train()
        for idx in torch.randperm(len(y)).split(64):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(augment(x[idx]))
            loss = torch.nn.functional.cross_entropy(prediction, y[idx], label_smoothing=.025)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(batch) for batch in vx.split(128)])
            pred = logits.argmax(1)
            score = float(f1_score(vy, pred, labels=np.unique(vy.numpy()), average="macro", zero_division=0))
            acc = float((pred == vy).float().mean())
        row = dict(epoch=epoch, validation_accuracy=acc, validation_macro_f1=score)
        history.append(row)
        print(f"{epoch}/{epochs} accuracy {acc:.4f} macro F1 {score:.4f}", flush=True)
        if score > best:
            best = score
            atomic_write(output / "motion.pt", lambda f: torch.save(model.state_dict(), f))
            write_json(output / "candidate.json", dict(**row, seed=seed, model="motion-v1",
                       sha256=digest(output / "motion.pt"), labels_sha256=digest(output / "label_map.json"),
                       status="candidate", training_examples=len(y), validation_examples=len(vy)))
        write_json(output / "history.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_ROOT / "candidates/motion-v1")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args.output, args.epochs, args.seed)

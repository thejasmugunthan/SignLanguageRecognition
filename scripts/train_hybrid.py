"""Standalone candidate training. Never updates deployed weights or app settings."""
import argparse
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from scripts.hybrid_data import PILOT, REV, ROOT, sample
from sign_language.features.isl_connect import load_h5
from sign_language.models.hybrid import Hybrid

SPLITS = {"train": range(1, 12), "validation": (12, 13), "test": (14, 15)}


def partition(groups):
    result = {}
    for split, numbers in groups.items():
        for number in numbers:
            user = f"user{number:03}"
            if user in result:
                raise ValueError("Signer overlap")
            result[user] = split
    return result


def augment(points, video):
    # One projective transform per clip in normalized coordinates.
    p = points.copy()
    corners = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    target = corners + np.random.uniform(-.085, .085, corners.shape).astype('f')
    matrix = cv2.getPerspectiveTransform(corners, target)
    present = p.any(axis=(2, 3))
    p[..., :2] = cv2.perspectiveTransform(p[..., :2].reshape(-1, 1, 2), matrix).reshape(p.shape[:-1]+(2,))
    p[~present] = 0
    if video is None:
        return p, None
    scale = np.diag([64., 64., 1.])
    warp = scale @ matrix @ np.diag([1/64, 1/64, 1])
    frames = np.stack([cv2.warpPerspective(f, warp, (64, 64), borderMode=cv2.BORDER_REFLECT)
                       for f in video]).astype('f')
    # Vary peripheral background without covering tracked hands or central torso.
    y, x = np.mgrid[:64, :64]
    mask = np.clip((abs(x-32)-17)/12, 0, 1).astype('f')
    for u, v in p[present][..., :2].reshape(-1, 2):
        cv2.circle(mask, (round(u*64), round(v*64)), 6, 0, -1)
    mask = cv2.GaussianBlur(mask, (7, 7), 2)[..., None]*random.uniform(0, .85)
    background = cv2.resize(np.random.uniform(0, 255, (5, 5, 3)).astype('f'), (64, 64))
    frames = frames*(1-mask) + background*mask
    gain = np.random.uniform(.72, 1.28)*(1+random.uniform(-.4, .4)*(x[..., None]/32-1))
    return p, np.clip(frames*gain + random.uniform(-22, 22), 0, 255).astype('uint8')


def inventory(labels, takes):
    paired = {k: [] for k in SPLITS}
    tracks = {k: [] for k in ("train", "validation")}
    manifest = []
    seen = set()
    for user, split in partition(SPLITS).items():
        for index, label in enumerate(labels):
            paths = sorted((ROOT/user).glob(label+"__*.npz"))[:takes]
            if not paths:
                raise ValueError(f"Missing paired data for {user} {label}")
            for path in paths:
                with np.load(path) as f:
                    digest = str(f["sha256"])
                    if digest in seen:
                        raise ValueError("Repeated source video")
                    seen.add(digest)
                    paired[split].append((f["xyz"], f["rgb"], index, user))
                    manifest.append([split, str(path), digest])
            if split in tracks:
                base = Path("data/isl_connect/Mediapipe")/user
                for path in sorted(base.glob(label+"__*.h5")):
                    raw = load_h5(path)
                    active = np.flatnonzero(raw.any((1, 2, 3)))
                    if len(active):
                        raw = raw[np.linspace(active[0], active[-1], 12).round().astype(int)]
                    else:
                        raw = raw[:1].repeat(12, axis=0)
                    tracks[split].append((raw, None, index, user))
                    manifest.append([split, str(path), None])
    return tracks, paired, manifest


def batches(rows, training=False):
    for i in range(0, len(rows), 32):
        batch = rows[i:i+32]
        pairs = [augment(p, v) if training else (p, v) for p, v, _, _ in batch]
        points, videos = zip(*pairs)
        rgb = None if videos[0] is None else torch.from_numpy(np.stack(videos))
        yield torch.from_numpy(np.stack(points)), rgb, torch.tensor([r[2] for r in batch])


@torch.no_grad()
def evaluate(model, rows, hands_only=False):
    model.eval()
    hits = {}
    for (points, video, labels), start in zip(batches(rows), range(0, len(rows), 32)):
        preds = model(points, None if hands_only else video).argmax(1)
        for offset, hit in enumerate((preds == labels).tolist()):
            hits.setdefault(rows[start+offset][3], []).append(hit)
    correct = sum(map(sum, hits.values()))
    return dict(correct=correct, clips=len(rows), accuracy=correct/len(rows),
                by_signer={k: sum(v)/len(v) for k, v in hits.items()})


def fit(model, data, epochs, path, rate):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    best = -1
    history = []
    for epoch in range(epochs):
        model.train()
        random.shuffle(data["train"])
        for points, video, labels in batches(data["train"], True):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(points, video), labels)
            loss.backward()
            optimizer.step()
        score = evaluate(model, data["validation"])["accuracy"]
        history.append(score)
        print(path.name, epoch+1, score, flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--takes", type=int, default=1)
    parser.add_argument("--predict", type=Path)
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ("", "..") or args.takes < 1:
        parser.error("Use a new candidate name and positive take count")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    out = Path("artifacts/candidates")/args.name
    if args.predict:
        labels = json.loads((out/"labels.json").read_text())
        model = Hybrid(len(labels))
        model.load_state_dict(torch.load(out/"hybrid.pt", map_location="cpu", weights_only=True))
        rgb, points = sample(args.predict)
        with torch.no_grad():
            scores = model.eval()(torch.tensor(points[None]), torch.tensor(rgb[None])).softmax(1)[0]
        print(dict(zip(labels, scores.tolist())))
        return
    labels = list(json.loads(Path("artifacts/connect/demo50/label_map.json").read_text())) if args.full else PILOT
    tracks, paired, manifest = inventory(labels, args.takes)
    out.mkdir(parents=True, exist_ok=False)
    (out/"labels.json").write_text(json.dumps(labels))
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    model = Hybrid(len(labels))
    result = dict(video_revision=REV, signers=partition(SPLITS), release=False)
    result["graph_validation"] = fit(model, tracks, 25, out/"graph.pt", .003)
    result["hybrid_validation"] = fit(model, paired, 18, out/"hybrid.pt", .001)
    result["hybrid_test"] = evaluate(model, paired["test"])
    model.load_state_dict(torch.load(out/"graph.pt", map_location="cpu", weights_only=True))
    result["graph_test"] = evaluate(model, paired["test"], True)
    (out/"results.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()

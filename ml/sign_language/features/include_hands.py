"""Read cached INCLUDE training/validation hands in original video coordinates."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from sign_language.labels import word
from sign_language.features.isl_connect import encode


def read_split(mapping, split, root=Path("data")):
    if split not in ("train", "validation"):
        raise ValueError("Only development splits allowed")
    names = {s.lower(): s for s in mapping}
    tracks, targets, hashes = [], [], []
    with (root/"splits"/f"{split}.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = names.get(word(row["class_name"]).replace(" ", "").lower())
            if not name:
                continue
            key = hashlib.sha256(row["video"].encode()).hexdigest()[:24]
            with np.load(root/"features"/split/f"{key}.npz") as data:
                if str(data["label"]) != row["class_name"]:
                    raise ValueError(key)
                hands = []
                size = np.array([int(row["width"]), int(row["height"])])
                scaled = np.maximum(1, np.rint(size*256/size.max()))
                for side in ("left_hand", "right_hand"):
                    points = data[side].copy()
                    points[..., :2] = (points[..., :2]*256 - (256-scaled)//2)/scaled
                    points[..., 2] *= 256/scaled[0]
                    points[~data[side+"_mask"].astype(bool)] = 0
                    hands.append(points)
                raw = np.stack(hands, axis=1)
                if not raw.any():
                    continue
                tracks.append(encode(raw))
                targets.append(mapping[name])
                hashes.append(row["sha256"])
    x = torch.from_numpy(np.stack(tracks))
    y = torch.tensor(targets)
    return (x, y, torch.ones_like(y, dtype=torch.bool)), hashes

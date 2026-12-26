"""A small temporal classifier for the two-hand ISL-Connect representation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sign_language.features import isl_connect as adapter


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoder_id():
    """Pin the landmark convention at training time, including hand order."""
    return sha256(adapter.__file__)


def augment(x):
    """Apply coherent, modest perturbations without interchanging the hands."""
    n, frames, _ = x.shape
    time = torch.linspace(0, 1, frames, device=x.device)[None, :]
    warp = time.pow(.78 + .5 * torch.rand(n, 1, device=x.device))
    warp += .12 * (torch.rand(n, 1, device=x.device) - .5)
    index = (warp.clamp(0, 1) * (frames - 1)).round().long()
    out = x[torch.arange(n, device=x.device)[:, None], index]
    coords = out[:, :, :126].reshape(n, frames, 2, 21, 3)
    mask = out[:, :, -2:]
    mask *= torch.rand_like(mask) > .035
    coords *= .9 + .2 * torch.rand(n, 1, 1, 1, 1, device=x.device)
    coords[:, :, :, 0, :2] += .05 * torch.randn(n, 1, 1, 2, device=x.device)
    coords += .012 * torch.randn_like(coords)
    coords *= mask[..., None, None]
    return out


class ConnectNet(nn.Module):
    """Temporal convolutions over hand shape, wrist paths and frame differences."""
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(256, 96, 1, bias=False), nn.BatchNorm1d(96), nn.GELU(),
            nn.Conv1d(96, 128, 5, padding=2, bias=False), nn.BatchNorm1d(128),
            nn.GELU(), nn.MaxPool1d(2), nn.Dropout(.12),
            nn.Conv1d(128, 160, 5, padding=2, bias=False), nn.BatchNorm1d(160),
            nn.GELU(), nn.MaxPool1d(2), nn.Dropout(.15),
            nn.Conv1d(160, 192, 3, padding=1, bias=False), nn.BatchNorm1d(192),
            nn.GELU(), nn.AdaptiveAvgPool1d(3),
            nn.Flatten(), nn.Linear(576, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(.25), nn.Linear(256, classes),
        )

    def forward(self, x):
        delta = torch.diff(x, dim=1, prepend=x[:, :1])
        return self.layers(torch.cat((x, delta), dim=-1).transpose(1, 2))


class TemporalAverage(nn.Module):
    """Average logits across small endpoint shifts without wrapping frames."""
    def __init__(self, model, radius):
        super().__init__()
        if radius not in (1, 2):
            raise ValueError("Unsupported temporal shift")
        self.model = model
        self.radius = radius

    def forward(self, x):
        steps = torch.arange(x.size(1), device=x.device)
        offsets = torch.arange(-self.radius, self.radius + 1, device=x.device)
        indices = (steps + offsets[:, None]).clamp(0, x.size(1)-1)
        views = x[:, indices].flatten(0, 1)
        return self.model(views).reshape(len(x), len(offsets), -1).mean(dim=1)


class ConnectEngine:
    def __init__(self, model, labels, threshold, model_id):
        self.model = model.eval()
        self.label_map = dict(enumerate(labels))
        self.threshold = threshold
        self.model_id = model_id

    @torch.inference_mode()
    def predict(self, raw):
        try:
            x = adapter.encode(raw)
            if not np.isfinite(x).all():
                raise ValueError("Invalid sample")
        except ValueError:
            return dict(class_id=None, sign=None, confidence=0., candidates=[], accepted=False, agreed=False)
        scores = self.model(torch.as_tensor(x, dtype=torch.float32)[None]).softmax(1)[0]
        if not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite ISL-Connect prediction")
        probs, ids = scores.topk(min(5, len(scores)))
        candidates = [{"id": self.label_map[i], "confidence": p}
                      for i, p in zip(ids.tolist(), probs.tolist())]
        return dict(class_id=int(ids[0]), sign=candidates[0]["id"], confidence=float(probs[0]),
                    candidates=candidates, accepted=bool(probs[0] >= self.threshold), agreed=True)


def load_connect(folder):
    """Load only a completed, checksummed local run."""
    folder = Path(folder)
    manifest = json.loads((folder / "metrics.json").read_text())
    path = folder / "best.pt"
    model_id = sha256(path)
    if model_id != manifest["model_id"]:
        raise ValueError("Model checksum mismatch")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["architecture"] == "demo-v1":
        from sign_language.models.demo import restore
        if json.loads((folder/"label_map.json").read_text()) != {s:i for i,s in enumerate(saved["labels"])}:
            raise ValueError("Demo vocabulary mismatch")
        return restore(saved, model_id)
    if saved["architecture"] != "connect-v1" or saved["encoder_id"] != encoder_id():
        raise ValueError("Incompatible model or ISL-Connect landmark encoding")
    labels = saved["labels"]
    if json.loads((folder / "label_map.json").read_text()) != {s: i for i, s in enumerate(labels)}:
        raise ValueError("ISL-Connect label map mismatch")
    model = ConnectNet(len(labels))
    model.load_state_dict(saved["weights"])
    if saved.get("temporal_radius", 0):
        model = TemporalAverage(model, saved["temporal_radius"])
    if saved.get("dual_view", False):
        model = DualView(model)
    if saved.get("normalize_left", False):
        model = HandPreference(model)
    engine = ConnectEngine(model, labels, saved["threshold"], model_id)
    if "context" in saved:
        from sign_language.models.context import attach
        attach(engine, saved["context"])
    return engine


class HandPreference(nn.Module):
    """Reflect a left-led clip and swap anatomical slots, including presence flags."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    @staticmethod
    def normalize(x):
        hands = x[..., :126].reshape(*x.shape[:2], 2, 21, 3)
        reflected = hands.flip(2)
        reflected[..., 0] *= -1
        flags = x[..., -2:]
        mirror = torch.cat([reflected.flatten(2), flags.flip(-1)], dim=-1)
        left_led = (flags[..., 0] - flags[..., 1]).mean(1) > .25
        return torch.where(left_led[:, None, None], mirror, x)

    def forward(self, x):
        return self.model(self.normalize(x))


def reflect(x):
    """Mirror normalized x coordinates and swap both hands and visibility."""
    hands = x[..., :126].reshape(*x.shape[:2], 2, 21, 3).flip(2)
    hands[..., 0] *= -1
    return torch.cat((hands.flatten(2), x[..., -2:].flip(-1)), dim=-1)


class DualView(nn.Module):
    """Resolve orientation per clip, keeping a single orientation across frames."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        a, b = self.model(torch.cat((x, reflect(x)))).chunk(2)
        confidence = lambda logits: logits.softmax(1).amax(1, keepdim=True)
        return torch.where(confidence(b) > confidence(a), b, a)

"""Isolated sign encoder using schema 2 hands and upper-body landmarks."""
import numpy as np
import torch
from torch import nn

# Hands are wrist-relative except for each wrist, which is shoulder-relative.
# Include the nose, elbows, wrists and shoulder direction. Exclude the face mesh.
STEPS = 32
POSE = [0, 11, 12, 13, 14, 15, 16]
DIM = 126 + len(POSE) * 2 + 3


def motion_input(sequence):
    """Convert unstandardized, engineered [time, 1633] features to a fixed clip."""
    if sequence.ndim != 2 or sequence.shape[1] != 1633 or not len(sequence):
        raise ValueError("Expected nonempty schema 2 features")
    mask = sequence[:, -4:-1].copy()
    active = np.flatnonzero(mask[:, :2].any(axis=1))
    lo, hi = 0, len(sequence) - 1
    if len(active) >= 4:
        lo, hi = max(0, active[0]-2), min(hi, active[-1]+2)
    idx = np.linspace(lo, hi, STEPS).round().astype(int)
    hands = sequence[idx, :126].copy().reshape(STEPS, 2, 21, 3)
    # MediaPipe hand z is wrist-relative. Pose depth has a different origin.
    hands[:, :, 0, 2] = 0
    hands[:, :, 0, :2] *= 2
    pose = sequence[idx, 126:225].reshape(STEPS, 33, 3)[:, POSE, :2]
    joined = np.concatenate([hands.reshape(STEPS, -1), pose.reshape(STEPS, -1), mask[idx]], axis=1)
    if not np.isfinite(joined).all():
        raise ValueError("Non-finite landmarks")
    return np.clip(joined, -3, 3).astype(np.float32)


def augment(x):
    n, t, _ = x.shape
    # Vary speed and boundaries, keeping landmarks synchronized.
    time = torch.linspace(0, 1, t, device=x.device)[None, :]
    warp = time.pow(.7 + .7 * torch.rand(n, 1, device=x.device))
    warp += (torch.rand(n, 1, device=x.device) - .5) * .18
    idx = (warp.clamp(0, 1) * (t-1)).round().long()
    x = x[torch.arange(n, device=x.device)[:, None], idx]
    x[:, :, :-3] *= .85 + .30 * torch.rand(n, 1, 1, device=x.device)
    for hand in range(2):
        part = x[:, :, 63*hand:63*(hand+1)]
        keep = torch.rand(n, t, device=x.device) > .06
        x[:, :, -3+hand] *= keep
        part *= keep[..., None]
        part += torch.randn_like(part) * .025 * x[:, :, -3+hand, None]
    return x


class MotionNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        blocks = []
        channels = DIM
        for width in (96, 128, 160):
            blocks.extend([nn.Conv1d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm1d(width), nn.GELU(), nn.MaxPool1d(2), nn.Dropout(.15)])
            channels = width
        self.encoder = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(640, 256), nn.LayerNorm(256),
                                  nn.GELU(), nn.Dropout(.3), nn.Linear(256, classes))

    def forward(self, x):
        return self.head(self.encoder(x.transpose(1, 2)))

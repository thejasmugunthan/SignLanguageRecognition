"""Offline ISL candidate for synchronized R3D embeddings and Holistic landmarks.

The first nine nodes are nose, shoulder pair, elbows, wrists and hips. MediaPipe
hands come next, followed by two eye contours, brows and the mouth contour.
"""
from __future__ import annotations

import torch
from torch import nn

STEPS = 32
GROUPS = (9, 21, 21, 16)
NODES = sum(GROUPS)


def adjacency() -> torch.Tensor:
    """Column-normalized anatomical neighbors. Each node has a separate self path."""
    edges = [
        (0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 5), (4, 6),
        (1, 7), (2, 8), (7, 8), (5, 9), (6, 30),
        (0, 53), (0, 55), (0, 64), (59, 60), (61, 62),
        (51, 59), (52, 60), (56, 61), (57, 62),
    ]
    for first in (51, 55, 63):
        edges.extend((first + i, first + (i + 1) % 4) for i in range(4))
    for wrist in (9, 30):
        for base in (1, 5, 9, 13, 17):
            edges.append((wrist, wrist + base))
            edges.extend((wrist + i, wrist + i + 1) for i in range(base, base + 3))
        edges.extend((wrist + i, wrist + i + 4) for i in (5, 9, 13))
    a = torch.zeros(NODES, NODES)
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    return a / a.sum(dim=0)


def geometry(points: torch.Tensor) -> torch.Tensor:
    """Keep body-relative motion and subsystem-local shapes in separate channels."""
    seen = points[..., 3:4]
    xyz = points[..., :3] * seen
    # A clip-level anchor avoids introducing spikes when a shoulder disappears.
    both = seen[:, :, 1:2] * seen[:, :, 2:3]
    count = both.sum(dim=1, keepdim=True)
    center = (xyz[:, :, 1:2] + xyz[:, :, 2:3]) / 2
    center = (center * both).sum(1, keepdim=True) / count.clamp_min(1)
    center = torch.where(count > 0, center, center.new_tensor([.5, .5, 0.]))
    width = (xyz[:, :, 1:2, :2] - xyz[:, :, 2:3, :2]).norm(dim=-1, keepdim=True)
    width = (width * both).sum(1, keepdim=True) / count.clamp_min(1)
    width = torch.where(count > 0, width, .25).clamp_min(.08)
    body = ((xyz - center) / width).clamp(-4, 4) * seen
    local = [body[:, :, :9]]
    # Depth origins differ between pose, hands and face. Never subtract a
    # pose depth from a hand or expression feature.
    for first, end, other in ((9, 30, 18), (30, 51, 39), (51, 67, 57)):
        relative = xyz[:, :, first:end] - xyz[:, :, first:first+1]
        size = relative[:, :, other-first:other-first+1].norm(dim=-1, keepdim=True)
        valid = seen[:, :, first:first+1] * seen[:, :, other:other+1]
        local.append((relative / size.clamp_min(.01)).clamp(-4, 4) * valid)
    position = torch.cat([body[..., :2], torch.cat(local, dim=2) * seen], dim=-1)
    velocity = (position[:, 1:] - position[:, :-1]) * seen[:, 1:] * seen[:, :-1]
    velocity = torch.cat([torch.zeros_like(position[:, :1]), velocity], dim=1)
    return torch.cat([position, velocity, seen], dim=-1)


class SpatialTemporalBlock(nn.Module):
    """Aggregate graph neighbors and self features, then convolve over time."""

    def __init__(self, inputs: int, outputs: int, stride: int):
        super().__init__()
        self.register_buffer("neighbors", adjacency())
        self.network = nn.Sequential(
            nn.Conv2d(2 * inputs, outputs, 1, bias=False),
            nn.BatchNorm2d(outputs), nn.GELU(),
            nn.Conv2d(outputs, outputs, (3, 1), stride=(stride, 1), padding=(1, 0),
                      bias=False),
            nn.BatchNorm2d(outputs), nn.GELU(),
        )

    def forward(self, x):
        neighbors = x.flatten(0, 2).mm(self.neighbors).reshape_as(x)
        return self.network(torch.cat((x, neighbors), 1))


class Model(nn.Module):
    """Attend to RGB, body, each hand and expression before temporal encoding."""

    def __init__(self, classes=50, dropout=.2):
        super().__init__()
        self.graph = nn.Sequential(SpatialTemporalBlock(11, 24, 2),
                                   SpatialTemporalBlock(24, 32, 1))
        self.visual = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, 96))
        self.pose = nn.Sequential(nn.Linear(32, 96), nn.LayerNorm(96))
        self.modality = nn.Parameter(.02 * torch.randn(1, 1, 5, 96))
        self.attend = nn.Sequential(nn.Linear(96, 32), nn.Tanh(), nn.Linear(32, 1))
        self.position = nn.Parameter(.02 * torch.randn(1, STEPS // 2, 96))
        self.temporal = nn.TransformerEncoderLayer(
            96, 4, 192, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.pool = nn.Linear(96, 1)
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Dropout(dropout), nn.Linear(96, classes))

    def forward(self, rgb, points):
        batch = len(points)
        if points.shape != (batch, STEPS, NODES, 4) or rgb.shape != (batch, 4, 512):
            raise ValueError("Expected points [B,32,67,4] and RGB embeddings [B,4,512]")
        x = geometry(points)
        if self.training:
            # Robustness to detector jitter and brief tracking gaps.
            noise = torch.randn_like(x[..., :-1]) * .012
            keep = torch.rand_like(x[:, :, :1, -1:]) > .04
            visible = x[..., -1:] * keep
            x = torch.cat(((x[..., :-1] + noise) * visible, visible), dim=-1)
        graph = self.graph(x.permute(0, 3, 1, 2))
        groups = torch.stack([g.mean(-1) for g in graph.split(GROUPS, dim=-1)], dim=2)
        joints = self.pose(groups.permute(0, 3, 2, 1))
        # Each R3D time bin covers eight frames, or four graph steps.
        visual = self.visual(rgb).repeat_interleave(4, dim=1).unsqueeze(2)
        tokens = torch.cat((visual, joints), dim=2) + self.modality
        present = torch.stack([g.amax(-1) for g in x[..., -1].split(GROUPS, dim=-1)], -1)
        present = present.reshape(batch, STEPS // 2, 2, 4).amax(2)
        visible = torch.cat((torch.ones_like(present[..., :1]), present), dim=-1)
        scores = self.attend(tokens).squeeze(-1).masked_fill(visible == 0, -1e4)
        fused = (tokens * scores.softmax(-1).unsqueeze(-1)).sum(2)
        sequence = self.temporal(fused + self.position)
        return self.head((sequence * self.pool(sequence).softmax(1)).sum(1))

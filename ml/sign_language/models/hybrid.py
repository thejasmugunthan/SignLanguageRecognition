"""Two hands (21 MediaPipe nodes each) and synchronized RGB video."""
import torch
from torch import nn


def adjacency():
    a = torch.eye(42)
    for offset in (0, 21):
        for base in (1, 5, 9, 13, 17):
            for j in range(base, base+4):
                i = 0 if j == base else j-1
                a[offset+i, offset+j] = a[offset+j, offset+i] = 1
        for i in (5, 9, 13):
            a[offset+i, offset+i+4] = a[offset+i+4, offset+i] = 1
    a[0, 21] = a[21, 0] = 1
    return a / a.sum(0)


class GraphBlock(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.register_buffer("edges", adjacency())
        self.layers = nn.Sequential(
            nn.Conv2d(2*inputs, outputs, 1), nn.BatchNorm2d(outputs), nn.ReLU(),
            nn.Conv2d(outputs, outputs, (3, 1), padding=(1, 0)),
            nn.BatchNorm2d(outputs), nn.ReLU())

    def forward(self, x):
        return self.layers(torch.cat([x, x @ self.edges], dim=1))


class Hybrid(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.graph = nn.Sequential(GraphBlock(9, 24), GraphBlock(24, 32))
        self.hand_head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(.25),
                                       nn.Linear(64, classes))
        self.video = nn.Sequential(
            nn.Conv3d(3, 8, (3, 5, 5), stride=(1, 4, 4), padding=(1, 2, 2)),
            nn.BatchNorm3d(8), nn.ReLU(),
            nn.Conv3d(8, 16, 3, stride=2, padding=1), nn.BatchNorm3d(16), nn.ReLU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1), nn.BatchNorm3d(32), nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 2, 2)), nn.Flatten())
        self.fusion = nn.Sequential(nn.Dropout(.3), nn.Linear(192, classes))

    def forward(self, xyz, rgb=None):
        b, t = xyz.shape[:2]
        wrist = xyz[:, :, :, :1]
        relative = xyz-wrist
        scale = relative[:, :, :, 9:10].norm(dim=-1, keepdim=True)
        valid = (scale > 1e-5).float()
        shape = (relative / scale.clamp_min(1e-5)).clamp(-4, 4)
        location = (wrist[..., :2]-.5)*4*valid
        velocity = location.diff(dim=1, prepend=location[:, :1])
        velocity *= valid * torch.cat([valid[:, :1], valid[:, :-1]], 1)
        cues = torch.cat([location, velocity, valid, scale], -1)
        nodes = torch.cat([shape, cues.expand(-1, -1, -1, 21, -1)], -1)
        x = self.graph(nodes.reshape(b, t, 42, 9).permute(0, 3, 1, 2))
        hands = x.reshape(b, 32, t, 2, 21).mean((2, 4)).flatten(1)
        logits = self.hand_head(hands)
        if rgb is None:
            return logits
        visual = self.video(rgb.permute(0, 4, 1, 2, 3).float()/127.5-1)
        return logits + self.fusion(torch.cat([hands, visual], 1))

"""Isolated-sign ensemble with a learned background class."""
import torch
from torch import nn
from sign_language.models.context import DIM


class MotionNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(2*DIM, 96), nn.LayerNorm(96), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(96, 96, 3, padding=d, dilation=d),
                          nn.BatchNorm1d(96), nn.GELU(), nn.Dropout(.18))
            for d in (1, 2, 4)])
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(3), nn.Flatten(),
                                  nn.LayerNorm(288), nn.Dropout(.25), nn.Linear(288, classes))

    def forward(self, x):
        delta = torch.diff(x, dim=1, prepend=x[:, :1])
        z = self.project(torch.cat((x, delta), -1)).transpose(1, 2)
        for layer in self.blocks:
            z = z + layer(z)
        return self.head(z)


def visible(x):
    hands = x[:, :, -4:-2].bool().any(-1)
    return (hands.sum(1) >= 2) & (x[:, :, -2].sum(1) >= 4)


def probabilities(nets, x):
    logits = torch.stack([net(x) for net in nets]).mean(0)
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid motion scores")
    return logits.softmax(1)


def restore(saved, model_id):
    from sign_language.models.context import ContextNet
    from sign_language.models.connect import ConnectEngine
    labels = saved["labels"]
    if len(set(labels)) != 50 or len(labels) != 50 or not 0 < saved["threshold"] < 1:
        raise ValueError("Invalid demonstration model")
    nets = nn.ModuleList([MotionNet(51), ContextNet(51), MotionNet(51)])
    for net, state in zip(nets, saved["weights"], strict=True):
        net.load_state_dict(state)
    engine = ConnectEngine(nets, labels, saved["threshold"], model_id)
    engine.demo50 = True
    return engine


@torch.inference_mode()
def recognize(engine, x):
    from sign_language.labels import word
    result = dict(prediction=None, threshold=engine.threshold,
                  handVisibility=float(x[0, :, -4:-2].bool().any(-1).float().mean()))
    if not visible(x)[0]:
        return dict(result, reason="hands")
    p = probabilities(engine.model, x)[0]
    if int(p.argmax()) == len(engine.label_map):
        return dict(result, reason="outside")
    values, indices = p[:-1].topk(3)
    options = [dict(id=engine.label_map[i], word=word(engine.label_map[i]), confidence=v)
               for v, i in zip(values.tolist(), indices.tolist())]
    if values[0] < engine.threshold:
        return dict(result, reason="uncertain", candidates=options)
    result["prediction"] = options[0]
    return result

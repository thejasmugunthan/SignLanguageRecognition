import numpy as np
import pytest
import torch

from scripts.train_hybrid import augment, partition, SPLITS
from sign_language.models.hybrid import adjacency, Hybrid


def test_signer_disjoint():
    assignment = partition(SPLITS)
    assert len(assignment) == 15
    assert {u for u, s in assignment.items() if s == "test"} == {"user014", "user015"}
    with pytest.raises(ValueError, match="overlap"):
        partition({"train": [1, 2], "test": [2]})


def test_missing_and_synchronized_augmentation():
    p = np.zeros((12, 2, 21, 3), np.float32)
    p[:, 0, :, :2] = .5
    rgb = np.zeros((12, 64, 64, 3), np.uint8)
    rgb[:, 30:35, 30:35] = 255
    points, frames = augment(p, rgb)
    assert not points[:, 1].any()
    assert np.array_equal(frames[0], frames[-1])
    x, y = np.round(points[0, 0, 0, :2]*64).astype(int)
    assert frames[0, y, x].min() > 100
    assert p[0, 0, 0, 0] == .5


def test_graph_and_rgb_gradients():
    edges = adjacency()
    assert edges[0, 21] and edges[21, 22] and not edges[20, 21]
    assert torch.allclose(edges.sum(0), torch.ones(42))
    model = Hybrid(5)
    points = torch.rand(2, 12, 2, 21, 3)
    video = torch.randint(256, (2, 12, 64, 64, 3), dtype=torch.uint8)
    logits = model(points, video)
    assert logits.shape == (2, 5)
    logits.square().mean().backward()
    assert model.video[0].weight.grad.abs().sum() > 0
    assert model.graph[0].layers[0].weight.grad.abs().sum() > 0
    assert torch.isfinite(model.eval()(points*0, video)).all()

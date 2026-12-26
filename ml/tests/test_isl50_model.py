"""Regression tests for the candidate's graph, geometry and modality fusion."""

import pytest
import torch

from sign_language.models.isl50 import Model, NODES, adjacency, geometry


def inputs():
    points = torch.rand(2, 32, NODES, 4)
    points[..., 3] = 1
    return torch.rand(2, 4, 512), points


def test_graph_connects_all_subsystems():
    graph = adjacency()
    torch.testing.assert_close(graph.sum(0), torch.ones(NODES))
    links = graph > 0
    assert torch.equal(links, links.T)
    assert links[5, 9] and links[6, 30] and links[0, 64]
    assert not links[9, 30]


def test_geometry_suppresses_missing_and_ignores_global_translation():
    _, p = inputs()
    p[:, :, 1, 0] = .2
    p[:, :, 2, 0] = .8
    p[:, 3, 9:30, 3] = 0
    x = geometry(p)
    assert not x[:, 3, 9:30].any()
    assert not x[:, 4, 9:30, 5:10].any()
    offset = torch.tensor([.06, -.03, 0., 0.])
    torch.testing.assert_close(geometry(p + offset), x, atol=1e-4, rtol=1e-4)
    assert not geometry(torch.zeros_like(p)).any()


def test_temporal_and_multimodal_gradients():
    rgb, points = inputs()
    model = Model(classes=5)
    out = model(rgb, points)
    assert out.shape == (2, 5)
    out.square().mean().backward()
    for module in (model.visual, model.graph, model.attend, model.temporal):
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters())


@torch.inference_mode()
def test_eval_is_deterministic_with_incomplete_detections():
    rgb, points = inputs()
    points[0] = 0
    model = Model().eval()
    logits = model(rgb, points)
    assert logits.shape == (2, 50) and torch.isfinite(logits).all()
    torch.testing.assert_close(logits, model(rgb, points))
    with pytest.raises(ValueError, match="Expected points"):
        model(rgb, points[:, :16])

import pytest
import torch

from scripts.train_connect import evaluate, validation_score
from sign_language.models.connect import TemporalAverage


def test_partial_vocabulary_and_abstentions():
    # Correct class 0, out-of-scope prediction for 0, rejected class 1.
    logits = torch.tensor([[9., 0., 0., 0.], [0., 0., 9., 0.], [0., 0., 0., 0.]])
    data = logits, torch.tensor([0, 0, 1]), torch.ones(3, dtype=torch.bool)
    metrics, predictions = evaluate(torch.nn.Identity(), data, 4)
    assert predictions == [0, 2, -1]
    assert metrics["supported"] == 2
    assert metrics["macro_f1"] == pytest.approx(1/3)
    assert validation_score(dict(macro_f1=.8, include=metrics)) == pytest.approx((.8+1/3)/2)


def test_no_nan_selection():
    with pytest.raises(ValueError, match="Non-finite"):
        validation_score(dict(macro_f1=.9, include=dict(macro_f1=float("nan"))))


def test_temporal_average_clips_boundaries():
    model = TemporalAverage(torch.nn.Flatten(), 1)
    x = torch.tensor([[[0.],[3.],[6.]], [[3.],[6.],[9.]]])
    torch.testing.assert_close(model(x), torch.tensor([[1.,3.,5.],[4.,6.,8.]]))


def test_hand_preference_corrects_left_only_and_preserves_two_hands():
    from sign_language.models.connect import HandPreference
    x = torch.zeros(3, 32, 128)
    x[0, :, -2] = 1
    x[0, :, :3] = torch.tensor([.4, .2, .1])
    x[1, :, -1] = 1
    x[2, :, -2:] = 1
    x[2, :, 0] = .3
    y = HandPreference.normalize(x)
    torch.testing.assert_close(y[0, 0, 63:66], torch.tensor([-.4, .2, .1]))
    assert y[0, 0, -2:].tolist() == [0., 1.]
    torch.testing.assert_close(y[1:], x[1:])
    torch.testing.assert_close(HandPreference.normalize(y), y)


def test_reflection_roundtrip_and_orientation_independence():
    from sign_language.models.connect import DualView, reflect
    x = torch.zeros(2, 32, 128)
    x[0, :, 0] = .6
    x[0, :, -2] = 1
    x[1, :, 63] = -.5
    x[1, :, -1] = 1
    flipped = reflect(x)
    torch.testing.assert_close(reflect(flipped), x)
    assert flipped[0, 0, 63] == -.6
    assert flipped[0, 0, -1] == 1

    class SimpleClassifier(torch.nn.Module):
        def forward(self, samples):
            return samples[:, 0, :2]

    net = DualView(SimpleClassifier())
    torch.testing.assert_close(net(x), net(flipped))
    torch.testing.assert_close(net(x)[0], torch.tensor([.6, 0.]))

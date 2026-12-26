import torch
from scripts.amrita_tracks import group
from scripts.train_amrita import Readout, eligible, embed, connect


def test_recording_groups_and_inconsistent_names():
    assert group("KrishnarajFriend2.mp4","Friend")=="validation"
    assert group("manideepfriend-2.mp4","Friend")=="test"
    assert group("Friend -1.mp4","Friend")=="dash"
    assert group("Friend_2.mp4","Friend")=="underscore"
    assert group("0403(15).mp4","Friend")=="numeric"
    assert group("Food1.mp4","Eat") is None


def test_cached_classifier_reproduces_both_orientations():
    model=connect.ConnectNet(12).eval()
    x=torch.randn(7,32,128)
    encoded,_,_=embed(model,(x,None,None))
    actual=Readout(model.layers[-1])(encoded)
    expected=connect.DualView(model)(x)
    torch.testing.assert_close(actual,expected)


def test_selection_keeps_previous_model_on_tie_or_regression():
    initial={key:{"accuracy":.75} for key in ("camera","connect","include","amrita")}
    assert not eligible(initial,initial)
    better=dict(initial,amrita={"accuracy":.85})
    assert eligible(better,initial)
    assert not eligible(dict(better,include={"accuracy":.73}),initial)

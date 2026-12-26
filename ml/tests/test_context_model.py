import numpy as np
import torch
from sign_language.models.context import ContextNet, decide, features, augment, STEPS, DIM
from sign_language.features.geometry import relative_features

policy=dict(bypass=.85,conflict=.5,rescue=.75,minimum=.6)


def test_selective_fusion():
    assert decide(("A",.95),("B",.97),policy)=="A"
    assert decide(("A",.70),("B",.9),policy) is None
    assert decide(("A",.40),("B",.8),policy)=="B"
    assert decide((None,0),("B",.8),policy) is None
    assert decide(("A",.3),("A",.7),policy)=="A"
    assert decide(("A",.51),("B",.1),policy) is None


def test_features_invariant_to_translation_and_absent_modalities():
    rng=np.random.default_rng(55)
    raw=rng.uniform(.2,.8,(16,1633)).astype("float32")
    raw[:,-4:]=1
    shifted=raw.copy()
    shifted[:,:1629:3]+=.1
    np.testing.assert_allclose(features(relative_features(raw)),features(relative_features(shifted)),atol=2e-5)
    raw[:,-4:]=0
    assert not features(relative_features(raw)).any()


def test_context_handles_empty_and_partial_clips():
    model=ContextNet(7).eval()
    x=torch.zeros(3,STEPS,DIM)
    x[1,:6,-4:]=1
    x[2,:,-4:]=1
    with torch.inference_mode():
        pred=model(x)
        assert pred.shape==(3,7) and torch.isfinite(pred).all()
        assert torch.isfinite(model(augment(x))).all()


def test_live_tracker_reuses_then_closes(monkeypatch):
    from types import SimpleNamespace
    from apps.backend import connect_capture as capture
    seen=[]
    class Tracker:
        def __init__(self,**kwargs):
            seen.append("open")
        def process(self,rgb):
            seen.append("track")
            return SimpleNamespace(multi_hand_landmarks=[],multi_handedness=[])
        def close(self):
            seen.append("close")
    monkeypatch.setattr(capture.mp.solutions.hands,"Hands",Tracker)
    frames=capture.LiveFrames()
    for i in range(60):
        frames.append(np.zeros((16,16,3),np.uint8))
    assert frames.tracks().shape==(48,2,21,3)
    frames.close()
    frames.close()
    assert seen==["open"]+["track"]*60+["close"]


def test_replay_comparison_requires_matching_clips():
    import pytest
    from scripts.report_context import paired
    report=dict(total=1,trials=[dict(sha256="a",target="X")])
    assert len(paired(report,report))==1
    with pytest.raises(ValueError):
        paired(report,dict(total=1,trials=[dict(sha256="b",target="X")]))


def test_expansion_requires_new_clips_from_existing_test_groups():
    import pytest
    from scripts.check_expansion import held_out
    original=dict(sha256="a",target="X",group="held",split="test")
    fresh=dict(original,sha256="b")
    assert held_out([fresh],[original])==[fresh]
    for invalid in ([original],[fresh,fresh],[dict(fresh,group="other")],[]):
        with pytest.raises(ValueError):
            held_out(invalid,[original])

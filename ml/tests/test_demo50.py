from types import SimpleNamespace
import torch
from apps.backend.grammar import correct
from sign_language.models.demo import recognize, MotionNet
from sign_language.models.context import DIM


def test_flat_sign_grammar():
    assert correct(["Hello","Friend"])["text"] == "Hello, friend."
    assert correct(["Mother","Happy"])["text"] == "Mother is happy."
    assert correct(["Yesterday","Hot"])["text"] == "It was hot yesterday."
    assert correct(["Thankyou"])["text"] == "Thank you."
    assert not correct(["Dog","Car"])["corrected"]


def test_demo_abstention_and_candidates():
    x = torch.zeros(1,16,DIM)
    logits = torch.zeros(1,51)
    engine = SimpleNamespace(label_map=dict(enumerate(map(str,range(50)))),
                             threshold=.35, model=[lambda _: logits])
    assert recognize(engine,x)["reason"] == "hands"
    x[:,:4,-4:] = 1
    assert len(recognize(engine,x)["candidates"]) == 3
    logits[0,50] = 10
    assert recognize(engine,x)["reason"] == "outside"
    logits[0,4] = 20
    assert recognize(engine,x)["prediction"]["id"] == "4"
    assert MotionNet(51).eval()(x).shape == (1,51)

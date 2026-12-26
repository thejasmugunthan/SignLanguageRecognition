import numpy as np
import pytest
import torch
from sign_language.models.motion import MotionNet, augment, motion_input, DIM
from sign_language.inference.consensus import consensus, load_motion
from sign_language.tools.export_model import digest
from sign_language.utils.persistence import write_json


def test_motion_ignores_face_and_padding():
    x = np.zeros((64, 1633), np.float32)
    x[20:40, -4] = 1
    a = motion_input(x)
    x[:, 225:1629] = 10
    x[:, -1] = 1
    np.testing.assert_array_equal(a, motion_input(x))
    assert a.shape == (32, DIM) and a[:, -3].mean() > .7
    batch = augment(torch.tensor(a[None]))
    assert torch.isfinite(batch).all()
    assert not batch[:, :, 63:126].any()
    x[28, 1] = np.nan
    with pytest.raises(ValueError):
        motion_input(x)


def test_disagreement_blocks_auto_prediction():
    p = torch.tensor([[.96, .04], [.95, .05]])
    q = torch.tensor([[.49, .51], [.90, .10]])
    scores, match = consensus(p, q)
    assert scores[0].max() > .70
    assert match.tolist() == [False, True]


def test_motion_binding(tmp_path):
    weights = tmp_path / "motion.pt"
    mapping = tmp_path / "label_map.json"
    torch.save(MotionNet(2).state_dict(), weights)
    write_json(mapping, {"a": 0, "b": 1})
    write_json(tmp_path / "candidate.json", dict(model="motion-v1", sha256=digest(weights),
                                                labels_sha256=digest(mapping)))
    labels = {0:"a", 1:"b"}
    assert not load_motion(tmp_path, labels).training
    with pytest.raises(ValueError, match="vocabularies"):
        load_motion(tmp_path, {0:"b", 1:"a"})
    weights.write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        load_motion(tmp_path, labels)


def test_external_overlap_is_rejected(tmp_path):
    from scripts.check_external import check_inputs
    from sign_language.tools.export_model import digest
    clip = tmp_path / "sample.mp4"
    clip.write_bytes(b"identical bytes")
    for split in ("train", "validation", "test"):
        (tmp_path / f"{split}.csv").write_text("sha256\n" + digest(clip) + "\n")
    manifest = tmp_path / "outside.csv"
    manifest.write_text("video,sign\nsample.mp4,hello\n")
    with pytest.raises(ValueError, match="previously used"):
        check_inputs(manifest, {"hello"}, tmp_path)
    clip.write_bytes(b"new bytes")
    assert len(check_inputs(manifest, {"hello"}, tmp_path)) == 1

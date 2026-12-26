import hashlib
import numpy as np
import pytest

from sign_language.features import include_hands


def test_forbid_test_split():
    with pytest.raises(ValueError):
        include_hands.read_split({}, "test")


def test_reverse_padding_and_mask(tmp_path, monkeypatch):
    (tmp_path/"splits").mkdir()
    folder = tmp_path/"features/train"
    folder.mkdir(parents=True)
    (tmp_path/"splits/train.csv").write_text(
        "video,class_name,sha256,width,height\nclip.mov,Greetings/55. Thank you,hash,1280,640\n")
    key = hashlib.sha256(b"clip.mov").hexdigest()[:24]
    points = np.full((8, 21, 3), .375, dtype=np.float32)
    np.savez(folder/f"{key}.npz", label="Greetings/55. Thank you",
             left_hand=points, right_hand=points, left_hand_mask=np.ones(8),
             right_hand_mask=np.zeros(8))
    monkeypatch.setattr(include_hands, "encode", lambda raw: raw)
    (tracks, labels, valid), hashes = include_hands.read_split({"Thankyou": 0}, "train", tmp_path)
    np.testing.assert_allclose(tracks[0, 0, 0, 0], [.375, .25, .375])
    assert not tracks[0, :, 1].any()
    assert labels.tolist() == [0] and valid.all() and hashes == ["hash"]

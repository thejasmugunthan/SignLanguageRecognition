import numpy as np
import pandas as pd
from sign_language.labels import sign_key, word
from sign_language.preprocessing.dataset_splitter import stratified_split, check_split_integrity
from sign_language.features.geometry import relative_features


def test_nested_signs_and_small_classes():
    assert word(sign_key("Home/24. Table/Extra/a.MOV")) == "Table"
    assert sign_key("Home/25. Chair/a.mp4") != sign_key("Home/24. Table/b.mp4")
    assert sign_key("file.mp4") is None
    df = pd.DataFrame({"video": list(range(10)), "class_name": ["thin"]*4 + ["nice"]*4 + ["rare"]*2})
    train, valid, test = stratified_split(df)
    check_split_integrity(train, valid, test, signer_aware=False)
    assert set(train.class_name) == {"thin", "nice", "rare"}
    assert set(valid.class_name) == set(test.class_name) == {"thin", "nice"}


def test_translation_preserves_relative_geometry_and_masks():
    a = np.zeros((4, 1633), dtype=np.float32)
    a[:, -4:] = [1, 0, 1, 0]
    a[:, 126 + 12*3] = .5
    a[:, 27] = .25
    b = a.copy()
    b[:, :225:3] += .25
    np.testing.assert_allclose(relative_features(a), relative_features(b))
    assert not relative_features(b)[:, 63:126].any()


def test_runner_activity(tmp_path, capsys):
    import os
    import pytest
    from sign_language.pipeline.activity import activity, status
    with activity(tmp_path):
        status(tmp_path)
        assert "running" in capsys.readouterr().out
        if os.name == "posix":
            with pytest.raises(RuntimeError, match="already running"):
                with activity(tmp_path):
                    pass
    status(tmp_path)
    assert "completed" in capsys.readouterr().out


def test_signer_separation():
    from sign_language.preprocessing.dataset_splitter import signer_aware_split
    df = pd.DataFrame({"video": list(range(6)), "class_name": ["a", "b"]*3,
                       "signer_id": ["one", "one", "two", "two", "three", "three"]})
    parts = signer_aware_split(df)
    check_split_integrity(*parts)
    assert all(part.signer_id.nunique() == 1 for part in parts)

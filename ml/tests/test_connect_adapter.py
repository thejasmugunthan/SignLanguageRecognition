import h5py
import numpy as np
import pytest

from sign_language.features.isl_connect import DIM, STEPS, encode, from_holistic, load_h5


def _hands():
    raw = np.zeros((8, 2, 21, 3), dtype=np.float32)
    raw[1:7, 0, :, :2] = [.7, .5]
    raw[1:7, 0, 9, 1] = .4
    raw[1:7, 0, 8, 1] = .3
    raw[4:7, 1, :, :2] = [.3, .6]
    raw[4:7, 1, 9, 0] = .2
    return raw


def test_hdf5_and_holistic_agree(tmp_path):
    path = tmp_path / "sample.h5"
    raw = _hands()
    with h5py.File(path, "w") as f:
        f.create_dataset("intermediate", data=raw, compression="gzip")
    hol = np.zeros((len(raw), 1633), dtype=np.float32)
    hol[:, :126] = raw.reshape(len(raw), 126)
    hol[:, -4:-2] = raw.any(axis=(2, 3))
    hol[1, 63:126] = .99  # mask overrides stale coordinates
    features = encode(load_h5(path))
    np.testing.assert_array_equal(features, encode(from_holistic(hol)))
    assert features.dtype == np.float32 and features.shape == (STEPS, DIM)
    np.testing.assert_allclose(features[0, :3], [.4, 0, 0], atol=1e-6)
    np.testing.assert_allclose(features[-1, 63:66], [-.4, .2, 0], atol=1e-6)
    assert not features[0, 63:126].any()
    np.testing.assert_array_equal(features[0, -2:], [1, 0])
    np.testing.assert_array_equal(features[-1, -2:], [1, 1])
    assert hol[1, 63] == np.float32(.99)


def test_finger_scale_and_padding_invariance():
    raw = _hands()
    enlarged = raw.copy()
    enlarged[:, 0] += raw[:, 0] - raw[:, 0, :1]
    np.testing.assert_allclose(encode(raw), encode(enlarged[1:-1]), atol=1e-6)
    np.testing.assert_allclose(encode(raw)[:, 25], -2, atol=1e-6)


def test_reject_missing_or_invalid_data(tmp_path):
    for bad in (np.zeros((1, 2, 21, 3)), np.full((5, 2, 21, 3), np.nan),
                np.zeros((0, 2, 21, 3)), np.ones((1, 1633))):
        with pytest.raises(ValueError):
            encode(bad)
    with pytest.raises(ValueError):
        from_holistic(np.ones((5, 126)))
    with pytest.raises(ValueError):
        from_holistic(np.full((5, 1633), .4))
    path = tmp_path / "bad.h5"
    with h5py.File(path, "w") as f:
        f["intermediate"] = np.ones((10, 133, 3))
    with pytest.raises(ValueError):
        load_h5(path)
    with h5py.File(path, "w") as f:
        f["intermediate"] = h5py.ExternalLink("other.h5", "/intermediate")
    with pytest.raises(ValueError):
        load_h5(path)
    path.write_bytes(b"Truncated")
    with pytest.raises(ValueError):
        load_h5(path)

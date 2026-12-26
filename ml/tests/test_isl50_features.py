from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from scripts import isl_features as features


def test_no_weight_download(tmp_path, monkeypatch):
    monkeypatch.setattr(features, "WEIGHTS", tmp_path / "missing.pth")
    with pytest.raises(ValueError, match="download_all.py"):
        features.Extractor("cpu")


def test_frame_count_fallback_and_bgr_conversion(tmp_path, monkeypatch):
    class Capture:
        def __init__(self, _):
            self.frame = -1

        def get(self, _):
            return 131  # ISL-Connect example with only 103 decodable frames.

        def grab(self):
            self.frame += 1
            return self.frame < 103

        def isOpened(self):
            return True

        def retrieve(self):
            return True, np.array([[[10, 20, self.frame]]], np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(features.cv2, "VideoCapture", Capture)
    seq = features.sample_frames(tmp_path / "video.mp4")
    assert seq.shape == (32, 1, 1, 3)
    np.testing.assert_array_equal(seq[:, 0, 0, 0], np.linspace(0, 102, 32).round())
    np.testing.assert_array_equal(seq[-1, 0, 0], [102, 20, 10])


def test_pose_and_face_layout():
    group = NS(landmark=[NS(x=i/500, y=.5, z=.1, visibility=1) for i in range(468)])
    group.landmark[11].visibility = .1
    result = NS(pose_landmarks=group, face_landmarks=group, left_hand_landmarks=None,
                right_hand_landmarks=group)
    points = features.landmarks(result)
    assert points.shape == (67, 4)
    assert not points[1].any() and not points[9:30].any()
    np.testing.assert_allclose(points[30], [0, .5, .1, 1])
    np.testing.assert_allclose(points[51:, 0], np.array(features.FACE) / 500)


def test_augmentation_deterministic_synchronized():
    clip = np.zeros((3, 64, 64, 3), np.uint8)
    clip[:, 30:35, 30:35] = 255
    mask = np.zeros(clip.shape[:3], np.uint8)
    points = np.zeros((3, 67, 4), np.float32)
    points[:, 10] = [.5, .5, .1, 1]
    first, joints = features.variation(clip, points, mask)
    second, repeated = features.variation(clip, points, mask)
    assert np.array_equal(first, second) and np.array_equal(joints, repeated)
    assert np.array_equal(first[0], first[2]) and not joints[:, 0].any()
    x, y = np.round(joints[0, 10, :2]*64).astype(int)
    assert first[0, y, x].min() > 175 and first[0, 0, 0].mean() > 0


def test_encoder_preserves_temporal_axis():
    extractor = features.Extractor.__new__(features.Extractor)
    extractor.device = torch.device("cpu")

    def encoder(x):
        assert x.shape == (1, 3, 32, 112, 112)
        assert not torch.is_grad_enabled()
        return torch.arange(4, dtype=torch.float32).view(1, 1, 4, 1, 1).expand(1, 512, 4, 2, 2)

    extractor.encoder = encoder
    out = extractor.encode(np.zeros((32, 5, 8, 3), np.uint8))
    assert out.shape == (4, 512)
    np.testing.assert_array_equal(out[:, 0], np.arange(4))

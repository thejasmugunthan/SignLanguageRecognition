"""Shared transformations for raw MediaPipe coordinates before standardization."""
import numpy as np


def relative_features(sequence):
    result = sequence.copy()
    pose = sequence[:, 126:225].reshape(-1, 33, 3)
    center = pose[:, [11, 12]].mean(axis=1)
    width = np.linalg.norm(pose[:, 11, :2] - pose[:, 12, :2], axis=1)
    valid = (sequence[:, -2] > 0) & (width > .04)
    for first, end, mask in [(0, 63, -4), (63, 126, -3), (126, 225, -2), (225, 1629, -1)]:
        points = result[:, first:end].reshape(len(result), -1, 3)
        present = sequence[:, mask] > 0
        if first < 126:
            # Retain wrist location and express fingers relative to that wrist.
            palm = np.linalg.norm(points[:, 9, :2] - points[:, 0, :2], axis=1)
            points[:, 1:] = (points[:, 1:] - points[:, :1]) / np.maximum(palm[:, None, None], .015)
            absolute = points[:, :1]
        else:
            absolute = points
        selected = present & valid
        absolute[selected, :, :2] = ((absolute[selected, :, :2] - center[selected, None, :2])
                                      / width[selected, None, None])
        points[~present] = 0
    return result

"""Shared ISL-Connect hand representation for files and live MediaPipe Holistic.

Raw frames use the signer's left hand followed by the right. Each hand contains
21 XYZ points in the original normalized image coordinate system. All-zero
hands are missing. The encoded columns are left XYZ (63), right XYZ (63),
then two binary presence flags. Never pass schema 2 engineered features here.
"""
from pathlib import Path

import numpy as np

STEPS = 32
DIM = 128
SCHEMA = "isl-connect-hands-v1"
_HAND_SHAPE = (2, 21, 3)


def _check_shape(shape):
    if len(shape) != 4 or shape[1:] != _HAND_SHAPE or not 0 < shape[0] <= 3600:
        raise ValueError(f"Expected 1–3600 frames of [2,21,3] landmarks, got {shape}")


def _validate(data):
    data = np.asarray(data, dtype=np.float32)
    _check_shape(data.shape)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite hand landmarks")
    return data


def load_h5(path: str | Path) -> np.ndarray:
    """Read the public ISL-Connect MediaPipe format, avoiding external links."""
    import h5py

    try:
        with h5py.File(path, "r") as f:
            if not isinstance(f.get("intermediate", getlink=True), h5py.HardLink):
                raise ValueError("Missing local intermediate dataset")
            data = f["intermediate"]
            if not isinstance(data, h5py.Dataset) or data.dtype.kind != "f":
                raise ValueError("Expected a floating-point intermediate dataset")
            _check_shape(data.shape)
            if data.is_virtual or data.external:
                raise ValueError("External storage is unsupported")
            return _validate(data[...])
    except OSError as exc:
        raise ValueError(f"Unable to read ISL-Connect landmarks from {path}") from exc


def from_holistic(sequence: np.ndarray) -> np.ndarray:
    """Extract hands before body-relative geometry or feature standardization."""
    frames = np.asarray(sequence, dtype=np.float32)
    if frames.ndim != 2 or frames.shape[1] != 1633:
        raise ValueError("Expected raw Holistic frames of shape [T,1633]")
    masks = frames[:, -4:-2]
    if not ((masks == 0) | (masks == 1)).all():
        raise ValueError("Expected binary hand presence flags")
    hands = frames[:, :126].reshape(len(frames), *_HAND_SHAPE).copy()
    hands[masks == 0] = 0
    return _validate(hands)


def encode(raw: np.ndarray) -> np.ndarray:
    """Trim idle boundaries and resample without blending absent hands.

    Finger coordinates are wrist-relative in units of the clip's median
    wrist-to-middle-MCP distance per hand. Preserve the wrist trajectory
    separately so signs that differ in location or direction stay distinct.
    """
    raw = _validate(raw)
    palm = np.linalg.norm(raw[:, :, 9] - raw[:, :, 0], axis=-1)
    present = palm > 1e-5
    active = np.flatnonzero(present.any(axis=1))
    if not active.size:
        raise ValueError("No hands detected")
    indices = np.linspace(active[0], active[-1], STEPS).round().astype(np.intp)
    points = raw[indices]
    valid = present[indices]
    wrist = points[:, :, :1]
    encoded = points - wrist
    for hand in range(2):
        distances = palm[present[:, hand], hand]
        if distances.size:
            encoded[:, hand] /= np.median(distances)
    encoded[:, :, 0, :2] = (wrist[:, :, 0, :2] - .5) * 2
    encoded[~valid] = 0
    out = np.empty((STEPS, DIM), dtype=np.float32)
    out[:, :126] = np.clip(encoded.reshape(STEPS, 126), -4, 4)
    out[:, -2:] = valid
    return out

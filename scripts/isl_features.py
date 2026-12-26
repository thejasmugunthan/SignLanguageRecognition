"""Offline ISL-50 feature extraction. The caller owns the on-disk feature cache."""
from __future__ import annotations

import hashlib
from pathlib import Path
import warnings

import cv2
import numpy as np
import torch

WEIGHTS = Path("data/isl50/r3d_18.pth")
STEPS = 32
POSE = (0, 11, 12, 13, 14, 15, 16, 23, 24)
FACE = (33, 159, 133, 145, 362, 386, 263, 374, 70, 105, 334, 300, 61, 13, 291, 14)


def sample_frames(path: Path) -> np.ndarray:
    """Decode only selected frames. Retain at most 32 frames of up to 512px."""
    # Some variable-frame-rate ISL-Connect videos overstate their frame count.
    # If the header is inaccurate, retry with the measured duration in frames.
    measured = None
    for _ in range(2):
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Cannot open {path}")
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if measured is None else measured
            indices = np.linspace(0, count - 1, STEPS).round().astype(int)
            frames = []
            actual = 0
            while cap.grab():
                i = actual
                actual += 1
                if actual > 3600:
                    raise ValueError(f"Video exceeds 3600 frames: {path}")
                if len(frames) == STEPS or indices[len(frames)] != i:
                    continue
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {i} in {path}")
                scale = min(1., 512 / max(bgr.shape[:2]))
                if scale < 1:
                    bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                while len(frames) < STEPS and indices[len(frames)] == i:
                    frames.append(rgb)
            if actual < 2:
                raise ValueError(f"Insufficient frames in {path}")
            if actual == count and len(frames) == STEPS:
                return np.stack(frames)
            measured = actual
        finally:
            cap.release()
    raise ValueError(f"Inconsistent decoded frame counts in {path}")


def landmarks(result) -> np.ndarray:
    """XYZ and visibility flag, in image coordinates with native relative depth."""
    points = np.zeros((67, 4), dtype=np.float32)
    groups = ((result.pose_landmarks, POSE, 0),
              (result.left_hand_landmarks, range(21), 9),
              (result.right_hand_landmarks, range(21), 30),
              (result.face_landmarks, FACE, 51))
    for group, ids, start in groups:
        if group is None:
            continue
        for j, idx in enumerate(ids, start):
            point = group.landmark[idx]
            if start == 0 and point.visibility < .4:
                continue
            points[j] = point.x, point.y, point.z, 1
    points[~np.isfinite(points).all(axis=-1)] = 0
    return points


def track(frames):
    import mediapipe as mp

    points, masks = [], []
    # Complexity 1 uses the bundled full model. Other settings may fetch weights.
    # A new tracker isolates each clip from the previous signer's temporal state.
    with mp.solutions.holistic.Holistic(model_complexity=1, enable_segmentation=True) as tracker:
        for frame in frames:
            result = tracker.process(frame)
            points.append(landmarks(result))
            mask = result.segmentation_mask
            if mask is None:
                mask = np.ones(frame.shape[:2], dtype=np.float32)
            masks.append(np.clip(mask*255, 0, 255).astype(np.uint8))
    return np.stack(points), np.stack(masks)


def variation(frames, points, masks):
    """Apply one perspective change and one relighting setup to the entire clip."""
    seed = hashlib.sha256(frames.tobytes()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    height, width = frames.shape[1:3]
    corners = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    target = corners + rng.uniform(-.06, .06, corners.shape).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(corners, target)
    pixels = np.diag([width, height, 1]) @ matrix @ np.diag([1/width, 1/height, 1])
    transformed = points.copy()
    xy = points[..., :2].reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(xy, matrix).reshape(points.shape[:-1]+(2,))
    transformed[..., :2] = moved
    transformed[(points[..., 3] == 0) | (moved < 0).any(-1) | (moved > 1).any(-1)] = 0

    texture = rng.uniform(20, 235, (5, 8, 3)).astype(np.float32)
    background = cv2.resize(texture, (width, height))
    brightness = rng.uniform(.78, 1.22)
    slope = rng.uniform(-.25, .25)
    gain = brightness + slope * np.linspace(-1, 1, width, dtype=np.float32)[None, :, None]
    strength = rng.uniform(.3, .8)
    blur = min(9, 2 * (width//100) + 3)
    output = np.empty_like(frames)
    for t, frame in enumerate(frames):
        mask = masks[t].copy()
        # Protect moving hands even when person segmentation misses fingertips.
        for x, y, _, visible in points[t, 9:51]:
            if visible:
                cv2.circle(mask, (round(x*width), round(y*height)), max(2, width//35), 255, -1)
        alpha = (1-cv2.GaussianBlur(mask, (blur, blur), 0).astype(np.float32)/255)[..., None]*strength
        lit = np.clip(((1-alpha)*frame + alpha*background)*gain, 0, 255).astype(np.uint8)
        output[t] = cv2.warpPerspective(lit, pixels, (width, height), borderMode=cv2.BORDER_REPLICATE)
    return output, transformed


def video_device(device):
    requested = torch.device(device)
    if requested.type == "mps":
        try:
            x = torch.ones((1, 1, 2, 2, 2), device=requested)
            torch.nn.functional.conv3d(x, x)
        except (NotImplementedError, RuntimeError):
            warnings.warn("MPS does not support Conv3D here. Using CPU for R3D-18 features.")
            return torch.device("cpu")
    return requested


class Extractor:
    """Frozen Kinetics R3D-18 encoder with spatial pooling and four temporal tokens."""

    def __init__(self, device):
        if not WEIGHTS.is_file():
            raise ValueError(f"Missing {WEIGHTS}. Run python download_all.py first.")
        try:
            from torchvision.models.video import r3d_18
        except (ImportError, RuntimeError) as exc:
            raise RuntimeError("Install matching torch and torchvision with requirements-isl50.txt") from exc

        self.device = video_device(device)
        model = r3d_18(weights=None)
        model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        self.encoder = torch.nn.Sequential(model.stem, model.layer1, model.layer2,
                                           model.layer3, model.layer4)
        self.encoder.requires_grad_(False).eval().to(self.device)
        self._key = None
        self._clip = None

    @torch.inference_mode()
    def encode(self, frames):
        # Keep the full frame instead of center-cropping out peripheral hands.
        rgb = np.stack([cv2.resize(f, (112, 112), interpolation=cv2.INTER_AREA) for f in frames])
        x = torch.from_numpy(rgb).float().div_(255.)
        x.sub_(torch.tensor([.43216, .394666, .37645]))
        x.div_(torch.tensor([.22803, .22145, .216989]))
        batch = x.permute(3, 0, 1, 2).unsqueeze(0).contiguous().to(self.device)
        out = self.encoder(batch).mean((-2, -1))[0].T.contiguous().cpu().numpy()
        if out.shape != (4, 512) or not np.isfinite(out).all():
            raise ValueError("Unexpected R3D-18 features")
        return out

    def extract(self, path: Path, augment: bool = False):
        """Return float32 RGB [4,512] and landmarks [32,67,4]. Augment only training."""
        path = Path(path)
        info = path.stat()
        key = (path.resolve(), info.st_size, info.st_mtime_ns)
        if key != self._key:
            frames = sample_frames(path)
            self._clip = (frames, *track(frames))
            self._key = key
        frames, points, masks = self._clip
        if augment:
            frames, points = variation(frames, points, masks)
        return self.encode(frames), points.copy()

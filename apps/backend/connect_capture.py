"""ISL-Connect pilot: sample a bounded clip and track only the two hands."""
import cv2
import mediapipe as mp
import numpy as np
from fastapi import HTTPException

from sign_language.labels import word

MAX_STEPS = 48
MIN_STEPS = 8


def resize(frame):
    # Keep the original image aspect and coordinate system used by MediaPipe.
    height, width = frame.shape[:2]
    if max(height, width) <= 512:
        return frame
    scale = 512 / max(height, width)
    return cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def read_video(video, fps, count):
    """Grab frames sequentially but decode and resize only selected samples."""
    limit = int(fps * 15)
    known = np.isfinite(count) and 0 < count <= 3600
    if known and count > limit:
        raise HTTPException(422, "Choose a single sign lasting at most 15 seconds.")
    # For streams with no duration metadata, bound the stored frames as we go.
    stride = max(1, round(fps / 15))
    indices = None
    if known:
        size = min(MAX_STEPS, int(count))
        indices = set(np.linspace(0, int(count) - 1, size).round().astype(int))
    frames = []
    for i in range(limit + 1):
        if not video.grab():
            break
        if i == limit:
            raise HTTPException(422, "Trim the clip to 15 seconds or less.")
        if (i in indices if known else i % stride == 0):
            ok, frame = video.retrieve()
            if not ok:
                raise HTTPException(422, "Cannot decode this video.")
            frames.append(resize(frame))
    return frames


def hand_frame(result):
    # MediaPipe Hands labels assume mirrored pixels. The app transmits the
    # camera's original pixels, so invert the labels, not the coordinates.
    points = np.zeros((2, 21, 3), np.float32)
    scores = [-1., -1.]
    for landmarks, handedness in zip(result.multi_hand_landmarks or (),
                                      result.multi_handedness or ()):
        classification = handedness.classification[0]
        slot = 0 if classification.label == "Right" else 1
        if classification.score > scores[slot]:
            scores[slot] = classification.score
            points[slot] = [(p.x, p.y, p.z) for p in landmarks.landmark]
    return points


def extract_hands(frames):
    indices = np.linspace(0, len(frames)-1, min(len(frames), MAX_STEPS)).round().astype(int)
    # Reset per clip so state never crosses people or recording boundaries.
    with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                   model_complexity=1, min_detection_confidence=.5,
                                   min_tracking_confidence=.5) as tracker:
        return np.stack([hand_frame(tracker.process(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)))
                         for i in indices])


def classify_connect(engine, frames):
    if len(frames) < MIN_STEPS:
        return {"prediction": None, "reason": "too_short"}
    if getattr(engine, "demo50", False):
        import torch
        from sign_language.features.context_tracks import holistic
        from sign_language.features.geometry import relative_features
        from sign_language.models.context import features
        from sign_language.models.demo import recognize
        return recognize(engine, torch.from_numpy(features(relative_features(holistic(frames))))[None])
    raw = frames.tracks() if isinstance(frames, LiveFrames) else extract_hands(frames)
    hands = np.linalg.norm(raw[:, :, 9] - raw[:, :, 0], axis=-1) > 1e-5
    count = int(hands.any(axis=1).sum())
    visible = count / len(raw)
    result = {"prediction": None, "handVisibility": visible, "threshold": engine.threshold}
    if count < 4 or visible < .25:
        return {**result, "reason": "hands"}
    prediction = engine.predict(raw)
    if hasattr(engine, "context_net") and prediction["confidence"] < engine.policy["bypass"]:
        return classify_context(engine, frames, prediction, result)
    if not prediction["accepted"]:
        options = [dict(item, word=word(item["id"])) for item in prediction["candidates"]]
        return {**result, "reason": "uncertain", "candidates": options}
    sign = prediction["sign"]
    return {**result, "prediction": {"id": sign, "word": word(sign),
                                      "confidence": prediction["confidence"]}}


def classify_context(engine, frames, prediction, result):
    import torch
    from sign_language.features.context_tracks import holistic
    from sign_language.features.geometry import relative_features
    from sign_language.models.context import decide, features
    primary=(prediction["sign"],prediction["confidence"])
    raw=holistic(frames)
    secondary=(None,0.)
    options=[dict(item, word=word(item["id"])) for item in prediction["candidates"]]
    if raw[:,-4:-2].any(1).sum()>=4 and raw[:,-2].sum()>=4:
        x=features(relative_features(raw))
        with torch.inference_mode():
            logits=engine.context_net(torch.from_numpy(x)[None])
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite context scores")
            prob,idx=logits.softmax(1)[0].max(0)
        secondary=(engine.context_labels[int(idx)],float(prob))
    selected=decide(primary,secondary,engine.policy)
    if selected is None:
        return {**result,"reason":"uncertain","candidates":options}
    confidence=max(p for label,p in (primary,secondary) if label==selected)
    return {**result,"prediction":dict(id=selected,word=word(selected),confidence=confidence)}


class LiveFrames(list):
    """One tracker per recording. Acknowledge each frame after hand tracking."""
    def __init__(self):
        super().__init__()
        self.tracker = None
        self.points = []

    def append(self, frame):
        if self.tracker is None:
            self.tracker = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=2, model_complexity=1,
                min_detection_confidence=.5, min_tracking_confidence=.5)
        self.points.append(hand_frame(self.tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        super().append(frame)

    def tracks(self):
        indices = np.linspace(0,len(self)-1,min(len(self),MAX_STEPS)).round().astype(int)
        return np.stack([self.points[i] for i in indices])

    def close(self):
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None

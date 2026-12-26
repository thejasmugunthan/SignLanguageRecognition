import cv2
import numpy as np
import mediapipe as mp

from collections import deque
from sign_language.config import load_settings


class FeatureProcessor:

    def __init__(
        self,
        sequence_length=None,
        feature_dim=1633,
        mediapipe_settings=None
    ):

        settings = load_settings()
        sequence_length = sequence_length or settings["preprocessing"]["frames"]
        mp_settings = mediapipe_settings or settings["mediapipe"]
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim

        self.sequence = deque(
            maxlen=sequence_length
        )

        self.mp_holistic = mp.solutions.holistic

        self.holistic = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=mp_settings["model_complexity"],
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=mp_settings["detection_confidence"],
            min_tracking_confidence=mp_settings["tracking_confidence"]
        )

    @staticmethod
    def extract_landmarks(landmarks, count):

        if landmarks is None:
            return np.zeros(
                (count, 3),
                dtype=np.float32
            )

        return np.asarray(
            [
                [point.x, point.y, point.z]
                for point in landmarks.landmark
            ],
            dtype=np.float32
        )

    def process_frame(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = self.holistic.process(rgb_frame)

        left_hand = self.extract_landmarks(
            results.left_hand_landmarks,
            21
        )

        right_hand = self.extract_landmarks(
            results.right_hand_landmarks,
            21
        )

        pose = self.extract_landmarks(
            results.pose_landmarks,
            33
        )

        face = self.extract_landmarks(
            results.face_landmarks,
            468
        )

        left_mask = float(
            results.left_hand_landmarks is not None
        )

        right_mask = float(
            results.right_hand_landmarks is not None
        )

        pose_mask = float(
            results.pose_landmarks is not None
        )

        face_mask = float(
            results.face_landmarks is not None
        )

        feature_vector = np.concatenate([
            left_hand.flatten(),
            right_hand.flatten(),
            pose.flatten(),
            face.flatten(),
            np.array([
                left_mask,
                right_mask,
                pose_mask,
                face_mask
            ], dtype=np.float32)
        ])

        if feature_vector.shape[0] != self.feature_dim:
            raise ValueError(
                f"Expected {self.feature_dim} features, "
                f"got {feature_vector.shape[0]}"
            )

        self.sequence.append(feature_vector)

        return results

    def get_sequence(self):

        if len(self.sequence) < self.sequence_length:
            return None

        return np.asarray(
            self.sequence,
            dtype=np.float32
        )

    def reset(self):

        self.sequence.clear()

    def close(self):

        self.holistic.close()
class FeatureNormalizer:
    """Apply the same component statistics and masks used during training."""

    def __init__(self, statistics_path, version=None):
        self.version = version if version is not None else load_settings()["feature_schema_version"]
        import json
        from pathlib import Path
        with Path(statistics_path).open(encoding="utf-8") as stream:
            raw = json.load(stream)
        self.statistics = {
            name: {**values, "mean": np.asarray(values["mean"], dtype=np.float32),
                   "std": np.asarray(values["std"], dtype=np.float32)}
            for name, values in raw.items()
        }

    def transform(self, sequence):
        from sign_language.features.feature_normalizer import normalize_features
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.ndim != 2 or sequence.shape[1] != 1633:
            raise ValueError("Expected a [frames, 1633] sequence")
        if self.version == 2:
            from sign_language.features.geometry import relative_features
            sequence = relative_features(sequence)
        return normalize_features(sequence[None, ...], self.statistics)[0]

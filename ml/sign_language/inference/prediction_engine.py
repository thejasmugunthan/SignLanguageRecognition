import torch
import numpy as np


class PredictionEngine:

    def __init__(
        self,
        model,
        label_map,
        device,
        normalizer,
        motion=None
    ):

        self.motion = motion
        self.model = model
        self.label_map = label_map
        self.device = device
        self.normalizer = normalizer

    @torch.inference_mode()
    def predict(self, sequence):

        if not np.isfinite(sequence).all():
            raise ValueError("Non-finite input landmarks")
        normalized = self.normalizer.transform(
            sequence
        )

        tensor = torch.from_numpy(
            normalized
        ).unsqueeze(0).to(self.device)

        outputs = self.model(tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        agreed = True
        if self.motion is not None:
            from sign_language.features.geometry import relative_features
            from sign_language.models.motion import motion_input
            from sign_language.inference.consensus import consensus
            features = motion_input(relative_features(sequence))
            batch = torch.from_numpy(features).unsqueeze(0).to(self.device)
            probabilities, matches = consensus(probabilities, self.motion(batch).softmax(1))
            agreed = bool(matches.item())
        if not torch.isfinite(probabilities).all():
            raise ValueError("Model returned invalid scores")

        confidence, class_id = torch.max(
            probabilities,
            dim=1
        )

        class_id = int(class_id.item())

        confidence = float(
            confidence.item()
        )

        predicted_sign = self.label_map.get(
            class_id,
            "Unknown"
        )

        scores, indices = probabilities[0].topk(min(5, probabilities.shape[1]))
        return {
            "candidates": [{"id": self.label_map[int(index)], "confidence": float(score)}
                           for index, score in zip(indices.tolist(), scores.tolist())],
            "agreed": agreed,
            "class_id": class_id,
            "sign": predicted_sign,
            "confidence": confidence
        }

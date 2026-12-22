import torch
import numpy as np


class PredictionEngine:

    def __init__(
        self,
        model,
        label_map,
        device,
        normalizer
    ):

        self.model = model
        self.label_map = label_map
        self.device = device
        self.normalizer = normalizer

    @torch.inference_mode()
    def predict(self, sequence):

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

        return {
            "class_id": class_id,
            "sign": predicted_sign,
            "confidence": confidence
        }
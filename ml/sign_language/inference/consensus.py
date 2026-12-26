"""A second, face-independent model may veto a Transformer prediction."""
import json
from pathlib import Path

import torch
from sign_language.models.motion import MotionNet
from sign_language.tools.export_model import digest


def load_motion(folder, labels, device="cpu"):
    folder = Path(folder)
    manifest = json.loads((folder / "candidate.json").read_text())
    if manifest["model"] != "motion-v1":
        raise ValueError("Unsupported motion model")
    for name, field in (("label_map.json", "labels_sha256"), ("motion.pt", "sha256")):
        if digest(folder / name) != manifest[field]:
            raise ValueError(f"Candidate checksum mismatch: {name}")
    mapping = json.loads((folder / "label_map.json").read_text())
    if mapping != {word: index for index, word in labels.items()}:
        raise ValueError("Motion and Transformer vocabularies do not match")
    model = MotionNet(len(mapping))
    model.load_state_dict(torch.load(folder / "motion.pt", map_location="cpu", weights_only=True))
    return model.eval().to(device)


def consensus(primary, motion):
    """Equal mixture for ranking. Disagreement is never auto-transcribed."""
    agreement = primary.argmax(-1) == motion.argmax(-1)
    return (primary + motion) / 2, agreement

"""Select a rejection threshold on local, held-back validation clips only."""
import json
import logging

import numpy as np
import torch

from sign_language.config import ARTIFACT_ROOT, DATA_ROOT
from sign_language.utils.persistence import fingerprint, write_json


def choose_threshold(confidence, correct):
    # Favor coverage subject to a precision target and a minimum sample count.
    # Known signs cannot establish rejection performance on unseen gestures.
    for percent in range(20, 100):
        mask = confidence >= percent / 100
        if mask.sum() >= 30 and correct[mask].mean() >= .85:
            return {"threshold": percent / 100, "source": "validation",
                    "accepted": int(mask.sum()), "total": len(mask),
                    "accepted_accuracy": float(correct[mask].mean())}
    return {"threshold": .70, "source": "fallback", "total": len(confidence)}


@torch.inference_mode()
def calibrate(engine, name):
    features = DATA_ROOT / "features/normalized/validation_X.npy"
    labels = DATA_ROOT / "features/engineered/validation_y.npy"
    checkpoint = ARTIFACT_ROOT / "checkpoints" / f"{name}_best.pth"
    report = ARTIFACT_ROOT / "reports/webcam_threshold.json"
    if not features.exists() or not labels.exists():
        return .70
    signature = fingerprint([(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                             for p in (checkpoint, features, labels)])
    if report.exists():
        try:
            cached = json.loads(report.read_text())
            if cached["signature"] == signature and 0 < cached["threshold"] <= 1:
                return cached["threshold"]
        except (ValueError, KeyError, TypeError):
            pass
    x, y = np.load(features, mmap_mode="r"), np.load(labels)
    confidence, guesses = [], []
    for offset in range(0, len(x), 16):
        batch = torch.tensor(x[offset:offset + 16], device=engine.device)
        scores, ids = engine.model(batch).softmax(1).max(1)
        confidence.extend(scores.cpu().tolist())
        guesses.extend(ids.cpu().tolist())
    choice = choose_threshold(np.asarray(confidence), np.asarray(guesses) == y)
    write_json(report, dict(choice, signature=signature))
    logging.info("Webcam confidence gate %s", choice)
    return choice["threshold"]

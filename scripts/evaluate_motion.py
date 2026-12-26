"""Compare the frozen candidate and baseline. Never fit on test or external clips."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from sign_language.config import DATA_ROOT
from sign_language.features.feature_normalizer import normalize_features
from sign_language.inference.consensus import consensus, load_motion
from sign_language.inference.feature_processor import FeatureNormalizer
from sign_language.inference.model_loader import load_best_model, load_label_map, statistics_path
from sign_language.models.motion import motion_input
from sign_language.utils.persistence import write_json


def metrics(probabilities, targets, eligible):
    scores, guesses = probabilities.max(1)
    accepted = eligible & (scores >= .70)
    correct = guesses == targets
    return dict(total=len(targets), classes=len(targets.unique()), top1=float(correct.float().mean()),
                macro_f1=float(f1_score(targets, guesses, labels=np.unique(targets.numpy()),
                                        average="macro", zero_division=0)),
                accepted=int(accepted.sum()), correct_accepted=int((correct & accepted).sum()),
                wrong_accepted=int((~correct & accepted).sum()), rejected=int((~accepted).sum()))


@torch.inference_mode()
def compare(engine, motion, statistics, data, targets):
    primary, secondary, eligible = [], [], []
    for i in range(0, len(data), 32):
        batch = data[i:i+32]
        normalized = normalize_features(batch, statistics)
        primary.append(engine(torch.from_numpy(normalized)).softmax(1))
        features = np.stack([motion_input(a) for a in batch])
        secondary.append(motion(torch.from_numpy(features)).softmax(1))
        eligible.extend(batch[:, :, -4:-2].max(2).mean(1) >= .25)
    p, q = torch.cat(primary), torch.cat(secondary)
    mixture, agreement = consensus(p, q)
    visible = torch.from_numpy(np.asarray(eligible, dtype=bool))
    truth = torch.tensor(targets, dtype=torch.long)
    return {"transformer": metrics(p, truth, visible), "motion": metrics(q, truth, visible),
            "consensus": metrics(mixture, truth, visible & agreement)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--external", type=Path, help="JSON list of schema 2 feature filenames and sign keys")
    args = parser.parse_args()
    os.environ["ISL_BUNDLE_DIR"] = str(args.bundle)
    torch.set_num_threads(3)
    engine, name, device = load_best_model()
    folder = DATA_ROOT / "features/engineered"
    mapping = json.loads((folder / "label_map.json").read_text())
    if name != "transformer" or device.type != "cpu" or mapping != {s: i for i, s in load_label_map().items()}:
        raise ValueError("Require matching local CPU Transformer and vocabulary")
    for root in [folder, args.bundle]:
        if json.loads((root / "feature_schema.json").read_text())["version"] != 2:
            raise ValueError("Expected schema 2")
    motion = load_motion(args.candidate, load_label_map())
    statistics = FeatureNormalizer(statistics_path(), 2).statistics
    results = {"baseline": args.bundle.name, "release": "unverified", "threshold": .70}
    for split in ["validation", "test"]:
        x = np.load(folder / f"{split}_X.npy", mmap_mode="r")
        y = np.load(folder / f"{split}_y.npy")
        results[split] = compare(engine, motion, statistics, x, y)
        print(split, results[split], flush=True)
    if args.external:
        rows = json.loads(args.external.read_text())
        x = np.stack([np.load(args.external.parent / row["file"], allow_pickle=False) for row in rows])
        y = [mapping[row["sign"]] for row in rows]
        results["external"] = compare(engine, motion, statistics, x, y)
        print("external", results["external"])
    write_json(args.candidate / "evaluation.json", results)


if __name__ == "__main__":
    main()

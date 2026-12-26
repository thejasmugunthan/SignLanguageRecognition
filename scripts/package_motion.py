"""Build an isolated review bundle. Never promote an unverified model."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from sign_language.inference.consensus import load_motion
from sign_language.tools.export_model import digest, validate_bundle
from sign_language.utils.persistence import write_json


def package(source, candidate, destination):
    manifest = validate_bundle(source)
    if manifest["model"] != "transformer" or manifest.get("secondary"):
        raise ValueError("A single Transformer baseline is required")
    if destination.exists():
        raise FileExistsError(destination)
    evaluation = json.loads((candidate / "evaluation.json").read_text())
    if evaluation["baseline"] != source.name or evaluation["threshold"] != .70:
        raise ValueError("Evaluation is for another baseline or decision rule")
    if json.loads((source / "feature_schema.json").read_text())["version"] != 2:
        raise ValueError("Schema 2 required")
    labels = json.loads((source / "label_map.json").read_text())
    load_motion(candidate, {idx: word for word, idx in labels.items()})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "review"
        folder.mkdir()
        for name in manifest["sha256"]:
            shutil.copyfile(source / name, folder / name)
        for name in ["motion.pt", "candidate.json", "evaluation.json"]:
            shutil.copyfile(candidate / name, folder / name)
        # The baseline's validation shortlist is not an ensemble shortlist.
        selection = {"best_model": "transformer", "demo_signs": [],
                     "metrics": evaluation["validation"]["consensus"]}
        write_json(folder / "metrics.json", selection["metrics"])
        manifest.update(format_version=3, version=destination.name, secondary="motion-v1",
                        status="candidate", selection=selection,
                        sha256={p.name: digest(p) for p in folder.iterdir()})
        write_json(folder / "manifest.json", manifest)
        validate_bundle(folder)
        folder.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "candidate", "destination"]:
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    package(args.source, args.candidate, args.destination)

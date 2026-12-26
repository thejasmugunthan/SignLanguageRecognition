"""Export and validate a portable, versioned model bundle."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
from sign_language.config import DATA_ROOT, ARTIFACT_ROOT, load_settings
from sign_language.utils.persistence import write_json

def digest(path):
    import hashlib
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()

def validate_bundle(bundle):
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest["model"] not in {"lstm", "gru", "transformer"}:
        raise ValueError("Invalid bundle model")
    required = {"model.pth", "label_map.json", "normalization_statistics.json"}
    if manifest.get("secondary") or manifest.get("format_version") == 3:
        if manifest.get("secondary") != "motion-v1" or manifest["model"] != "transformer":
            raise ValueError("Unsupported secondary model")
        required.update({"motion.pt", "candidate.json", "evaluation.json"})
    if not required.issubset(manifest["sha256"]):
        raise ValueError("Incomplete bundle manifest")
    for name, checksum in manifest["sha256"].items():
        if Path(name).name != name or digest(bundle / name) != checksum:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    if manifest.get("format_version", 1) >= 2:
        for name in ("model_config.json", "feature_schema.json", "training_config.json", "metrics.json", "inference_config.json"):
            if name not in manifest["sha256"]:
                raise ValueError(f"Missing bundle metadata: {name}")
    return manifest

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    if not args.version or Path(args.version).name != args.version or args.version in {".", ".."}:
        parser.error("Version must be a single directory name")
    selection = json.loads((ARTIFACT_ROOT / "reports/best_model.json").read_text())
    name = selection["best_model"]
    if name not in {"lstm", "gru", "transformer"}:
        raise ValueError("Unsupported selected model")
    checkpoint = ARTIFACT_ROOT / "checkpoints" / f"{name}_best.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if os.environ.get("ISL_RUN_SIGNATURE") and state.get("run_signature") != os.environ["ISL_RUN_SIGNATURE"]:
        raise ValueError("Selected checkpoint belongs to a different pipeline run")
    settings = load_settings()
    root = ARTIFACT_ROOT / "exports"
    root.mkdir(parents=True, exist_ok=True)
    target = root / args.version
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        folder = Path(temporary) / "bundle"
        folder.mkdir()
        sources = {"model.pth": checkpoint,
                   "label_map.json": DATA_ROOT / "features/engineered/label_map.json",
                   "normalization_statistics.json": DATA_ROOT / "features/normalized/normalization_statistics.json"}
        for filename, source in sources.items():
            shutil.copy2(source, folder / filename)
        write_json(folder / "model_config.json", {"model_name": name, "input_size": state["input_size"],
                   "architecture": state.get("architecture", settings["models"][name])})
        schema_path = DATA_ROOT / "features/engineered/feature_schema.json"
        if schema_path.exists():
            shutil.copy2(schema_path, folder / "feature_schema.json")
        else:
            write_json(folder / "feature_schema.json", {"version": 0, "dimension": state["input_size"]})
        write_json(folder / "training_config.json", state.get("training_config", settings["training"]))
        write_json(folder / "inference_config.json", {"preprocessing": settings["preprocessing"],
                   "mediapipe": settings["mediapipe"]})
        write_json(folder / "metrics.json", selection.get("metrics", selection))
        hashes = {p.name: digest(p) for p in folder.iterdir()}
        write_json(folder / "manifest.json", {"format_version": 2, "version": args.version, "model": name,
                   "selection": selection, "dataset_fingerprint": state.get("dataset_fingerprint"), "sha256": hashes})
        validate_bundle(folder)
        folder.replace(target)
    print(f"Exported {target}")

if __name__ == "__main__":
    main()

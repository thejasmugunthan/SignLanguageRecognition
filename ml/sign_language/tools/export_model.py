"""Export a portable, versioned bundle of the validation-selected model."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from sign_language.config import DATA_ROOT, ARTIFACT_ROOT


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="New bundle directory name")
    args = parser.parse_args()
    if not args.version or Path(args.version).name != args.version or args.version in {".", ".."}:
        parser.error("Version must be a single directory name")
    selection = json.loads((ARTIFACT_ROOT / "reports/best_model.json").read_text())
    name = selection["best_model"]
    if name not in {"lstm", "gru", "transformer"}:
        raise ValueError("Unsupported selected model")
    sources = {
        "model.pth": ARTIFACT_ROOT / "checkpoints" / f"{name}_best.pth",
        "label_map.json": DATA_ROOT / "features/engineered/label_map.json",
        "normalization_statistics.json": DATA_ROOT / "features/normalized/normalization_statistics.json",
    }
    root = ARTIFACT_ROOT / "exports"
    root.mkdir(parents=True, exist_ok=True)
    target = root / args.version
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        folder = Path(temporary) / "bundle"
        folder.mkdir()
        for filename, source in sources.items():
            shutil.copy2(source, folder / filename)
        manifest = {"version": args.version, "model": name, "selection": selection,
                    "sha256": {file: digest(folder / file) for file in sources}}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        folder.replace(target)
    print(f"Exported {target}")


if __name__ == "__main__":
    main()

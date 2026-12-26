"""Run or resume the shared ISL pipeline without evaluating the held out test set."""
import argparse
import csv
import json
import logging
import os
import pickle
from pathlib import Path
import subprocess
import sys
import shutil
import uuid
from datetime import datetime, timezone

import numpy as np
from sign_language.config import ARTIFACT_ROOT, DATA_ROOT, DATASET_ROOT, PROJECT_ROOT, load_settings
from sign_language.utils.persistence import fingerprint, write_json

STAGES = ("inspect", "validate", "split", "preprocess", "landmarks", "features", "normalize", "train", "evaluate", "export")
MODULES = {
    "inspect": "data.inspect_dataset", "validate": "preprocessing.dataset_validator",
    "split": "preprocessing.dataset_splitter", "preprocess": "preprocessing.video_preprocessor",
    "landmarks": "features.landmark_extractor", "features": "features.feature_builder",
    "normalize": "features.feature_normalizer", "train": "training.train",
    "evaluate": "evaluation.evaluate", "export": "tools.export_model",
}
log = logging.getLogger(__name__)


def now():
    return datetime.now(timezone.utc).isoformat()


def dataset_identity(root):
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset missing: {root}")
    extensions = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            stat = path.stat()
            entries.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    if not entries:
        raise ValueError(f"No supported videos in {root}")
    return fingerprint(entries)


def code_identity():
    files = sorted((PROJECT_ROOT / "ml/sign_language").rglob("*.py"))
    return fingerprint([(str(p.relative_to(PROJECT_ROOT)), p.read_text(encoding="utf-8")) for p in files])


def storage_report():
    settings = load_settings()["preprocessing"]
    count = sum(1 for p in DATASET_ROOT.rglob("*") if p.is_file() and p.suffix.lower() in
                {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"})
    frame_bytes = count * settings["frames"] * settings["height"] * settings["width"] * 3
    root = DATA_ROOT
    root.mkdir(parents=True, exist_ok=True)
    report = {"videos": count, "estimated_uint8_frame_bytes": frame_bytes,
              "free_bytes_at_data_root": shutil.disk_usage(root).free,
              "note": "Landmarks, features and checkpoints require additional space."}
    write_json(ARTIFACT_ROOT / "reports/storage_estimate.json", report)
    log.info("Storage estimate: %s", report)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def output_paths(stage, version, model="all"):
    reports = ARTIFACT_ROOT / "reports"
    engineered = DATA_ROOT / "features/engineered"
    normalized = DATA_ROOT / "features/normalized"
    splits = ("train", "validation", "test")
    models = ("lstm", "gru", "transformer") if model == "all" else (model,)
    return {
        "inspect": [reports / "video_metadata.csv", reports / "class_distribution.csv"],
        "validate": [reports / "validation_summary.json", reports / "unique_valid_videos.csv"],
        "split": [DATA_ROOT / "splits" / f"{s}.csv" for s in splits] + [DATA_ROOT / "splits/split_summary.json"],
        "preprocess": [reports / "preprocessing_report.csv", reports / "preprocessing_summary.json"],
        "landmarks": [reports / "landmark_extraction_report.csv", reports / "landmark_extraction_summary.json"],
        "features": [engineered / f"{s}_{kind}.npy" for s in splits for kind in ("X", "y")]
                    + [engineered / "label_map.json", engineered / "feature_schema.json"],
        "normalize": [normalized / f"{s}_X.npy" for s in splits] + [normalized / "normalization_statistics.json"],
        "train": [ARTIFACT_ROOT / f"checkpoints/{m}_{kind}.pth" for m in models for kind in ("best", "latest")],
        "evaluate": [reports / "best_model.json", reports / "validation_model_comparison.csv"],
        "export": [ARTIFACT_ROOT / "exports" / version / name for name in
                   ("manifest.json", "model.pth", "label_map.json", "normalization_statistics.json")],
    }[stage]


def valid_outputs(stage, version, model="all"):
    try:
        for path in output_paths(stage, version, model):
            if not path.is_file() or path.stat().st_size == 0:
                return False
            if path.suffix == ".json":
                json.loads(path.read_text(encoding="utf-8"))
            elif path.suffix == ".npy":
                np.load(path, mmap_mode="r", allow_pickle=False)
        if stage in {"preprocess", "landmarks"}:
            report = ARTIFACT_ROOT / "reports" / ("preprocessing_report.csv" if stage == "preprocess" else "landmark_extraction_report.csv")
            with report.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            key = "processed_path" if stage == "preprocess" else "feature_path"
            if not rows or any(row["status"] != "success" or not Path(row[key]).is_file() for row in rows):
                return False
            for row in rows:
                if stage == "preprocess":
                    array = np.load(row[key], mmap_mode="r", allow_pickle=False)
                    if array.dtype != np.uint8 or array.ndim != 4:
                        return False
                else:
                    with np.load(row[key], allow_pickle=False) as archive:
                        if not all(k in archive for k in ("left_hand", "right_hand", "pose", "face", "source_fingerprint")):
                            return False
        if stage == "export":
            from sign_language.tools.export_model import validate_bundle
            validate_bundle(ARTIFACT_ROOT / "exports" / version)
        if stage == "train":
            import torch
            for name in (("lstm", "gru", "transformer") if model == "all" else (model,)):
                best = torch.load(ARTIFACT_ROOT / f"checkpoints/{name}_best.pth", map_location="cpu", weights_only=True)
                latest = torch.load(ARTIFACT_ROOT / f"checkpoints/{name}_latest.pth", map_location="cpu", weights_only=False)
                if not best.get("model_state_dict") or best.get("signature") != latest.get("signature"):
                    return False
        return True
    except (OSError, ValueError, KeyError, EOFError, TypeError, RuntimeError, pickle.UnpicklingError):
        return False


def execute(stage, version, signature, resume=False, force=False, model="all", dataset_fingerprint=None):
    env = os.environ.copy()
    env["ISL_RUN_SIGNATURE"] = signature
    if dataset_fingerprint:
        env["ISL_DATASET_FINGERPRINT"] = dataset_fingerprint
    env["PYTHONPATH"] = str(PROJECT_ROOT / "ml") + os.pathsep + env.get("PYTHONPATH", "")
    if force:
        env["ISL_REBUILD"] = "1"
    command = [sys.executable, "-u", "-m", "sign_language." + MODULES[stage]]
    if stage == "train" and resume:
        command.append("--resume-available")
    if stage == "train":
        command.extend(["--model", model])
    if stage == "evaluate":
        command.extend(["--validation-only", "--model", model])
    if stage == "export":
        command.extend(["--version", version])
    log_dir = ARTIFACT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / f"{stage}.log").open("a", encoding="utf-8") as stream:
        with subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def run(stage=None, resume=False, force_stage=None, version=None, model="all"):
    settings = load_settings()
    signer_path = os.environ.get("ISL_SIGNER_METADATA")
    signer_identity = None
    if signer_path:
        signer_identity = Path(signer_path).read_text(encoding="utf-8")
    dataset_fingerprint = dataset_identity(DATASET_ROOT)
    code_fingerprint = code_identity()
    config_fingerprint = fingerprint([settings, signer_identity, model])
    signature = fingerprint([dataset_fingerprint, code_fingerprint, config_fingerprint])
    state_path = ARTIFACT_ROOT / "manifests/pipeline_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    same_run = bool(state and state.get("signature") == signature and resume)
    if not same_run:
        if resume and state:
            log.warning("Configuration, dataset or code changed. Starting a new run.")
        state = {"run_id": uuid.uuid4().hex, "signature": signature, "git_commit": git_commit(), "stages": {}}
    state.update(dataset_fingerprint=dataset_fingerprint, code_fingerprint=code_fingerprint,
                 config_fingerprint=config_fingerprint)
    requested_version = version
    version = version or state.get("version") or ("run-" + state["run_id"][:12])
    if Path(version).name != version or version in {".", ".."}:
        raise ValueError("Version must be a single directory name")
    state["version"] = version
    state["updated_at"] = now()
    write_json(state_path, state)
    storage_report()
    if force_stage:
        for later in STAGES[STAGES.index(force_stage):]:
            state["stages"].pop(later, None)
    selected = (stage,) if stage else STAGES
    invalid = False
    for current in selected:
        record = state["stages"].get(current, {})
        if resume and not invalid and record.get("status") == "completed" and valid_outputs(current, version, model):
            log.info("Skipping valid stage %s", current)
            continue
        invalid = True
        for later in STAGES[STAGES.index(current) + 1:]:
            state["stages"].pop(later, None)
        if current == "export" and (ARTIFACT_ROOT / "exports" / version).exists():
            if requested_version:
                raise FileExistsError("Export version already exists")
            version = "run-" + uuid.uuid4().hex[:12]
            state["version"] = version
        log.info("Stage %d/%d: %s", STAGES.index(current) + 1, len(STAGES), current)
        state["current_stage"] = current
        state["stages"][current] = {"status": "running", "started_at": now()}
        write_json(state_path, state)
        try:
            latest = [ARTIFACT_ROOT / f"checkpoints/{m}_latest.pth" for m in ("lstm", "gru", "transformer")]
            execute(current, version, signature, resume=same_run and current == "train" and force_stage != "train",
                    force=force_stage == current, model=model, dataset_fingerprint=dataset_fingerprint)
            if not valid_outputs(current, version, model):
                raise RuntimeError(f"Invalid or incomplete outputs for {current}")
        except BaseException as exc:
            state["stages"][current].update(status="failed", error=str(exc), finished_at=now())
            write_json(state_path, state)
            raise
        state["stages"][current].update(status="completed", finished_at=now(),
                                        outputs=[str(p) for p in output_paths(current, version, model)])
        summaries = {"validate": "validation_summary.json", "preprocess": "preprocessing_summary.json",
                     "landmarks": "landmark_extraction_summary.json"}
        if current in summaries:
            state["stages"][current]["statistics"] = json.loads(
                (ARTIFACT_ROOT / "reports" / summaries[current]).read_text(encoding="utf-8"))
        if current == "train":
            state["last_checkpoint"] = str(ARTIFACT_ROOT / f"checkpoints/{'transformer' if model == 'all' else model}_latest.pth")
        write_json(state_path, state)
    state["current_stage"] = None
    write_json(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--workflow", choices=["auto"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-stage", choices=STAGES)
    parser.add_argument("--version")
    parser.add_argument("--model", choices=("all", "lstm", "gru", "transformer"), default="all")
    args = parser.parse_args()
    if bool(args.stage) == bool(args.workflow):
        parser.error("Choose either --stage or --workflow auto")
    logging.basicConfig(level=logging.INFO)
    from .activity import activity
    with activity(ARTIFACT_ROOT):
        run(args.stage, args.resume, args.force_stage, args.version, args.model)


if __name__ == "__main__":
    main()

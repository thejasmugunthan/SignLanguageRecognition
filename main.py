"""Interactive entry point for the ISL development pipeline."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = {
    "1": ("Inspect models", "sign_language.tools.inspect_models"),
    "2": ("Inspect dataset", "sign_language.data.inspect_dataset"),
    "3": ("Validate dataset", "sign_language.preprocessing.dataset_validator"),
    "4": ("Create dataset splits", "sign_language.preprocessing.dataset_splitter"),
    "5": ("Preprocess videos", "sign_language.preprocessing.video_preprocessor"),
    "6": ("Extract landmarks", "sign_language.features.landmark_extractor"),
    "7": ("Build features", "sign_language.features.feature_builder"),
    "8": ("Normalize features", "sign_language.features.feature_normalizer"),
    "9": ("Train models", "sign_language.training.train"),
    "10": ("Validate and select models", "sign_language.evaluation.evaluate"),
    "11": ("Run webcam", "sign_language.inference.realtime_camera"),
    "12": ("Evaluate selected model on test set", "sign_language.evaluation.evaluate"),
}


def run_stage(option: str, model: str = "all", resume: bool = False) -> int:
    module = STAGES[option][1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "ml") + os.pathsep + env.get("PYTHONPATH", "")
    command = [sys.executable, "-m", module]
    if option == "10":
        command.append("--validation-only")
    if option == "12":
        command.append("--final-test")
    if option == "9":
        command.extend(["--model", model])
        if resume:
            command.append("--resume")
    print("Running:", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", choices=["auto", "legacy", "app"], help="Run automatic ML training or start the local web app")
    parser.add_argument("--stage", choices=STAGES, help="Run one stage without the menu")
    parser.add_argument("--model", choices=["all", "lstm", "gru", "transformer"], default="all")
    parser.add_argument("--resume", action="store_true", help="Resume training from trusted latest checkpoints")
    parser.add_argument("--status", action="store_true", help="Show local pipeline status")
    args = parser.parse_args()
    if args.status:
        sys.path.insert(0, str(ROOT / "ml"))
        from sign_language.pipeline.activity import status
        from sign_language.config import ARTIFACT_ROOT
        status(ARTIFACT_ROOT)
        return 0
    if args.workflow == "app":
        from workflows import local_workflow
        return local_workflow(run_stage)
    if args.workflow == "auto":
        if args.model != "all":
            parser.error("Use --workflow legacy for LSTM, GRU or Transformer training")
        from workflows import offline_workflow
        return offline_workflow()
    if args.workflow == "legacy":
        from workflows import automatic_workflow
        return automatic_workflow(run_stage, args.model, args.resume)
    if args.stage:
        return run_stage(args.stage, args.model, args.resume)
    while True:
        print("\nISL pipeline")
        for key, (label, _) in STAGES.items():
            print(f"{key}. {label}")
        print("13. Automatic ML training and evaluation")
        print("14. Start local web application")
        print("0. Exit")
        option = input("Select an option: ").strip()
        if option == "0":
            return 0
        if option in {"13", "14"}:
            from workflows import offline_workflow, local_workflow
            try:
                if option == "13":
                    print("Offline ISL-50 training and evaluation. Checkpoints resume automatically.")
                    code = offline_workflow()
                else:
                    code = local_workflow(run_stage)
                if code:
                    print(f"Workflow stopped with exit code {code}.")
            except KeyboardInterrupt:
                print("\nWorkflow interrupted.")
            continue
        if option not in STAGES:
            print("Invalid option.")
            continue
        model = "all"
        if option == "9":
            model = input("Model [all/lstm/gru/transformer]: ").strip().lower() or "all"
            if model not in {"all", "lstm", "gru", "transformer"}:
                print("Invalid model.")
                continue
        resume = option == "9" and input("Resume latest checkpoint? [y/N]: ").strip().lower() == "y"
        try:
            code = run_stage(option, model, resume)
            if code:
                print(f"Stage failed with exit code {code}.")
        except KeyboardInterrupt:
            print("\nStage interrupted.")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (EOFError, KeyboardInterrupt):
        sys.exit(130)


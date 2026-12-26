"""Exercise the pipeline on tiny generated videos with simulated landmarks."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory(prefix="isl-smoke-") as tmp:
        base = Path(tmp)
        dataset = base / "data/raw/INCLUDE_Dataset"
        for label in range(2):
            folder = dataset / "Category" / f"class{label}"
            folder.mkdir(parents=True)
            for index in range(20):
                writer = cv2.VideoWriter(str(folder / f"{index}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 15, (96, 96))
                if not writer.isOpened():
                    raise RuntimeError("MJPG video writer unavailable")
                for frame in range(12):
                    writer.write(np.full((96, 96, 3), (index * 9 + label * 31 + frame * 3) % 256, dtype=np.uint8))
                writer.release()
        settings = json.loads((ROOT / "ml/configs/default.json").read_text())
        settings["preprocessing"].update(frames=8, width=64, height=64, min_frames=2)
        settings["training"].update(epochs=1, batch_size=8)
        for name in ("lstm", "gru"):
            settings["models"][name].update(hidden_size=8, num_layers=1)
        settings["models"]["transformer"].update(d_model=8, num_heads=2, num_layers=1)
        config = base / "config.json"
        config.write_text(json.dumps(settings))
        env = os.environ.copy()
        env.update(ISL_DATA_ROOT=str(base / "data"), ISL_ARTIFACT_ROOT=str(base / "artifacts"),
                   ISL_DATASET_ROOT=str(dataset), ISL_CONFIG=str(config), PYTHONPATH=str(ROOT / "ml"),
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

        def run(*args):
            result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            if result.returncode:
                print(result.stdout[-8000:])
                raise RuntimeError(f"Smoke command failed: {args}")

        for stage in ("inspect", "validate", "split", "preprocess"):
            run("-m", "sign_language.pipeline.run", "--stage", stage, "--resume")
            print(stage, "OK", flush=True)
        mock = """
from sign_language.features import landmark_extractor as m
from sign_language.pipeline import run as pipeline
import numpy as np
def extract(path):
    f = m.create_empty_features(m.EXPECTED_FRAMES)
    rng = np.random.default_rng(sum(str(path).encode()))
    for key in ('left_hand', 'right_hand', 'pose', 'face'):
        f[key][:] = rng.random(f[key].shape)
        f[key + '_mask'][:] = 1
    return f, dict.fromkeys(('left_hand', 'right_hand', 'pose', 'face'), 100.0)
m.extract_video_landmarks = extract
pipeline.execute = lambda stage, *args, **kwargs: m.main() if stage == 'landmarks' else None
pipeline.run(stage='landmarks', resume=True)
"""
        run("-c", mock)
        print("synthetic landmarks OK", flush=True)
        for stage in ("features", "normalize", "train", "evaluate", "export"):
            run("-m", "sign_language.pipeline.run", "--stage", stage, "--resume")
            print(stage, "OK", flush=True)
        run("-m", "sign_language.pipeline.run", "--workflow", "auto", "--resume")
        print("resume OK", flush=True)
        # Corrupt only a generated file inside this temporary test directory.
        (base / "data/features/normalized/validation_X.npy").write_bytes(b"corrupt")
        run("-m", "sign_language.pipeline.run", "--workflow", "auto", "--resume")
        print("corrupt output recovery OK", flush=True)


if __name__ == "__main__":
    main()

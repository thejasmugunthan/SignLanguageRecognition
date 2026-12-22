import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from sign_language import config
from sign_language.preprocessing import dataset_splitter, video_preprocessor


class PipelinePathTests(unittest.TestCase):
    def test_project_paths(self):
        root = Path(__file__).resolve().parents[2]
        self.assertEqual(config.PROJECT_ROOT, root)
        self.assertEqual(config.REPORTS_DIR, root / "artifacts" / "reports")
        self.assertEqual(dataset_splitter.OUTPUT_DIR, root / "data" / "splits")
        self.assertEqual(video_preprocessor.SPLIT_DIR, dataset_splitter.OUTPUT_DIR)

    def test_split_schema_and_video_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "class_a" / "example.mp4"
            video.parent.mkdir()
            video.touch()
            pd.DataFrame([{"video": str(video.relative_to(root)), "class_name": "class_a"}]).to_csv(
                root / "train.csv", index=False
            )
            frames = np.zeros((8, 2, 2, 3), dtype=np.uint8)
            metadata = {"source_fps": 25, "source_frames": 8,
                        "source_duration": 0.32, "sampled_frames": 8}
            with patch.object(video_preprocessor, "SPLIT_DIR", root), \
                 patch.object(video_preprocessor, "DATASET_ROOT", root), \
                 patch.object(video_preprocessor, "OUTPUT_DIR", root), \
                 patch.object(video_preprocessor, "extract_frames", return_value=(frames, metadata)):
                row = video_preprocessor.load_split("train").iloc[0].to_dict()
                result = video_preprocessor.process_video(row, "train", 0)
            self.assertEqual(result["label"], "class_a")
            self.assertEqual(result["original_path"], str(video))
            array = np.load(result["processed_path"], allow_pickle=False)
            self.assertEqual(array.shape, (video_preprocessor.TARGET_FRAMES, 2, 2, 3))
            self.assertEqual(array.dtype, np.float32)

    def test_stratified_split_integrity(self):
        data = pd.DataFrame([{"video": f"{c}/{i}.mp4", "class_name": c}
                             for c in ("a", "b", "c") for i in range(20)])
        train, validation, test = dataset_splitter.stratified_split(data)
        dataset_splitter.check_split_integrity(train, validation, test)
        self.assertEqual(len(train) + len(validation) + len(test), len(data))
        for split in (train, validation, test):
            self.assertEqual(set(split["class_name"]), {"a", "b", "c"})


if __name__ == "__main__":
    unittest.main()
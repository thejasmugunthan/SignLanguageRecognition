import numpy as np
import torch

from torch.utils.data import Dataset


class SignLanguageDataset(Dataset):

    def __init__(self, features_path, labels_path, augment=False):
        self.augment = augment

        self.X = np.load(
            features_path,
            mmap_mode="r"
        )

        self.y = np.load(
            labels_path
        )

        if len(self.X) != len(self.y):
            raise ValueError(
                "Feature and label counts do not match."
            )

        if self.X.ndim != 3:
            raise ValueError(
                f"Expected 3D features, received {self.X.shape}"
            )

        if any(not np.isfinite(self.X[i:i + 32]).all() for i in range(0, len(self.X), 32)):
            raise ValueError(
                "Features contain NaN or infinite values."
            )

        if self.y.ndim != 1:
            raise ValueError(
                "Labels must be a one-dimensional array."
            )

    def __len__(self):

        return len(self.y)

    def __getitem__(self, index):

        # Copy avoids issues with read-only memory-mapped arrays.
        features = torch.from_numpy(
            np.array(self.X[index], dtype=np.float32)
        )

        if self.augment and len(features) > 3 and torch.rand(()).item() < 0.5:
            # Monotonic time warp keeps endpoints and all landmark masks together.
            exponent = 0.85 + 0.3 * torch.rand(()).item()
            time = torch.linspace(0, 1, len(features)).pow(exponent)
            features = features[(time * (len(features) - 1)).round().long()]
        label = torch.tensor(
            int(self.y[index]),
            dtype=torch.long
        )

        return features, label

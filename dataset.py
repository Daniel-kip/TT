"""
data/dataset.py

PyTorch Dataset classes for:
  1. CyberTextDataset    — instruction-tuned LM data (npz format)
  2. CyberClassifierDataset — NSL-KDD tabular data (npy format)
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset


class CyberTextDataset(Dataset):
    """
    Dataset for instruction-tuned language model training.
    Loads from .npz files produced by the preprocessor.

    Each sample returns:
      input_ids      [seq_len]   token ids
      labels         [seq_len]   token ids (-100 for masked positions)
      attention_mask [seq_len]   1 for real tokens, 0 for padding
    """

    def __init__(self, data_dir: str, split: str):
        path = os.path.join(data_dir, f"{split}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Preprocessed data not found: {path}\n"
                f"Run: python train.py --mode preprocess"
            )

        data = np.load(path)
        self.input_ids = torch.from_numpy(data["input_ids"].astype(np.int64))
        self.labels = torch.from_numpy(data["labels"].astype(np.int64))
        self.attention_mask = torch.from_numpy(data["attention_mask"].astype(np.int64))

        print(f"  [{split}] {len(self):,} samples | max_len={self.input_ids.shape[1]}")

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "labels": self.labels[idx],
            "attention_mask": self.attention_mask[idx],
        }


class CyberClassifierDataset(Dataset):
    """
    Dataset for network intrusion detection classifier.
    Loads from .npy files produced by the preprocessor.
    """

    CLASS_NAMES = {0: "Normal", 1: "DoS", 2: "Probe", 3: "R2L", 4: "U2R"}

    def __init__(self, data_dir: str, split: str):
        X_path = os.path.join(data_dir, f"X_{split}.npy")
        y_path = os.path.join(data_dir, f"y_{split}.npy")

        if not os.path.exists(X_path):
            raise FileNotFoundError(
                f"Classifier data not found: {X_path}\n"
                f"Run: python train.py --mode preprocess"
            )

        self.X = torch.from_numpy(np.load(X_path).astype(np.float32))
        self.y = torch.from_numpy(np.load(y_path).astype(np.int64))

        # Print class distribution
        unique, counts = self.y.unique(return_counts=True)
        dist = {self.CLASS_NAMES[int(u)]: int(c) for u, c in zip(unique, counts)}
        print(f"  [{split}] {len(self):,} samples | features={self.X.shape[1]} | {dist}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

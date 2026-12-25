"""Read the existing Synapse NPZ split without modifying any source files."""
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def case_id(path):
    return path.stem.split("_slice")[0]


class SynapseDataset(Dataset):
    def __init__(self, root, train, transforms=None, original_split=False):
        root = Path(root)
        if (root / "Synapse").is_dir():
            root = root / "Synapse"
        folder = root / ("train_npz" if train else "val_npz")
        self.files = sorted(folder.glob("*.npz"))
        if not self.files:
            raise FileNotFoundError(f"找不到 Synapse 切片 {folder}")
        self.transforms = transforms
        if train:
            val_cases = {case_id(p) for p in (root / "val_npz").glob("*.npz")}
            overlap = val_cases & {case_id(p) for p in self.files}
            if overlap:
                if original_split:
                    warnings.warn(f"训练集和验证集有相同病例 {sorted(overlap)}，请勿作为独立验证结果。")
                else:
                    before = len(self.files)
                    self.files = [p for p in self.files if case_id(p) not in overlap]
                    print(f"验证病例 {sorted(overlap)} 从训练列表排除 {before-len(self.files)} 张切片")
                    if not self.files:
                        raise ValueError("按病例去重后训练集为空，请检查数据划分。")

    def __getitem__(self, i):
        path = self.files[i]
        with np.load(path, allow_pickle=False) as data:
            x, y = data["image"], data["label"]
        if x.ndim != 2 or x.shape != y.shape or not np.isfinite(x).all():
            raise ValueError(f"无效的单通道图像或尺寸不一致 {path}")
        if not np.isfinite(y).all() or y.min() < 0 or y.max() > 8 or not np.equal(y, np.floor(y)).all():
            raise ValueError(f"Synapse 标签应为 0 至 8 的整数 {path}")
        x = torch.from_numpy(x).float().unsqueeze(0)
        y = torch.from_numpy(y).long()
        return self.transforms(x, y) if self.transforms else (x, y)

    def __len__(self):
        return len(self.files)

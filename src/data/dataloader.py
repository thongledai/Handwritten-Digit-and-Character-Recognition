"""Chia phân tầng tập Train chính thức và tạo ba DataLoader cho CNN."""

from copy import copy
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Compose

from src.config import BATCH_SIZE, NUM_WORKERS, RANDOM_SEED, RAW_DATA_DIR, VALIDATION_RATIO
from src.data.augmentation import build_augmentation
from src.data.load_dataset import load_emnist
from src.data.preprocessing import preprocess_emnist


def stratified_split(
    labels: torch.Tensor,
    validation_ratio: float = VALIDATION_RATIO,
    seed: int = RANDOM_SEED,
) -> tuple[list[int], list[int]]:
    """Trả hai danh sách chỉ số Train và Validation từ nhãn Train gốc."""
    train, val = train_test_split(
        np.arange(len(labels)),
        test_size=validation_ratio,
        random_state=seed,
        stratify=labels.numpy(),
    )
    return train.tolist(), val.tolist()


def get_dataloaders(
    root: str | Path = RAW_DATA_DIR,
    *,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    seed: int = RANDOM_SEED,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Trả loader Train, Validation, Test. Chỉ Train xáo trộn và tăng cường ảnh."""
    train, test = load_emnist(root)
    train_indices, val_indices = stratified_split(train.targets, seed=seed)

    # Hai Subset dùng chung tensor gốc nhưng mỗi bản có thuộc tính transform riêng.
    val = copy(train)
    train.transform = Compose([preprocess_emnist, build_augmentation()])
    val.transform = Compose([preprocess_emnist])
    test.transform = Compose([preprocess_emnist])

    options = {"batch_size": batch_size, "num_workers": num_workers}
    train_loader = DataLoader(
        Subset(train, train_indices),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **options,
    )
    val_loader = DataLoader(Subset(val, val_indices), shuffle=False, **options)
    test_loader = DataLoader(test, shuffle=False, **options)
    return train_loader, val_loader, test_loader

"""Tải và khảo sát hai tập chính thức của EMNIST Balanced."""

import argparse
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from torchvision.datasets import EMNIST

from src.config import (
    CLASS_NAMES,
    DATASET_NAME,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    RANDOM_SEED,
    RAW_DATA_DIR,
    RESULTS_DIR,
)

Dataset = tuple[EMNIST, EMNIST]


class DatasetInfo(TypedDict):
    """Thống kê từ các tensor gốc, trước khi tách Validation."""

    train_count: int
    test_count: int
    total_images: int
    image_size: tuple[int, ...]
    channels: int
    dtype: str
    pixel_min: int
    pixel_max: int
    num_classes: int
    train_counts: list[int]
    test_counts: list[int]


def _class_counts(images: torch.Tensor, labels: torch.Tensor) -> list[int]:
    """Kiểm tra ảnh và nhãn, trả số mẫu theo đúng thứ tự nhãn."""
    if images.ndim != 3 or images.shape[1:] != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError("Kích thước ảnh EMNIST phải là (N, 28, 28).")
    if images.dtype != torch.uint8 or not len(images):
        raise ValueError("Cần tập ảnh uint8 không rỗng.")
    if labels.shape != (len(images),) or labels.dtype != torch.long:
        raise ValueError("Mỗi ảnh phải có đúng một nhãn torch.long.")
    if labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise ValueError(f"Nhãn nằm ngoài khoảng 0–{NUM_CLASSES - 1}.")
    counts = torch.bincount(labels, minlength=NUM_CLASSES).tolist()
    if 0 in counts:
        raise ValueError(f"Thiếu mẫu cho nhãn {counts.index(0)}.")
    return counts


def _official_counts(dataset: Dataset) -> tuple[list[int], list[int]]:
    """Phát hiện cả trường hợp mất một cặp ảnh và nhãn trong tệp gốc."""
    train, test = dataset
    train_counts = _class_counts(train.data, train.targets)
    test_counts = _class_counts(test.data, test.targets)
    if train_counts != [2400] * NUM_CLASSES:
        raise ValueError("Train gốc phải có 2400 ảnh cho mỗi lớp.")
    if test_counts != [400] * NUM_CLASSES:
        raise ValueError("Test gốc phải có 400 ảnh cho mỗi lớp.")
    return train_counts, test_counts


def load_emnist(root: str | Path = RAW_DATA_DIR) -> Dataset:
    """Tải một lần vào bộ nhớ đệm của Torchvision và kiểm tra đủ mẫu."""
    try:
        train = EMNIST(root=root, split="balanced", train=True, download=True)
        test = EMNIST(root=root, split="balanced", train=False, download=True)
    except Exception as exc:
        # Torchvision có thể báo lỗi mạng, giải nén hoặc đọc tệp IDX hỏng.
        raise RuntimeError(
            f"Không thể tải hoặc đọc {DATASET_NAME}. Kiểm tra Internet, dung lượng "
            f"đĩa, quyền ghi và dữ liệu trong {root}. Chi tiết: {exc}"
        ) from exc
    _official_counts((train, test))
    return train, test


def get_dataset_info(dataset: Dataset | None = None) -> DatasetInfo:
    """Tính thống kê mô tả, không dùng thống kê Test để chuẩn hóa."""
    train, test = load_emnist() if dataset is None else dataset
    train_counts, test_counts = _official_counts((train, test))
    return DatasetInfo(
        train_count=len(train),
        test_count=len(test),
        total_images=len(train) + len(test),
        image_size=tuple(train.data.shape[1:]),
        channels=IMAGE_CHANNELS,
        dtype=str(train.data.dtype),
        pixel_min=min(int(train.data.min()), int(test.data.min())),
        pixel_max=max(int(train.data.max()), int(test.data.max())),
        num_classes=len(train_counts),
        train_counts=train_counts,
        test_counts=test_counts,
    )


def print_dataset_info(info: DatasetInfo | None = None) -> None:
    """In thông tin toàn bộ dữ liệu và từng lớp ra terminal."""
    if info is None:
        info = get_dataset_info()
    print(f"{DATASET_NAME} | {info['num_classes']} lớp | {info['total_images']} ảnh")
    print(f"Train gốc {info['train_count']} | Test {info['test_count']}")
    print(
        f"Ảnh {info['image_size']} | {info['channels']} kênh | {info['dtype']} "
        f"| Pixel [{info['pixel_min']}, {info['pixel_max']}]"
    )
    print("Nhãn  Ký tự   Train    Test    Tổng")
    for label, char in enumerate(CLASS_NAMES):
        train = info["train_counts"][label]
        test = info["test_counts"][label]
        print(f"{label:4} {char:>6} {train:7} {test:7} {train + test:7}")


def get_sample_per_class(
    images: torch.Tensor, labels: torch.Tensor, seed: int = RANDOM_SEED
) -> dict[int, torch.Tensor]:
    """Chọn ngẫu nhiên một ảnh thô cho mỗi nhãn, tái lập theo seed."""
    _class_counts(images, labels)
    rng = np.random.default_rng(seed)
    targets = labels.numpy()
    return {
        label: images[int(rng.choice(np.flatnonzero(targets == label)))]
        for label in range(NUM_CLASSES)
    }


def main() -> None:
    """Khảo sát dữ liệu và lưu hình minh họa, tùy chọn xem trực tiếp."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Mở từng biểu đồ sau khi lưu.")
    parser.add_argument("--stats-only", action="store_true", help="Chỉ in thống kê.")
    args = parser.parse_args()
    try:
        dataset = load_emnist()
        info = get_dataset_info(dataset)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print_dataset_info(info)
    if args.stats_only:
        return
    if not args.show:
        import matplotlib

        matplotlib.use("Agg")
    from src.utils.visualization import plot_dataset

    train, _ = dataset
    samples = get_sample_per_class(train.data, train.targets)
    plot_dataset(samples, info, output_dir=RESULTS_DIR, show=args.show)
    print(f"Đã lưu biểu đồ tại {RESULTS_DIR}")


if __name__ == "__main__":
    main()

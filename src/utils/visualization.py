"""Trực quan hóa dữ liệu EMNIST Balanced từ ảnh thô của tập Train."""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config import CLASS_NAMES, DATASET_NAME, NUM_CLASSES, RANDOM_SEED
from src.data.augmentation import build_augmentation
from src.data.preprocessing import preprocess_emnist

if TYPE_CHECKING:
    from src.data.load_dataset import DatasetInfo


def _finish(fig: Figure, path: Path | None, show: bool) -> None:
    """Lưu hoặc hiển thị hình và giải phóng bộ nhớ sau khi vẽ."""
    try:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=150)
        if show:
            plt.show()
    finally:
        plt.close(fig)


def _draw(ax: Axes, image: torch.Tensor, title: str) -> None:
    """Dùng cùng thang xám cho cả ảnh thô và ảnh chuẩn hóa."""
    ax.imshow(
        image.squeeze(0), cmap="gray", vmin=0,
        vmax=255 if image.dtype == torch.uint8 else 1, interpolation="nearest",
    )
    ax.set_title(title, color="#18324a")
    ax.set_axis_off()


def plot_dataset(
    samples: Mapping[int, torch.Tensor],
    info: "DatasetInfo",
    *,
    output_dir: Path | None = None,
    show: bool = True,
) -> None:
    """Vẽ 47 lớp, phân bố, kết quả chuyển vị và ví dụ tăng cường ảnh."""
    if set(samples) != set(range(NUM_CLASSES)):
        raise ValueError(f"Cần đúng một ảnh cho mỗi nhãn từ 0 đến {NUM_CLASSES - 1}.")

    def save(fig: Figure, name: str) -> None:
        _finish(fig, output_dir / name if output_dir else None, show)

    images = [preprocess_emnist(samples[i]) for i in range(NUM_CLASSES)]
    fig, axes = plt.subplots(6, 8, figsize=(12, 11), layout="constrained")
    fig.suptitle(f"{DATASET_NAME} · Mỗi lớp một ảnh", fontsize=17, fontweight="bold")
    for label, ax in enumerate(axes.flat):
        if label < NUM_CLASSES:
            _draw(ax, images[label], f"{label} · {CLASS_NAMES[label]}")
        else:
            ax.set_axis_off()
    save(fig, "samples.png")

    fig, ax = plt.subplots(figsize=(15, 5), layout="constrained")
    labels = np.arange(NUM_CLASSES)
    ax.bar(labels, info["train_counts"], color="#24587a", label="Train gốc")
    ax.bar(labels, info["test_counts"], bottom=info["train_counts"],
           color="#e39736", label="Test")
    ax.set_xticks(labels, [f"{i}\n{c}" for i, c in enumerate(CLASS_NAMES)])
    ax.set(ylabel="Số ảnh", xlabel="Nhãn và ký tự", title="Phân bố ảnh theo lớp")
    ax.legend(loc="upper center", ncols=2)
    ax.margins(x=0.01, y=0.18)
    save(fig, "distribution.png")

    examples = [CLASS_NAMES.index(c) for c in "2EKRag"]
    fig, axes = plt.subplots(2, len(examples), figsize=(11, 4.5), layout="constrained")
    fig.suptitle("Ảnh gốc và ảnh sau khi sửa hướng, chuẩn hóa")
    for column, label in enumerate(examples):
        _draw(axes[0, column], samples[label], f"Gốc · {CLASS_NAMES[label]}")
        _draw(axes[1, column], images[label], f"Sau · {CLASS_NAMES[label]}")
    save(fig, "preprocessing.png")

    augment = build_augmentation()
    fig, axes = plt.subplots(3, len(examples), figsize=(11, 6), layout="constrained")
    fig.suptitle("Tăng cường ảnh Train · Hai lần biến đổi độc lập")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(RANDOM_SEED)
        for column, label in enumerate(examples):
            image = images[label]
            _draw(axes[0, column], image, f"{label} · {CLASS_NAMES[label]}")
            for row in (1, 2):
                _draw(axes[row, column], augment(image), f"Lần {row}")
    save(fig, "augmentation.png")

"""Trình bày các ảnh mẫu MNIST ở thang xám gốc."""

from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from src.config import CLASS_NAMES, NUM_CLASSES


def plot_sample_digits(
    samples: Mapping[int, NDArray[np.uint8]],
    *,
    save_path: Path | None = None,
    show: bool = True,
) -> None:
    """Vẽ lưới 2 × 5 theo nhãn, tùy chọn lưu PNG 300 dpi và hiển thị."""
    if set(samples) != set(range(NUM_CLASSES)):
        raise ValueError("Cần đúng một ảnh cho mỗi nhãn từ 0 đến 9.")

    fig, axes = plt.subplots(2, 5, figsize=(10, 5.5), facecolor="white")
    fig.subplots_adjust(
        left=0.04, right=0.96, top=0.80, bottom=0.06, hspace=0.40, wspace=0.10
    )
    fig.suptitle(
        "Chữ số viết tay trong tập huấn luyện MNIST",
        fontsize=17, fontweight="bold", color="#18324a", y=0.96,
    )
    try:
        for label, ax in enumerate(axes.flat):
            ax.imshow(
                samples[label], cmap="gray", vmin=0, vmax=255,
                interpolation="nearest",
            )
            ax.set_title(CLASS_NAMES[label], fontsize=13, color="#18324a")
            ax.set_axis_off()

        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300)
        if show:
            plt.show()
    finally:
        plt.close(fig)

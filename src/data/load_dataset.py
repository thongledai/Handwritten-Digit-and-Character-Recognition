"""Đọc MNIST gốc, tóm tắt hai tập dữ liệu và chọn ảnh minh họa."""

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from src.config import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    PROJECT_ROOT,
    RANDOM_SEED,
    SAMPLE_FIGURE,
)

UInt8Array = NDArray[np.uint8]
Split = tuple[UInt8Array, UInt8Array]
Dataset = tuple[Split, Split]


class DatasetInfo(TypedDict):
    """Thông tin mô tả tính trực tiếp từ ảnh và nhãn của cả hai tập."""

    train_images_shape: tuple[int, ...]
    train_labels_shape: tuple[int, ...]
    test_images_shape: tuple[int, ...]
    test_labels_shape: tuple[int, ...]
    train_count: int
    test_count: int
    total_images: int
    image_size: tuple[int, ...]
    dtype: str
    pixel_min: int
    pixel_max: int
    num_classes: int
    labels: list[int]


def load_mnist() -> Dataset:
    """Đọc (ảnh, nhãn) của Train và Test qua bộ nhớ đệm mặc định của Keras."""
    from tensorflow.keras.datasets import mnist

    try:
        return mnist.load_data()
    except Exception as exc:
        # Keras có thể bọc lỗi mạng trong Exception thay vì OSError.
        raise RuntimeError(
            "Không thể tải hoặc đọc MNIST. Hãy kiểm tra Internet, quyền "
            f"ghi và tệp mnist.npz trong bộ nhớ đệm của Keras. Lỗi: {exc}"
        ) from exc


def get_dataset_info(dataset: Dataset | None = None) -> DatasetInfo:
    """Thống kê MNIST, dùng lại dữ liệu đã tải nếu được truyền vào."""
    (x_train, y_train), (x_test, y_test) = (
        load_mnist() if dataset is None else dataset
    )
    labels = np.union1d(y_train, y_test).tolist()
    return DatasetInfo(
        train_images_shape=x_train.shape,
        train_labels_shape=y_train.shape,
        test_images_shape=x_test.shape,
        test_labels_shape=y_test.shape,
        train_count=len(x_train),
        test_count=len(x_test),
        total_images=len(x_train) + len(x_test),
        image_size=x_train.shape[1:],
        dtype=str(x_train.dtype),
        pixel_min=int(min(x_train.min(), x_test.min())),
        pixel_max=int(max(x_train.max(), x_test.max())),
        num_classes=len(labels),
        labels=labels,
    )


def print_dataset_info(info: DatasetInfo | None = None) -> None:
    """In kích thước mảng, số lượng mẫu, miền giá trị và danh sách nhãn."""
    if info is None:
        info = get_dataset_info()
    print(f"Training images: {info['train_images_shape']}")
    print(f"Training labels: {info['train_labels_shape']}")
    print(f"Testing images: {info['test_images_shape']}")
    print(f"Testing labels: {info['test_labels_shape']}")
    print(f"Total images: {info['total_images']}")
    print(f"Image size: {info['image_size']}")
    print(f"Number of classes: {info['num_classes']}")
    print(f"Labels: {info['labels']}")
    print(f"Pixel range: {info['pixel_min']}-{info['pixel_max']}")
    print(f"Data type: {info['dtype']}")


def get_sample_per_class(
    images: UInt8Array, labels: UInt8Array, seed: int = RANDOM_SEED
) -> dict[int, UInt8Array]:
    """Chọn ngẫu nhiên một ảnh gốc cho mỗi nhãn theo thứ tự từ 0 đến 9."""
    if images.ndim != 3 or images.shape[1:] != (IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError("Kích thước ảnh không phù hợp với MNIST.")
    if labels.shape != (len(images),):
        raise ValueError("Mỗi ảnh phải có đúng một nhãn.")

    rng = np.random.default_rng(seed)
    samples = {}
    for label in range(NUM_CLASSES):
        indices = np.flatnonzero(labels == label)
        if not indices.size:
            raise ValueError(f"Không có ảnh cho nhãn {label}.")
        samples[label] = images[rng.choice(indices)]
    return samples


def main() -> None:
    """Chạy khảo sát cơ bản và lưu hình ngay cả khi không có màn hình."""
    import matplotlib

    matplotlib.use("Agg")
    from src.utils.visualization import plot_sample_digits

    try:
        dataset = load_mnist()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    print_dataset_info(get_dataset_info(dataset))
    samples = get_sample_per_class(*dataset[0])
    plot_sample_digits(samples, save_path=SAMPLE_FIGURE, show=False)
    output = SAMPLE_FIGURE.relative_to(PROJECT_ROOT)
    print(f"Saved figure: {output.as_posix()}")


if __name__ == "__main__":
    main()

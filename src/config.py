"""Đường dẫn của dự án và các hằng số cho bộ chữ số MNIST."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CUSTOM_DATA_DIR: Path = DATA_DIR / "custom"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
SAMPLE_FIGURE: Path = RESULTS_DIR / "day-01" / "mnist_sample_digits.png"

IMAGE_HEIGHT: int = 28
IMAGE_WIDTH: int = 28
IMAGE_CHANNELS: int = 1
NUM_CLASSES: int = 10
RANDOM_SEED: int = 42
CLASS_NAMES: tuple[str, ...] = tuple(str(i) for i in range(NUM_CLASSES))

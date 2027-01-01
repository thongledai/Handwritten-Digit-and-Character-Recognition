"""Đường dẫn và cấu hình chung cho EMNIST Balanced và CNN."""

from pathlib import Path

from torchvision.datasets import EMNIST

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
CUSTOM_DATA_DIR: Path = DATA_DIR / "custom"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

DATASET_NAME: str = "EMNIST Balanced"
IMAGE_HEIGHT: int = 28
IMAGE_WIDTH: int = 28
IMAGE_CHANNELS: int = 1
NUM_CLASSES: int = 47
RANDOM_SEED: int = 42
BATCH_SIZE: int = 64
VALIDATION_RATIO: float = 0.1
NUM_WORKERS: int = 0
CLASS_NAMES: tuple[str, ...] = tuple(EMNIST.classes_split_dict["balanced"])

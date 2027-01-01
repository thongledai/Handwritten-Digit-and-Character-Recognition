"""Chuẩn bị một ảnh EMNIST hoặc một ký tự thực tế cho CNN."""

from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torchvision.transforms import functional as TF

from src.config import IMAGE_HEIGHT, IMAGE_WIDTH

ImageArray = NDArray[np.uint8]


def preprocess_emnist(image: Image.Image | ImageArray | torch.Tensor) -> torch.Tensor:
    """Sửa chuyển vị trên ảnh gốc uint8 và trả tensor float32 (1, 28, 28)."""
    if isinstance(image, Image.Image):
        pixels = TF.pil_to_tensor(image.convert("L"))
    else:
        pixels = torch.as_tensor(image)
    if pixels.ndim == 2:
        pixels = pixels.unsqueeze(0)
    if pixels.dtype != torch.uint8 or pixels.shape != (1, IMAGE_HEIGHT, IMAGE_WIDTH):
        raise ValueError("Ảnh EMNIST phải là ảnh xám uint8 kích thước 28 × 28.")
    return pixels.transpose(-2, -1).contiguous().float().div_(255)


def _read_grayscale(
    source: str | Path | ImageArray, color_order: Literal["BGR", "RGB"]
) -> ImageArray:
    """Giải mã tệp bằng OpenCV hoặc đọc mảng uint8 theo thứ tự kênh đã chọn."""
    if color_order not in ("BGR", "RGB"):
        raise ValueError("color_order phải là BGR hoặc RGB.")
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp ảnh {path}.")
        # Đọc byte trước để hỗ trợ đường dẫn có dấu trên Windows.
        encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE) if encoded.size else None
        if image is None:
            raise ValueError(f"Tệp ảnh rỗng hoặc không giải mã được tại {path}.")
        return image
    if not isinstance(source, np.ndarray) or not source.size or source.dtype != np.uint8:
        raise ValueError("Cần một đường dẫn hoặc mảng ảnh uint8 không rỗng.")
    if source.ndim == 2:
        return source
    if source.ndim == 3 and source.shape[2] == 1:
        return source[:, :, 0]
    if source.ndim == 3 and source.shape[2] == 3:
        code = cv2.COLOR_BGR2GRAY if color_order == "BGR" else cv2.COLOR_RGB2GRAY
        return cv2.cvtColor(source, code)
    raise ValueError("Ảnh đầu vào phải có một hoặc ba kênh.")


def preprocess_real_image(
    source: str | Path | ImageArray,
    *,
    color_order: Literal["BGR", "RGB"] = "BGR",
    use_clahe: bool = False,
) -> torch.Tensor:
    """Tách một ký tự khỏi nền, giữ tỷ lệ và căn giữa trên nền đen 28 × 28."""
    gray = _read_grayscale(source, color_order)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    if gray.min() == gray.max():
        raise ValueError("Không phát hiện ký tự trên ảnh đồng màu.")
    if use_clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    # Nền thường chiếm đa số pixel trên viền, ngay cả khi nét chữ rất dày.
    border = np.concatenate((mask[0], mask[-1], mask[1:-1, 0], mask[1:-1, -1]))
    if border.mean() > 127.5:
        mask = cv2.bitwise_not(mask)

    # Loại đốm nhỏ ở xa chữ để khung bao không kéo dài tới mép ảnh.
    # Giữ các nét rời đủ lớn, chẳng hạn dấu chấm trên chữ i.
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[:, cv2.CC_STAT_AREA]
    min_area = max(3, areas[1:].max(initial=0) * 0.01)
    keep = areas >= min_area
    keep[0] = False  # Nhãn 0 của OpenCV là nền.
    mask[~keep[components]] = 0
    x, y, width, height = cv2.boundingRect(mask)
    if max(width, height) < 4:
        raise ValueError("Không phát hiện được ký tự.")
    crop = mask[y : y + height, x : x + width]

    # Chừa hai pixel mỗi phía trên trục dài nhất để tránh cắt nét.
    scale = min((IMAGE_WIDTH - 4) / width, (IMAGE_HEIGHT - 4) / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (w, h), interpolation=interpolation)
    canvas = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.uint8)
    left, top = (IMAGE_WIDTH - w) // 2, (IMAGE_HEIGHT - h) // 2
    canvas[top : top + h, left : left + w] = resized
    return torch.from_numpy(canvas).unsqueeze(0).float().div_(255)

"""Biến đổi ngẫu nhiên nhẹ trên tensor ảnh của tập Train."""

from torchvision.transforms import InterpolationMode, RandomAffine


def build_augmentation() -> RandomAffine:
    """Lấy mẫu góc, độ dịch, tỷ lệ và độ xiên mới cho từng lần đọc ảnh."""
    return RandomAffine(
        degrees=10,
        translate=(0.05, 0.05),
        scale=(0.9, 1.1),
        shear=4,
        interpolation=InterpolationMode.BILINEAR,
        fill=0,
    )

"""Common RGB letterbox preprocessing and exact resize/padding geometry."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LetterboxTransform:
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    left: int
    top: int
    size: int

    @property
    def scale_x(self) -> float:
        return self.resized_width / self.original_width

    @property
    def scale_y(self) -> float:
        return self.resized_height / self.original_height


def letterbox_tensor_with_transform(
    image: Image.Image, size: int = 640,
) -> tuple[np.ndarray, LetterboxTransform]:
    """Preserve the Step 3.1 pixels and also return geometry for box restoration."""
    if size <= 0:
        raise ValueError("size must be positive")
    image = image.convert("RGB")
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    gain = min(size / width, size / height)
    new_width = max(1, round(width * gain))
    new_height = max(1, round(height * gain))

    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas.paste(resized, (left, top))

    pixels = np.asarray(canvas, dtype=np.float32) / np.float32(255.0)
    tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None, ...])
    transform = LetterboxTransform(width, height, new_width, new_height, left, top, size)
    return tensor, transform


def letterbox_tensor(image: Image.Image, size: int = 640) -> np.ndarray:
    """Backward-compatible Step 3.1 API; unchanged preprocessing pixels."""
    tensor, _ = letterbox_tensor_with_transform(image, size)
    return tensor


def load_image_tensor(path: str | Path, size: int = 640) -> np.ndarray:
    with Image.open(path) as image:
        return letterbox_tensor(image, size)

"""Loading images to benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .base import as_rgb_uint8

__all__ = ["IMAGE_EXTENSIONS", "load_images", "sample_images", "limit_size"]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

# scikit-image sample photos that are CC0 or in the public domain (and show no people).
_SAMPLE_NAMES = ("coffee", "chelsea", "rocket", "hubble_deep_field", "immunohistochemistry")


def limit_size(image: np.ndarray, max_side: int | None) -> np.ndarray:
    """Downscale ``image`` so that its longest side is at most ``max_side`` pixels."""
    if not max_side or max(image.shape[:2]) <= max_side:
        return image
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.array(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)


def load_images(
    folder: str | Path, max_images: int | None = None, max_side: int | None = None
) -> list[tuple[str, np.ndarray]]:
    """Load the images of a folder (sorted by name) as ``(name, RGB uint8 array)`` pairs."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no such folder: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if max_images:
        paths = paths[:max_images]
    images = []
    for path in paths:
        with Image.open(path) as pil:
            pil = ImageOps.exif_transpose(pil)
            images.append((path.name, limit_size(as_rgb_uint8(np.array(pil.convert("RGB"))), max_side)))
    if not images:
        raise ValueError(f"no images found in {folder}")
    return images


def sample_images(max_side: int | None = None) -> list[tuple[str, np.ndarray]]:
    """Five sample photos bundled with scikit-image (CC0 or public domain).

    Needs ``pip install scikit-image``. Use your own dataset for real
    evaluations: five images only show how the tool works.
    """
    try:
        from skimage import data
    except ImportError as exc:
        raise ImportError("sample images need scikit-image: pip install 'markstress[samples]'") from exc
    return [(name, limit_size(as_rgb_uint8(getattr(data, name)()), max_side)) for name in _SAMPLE_NAMES]

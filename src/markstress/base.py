"""Interfaces that every watermarking method implements, plus small helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

__all__ = ["ImageWatermarker", "VideoWatermarker", "as_rgb_uint8", "as_bits"]


class ImageWatermarker(ABC):
    """An image watermarking method.

    Images are RGB ``uint8`` arrays of shape ``(H, W, 3)``. A message is a
    1-D array of ``num_bits`` values in ``{0, 1}``.

    ``extract`` must accept images of any size: after a resize or a crop
    attack, the image it receives is no longer the size that was
    watermarked. It returns one score per bit in ``[0, 1]``; scores above
    0.5 are read as 1. Soft scores are welcome, hard 0/1 decisions work too.
    """

    #: Short name shown in reports.
    name: str = "unnamed-method"
    #: Number of message bits the method embeds.
    num_bits: int = 32

    @abstractmethod
    def embed(self, image: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Return the watermarked image (same shape as ``image``, ``uint8``)."""

    @abstractmethod
    def extract(self, image: np.ndarray) -> np.ndarray:
        """Return ``num_bits`` bit scores in ``[0, 1]``."""

    def describe(self) -> dict:
        """Settings shown in the report. Override to list your parameters."""
        return {"name": self.name, "num_bits": int(self.num_bits)}


class VideoWatermarker(ABC):
    """A video watermarking method working on stacks of frames.

    Videos are RGB ``uint8`` arrays of shape ``(T, H, W, 3)``. ``extract``
    must cope with fewer frames (frame drops) and smaller frames (downscaling).
    """

    name: str = "unnamed-video-method"
    num_bits: int = 32

    @abstractmethod
    def embed(self, frames: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """Return the watermarked frames (same shape as ``frames``, ``uint8``)."""

    @abstractmethod
    def extract(self, frames: np.ndarray) -> np.ndarray:
        """Return ``num_bits`` bit scores in ``[0, 1]``."""

    def describe(self) -> dict:
        return {"name": self.name, "num_bits": int(self.num_bits)}


def as_rgb_uint8(image) -> np.ndarray:
    """Return ``image`` as a contiguous RGB ``uint8`` array of shape ``(H, W, 3)``.

    Accepts grayscale, single-channel, RGBA (alpha is dropped) and float
    images (floats with a maximum of at most 1 are read as ``[0, 1]``).
    """
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float64)
        if arr.size and arr.max() <= 1.0 + 1e-6:
            arr = arr * 255.0
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected an RGB image of shape (H, W, 3), got {arr.shape}")
    return np.ascontiguousarray(arr)


def as_bits(scores, num_bits: int | None = None) -> np.ndarray:
    """Threshold bit scores at 0.5 and return a ``uint8`` array of 0/1."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if num_bits is not None and arr.size != num_bits:
        raise ValueError(f"expected {num_bits} bit scores, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("bit scores contain NaN or infinite values")
    return (arr > 0.5).astype(np.uint8)

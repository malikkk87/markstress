"""Video attacks. Each one is called as ``attack(frames, fps)`` and returns RGB frames."""

from __future__ import annotations

from typing import Callable

import numpy as np

from . import Attack
from .image import center_crop

__all__ = [
    "identity",
    "reencode",
    "per_frame",
    "frame_drop",
    "temporal_crop",
    "chain",
    "video_suite",
]

VideoFn = Callable[[np.ndarray, float], np.ndarray]


def identity(frames: np.ndarray, fps: float) -> np.ndarray:
    return frames.copy()


def reencode(codec: str = "libx264", crf: int = 23, scale: float | None = None, preset: str = "medium") -> VideoFn:
    """Re-encode with ffmpeg at a constant quality (CRF), optionally after resizing."""
    from ..video import encode_decode

    def apply(frames: np.ndarray, fps: float) -> np.ndarray:
        return encode_decode(frames, fps, codec=codec, crf=crf, scale=scale, preset=preset)

    return apply


def per_frame(image_fn: Callable[[np.ndarray], np.ndarray]) -> VideoFn:
    """Apply an image attack to every frame."""

    def apply(frames: np.ndarray, fps: float) -> np.ndarray:
        return np.stack([image_fn(frame) for frame in frames])

    return apply


def frame_drop(keep_every: int = 2) -> VideoFn:
    """Keep one frame out of ``keep_every`` (halving the frame rate for 2)."""

    def apply(frames: np.ndarray, fps: float) -> np.ndarray:
        return frames[::keep_every].copy()

    return apply


def temporal_crop(keep: float = 0.5) -> VideoFn:
    """Keep only the first ``keep`` fraction of the frames (a trimmed clip)."""

    def apply(frames: np.ndarray, fps: float) -> np.ndarray:
        return frames[: max(1, int(round(len(frames) * keep)))].copy()

    return apply


def chain(*fns: VideoFn) -> VideoFn:
    """Apply several video attacks one after the other."""

    def apply(frames: np.ndarray, fps: float) -> np.ndarray:
        for fn in fns:
            frames = fn(frames, fps)
        return frames

    return apply


def video_suite(name: str = "video") -> list[Attack]:
    """Ready-made video attack suites: ``video-quick`` or ``video``."""

    def attack(family: str, level: str, fn: VideoFn, axis: str = "") -> Attack:
        return Attack(family, level, fn, axis, kind="video")

    no_attack = attack("No attack", "", identity)
    downscale = attack("Downscale ×0.5 + H.264 CRF 23", "", reencode(crf=23, scale=0.5))
    drop = attack("Frame drop (1 of 2 kept)", "", frame_drop(2))
    if name == "video-quick":
        return [
            no_attack,
            *[attack("H.264", f"CRF {c}", reencode(crf=c), "CRF") for c in (23, 33)],
            downscale,
            drop,
        ]
    if name == "video":
        return [
            no_attack,
            *[attack("H.264", f"CRF {c}", reencode(crf=c), "CRF") for c in (18, 23, 28, 33, 38)],
            *[attack("H.265", f"CRF {c}", reencode("libx265", crf=c, preset="fast"), "CRF") for c in (23, 28, 33)],
            downscale,
            attack("Crop 80% + H.264 CRF 23", "", chain(per_frame(center_crop(0.8)), reencode(crf=23))),
            drop,
            attack("Trim (first half kept)", "", temporal_crop(0.5)),
        ]
    raise KeyError(f"unknown video suite {name!r}")

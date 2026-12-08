"""Image attacks. Each factory returns a function mapping an RGB ``uint8`` image to an RGB ``uint8`` image."""

from __future__ import annotations

import io
import zlib
from typing import Callable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from . import Attack

__all__ = [
    "identity",
    "jpeg",
    "webp",
    "resize",
    "center_crop",
    "rotate",
    "gaussian_noise",
    "gaussian_blur",
    "median_filter",
    "brightness",
    "contrast",
    "hflip",
    "chain",
    "image_suite",
]

ImageFn = Callable[[np.ndarray], np.ndarray]


def _to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(img))


def _from_pil(pil: Image.Image) -> np.ndarray:
    return np.array(pil.convert("RGB"), dtype=np.uint8)


def identity(img: np.ndarray) -> np.ndarray:
    return img.copy()


def _codec(fmt: str, quality: int) -> ImageFn:
    def apply(img: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        _to_pil(img).save(buf, format=fmt, quality=int(quality))
        buf.seek(0)
        with Image.open(buf) as decoded:
            return _from_pil(decoded)

    return apply


def jpeg(quality: int) -> ImageFn:
    """JPEG compression at the given quality (1-95)."""
    return _codec("JPEG", quality)


def webp(quality: int) -> ImageFn:
    """Lossy WebP compression at the given quality (0-100)."""
    return _codec("WEBP", quality)


def resize(scale: float, restore: bool = False) -> ImageFn:
    """Bicubic resize by ``scale``. With ``restore=True`` the image is resized back afterwards."""

    def apply(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        out = _to_pil(img).resize(size, Image.Resampling.BICUBIC)
        if restore:
            out = out.resize((w, h), Image.Resampling.BICUBIC)
        return _from_pil(out)

    return apply


def center_crop(keep: float) -> ImageFn:
    """Keep the central ``keep`` fraction of the width and of the height."""

    def apply(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        ch, cw = max(1, round(h * keep)), max(1, round(w * keep))
        top, left = (h - ch) // 2, (w - cw) // 2
        return img[top : top + ch, left : left + cw].copy()

    return apply


def rotate(degrees: float) -> ImageFn:
    """Rotate around the centre, keeping the frame size (corners are filled with black)."""

    def apply(img: np.ndarray) -> np.ndarray:
        out = _to_pil(img).rotate(
            degrees, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(0, 0, 0)
        )
        return _from_pil(out)

    return apply


def gaussian_noise(sigma: float, seed: int = 0) -> ImageFn:
    """Additive Gaussian noise with standard deviation ``sigma`` (on the 0-255 scale).

    The noise is seeded from the image content, so runs are reproducible.
    """

    def apply(img: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng([seed, zlib.crc32(img.tobytes())])
        noisy = img.astype(np.float64) + rng.normal(0.0, sigma, size=img.shape)
        return np.clip(np.round(noisy), 0, 255).astype(np.uint8)

    return apply


def gaussian_blur(radius: float) -> ImageFn:
    """Gaussian blur with the given radius in pixels."""

    def apply(img: np.ndarray) -> np.ndarray:
        return _from_pil(_to_pil(img).filter(ImageFilter.GaussianBlur(radius)))

    return apply


def median_filter(size: int) -> ImageFn:
    """Median filter with a ``size`` x ``size`` window (odd size)."""

    def apply(img: np.ndarray) -> np.ndarray:
        return _from_pil(_to_pil(img).filter(ImageFilter.MedianFilter(int(size))))

    return apply


def brightness(factor: float) -> ImageFn:
    """Multiply brightness by ``factor`` (1 leaves the image unchanged)."""

    def apply(img: np.ndarray) -> np.ndarray:
        return _from_pil(ImageEnhance.Brightness(_to_pil(img)).enhance(factor))

    return apply


def contrast(factor: float) -> ImageFn:
    """Scale contrast around the mean grey level by ``factor``."""

    def apply(img: np.ndarray) -> np.ndarray:
        return _from_pil(ImageEnhance.Contrast(_to_pil(img)).enhance(factor))

    return apply


def hflip(img: np.ndarray) -> np.ndarray:
    """Mirror the image left to right."""
    return img[:, ::-1].copy()


def chain(*fns: ImageFn) -> ImageFn:
    """Apply several attacks one after the other."""

    def apply(img: np.ndarray) -> np.ndarray:
        for fn in fns:
            img = fn(img)
        return img

    return apply


def image_suite(name: str = "standard") -> list[Attack]:
    """Ready-made image attack suites: ``none``, ``quick`` or ``standard``."""
    no_attack = Attack("No attack", "", identity)
    if name == "none":
        return [no_attack]
    social = Attack("Resize ×0.75 + JPEG q=75", "", chain(resize(0.75), jpeg(75)))
    if name == "quick":
        return [
            no_attack,
            *[Attack("JPEG", f"q={q}", jpeg(q), "quality") for q in (75, 50)],
            Attack("Resize", "×0.5", resize(0.5), "scale"),
            Attack("Crop", "80%", center_crop(0.8), "kept side"),
            Attack("Rotation", "5°", rotate(5), "angle"),
            Attack("Gaussian noise", "σ=10", gaussian_noise(10), "std (0-255)"),
            Attack("Gaussian blur", "r=2", gaussian_blur(2), "radius (px)"),
            social,
        ]
    if name == "standard":
        return [
            no_attack,
            *[Attack("JPEG", f"q={q}", jpeg(q), "quality") for q in (90, 70, 50, 30)],
            *[Attack("WebP", f"q={q}", webp(q), "quality") for q in (80, 50)],
            *[Attack("Resize", f"×{s:g}", resize(s), "scale") for s in (0.75, 0.5, 0.25)],
            *[Attack("Crop", f"{round(k * 100)}%", center_crop(k), "kept side") for k in (0.9, 0.7, 0.5)],
            *[Attack("Rotation", f"{d:g}°", rotate(d), "angle") for d in (2, 5, 10, 30)],
            *[Attack("Gaussian noise", f"σ={s:g}", gaussian_noise(s), "std (0-255)") for s in (5, 10, 20)],
            *[Attack("Gaussian blur", f"r={r:g}", gaussian_blur(r), "radius (px)") for r in (1, 2, 3)],
            *[Attack("Median filter", f"{k}×{k}", median_filter(k), "window") for k in (3, 5)],
            *[Attack("Brightness", f"×{f:g}", brightness(f), "factor") for f in (0.7, 1.3)],
            *[Attack("Contrast", f"×{f:g}", contrast(f), "factor") for f in (0.7, 1.3)],
            Attack("Horizontal flip", "", hflip),
            social,
        ]
    raise KeyError(f"unknown image suite {name!r}")

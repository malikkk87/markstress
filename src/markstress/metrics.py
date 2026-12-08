"""Image quality and watermark detection metrics."""

from __future__ import annotations

from fractions import Fraction
from math import comb

import numpy as np
from scipy.ndimage import gaussian_filter

from .base import as_bits

__all__ = [
    "psnr",
    "ssim",
    "matching_bits",
    "bit_accuracy",
    "false_positive_rate",
    "detection_threshold",
]


def psnr(reference, test, data_range: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB (``inf`` when the inputs are identical)."""
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10(data_range**2 / mse))


def ssim(reference, test, data_range: float = 255.0, sigma: float = 1.5) -> float:
    """Structural similarity (Wang et al., 2004) with a Gaussian window.

    Gives the same value as ``skimage.metrics.structural_similarity`` with
    ``gaussian_weights=True, sigma=1.5, use_sample_covariance=False``.
    Colour images are averaged over their channels.
    """
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(test, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim == 2:
        return _ssim_channel(a, b, data_range, sigma)
    return float(
        np.mean([_ssim_channel(a[..., c], b[..., c], data_range, sigma) for c in range(a.shape[-1])])
    )


def _ssim_channel(x: np.ndarray, y: np.ndarray, data_range: float, sigma: float) -> float:
    truncate = 3.5
    pad = int(truncate * sigma + 0.5)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    def blur(z: np.ndarray) -> np.ndarray:
        return gaussian_filter(z, sigma=sigma, truncate=truncate, mode="reflect")

    ux, uy = blur(x), blur(y)
    vx = blur(x * x) - ux * ux
    vy = blur(y * y) - uy * uy
    vxy = blur(x * y) - ux * uy
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux**2 + uy**2 + c1) * (vx + vy + c2))
    if s.shape[0] > 2 * pad and s.shape[1] > 2 * pad:
        s = s[pad:-pad, pad:-pad]
    return float(s.mean())


def matching_bits(bits, scores) -> int:
    """Number of bits decoded correctly (scores are thresholded at 0.5)."""
    truth = np.asarray(bits).astype(np.uint8).ravel()
    return int(np.sum(as_bits(scores, truth.size) == truth))


def bit_accuracy(bits, scores) -> float:
    """Fraction of bits decoded correctly."""
    truth = np.asarray(bits).ravel()
    return matching_bits(bits, scores) / truth.size


def false_positive_rate(num_bits: int, threshold: int) -> float:
    """Chance that an unwatermarked image matches at least ``threshold`` bits.

    Without a watermark, each decoded bit matches the message with
    probability 1/2, so the number of matches follows Binomial(k, 1/2).
    """
    if threshold <= 0:
        return 1.0
    if threshold > num_bits:
        return 0.0
    tail = sum(comb(num_bits, m) for m in range(threshold, num_bits + 1))
    return float(Fraction(tail, 2**num_bits))


def detection_threshold(num_bits: int, fpr: float = 1e-6) -> int:
    """Smallest number of matching bits ``m`` with ``P[Binomial(k, 1/2) >= m] <= fpr``.

    An image counts as watermarked when at least ``m`` of its ``k`` decoded
    bits match the embedded message. Returns ``num_bits + 1`` when even a
    perfect match is too likely by chance, i.e. the message is too short for
    the requested false-positive rate.
    """
    if not 0.0 < fpr < 1.0:
        raise ValueError("fpr must be strictly between 0 and 1")
    if num_bits < 1:
        raise ValueError("num_bits must be positive")
    target = Fraction(fpr).limit_denominator(10**15)
    total = 2**num_bits
    tail = 0
    for m in range(num_bits, -1, -1):
        tail += comb(num_bits, m)
        if Fraction(tail, total) > target:
            return m + 1
    return 0

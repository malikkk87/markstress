import math

import numpy as np
import pytest

from markstress import as_bits, as_rgb_uint8, bit_accuracy, detection_threshold, false_positive_rate, psnr, ssim


def test_psnr_identical_is_infinite(image):
    assert math.isinf(psnr(image, image))


def test_psnr_known_value():
    a = np.zeros((8, 8, 3), dtype=np.uint8)
    b = np.full((8, 8, 3), 10, dtype=np.uint8)
    assert psnr(a, b) == pytest.approx(10 * math.log10(255**2 / 100))


def test_psnr_shape_mismatch(image):
    with pytest.raises(ValueError):
        psnr(image, image[:-1])


def test_ssim_identical_is_one(image):
    assert ssim(image, image) == pytest.approx(1.0)


def test_ssim_matches_scikit_image(image):
    metrics = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(0)
    noisy = np.clip(image.astype(int) + rng.integers(-20, 21, image.shape), 0, 255).astype(np.uint8)
    expected = metrics.structural_similarity(
        image, noisy, channel_axis=2, gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False, data_range=255,
    )
    assert ssim(image, noisy) == pytest.approx(expected, abs=1e-6)


def test_bit_accuracy_thresholds_scores():
    bits = np.array([1, 0, 1, 0])
    assert bit_accuracy(bits, [0.9, 0.2, 0.6, 0.4]) == 1.0
    assert bit_accuracy(bits, [0.1, 0.2, 0.6, 0.4]) == 0.75


def test_as_bits_rejects_wrong_length_and_nan():
    with pytest.raises(ValueError):
        as_bits([0.1, 0.9], num_bits=3)
    with pytest.raises(ValueError):
        as_bits([0.1, float("nan")])


def test_detection_threshold_known_values():
    # P[Binomial(32, 1/2) >= 30] = 529 / 2^32 = 1.2e-7 <= 1e-6, while >= 29 gives 1.3e-6.
    assert detection_threshold(32, 1e-6) == 30
    assert false_positive_rate(32, 30) == pytest.approx(529 / 2**32)
    assert false_positive_rate(32, 29) > 1e-6


@pytest.mark.parametrize("k", [16, 32, 48, 64, 128, 256])
@pytest.mark.parametrize("fpr", [1e-2, 1e-4, 1e-6, 1e-9])
def test_detection_threshold_is_tight(k, fpr):
    m = detection_threshold(k, fpr)
    if m <= k:
        assert false_positive_rate(k, m) <= fpr
    assert false_positive_rate(k, m - 1) > fpr


def test_detection_threshold_too_short_message():
    assert detection_threshold(8, 1e-6) == 9


def test_as_rgb_uint8_conversions():
    gray = np.zeros((4, 5), dtype=np.uint8)
    assert as_rgb_uint8(gray).shape == (4, 5, 3)
    rgba = np.zeros((4, 5, 4), dtype=np.uint8)
    assert as_rgb_uint8(rgba).shape == (4, 5, 3)
    floats = np.full((4, 5, 3), 0.5)
    assert as_rgb_uint8(floats).max() == 128
    with pytest.raises(ValueError):
        as_rgb_uint8(np.zeros((4, 5, 2)))

import numpy as np
import pytest

from markstress import get_suite, list_suites
from markstress.attacks import IMAGE_SUITES
from markstress.attacks.image import center_crop, gaussian_noise, jpeg, resize, rotate


@pytest.mark.parametrize("suite", IMAGE_SUITES)
def test_image_suites_return_rgb_uint8(suite, image):
    for attack in get_suite(suite):
        out = attack(image)
        assert out.dtype == np.uint8, attack.label
        assert out.ndim == 3 and out.shape[2] == 3, attack.label


def test_suite_labels_are_unique():
    for name, labels in list_suites().items():
        assert len(labels) == len(set(labels)), name


def test_unknown_suite():
    with pytest.raises(KeyError):
        get_suite("nope")


def test_no_attack_is_identity(image):
    out = get_suite("none")[0](image)
    assert np.array_equal(out, image)
    assert out is not image


def test_jpeg_changes_pixels(image):
    assert not np.array_equal(jpeg(50)(image), image)


def test_resize_and_crop_shapes(image):
    h, w = image.shape[:2]
    assert resize(0.5)(image).shape[:2] == (round(h * 0.5), round(w * 0.5))
    assert resize(0.5, restore=True)(image).shape == image.shape
    assert center_crop(0.5)(image).shape[:2] == (round(h * 0.5), round(w * 0.5))


def test_rotation_keeps_size(image):
    assert rotate(10)(image).shape == image.shape


def test_noise_is_reproducible(image):
    assert np.array_equal(gaussian_noise(10)(image), gaussian_noise(10)(image))

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter


def make_image(seed: int, height: int, width: int) -> np.ndarray:
    """A smooth, textured synthetic photo-like image (no external data needed)."""
    rng = np.random.default_rng(seed)
    coarse = gaussian_filter(rng.normal(size=(height, width, 3)), sigma=(8, 8, 0))
    coarse = (coarse - coarse.min()) / (np.ptp(coarse) + 1e-9)
    fine = gaussian_filter(rng.normal(size=(height, width, 3)), sigma=(1.2, 1.2, 0))
    ramp = np.linspace(0.0, 1.0, width)[None, :, None] * np.array([0.25, 0.1, 0.35])
    img = 0.7 * coarse + 0.25 * ramp + 0.08 * fine
    img = (img - img.min()) / (np.ptp(img) + 1e-9)
    return np.round(img * 220 + 15).astype(np.uint8)


@pytest.fixture(scope="session")
def images():
    return [
        ("square", make_image(1, 256, 256)),
        ("landscape", make_image(2, 300, 451)),
        ("portrait", make_image(3, 420, 280)),
    ]


@pytest.fixture(scope="session")
def image(images):
    return images[1][1]

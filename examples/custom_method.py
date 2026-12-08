"""Plug your own method into markstress: a least-significant-bit (LSB) watermark.

LSB embedding hides the message in the last bit of the blue channel. It is
invisible (PSNR above 50 dB) and decodes perfectly when nothing happens to
the image, but almost any edit erases it. Benchmark it against the DCT-QIM
baseline to see the difference:

    markstress images --samples --method dct-qim --method examples/custom_method.py:LSBWatermark

Any class works the same way: subclass ``ImageWatermarker`` and implement
``embed`` and ``extract``.
"""

import numpy as np

from markstress import ImageWatermarker, as_rgb_uint8


class LSBWatermark(ImageWatermarker):
    name = "lsb"

    def __init__(self, num_bits: int = 32):
        self.num_bits = num_bits

    def _bit_of_each_pixel(self, height: int, width: int) -> np.ndarray:
        # Pixel n (in reading order) carries bit n mod k, so every bit is repeated all over the image.
        return np.arange(height * width).reshape(height, width) % self.num_bits

    def embed(self, image, bits):
        img = as_rgb_uint8(image).copy()
        bits = np.asarray(bits, dtype=np.uint8)
        which = self._bit_of_each_pixel(*img.shape[:2])
        img[..., 2] = (img[..., 2] & 0xFE) | bits[which]
        return img

    def extract(self, image):
        img = as_rgb_uint8(image)
        which = self._bit_of_each_pixel(*img.shape[:2]).ravel()
        lsb = (img[..., 2] & 1).ravel().astype(np.float64)
        # Share of pixels voting 1 for each bit: a soft score in [0, 1].
        return np.bincount(which, weights=lsb, minlength=self.num_bits) / np.bincount(which, minlength=self.num_bits)

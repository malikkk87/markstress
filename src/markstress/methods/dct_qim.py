"""A classical blind watermark: dithered QIM on mid-frequency DCT coefficients.

How it works
------------
1. The luminance is resized to a fixed working resolution (256 x 256 by
   default). Working at a fixed resolution makes the watermark survive
   resizing, and lets the decoder handle images of any size.
2. The working image is split into 8 x 8 blocks. Two mid-frequency DCT
   coefficients per block carry the message: each bit is spread over many
   coefficients chosen by a secret key, and each coefficient is quantised
   onto the lattice of its bit (dithered quantisation index modulation).
3. The change made at the working resolution is upscaled and added to the
   original luminance, so the colours and the full resolution are kept.

Decoding resizes the luminance the same way and measures, for every
coefficient, how close it sits to the lattice of a 0 or of a 1; the votes
of all coefficients of a bit are averaged into a soft score.

This is a teaching baseline with well-known weaknesses: QIM breaks when
the contrast or brightness is scaled, and the fixed block grid breaks under
cropping and rotation. A robustness benchmark should reveal exactly that.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn

from ..base import ImageWatermarker, as_rgb_uint8

__all__ = ["DCTQIM"]

_BLOCK = 8


class DCTQIM(ImageWatermarker):
    """Dithered QIM in the block DCT of the luminance, at a fixed working resolution.

    Parameters
    ----------
    num_bits:
        Message length.
    step:
        Quantisation step. Larger steps are more robust and more visible.
    key:
        Secret key that chooses which coefficients carry each bit, and the dithers.
    work_size:
        Side of the square working resolution (a multiple of 8).
    coeffs:
        Positions ``(row, col)`` of the DCT coefficients used in each 8 x 8 block.
    """

    def __init__(
        self,
        num_bits: int = 32,
        step: float = 24.0,
        key: int = 2026,
        work_size: int = 256,
        coeffs: tuple[tuple[int, int], ...] = ((1, 2), (2, 1)),
        name: str = "dct-qim",
    ) -> None:
        if work_size % _BLOCK:
            raise ValueError("work_size must be a multiple of 8")
        n_slots = (work_size // _BLOCK) ** 2 * len(coeffs)
        if num_bits < 1 or num_bits > n_slots:
            raise ValueError(f"num_bits must be between 1 and {n_slots}")
        self.num_bits = int(num_bits)
        self.step = float(step)
        self.key = int(key)
        self.work_size = int(work_size)
        self.coeffs = tuple((int(r), int(c)) for r, c in coeffs)
        self.name = name

        rng = np.random.default_rng(self.key)
        order = rng.permutation(n_slots)
        self._slot_bit = np.empty(n_slots, dtype=np.int64)
        self._slot_bit[order] = np.arange(n_slots) % self.num_bits
        self._dither = rng.uniform(0.0, self.step, size=n_slots)
        self._rows = np.array([r for r, _ in self.coeffs])
        self._cols = np.array([c for _, c in self.coeffs])

    def describe(self) -> dict:
        return {
            "name": self.name,
            "num_bits": self.num_bits,
            "step": self.step,
            "work_size": self.work_size,
            "coeffs": [list(c) for c in self.coeffs],
        }

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _luma(img: np.ndarray) -> np.ndarray:
        rgb = img.astype(np.float64)
        return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    @staticmethod
    def _resize(plane: np.ndarray, width: int, height: int) -> np.ndarray:
        pil = Image.fromarray(plane.astype(np.float32))
        return np.asarray(pil.resize((width, height), Image.Resampling.BICUBIC), dtype=np.float64)

    def _block_dct(self, plane: np.ndarray) -> np.ndarray:
        n = self.work_size // _BLOCK
        blocks = plane.reshape(n, _BLOCK, n, _BLOCK).transpose(0, 2, 1, 3).reshape(-1, _BLOCK, _BLOCK)
        return dctn(blocks, axes=(1, 2), norm="ortho")

    def _block_idct(self, coefs: np.ndarray) -> np.ndarray:
        n = self.work_size // _BLOCK
        blocks = idctn(coefs, axes=(1, 2), norm="ortho")
        return blocks.reshape(n, n, _BLOCK, _BLOCK).transpose(0, 2, 1, 3).reshape(self.work_size, self.work_size)

    def _carriers(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        work = self._resize(self._luma(img), self.work_size, self.work_size)
        coefs = self._block_dct(work)
        return work, coefs

    # -- interface ---------------------------------------------------------
    def embed(self, image: np.ndarray, bits: np.ndarray) -> np.ndarray:
        img = as_rgb_uint8(image)
        bits = np.asarray(bits).astype(np.int64).ravel()
        if bits.size != self.num_bits:
            raise ValueError(f"expected {self.num_bits} bits, got {bits.size}")
        work, coefs = self._carriers(img)
        x = coefs[:, self._rows, self._cols].reshape(-1)
        offset = self._dither + bits[self._slot_bit] * (self.step / 2.0)
        q = self.step * np.round((x - offset) / self.step) + offset
        coefs[:, self._rows, self._cols] = q.reshape(coefs.shape[0], len(self.coeffs))
        residual_work = self._block_idct(coefs) - work
        h, w = img.shape[:2]
        residual = self._resize(residual_work, w, h)
        out = img.astype(np.float64) + residual[..., None]
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def extract(self, image: np.ndarray) -> np.ndarray:
        img = as_rgb_uint8(image)
        _, coefs = self._carriers(img)
        x = coefs[:, self._rows, self._cols].reshape(-1)
        phase = ((x - self._dither) / self.step) % 1.0  # 0 on the lattice of a 0, 0.5 on the lattice of a 1
        votes = np.cos(2.0 * np.pi * phase)  # +1 for a 0, -1 for a 1
        total = np.bincount(self._slot_bit, weights=votes, minlength=self.num_bits)
        count = np.bincount(self._slot_bit, minlength=self.num_bits)
        return (1.0 - total / count) / 2.0

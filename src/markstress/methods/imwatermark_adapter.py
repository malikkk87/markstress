"""Adapter for the open-source ``invisible-watermark`` package (``pip install invisible-watermark``).

Its ``dwtDct`` method is the watermark added by the Stable Diffusion XL
reference pipelines (Stability AI's ``generative-models`` and Hugging Face
``diffusers``), which embed a fixed 48-bit message.
"""

from __future__ import annotations

import importlib.util
import sys
import types

import numpy as np

from ..base import ImageWatermarker, as_rgb_uint8

__all__ = ["InvisibleWatermark", "imwatermark_available"]


def _import_imwatermark():
    """Import ``imwatermark``, even when PyTorch is not installed.

    The package imports PyTorch at load time for its ``rivaGan`` method
    only. The DWT-DCT methods do not need it, so a stand-in module is
    registered for ``rivaGan`` when PyTorch is missing.
    """
    if importlib.util.find_spec("torch") is None:
        if "imwatermark.rivaGan" not in sys.modules:
            stub = types.ModuleType("imwatermark.rivaGan")

            class RivaWatermark:  # pragma: no cover - only reached for rivaGan
                def __init__(self, *args, **kwargs):
                    raise ImportError("the rivaGan method of invisible-watermark needs PyTorch")

            stub.RivaWatermark = RivaWatermark
            sys.modules["imwatermark.rivaGan"] = stub
    try:
        from imwatermark import WatermarkDecoder, WatermarkEncoder
    except ImportError as exc:
        raise ImportError(
            "invisible-watermark is not installed. Install it with: pip install 'markstress[imwatermark]'"
        ) from exc
    return WatermarkEncoder, WatermarkDecoder


def imwatermark_available() -> bool:
    try:
        _import_imwatermark()
    except ImportError:
        return False
    return True


class InvisibleWatermark(ImageWatermarker):
    """``invisible-watermark`` with the ``dwtDct`` or ``dwtDctSvd`` method.

    The package refuses images smaller than 256 x 256 pixels in area; the
    benchmark records those cases as decoding failures.
    """

    def __init__(self, method: str = "dwtDct", num_bits: int = 48, name: str | None = None) -> None:
        if method not in ("dwtDct", "dwtDctSvd"):
            raise ValueError("method must be 'dwtDct' or 'dwtDctSvd'")
        self._encoder_cls, self._decoder_cls = _import_imwatermark()
        self.method = method
        self.num_bits = int(num_bits)
        self.name = name or f"imwatermark-{method.lower()}"

    def describe(self) -> dict:
        return {"name": self.name, "num_bits": self.num_bits, "method": self.method}

    def embed(self, image: np.ndarray, bits: np.ndarray) -> np.ndarray:
        img = as_rgb_uint8(image)
        bits = [int(b) for b in np.asarray(bits).ravel()]
        if len(bits) != self.num_bits:
            raise ValueError(f"expected {self.num_bits} bits, got {len(bits)}")
        encoder = self._encoder_cls()
        encoder.set_watermark("bits", bits)
        bgr = np.ascontiguousarray(img[:, :, ::-1])
        out = encoder.encode(bgr, self.method)
        return as_rgb_uint8(np.asarray(out)[:, :, ::-1])

    def extract(self, image: np.ndarray) -> np.ndarray:
        img = as_rgb_uint8(image)
        decoder = self._decoder_cls("bits", self.num_bits)
        bgr = np.ascontiguousarray(img[:, :, ::-1])
        return np.asarray(decoder.decode(bgr, self.method), dtype=np.float64)

"""Template: benchmark a PyTorch encoder/decoder watermarking model (HiDDeN-style, invertible networks, ...).

Fill in ``load_models()`` with your own networks, then run:

    markstress images --images path/to/images --method examples/torch_model_adapter.py:MyModel

Assumptions (adapt them to your model):

* ``encoder(images, messages)`` takes images in [-1, 1] of shape (B, 3, S, S)
  and messages of shape (B, k) with 0/1 floats, and returns watermarked
  images of the same shape;
* ``decoder(images)`` returns one value per bit, shape (B, k). Set
  ``decoder_output`` to "logits" (default), "prob" (values in [0, 1]) or
  "pm1" (values in [-1, 1]).

The adapter works at any image size: the encoder runs at the model
resolution ``S`` and only the watermark residual is upscaled back to the
original size, so high-resolution images keep their detail. The decoder
sees the (attacked) image resized to ``S``.
"""

import numpy as np
import torch
import torch.nn.functional as F

from markstress import ImageWatermarker, as_rgb_uint8


class TorchModelWatermark(ImageWatermarker):
    def __init__(self, encoder, decoder, num_bits, image_size=256, decoder_output="logits",
                 device=None, name="torch-model"):
        if decoder_output not in ("logits", "prob", "pm1"):
            raise ValueError("decoder_output must be 'logits', 'prob' or 'pm1'")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = encoder.eval().to(self.device)
        self.decoder = decoder.eval().to(self.device)
        self.num_bits = int(num_bits)
        self.image_size = int(image_size)
        self.decoder_output = decoder_output
        self.name = name

    def describe(self):
        return {"name": self.name, "num_bits": self.num_bits, "image_size": self.image_size}

    def _to_tensor(self, image):
        x = torch.from_numpy(as_rgb_uint8(image)).to(self.device)
        return x.permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0

    @staticmethod
    def _resize(x, height, width):
        return F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False, antialias=True)

    @torch.no_grad()
    def embed(self, image, bits):
        x = self._to_tensor(image)
        height, width = x.shape[-2:]
        small = self._resize(x, self.image_size, self.image_size)
        message = torch.as_tensor(np.asarray(bits), dtype=torch.float32, device=self.device).unsqueeze(0)
        residual = self.encoder(small, message) - small
        marked = (x + self._resize(residual, height, width)).clamp(-1.0, 1.0)
        out = (marked[0].permute(1, 2, 0) + 1.0) * 127.5
        return out.round().clamp(0, 255).to(torch.uint8).cpu().numpy()

    @torch.no_grad()
    def extract(self, image):
        x = self._resize(self._to_tensor(image), self.image_size, self.image_size)
        out = self.decoder(x)[0].float()
        if self.decoder_output == "logits":
            out = torch.sigmoid(out)
        elif self.decoder_output == "pm1":
            out = (out + 1.0) / 2.0
        return out.clamp(0.0, 1.0).cpu().numpy()


def load_models():
    """Return ``(encoder, decoder, num_bits, image_size)`` for your trained model."""
    raise NotImplementedError(
        "Edit load_models() in examples/torch_model_adapter.py to build your networks and load their weights."
    )


class MyModel(TorchModelWatermark):
    """The class to pass to --method. It loads the networks defined in load_models()."""

    def __init__(self):
        encoder, decoder, num_bits, image_size = load_models()
        super().__init__(encoder, decoder, num_bits=num_bits, image_size=image_size, name="my-model")

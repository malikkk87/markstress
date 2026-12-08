"""Video helpers: ffmpeg input/output, synthetic test clips, and a frame-wise wrapper."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

from .base import ImageWatermarker, VideoWatermarker, as_rgb_uint8

__all__ = [
    "find_ffmpeg",
    "encode_decode",
    "read_video",
    "write_video",
    "synthetic_clip",
    "FrameWiseVideoWatermarker",
    "as_video_method",
]


def find_ffmpeg() -> str:
    """Path of an ffmpeg executable (system ffmpeg first, then ``imageio-ffmpeg``)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on the machine
        raise RuntimeError(
            "ffmpeg was not found. Install it (for example 'apt install ffmpeg' or "
            "'conda install ffmpeg') or run 'pip install imageio-ffmpeg'."
        ) from exc


def _run(cmd: list[str], data: bytes | None = None) -> bytes:
    proc = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        message = proc.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError("ffmpeg failed: " + (message[-1] if message else f"exit code {proc.returncode}"))
    return proc.stdout


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def _even_crop(frames: np.ndarray) -> np.ndarray:
    h, w = frames.shape[1:3]
    return frames[:, : h - h % 2, : w - w % 2]


def _decode_raw(path: str, width: int, height: int, extra: list[str] | None = None) -> np.ndarray:
    cmd = [find_ffmpeg(), "-v", "error", "-i", path, *(extra or []), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = _run(cmd)
    frame_size = width * height * 3
    if len(raw) < frame_size:
        raise RuntimeError("ffmpeg decoded no frames")
    count = len(raw) // frame_size
    return np.frombuffer(raw[: count * frame_size], dtype=np.uint8).reshape(count, height, width, 3).copy()


def encode_decode(
    frames: np.ndarray,
    fps: float,
    codec: str = "libx264",
    crf: int = 23,
    preset: str = "medium",
    scale: float | None = None,
) -> np.ndarray:
    """Encode ``frames`` with ffmpeg (yuv420p, constant-quality CRF) and decode them back.

    ``codec`` is any ffmpeg video encoder that accepts ``-crf`` (``libx264``,
    ``libx265``, ``libvpx-vp9``, ...). Frames are cropped to even sizes, as
    4:2:0 chroma subsampling requires. With ``scale``, the video is resized
    before encoding and the decoded frames keep the smaller size.
    """
    frames = _even_crop(np.ascontiguousarray(frames, dtype=np.uint8))
    count, height, width = frames.shape[:3]
    out_w, out_h = (width, height) if scale is None else (_even(width * scale), _even(height * scale))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "clip.mkv")
        cmd = [
            find_ffmpeg(), "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
        ]
        if scale is not None:
            cmd += ["-vf", f"scale={out_w}:{out_h}:flags=bicubic"]
        cmd += ["-c:v", codec, "-crf", str(int(crf)), "-pix_fmt", "yuv420p"]
        if codec in ("libx264", "libx265"):
            cmd += ["-preset", preset]
        if codec == "libx265":
            cmd += ["-x265-params", "log-level=error"]
        if codec.startswith("libvpx"):
            cmd += ["-b:v", "0"]
        cmd.append(path)
        _run(cmd, frames.tobytes())
        decoded = _decode_raw(path, out_w, out_h)
    return decoded[:count]


def _probe(path: str) -> tuple[int, int, float]:
    proc = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    info = proc.stderr.decode(errors="replace")
    video_lines = [line for line in info.splitlines() if "Video:" in line]
    if not video_lines:
        raise RuntimeError(f"no video stream found in {path}")
    line = video_lines[0]
    size = re.search(r"[ ,](\d{2,5})x(\d{2,5})[ ,\[]", line + " ")
    fps = re.search(r"(\d+(?:\.\d+)?) fps", line) or re.search(r"(\d+(?:\.\d+)?) tbr", line)
    if not size:
        raise RuntimeError(f"could not read the frame size of {path}")
    return int(size.group(1)), int(size.group(2)), float(fps.group(1)) if fps else 25.0


def read_video(path: str, max_frames: int | None = None, max_side: int | None = None) -> tuple[np.ndarray, float]:
    """Decode a video file into RGB frames ``(T, H, W, 3)`` and return them with the frame rate."""
    path = os.fspath(path)
    width, height, fps = _probe(path)
    extra: list[str] = []
    if max_side and max(width, height) > max_side:
        ratio = max_side / max(width, height)
        width, height = _even(width * ratio), _even(height * ratio)
        extra += ["-vf", f"scale={width}:{height}:flags=lanczos"]
    if max_frames:
        extra += ["-frames:v", str(int(max_frames))]
    return _decode_raw(path, width, height, extra), fps


def write_video(path: str, frames: np.ndarray, fps: float, crf: int = 18, codec: str = "libx264") -> None:
    """Write RGB frames to a video file (H.264, near-transparent quality by default)."""
    frames = _even_crop(np.ascontiguousarray(frames, dtype=np.uint8))
    count, height, width = frames.shape[:3]
    cmd = [
        find_ffmpeg(), "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
        "-c:v", codec, "-crf", str(int(crf)), "-pix_fmt", "yuv420p", os.fspath(path),
    ]
    _run(cmd, frames.tobytes())


def synthetic_clip(
    image: np.ndarray, num_frames: int = 48, size: tuple[int, int] = (384, 256), zoom: float = 1.25
) -> np.ndarray:
    """Make a short test clip from a still image with a slow pan and zoom (a "Ken Burns" move).

    ``size`` is ``(width, height)`` of the output frames.
    """
    pil = Image.fromarray(as_rgb_uint8(image))
    src_w, src_h = pil.size
    out_w, out_h = size
    aspect = out_w / out_h
    base_w = min(src_w, src_h * aspect)
    base_h = base_w / aspect
    frames = []
    for t in range(num_frames):
        a = t / max(1, num_frames - 1)
        z = 1.0 + (zoom - 1.0) * a
        crop_w, crop_h = base_w / z, base_h / z
        cx = crop_w / 2 + (src_w - crop_w) * (0.25 + 0.5 * a)
        cy = src_h / 2
        box = (cx - crop_w / 2, cy - crop_h / 2, cx + crop_w / 2, cy + crop_h / 2)
        frames.append(np.array(pil.resize((out_w, out_h), Image.Resampling.BICUBIC, box=box), dtype=np.uint8))
    return np.stack(frames)


class FrameWiseVideoWatermarker(VideoWatermarker):
    """Turn an image method into a video method.

    The same message is embedded in every frame. At decoding time the bit
    scores of all frames are averaged (or their median is taken), so the
    message survives dropped frames and per-frame compression noise.
    """

    def __init__(self, image_method: ImageWatermarker, aggregate: str = "mean") -> None:
        if aggregate not in ("mean", "median"):
            raise ValueError("aggregate must be 'mean' or 'median'")
        self.image_method = image_method
        self.aggregate = aggregate
        self.num_bits = image_method.num_bits
        self.name = f"{image_method.name} (frame-wise)"

    def describe(self) -> dict:
        return {
            "name": self.name,
            "num_bits": self.num_bits,
            "aggregate": self.aggregate,
            "frame_method": self.image_method.describe(),
        }

    def embed(self, frames: np.ndarray, bits: np.ndarray) -> np.ndarray:
        return np.stack([as_rgb_uint8(self.image_method.embed(frame, bits)) for frame in frames])

    def extract(self, frames: np.ndarray) -> np.ndarray:
        scores, last_error = [], None
        for frame in frames:
            try:
                scores.append(np.asarray(self.image_method.extract(frame), dtype=np.float64).ravel())
            except Exception as exc:  # a frame the image method cannot read
                last_error = exc
        if not scores:
            raise RuntimeError(f"no frame could be decoded ({last_error})")
        stacked = np.stack(scores)
        return np.median(stacked, axis=0) if self.aggregate == "median" else stacked.mean(axis=0)


def as_video_method(method: ImageWatermarker | VideoWatermarker) -> VideoWatermarker:
    """Return ``method`` unchanged if it handles videos, else wrap it frame by frame."""
    if isinstance(method, VideoWatermarker):
        return method
    if isinstance(method, ImageWatermarker):
        return FrameWiseVideoWatermarker(method)
    raise TypeError(f"not a watermarking method: {method!r}")

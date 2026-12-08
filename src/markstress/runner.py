"""Run a robustness benchmark: embed, attack, decode, measure."""

from __future__ import annotations

import datetime as _dt
import platform
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from ._version import __version__
from .attacks import Attack, get_suite
from .base import ImageWatermarker, VideoWatermarker, as_bits, as_rgb_uint8
from .metrics import detection_threshold, false_positive_rate, psnr, ssim
from .video import as_video_method

__all__ = ["BenchmarkResult", "run_image_benchmark", "run_video_benchmark"]

DEFAULT_IMAGE_EXAMPLES = (
    "JPEG q=50",
    "Resize ×0.5",
    "Crop 70%",
    "Rotation 5°",
    "Gaussian noise σ=10",
    "Resize ×0.75 + JPEG q=75",
)
DEFAULT_VIDEO_EXAMPLES = (
    "H.264 CRF 28",
    "H.264 CRF 38",
    "Downscale ×0.5 + H.264 CRF 23",
    "Frame drop (1 of 2 kept)",
)

Logger = Callable[[str], None]


@dataclass
class BenchmarkResult:
    """Everything measured during a benchmark run.

    ``records`` holds one row per (method, item, message, attack);
    ``quality`` one row per (method, item, message); ``false_positives``
    one row per (method, item) decoded *without* a watermark.
    """

    kind: str
    suite: str
    settings: dict
    methods: list[dict]
    attacks: list[dict]
    records: list[dict] = field(default_factory=list)
    quality: list[dict] = field(default_factory=list)
    false_positives: list[dict] = field(default_factory=list)
    examples: dict = field(default_factory=dict)

    @property
    def method_names(self) -> list[str]:
        return [m["name"] for m in self.methods]

    def summary(self) -> list[dict]:
        """Aggregate the records per (method, attack)."""
        grouped: dict[tuple[str, str], list[dict]] = {}
        for rec in self.records:
            grouped.setdefault((rec["method"], rec["attack"]), []).append(rec)
        rows = []
        for method in self.methods:
            for attack in self.attacks:
                recs = grouped.get((method["name"], attack["label"]))
                if not recs:
                    continue
                acc = np.array([r["bit_acc"] for r in recs], dtype=np.float64)
                det = np.array([r["detected"] for r in recs], dtype=np.float64)
                rows.append(
                    {
                        "method": method["name"],
                        "family": attack["family"],
                        "level": attack["level"],
                        "attack": attack["label"],
                        "n": len(recs),
                        "bit_acc_mean": float(acc.mean()),
                        "bit_acc_std": float(acc.std()),
                        "detection_rate": float(det.mean()),
                        "errors": sum(1 for r in recs if r["error"]),
                    }
                )
        return rows

    def quality_summary(self) -> list[dict]:
        """Imperceptibility, speed and clean decoding per method."""
        rows = []
        for method in self.methods:
            name = method["name"]
            quality = [q for q in self.quality if q["method"] == name]
            psnrs = np.array([q["psnr"] for q in quality], dtype=np.float64)
            finite = psnrs[np.isfinite(psnrs)]
            clean = [r for r in self.records if r["method"] == name and r["family"] == "No attack"]
            extract_ms = [r["extract_ms"] for r in self.records if r["method"] == name and r["extract_ms"] is not None]
            fps = [f for f in self.false_positives if f["method"] == name]
            rows.append(
                {
                    "method": name,
                    "num_bits": method["num_bits"],
                    "threshold": method["threshold"],
                    "psnr_mean": float(finite.mean()) if finite.size else float("inf"),
                    "psnr_min": float(finite.min()) if finite.size else float("inf"),
                    "ssim_mean": float(np.mean([q["ssim"] for q in quality])) if quality else float("nan"),
                    "ssim_min": float(np.min([q["ssim"] for q in quality])) if quality else float("nan"),
                    "embed_ms": float(np.mean([q["embed_ms"] for q in quality])) if quality else float("nan"),
                    "extract_ms": float(np.mean(extract_ms)) if extract_ms else float("nan"),
                    "clean_bit_acc": float(np.mean([r["bit_acc"] for r in clean])) if clean else float("nan"),
                    "clean_detection": float(np.mean([r["detected"] for r in clean])) if clean else float("nan"),
                    "false_alarms": int(sum(f["detected"] for f in fps)),
                    "false_alarm_trials": len(fps),
                    "unmarked_bit_acc": float(np.mean([f["bit_acc"] for f in fps])) if fps else float("nan"),
                }
            )
        return rows

    def to_dict(self) -> dict:
        """JSON-friendly summary (without the raw images)."""
        return {
            "kind": self.kind,
            "suite": self.suite,
            "settings": self.settings,
            "methods": self.methods,
            "attacks": self.attacks,
            "quality": self.quality_summary(),
            "summary": self.summary(),
        }


def _unique_names(methods: Sequence) -> list[str]:
    seen: dict[str, int] = {}
    names = []
    for method in methods:
        base = getattr(method, "name", type(method).__name__)
        seen[base] = seen.get(base, 0) + 1
        names.append(base if seen[base] == 1 else f"{base} #{seen[base]}")
    return names


def _middle(frames: np.ndarray) -> np.ndarray:
    return frames[len(frames) // 2]


def _quality(kind: str, original: np.ndarray, marked: np.ndarray) -> tuple[float, float]:
    if kind == "image":
        return psnr(original, marked), ssim(original, marked)
    picks = np.unique(np.linspace(0, len(original) - 1, num=min(len(original), 12)).round().astype(int))
    return psnr(original, marked), float(np.mean([ssim(original[i], marked[i]) for i in picks]))


def _benchmark(
    kind: str,
    methods: Sequence,
    items: Sequence[tuple],
    attacks: Sequence[Attack],
    suite: str,
    repeats: int,
    seed: int,
    fpr: float,
    example_labels: Sequence[str],
    log: Logger | None,
) -> BenchmarkResult:
    if not methods:
        raise ValueError("no method to benchmark")
    if not items:
        raise ValueError("nothing to benchmark: no image or video was given")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    names = _unique_names(methods)
    attacks = list(attacks)
    labels = [a.label for a in attacks]
    if len(set(labels)) != len(labels):
        raise ValueError("attack labels must be unique")
    wanted = [label for label in example_labels if label in labels]
    if not wanted:
        wanted = [a.label for a in attacks if a.family != "No attack"][:6]

    method_meta = []
    for method, name in zip(methods, names):
        k = int(method.num_bits)
        threshold = detection_threshold(k, fpr)
        method_meta.append(
            {
                "name": name,
                "num_bits": k,
                "threshold": threshold,
                "threshold_fpr": false_positive_rate(k, threshold),
                "fpr_reachable": threshold <= k,
                "params": method.describe(),
            }
        )

    result = BenchmarkResult(
        kind=kind,
        suite=suite,
        settings={
            "markstress_version": __version__,
            "kind": kind,
            "suite": suite,
            "items": [item[0] for item in items],
            "item_shapes": [list(item[1].shape) for item in items],
            "repeats": repeats,
            "seed": seed,
            "fpr": fpr,
            "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "python": platform.python_version(),
        },
        methods=method_meta,
        attacks=[{"family": a.family, "level": a.level, "label": a.label, "axis_label": a.axis_label} for a in attacks],
    )

    for mi, (method, meta) in enumerate(zip(methods, method_meta)):
        name, k, threshold = meta["name"], meta["num_bits"], meta["threshold"]
        for ii, item in enumerate(items):
            item_id, content = item[0], item[1]
            fps = item[2] if kind == "video" else None
            if log:
                log(f"[{name}] {ii + 1}/{len(items)} {item_id}")

            # False-alarm check: decode content that carries no watermark.
            rng = np.random.default_rng([seed, mi, ii, 99991])
            unmarked_bits = rng.integers(0, 2, size=k, dtype=np.uint8)
            try:
                matches = int(np.sum(as_bits(method.extract(content), k) == unmarked_bits))
                result.false_positives.append(
                    {"method": name, "item": item_id, "matches": matches, "bit_acc": matches / k,
                     "detected": matches >= threshold, "error": None}
                )
            except Exception as exc:
                result.false_positives.append(
                    {"method": name, "item": item_id, "matches": None, "bit_acc": 0.5,
                     "detected": False, "error": f"{type(exc).__name__}: {exc}"}
                )

            for rep in range(repeats):
                rng = np.random.default_rng([seed, mi, ii, rep])
                bits = rng.integers(0, 2, size=k, dtype=np.uint8)
                start = time.perf_counter()
                marked = method.embed(content, bits)
                embed_ms = (time.perf_counter() - start) * 1000.0
                marked = as_rgb_uint8(marked) if kind == "image" else np.asarray(marked, dtype=np.uint8)
                if marked.shape != content.shape:
                    raise ValueError(f"{name}: embed() changed the shape from {content.shape} to {marked.shape}")
                p, s = _quality(kind, content, marked)
                result.quality.append(
                    {"method": name, "item": item_id, "repeat": rep, "psnr": p, "ssim": s, "embed_ms": embed_ms}
                )
                keep_examples = ii == 0 and rep == 0
                if keep_examples:
                    result.examples[name] = {
                        "item": item_id,
                        "original": content if kind == "image" else _middle(content),
                        "marked": marked if kind == "image" else _middle(marked),
                        "attacked": [],
                    }

                for attack in attacks:
                    error, extract_ms, attacked = None, None, None
                    try:
                        attacked = attack(marked) if kind == "image" else attack(marked, fps)
                        attacked = as_rgb_uint8(attacked) if kind == "image" else np.asarray(attacked, dtype=np.uint8)
                        start = time.perf_counter()
                        scores = method.extract(attacked)
                        extract_ms = (time.perf_counter() - start) * 1000.0
                        matches = int(np.sum(as_bits(scores, k) == bits))
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        matches = None
                    bit_acc = 0.5 if matches is None else matches / k
                    detected = matches is not None and matches >= threshold
                    result.records.append(
                        {
                            "method": name,
                            "item": item_id,
                            "repeat": rep,
                            "family": attack.family,
                            "level": attack.level,
                            "attack": attack.label,
                            "num_bits": k,
                            "matches": matches,
                            "bit_acc": bit_acc,
                            "detected": bool(detected),
                            "extract_ms": extract_ms,
                            "error": error,
                        }
                    )
                    if keep_examples and attack.label in wanted and attacked is not None:
                        result.examples[name]["attacked"].append(
                            {
                                "label": attack.label,
                                "image": attacked if kind == "image" else _middle(attacked),
                                "bit_acc": bit_acc,
                                "detected": bool(detected),
                            }
                        )
    return result


def run_image_benchmark(
    methods: Sequence[ImageWatermarker],
    images: Sequence[tuple[str, np.ndarray]],
    attacks: Sequence[Attack] | None = None,
    suite: str = "standard",
    repeats: int = 1,
    seed: int = 0,
    fpr: float = 1e-6,
    example_labels: Sequence[str] = DEFAULT_IMAGE_EXAMPLES,
    log: Logger | None = None,
) -> BenchmarkResult:
    """Benchmark image watermarking methods.

    ``images`` is a list of ``(name, RGB uint8 array)`` pairs. Each image is
    watermarked ``repeats`` times with random messages, then every attack is
    applied and the message decoded. ``attacks`` defaults to the ``suite``.
    """
    for method in methods:
        if not isinstance(method, ImageWatermarker):
            raise TypeError(f"{method!r} is not an ImageWatermarker")
    attack_list = list(attacks) if attacks is not None else get_suite(suite)
    if any(a.kind != "image" for a in attack_list):
        raise ValueError("video attacks cannot be used in an image benchmark")
    items = [(name, as_rgb_uint8(img)) for name, img in images]
    suite_name = suite if attacks is None else "custom"
    return _benchmark("image", list(methods), items, attack_list, suite_name, repeats, seed, fpr, example_labels, log)


def run_video_benchmark(
    methods: Sequence[ImageWatermarker | VideoWatermarker],
    videos: Sequence[tuple[str, np.ndarray, float]],
    attacks: Sequence[Attack] | None = None,
    suite: str = "video",
    repeats: int = 1,
    seed: int = 0,
    fpr: float = 1e-6,
    example_labels: Sequence[str] = DEFAULT_VIDEO_EXAMPLES,
    log: Logger | None = None,
) -> BenchmarkResult:
    """Benchmark video watermarking methods.

    ``videos`` is a list of ``(name, frames, fps)`` with RGB ``uint8`` frames
    of shape ``(T, H, W, 3)``. Image methods are applied frame by frame
    (see :class:`markstress.video.FrameWiseVideoWatermarker`).
    """
    video_methods = [as_video_method(m) for m in methods]
    attack_list = list(attacks) if attacks is not None else get_suite(suite)
    if any(a.kind != "video" for a in attack_list):
        raise ValueError("image attacks cannot be used in a video benchmark; wrap them with attacks.video.per_frame")
    items = []
    for name, frames, fps in videos:
        frames = np.asarray(frames, dtype=np.uint8)
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"{name}: expected frames of shape (T, H, W, 3), got {frames.shape}")
        items.append((name, np.ascontiguousarray(frames), float(fps)))
    suite_name = suite if attacks is None else "custom"
    return _benchmark("video", video_methods, items, attack_list, suite_name, repeats, seed, fpr, example_labels, log)

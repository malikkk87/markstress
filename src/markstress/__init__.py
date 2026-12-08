"""markstress: stress-test image and video watermarks and get a clear robustness report.

Quick start::

    from markstress import get_method, get_suite, run_image_benchmark, sample_images, write_report

    result = run_image_benchmark([get_method("dct-qim")], sample_images(), get_suite("standard"))
    write_report(result, "markstress-report")
"""

from ._version import __version__
from .attacks import Attack, get_suite, list_suites
from .base import ImageWatermarker, VideoWatermarker, as_bits, as_rgb_uint8
from .io import load_images, sample_images
from .methods import get_method, list_methods, load_method
from .metrics import bit_accuracy, detection_threshold, false_positive_rate, psnr, ssim
from .report import write_report
from .runner import BenchmarkResult, run_image_benchmark, run_video_benchmark
from .video import FrameWiseVideoWatermarker, read_video, synthetic_clip, write_video

__all__ = [
    "__version__",
    "Attack",
    "BenchmarkResult",
    "FrameWiseVideoWatermarker",
    "ImageWatermarker",
    "VideoWatermarker",
    "as_bits",
    "as_rgb_uint8",
    "bit_accuracy",
    "detection_threshold",
    "false_positive_rate",
    "get_method",
    "get_suite",
    "list_methods",
    "list_suites",
    "load_images",
    "load_method",
    "psnr",
    "read_video",
    "run_image_benchmark",
    "run_video_benchmark",
    "sample_images",
    "ssim",
    "synthetic_clip",
    "write_report",
    "write_video",
]

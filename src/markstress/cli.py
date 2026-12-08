"""Command-line interface: ``markstress list | images | video``."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ._version import __version__

_METHOD_HELP = (
    "method to test, repeatable: a built-in name (see 'markstress list'), a built-in name with "
    "parameters such as 'dct-qim:step=32', or your own class as 'path/to/file.py:ClassName'"
)


def _add_common(parser: argparse.ArgumentParser, default_suite: str, default_out: str) -> None:
    parser.add_argument("-m", "--method", action="append", required=True, help=_METHOD_HELP)
    parser.add_argument("--suite", default=default_suite, help=f"attack suite (default: {default_suite})")
    parser.add_argument("--repeats", type=int, default=1, help="random messages per item (default: 1)")
    parser.add_argument("--bits", type=int, default=None, help="message length, for methods that accept it")
    parser.add_argument("--fpr", type=float, default=1e-6, help="false-positive rate for detection (default: 1e-6)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--max-side", type=int, default=None, help="downscale inputs to this longest side first")
    parser.add_argument("-o", "--out", default=default_out, help=f"output folder (default: {default_out})")
    parser.add_argument("--title", default=None, help="report title")
    parser.add_argument("-q", "--quiet", action="store_true", help="do not print progress")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="markstress",
        description="Stress-test image and video watermarks and get a clear robustness report.",
    )
    parser.add_argument("--version", action="version", version=f"markstress {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list built-in methods and attack suites")

    images = sub.add_parser("images", help="benchmark image watermarking methods")
    source = images.add_mutually_exclusive_group(required=True)
    source.add_argument("-i", "--images", help="folder of images to watermark")
    source.add_argument("--samples", action="store_true", help="use 5 sample photos (needs scikit-image)")
    images.add_argument("--max-images", type=int, default=None, help="use at most this many images")
    _add_common(images, "standard", "markstress-report")

    video = sub.add_parser("video", help="benchmark video watermarking methods (needs ffmpeg)")
    vsource = video.add_mutually_exclusive_group(required=True)
    vsource.add_argument("-v", "--video", action="append", help="video file, repeatable")
    vsource.add_argument("--synthetic", action="store_true", help="use short synthetic clips made from sample photos")
    video.add_argument("--max-frames", type=int, default=48, help="frames read per video (default: 48)")
    _add_common(video, "video", "markstress-video-report")
    return parser


def _cmd_list() -> int:
    from .attacks import list_suites
    from .methods import list_methods

    print("Built-in methods:")
    for name, description, available in list_methods():
        flag = "" if available else "  [not installed]"
        print(f"  {name:<24}{description}{flag}")
    print("\nYour own method: --method path/to/file.py:ClassName (subclass markstress.ImageWatermarker)")
    print("\nAttack suites:")
    for name, labels in list_suites().items():
        print(f"  {name} ({len(labels)} attack{'s' if len(labels) != 1 else ''}): " + ", ".join(labels))
    return 0


def _load_methods(specs: list[str], bits: int | None):
    from .methods import load_method

    return [load_method(spec, num_bits=bits) for spec in specs]


def _cmd_images(args) -> int:
    from .io import load_images, sample_images
    from .report import write_report
    from .runner import run_image_benchmark

    methods = _load_methods(args.method, args.bits)
    if args.samples:
        images = sample_images(max_side=args.max_side)
    else:
        images = load_images(args.images, max_images=args.max_images, max_side=args.max_side)
    if args.max_images:
        images = images[: args.max_images]
    log = None if args.quiet else (lambda msg: print(msg, flush=True))
    start = time.perf_counter()
    result = run_image_benchmark(
        methods, images, suite=args.suite, repeats=args.repeats, seed=args.seed, fpr=args.fpr, log=log
    )
    paths = write_report(result, args.out, title=args.title)
    _print_summary(result, paths, time.perf_counter() - start)
    return 0


def _cmd_video(args) -> int:
    from .io import sample_images
    from .report import write_report
    from .runner import run_video_benchmark
    from .video import read_video, synthetic_clip

    methods = _load_methods(args.method, args.bits)
    if args.synthetic:
        videos = [
            (f"{name} (synthetic pan)", synthetic_clip(image, num_frames=args.max_frames), 24.0)
            for name, image in sample_images()[:3]
        ]
    else:
        videos = []
        for path in args.video:
            frames, fps = read_video(path, max_frames=args.max_frames, max_side=args.max_side)
            videos.append((Path(path).name, frames, fps))
    log = None if args.quiet else (lambda msg: print(msg, flush=True))
    start = time.perf_counter()
    result = run_video_benchmark(
        methods, videos, suite=args.suite, repeats=args.repeats, seed=args.seed, fpr=args.fpr, log=log
    )
    paths = write_report(result, args.out, title=args.title)
    _print_summary(result, paths, time.perf_counter() - start)
    return 0


def _print_summary(result, paths, seconds: float) -> None:
    print(f"\nDone in {seconds:.0f} s.")
    for row in result.quality_summary():
        print(
            f"  {row['method']}: PSNR {row['psnr_mean']:.1f} dB, detected without attack "
            f"{row['clean_detection'] * 100:.0f}%, false alarms {row['false_alarms']}/{row['false_alarm_trials']}"
        )
    print(f"Report: {paths['html']}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return _cmd_list()
        if args.command == "images":
            return _cmd_images(args)
        if args.command == "video":
            return _cmd_video(args)
    except (FileNotFoundError, ImportError, KeyError, ValueError, RuntimeError, TypeError) as exc:
        print(f"markstress: error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

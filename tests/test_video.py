import numpy as np
import pytest

from markstress import FrameWiseVideoWatermarker, get_method, get_suite, run_video_benchmark, synthetic_clip, write_report
from markstress.attacks.video import frame_drop, reencode, temporal_crop
from markstress.metrics import bit_accuracy
from markstress.video import find_ffmpeg, read_video, write_video


def _has_ffmpeg():
    try:
        find_ffmpeg()
    except RuntimeError:
        return False
    return True


needs_ffmpeg = pytest.mark.skipif(not _has_ffmpeg(), reason="ffmpeg is not installed")


@pytest.fixture(scope="module")
def clip(images):
    return synthetic_clip(images[1][1], num_frames=12, size=(320, 240))


def test_synthetic_clip_shape(clip):
    assert clip.shape == (12, 240, 320, 3) and clip.dtype == np.uint8
    assert not np.array_equal(clip[0], clip[-1])


def test_frame_wise_round_trip(clip):
    method = FrameWiseVideoWatermarker(get_method("dct-qim"))
    bits = np.random.default_rng(0).integers(0, 2, size=32)
    marked = method.embed(clip, bits)
    assert marked.shape == clip.shape
    assert bit_accuracy(bits, method.extract(marked)) == 1.0
    assert bit_accuracy(bits, method.extract(frame_drop(2)(marked, 24.0))) == 1.0
    assert bit_accuracy(bits, method.extract(temporal_crop(0.5)(marked, 24.0))) == 1.0


@needs_ffmpeg
def test_reencode_keeps_frame_count(clip):
    out = reencode(crf=23)(clip, 24.0)
    assert out.shape == clip.shape
    smaller = reencode(crf=23, scale=0.5)(clip, 24.0)
    assert smaller.shape == (12, 120, 160, 3)


@needs_ffmpeg
def test_write_and_read_video(tmp_path, clip):
    path = tmp_path / "clip.mp4"
    write_video(path, clip, fps=24.0)
    frames, fps = read_video(path)
    assert frames.shape == clip.shape and fps == pytest.approx(24.0)
    frames, _ = read_video(path, max_frames=5, max_side=160)
    assert frames.shape == (5, 120, 160, 3)


@needs_ffmpeg
def test_video_benchmark_and_report(tmp_path, clip):
    result = run_video_benchmark([get_method("dct-qim")], [("clip", clip, 24.0)], suite="video-quick")
    rows = {row["attack"]: row for row in result.summary()}
    assert rows["No attack"]["detection_rate"] == 1.0
    assert rows["Frame drop (1 of 2 kept)"]["detection_rate"] == 1.0
    paths = write_report(result, tmp_path)
    assert "Video watermark robustness report" in paths["html"].read_text(encoding="utf-8")


def test_video_benchmark_rejects_image_attacks(clip):
    with pytest.raises(ValueError):
        run_video_benchmark([get_method("dct-qim")], [("clip", clip, 24.0)], attacks=get_suite("quick"))

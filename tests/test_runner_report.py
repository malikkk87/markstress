import json
import math

import numpy as np
import pytest

from markstress import ImageWatermarker, get_method, get_suite, run_image_benchmark, write_report
from markstress.attacks import Attack


class Fragile(ImageWatermarker):
    """Fails on purpose when the image size changes, to exercise error handling."""

    name = "fragile"
    num_bits = 32  # 16 bits would be too short to reach a 1e-6 false-positive rate

    def embed(self, image, bits):
        self._shape = image.shape
        self._bits = np.asarray(bits)
        return image.copy()

    def extract(self, image):
        if image.shape != self._shape:
            raise RuntimeError("image too small")
        return self._bits.astype(float)


def test_benchmark_counts_and_summary(images):
    attacks = get_suite("quick")
    result = run_image_benchmark([get_method("dct-qim")], images[:2], attacks, repeats=2, seed=1)
    assert len(result.records) == 2 * 2 * len(attacks)
    assert len(result.quality) == 4
    assert len(result.false_positives) == 2
    summary = {row["attack"]: row for row in result.summary()}
    assert summary["No attack"]["bit_acc_mean"] == 1.0
    assert summary["No attack"]["detection_rate"] == 1.0
    quality = result.quality_summary()[0]
    assert quality["psnr_mean"] > 40 and quality["false_alarms"] == 0


def test_benchmark_is_reproducible(images):
    run = lambda: run_image_benchmark([get_method("dct-qim")], images[:1], get_suite("quick"), seed=3)
    first, second = run(), run()
    assert [r["matches"] for r in first.records] == [r["matches"] for r in second.records]


def test_decoding_errors_count_as_misses(images):
    from markstress.attacks.image import identity, resize

    attacks = [Attack("No attack", "", identity), Attack("Resize", "×0.5", resize(0.5), "scale")]
    result = run_image_benchmark([Fragile()], images[:1], attacks)
    rows = {r["attack"]: r for r in result.summary()}
    assert rows["No attack"]["detection_rate"] == 1.0
    assert rows["Resize ×0.5"]["errors"] == 1
    assert rows["Resize ×0.5"]["detection_rate"] == 0.0
    assert rows["Resize ×0.5"]["bit_acc_mean"] == 0.5


def test_embed_must_keep_shape(images):
    class Cropper(Fragile):
        def embed(self, image, bits):
            return image[:-1]

    with pytest.raises(ValueError):
        run_image_benchmark([Cropper()], images[:1], get_suite("none"))


def test_duplicate_names_are_made_unique(images):
    result = run_image_benchmark([get_method("dct-qim"), get_method("dct-qim", step=30)], images[:1], get_suite("none"))
    assert result.method_names == ["dct-qim", "dct-qim #2"]


def test_write_report(tmp_path, images):
    from markstress.methods.dct_qim import DCTQIM

    result = run_image_benchmark([DCTQIM(), Fragile()], images[:2], get_suite("quick"), repeats=1)
    paths = write_report(result, tmp_path / "report", title="Test report")
    for key in ("html", "markdown", "results_csv", "summary_csv", "methods_csv", "json", "bit_accuracy", "detection_rate"):
        assert paths[key].exists() and paths[key].stat().st_size > 0, key
    html = paths["html"].read_text(encoding="utf-8")
    assert "Test report" in html and "Where each method breaks" in html and "data:image/png;base64," in html
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["kind"] == "image" and len(payload["summary"]) == 2 * len(get_suite("quick"))
    assert paths["bit_accuracy"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not math.isnan(result.quality_summary()[0]["psnr_mean"])


def test_report_without_attacks(tmp_path, images):
    result = run_image_benchmark([get_method("dct-qim")], images[:1], get_suite("none"))
    paths = write_report(result, tmp_path)
    assert "bit_accuracy" not in paths
    assert "No attack was run" in paths["html"].read_text(encoding="utf-8")

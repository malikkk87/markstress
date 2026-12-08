from pathlib import Path

import numpy as np
import pytest

from markstress import ImageWatermarker, bit_accuracy, get_method, list_methods, load_method, psnr
from markstress.attacks.image import gaussian_noise, jpeg, resize
from markstress.methods.dct_qim import DCTQIM

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _bits(seed, k):
    return np.random.default_rng(seed).integers(0, 2, size=k, dtype=np.uint8)


def test_dct_qim_round_trip(images):
    method = DCTQIM()
    for i, (_, img) in enumerate(images):
        bits = _bits(i, method.num_bits)
        marked = method.embed(img, bits)
        assert marked.shape == img.shape and marked.dtype == np.uint8
        assert psnr(img, marked) > 40
        assert bit_accuracy(bits, method.extract(marked)) == 1.0


def test_dct_qim_survives_common_edits(image):
    method = DCTQIM()
    bits = _bits(7, method.num_bits)
    marked = method.embed(image, bits)
    for attack in (jpeg(50), resize(0.5), gaussian_noise(5)):
        assert bit_accuracy(bits, method.extract(attack(marked))) >= 0.9


def test_dct_qim_unmarked_image_is_near_chance(images):
    method = DCTQIM()
    accs = [bit_accuracy(_bits(i, method.num_bits), method.extract(img)) for i, (_, img) in enumerate(images)]
    assert 0.2 < np.mean(accs) < 0.8


def test_dct_qim_validates_arguments(image):
    with pytest.raises(ValueError):
        DCTQIM(work_size=250)
    with pytest.raises(ValueError):
        DCTQIM().embed(image, np.zeros(5))


def test_dct_qim_key_matters(image):
    bits = _bits(3, 32)
    marked = DCTQIM(key=1).embed(image, bits)
    assert bit_accuracy(bits, DCTQIM(key=2).extract(marked)) < 0.8


def test_registry_and_loader():
    names = [name for name, _, _ in list_methods()]
    assert "dct-qim" in names
    method = load_method("dct-qim:step=30,num_bits=48")
    assert isinstance(method, DCTQIM) and method.step == 30 and method.num_bits == 48
    assert load_method("dct-qim", num_bits=16).num_bits == 16
    assert get_method("dct-qim").name == "dct-qim"
    assert get_method("dct-qim", name="strong", step=40).name == "strong"
    with pytest.raises(KeyError):
        load_method("does-not-exist")


def test_load_custom_method_from_file(image):
    method = load_method(f"{EXAMPLES / 'custom_method.py'}:LSBWatermark", num_bits=24)
    assert isinstance(method, ImageWatermarker) and method.num_bits == 24
    bits = _bits(5, 24)
    assert bit_accuracy(bits, method.extract(method.embed(image, bits))) == 1.0


def test_load_rejects_non_methods(tmp_path):
    path = tmp_path / "bad.py"
    path.write_text("class NotAMethod:\n    pass\n")
    with pytest.raises(TypeError):
        load_method(f"{path}:NotAMethod")


def test_invisible_watermark_adapter(image):
    pytest.importorskip("pywt")
    pytest.importorskip("cv2")
    from markstress.methods.imwatermark_adapter import imwatermark_available

    if not imwatermark_available():
        pytest.skip("invisible-watermark is not installed")
    method = get_method("imwatermark-dwtdct")
    bits = _bits(11, method.num_bits)
    marked = method.embed(image, bits)
    assert marked.shape == image.shape
    assert bit_accuracy(bits, method.extract(marked)) > 0.75

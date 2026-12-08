from pathlib import Path

from PIL import Image

from markstress.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "dct-qim" in out and "standard" in out


def test_images_command(tmp_path, images, capsys):
    folder = tmp_path / "imgs"
    folder.mkdir()
    for name, img in images[:2]:
        Image.fromarray(img).save(folder / f"{name}.png")
    out_dir = tmp_path / "out"
    code = main([
        "images", "--images", str(folder), "--method", "dct-qim",
        "--method", f"{EXAMPLES / 'custom_method.py'}:LSBWatermark",
        "--suite", "quick", "--bits", "32", "--out", str(out_dir), "--quiet",
    ])
    assert code == 0
    assert (out_dir / "report.html").exists()
    assert "Report:" in capsys.readouterr().out


def test_errors_are_reported(tmp_path, capsys):
    code = main(["images", "--images", str(tmp_path / "missing"), "--method", "dct-qim", "--quiet"])
    assert code == 2
    assert "error" in capsys.readouterr().err

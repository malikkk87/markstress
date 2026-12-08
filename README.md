# markstress

**Stress-test image and video watermarks against real-world edits, and see exactly where they break.**

markstress embeds random messages with your watermarking method, applies the edits that content goes
through after publication (compression, resizing, cropping, rotation, noise, filters, video re-encoding),
decodes the message, and writes a report you can hand to a client or a reviewer.

![Detection rate of three watermarking methods under 30 attacks](docs/example-image-report/figures/detection_rate.png)

*Detection rate of three methods on five sample photos ([full report](docs/example-image-report/report.md)).*

## Why

Since 2 August 2026, Article 50(2) of the EU AI Act requires providers of generative AI systems to mark
their outputs in a machine-readable format, so that they can be detected as AI-generated. Watermarking is
one of the main ways to do it, but a watermark only helps if it survives what happens to content once it
leaves the generator: a social network re-compresses it, a user crops it, a platform re-encodes the video.
markstress measures that, with numbers you can compare and reproduce.

## Features

- **31 image attacks** in the `standard` suite: JPEG and WebP compression, resizing, cropping, rotation,
  Gaussian noise, blur, median filtering, brightness and contrast changes, flipping, and a social-media
  style resize + JPEG.
- **13 video attacks** in the `video` suite: H.264 and H.265 re-encoding at several quality levels,
  downscaling, cropping, frame dropping and trimming (with ffmpeg).
- **Metrics that answer the real question**: imperceptibility (PSNR, SSIM), bit accuracy, and the
  **detection rate at a false-positive rate you choose**, with the threshold derived from the binomial law.
  Every method is also checked for false alarms on unwatermarked content.
- **Reports for people, data for code**: a self-contained HTML report (one file, easy to send), Markdown
  for GitHub, CSV and JSON.
- **Any method**: implement `embed` and `extract`, or wrap a PyTorch encoder/decoder. Image methods work on
  video automatically, frame by frame, with the bit scores averaged over frames.
- **Baselines included**: a classical DCT-QIM watermark (no extra dependency) and adapters for the
  open-source [invisible-watermark](https://github.com/ShieldMnt/invisible-watermark) package, whose DWT-DCT
  method is the watermark added by the Stable Diffusion XL reference pipelines.
- Runs on a CPU, seeded and reproducible, tested with pytest and GitHub Actions, MIT licensed.

## Install

```bash
git clone https://github.com/<your-username>/markstress.git
cd markstress
pip install -e ".[samples]"       # scikit-image provides the sample photos
pip install -e ".[imwatermark]"   # optional: the invisible-watermark baselines
```

Python 3.10 or newer. Video benchmarks need [ffmpeg](https://ffmpeg.org) on your `PATH`
(or `pip install imageio-ffmpeg`).

## Quick start

```bash
markstress list                                                # methods and attack suites
markstress images --samples -m dct-qim -m imwatermark-dwtdct   # 5 sample photos, standard suite
```

Then open `markstress-report/report.html` in a browser.

On your own data, for example COCO:

```bash
markstress images --images coco/val2017 --max-images 500 --max-side 512 --repeats 2 \
    -m dct-qim -m my_method.py:MyWatermark --fpr 1e-6 -o reports/coco
markstress video --video clip.mp4 -m dct-qim -o reports/video
```

Each run writes `report.html`, `report.md`, `results.csv` (one row per trial), `summary.csv`,
`methods.csv`, `summary.json` and the charts in `figures/`.

## Benchmark your own method

```python
from markstress import ImageWatermarker

class MyWatermark(ImageWatermarker):
    name = "my-method"
    num_bits = 48

    def embed(self, image, bits):
        # image: RGB uint8 array (H, W, 3); bits: 48 values in {0, 1}
        ...
        return watermarked  # same shape, uint8

    def extract(self, image):
        # Any size: after a resize or a crop, the image is not the one you watermarked.
        ...
        return scores  # 48 values in [0, 1]; above 0.5 reads as 1
```

```bash
markstress images --samples -m my_method.py:MyWatermark
```

- [`examples/custom_method.py`](examples/custom_method.py): a complete (and deliberately fragile) LSB watermark.
- [`examples/torch_model_adapter.py`](examples/torch_model_adapter.py): a template for PyTorch
  encoder/decoder models (HiDDeN-style networks, invertible networks, ...).
- Built-in methods take parameters on the command line: `-m dct-qim:step=32,num_bits=48`.
- For video-native methods, subclass `VideoWatermarker` (frames of shape `(T, H, W, 3)`).

## Python API

```python
from markstress import Attack, get_method, run_image_benchmark, sample_images, write_report
from markstress.attacks.image import center_crop, chain, identity, jpeg

attacks = [
    Attack("No attack", "", identity),
    *[Attack("JPEG", f"q={q}", jpeg(q), "quality") for q in (85, 70, 50)],
    Attack("Crop 90% + JPEG q=80", "", chain(center_crop(0.9), jpeg(80))),
]
result = run_image_benchmark([get_method("dct-qim")], sample_images(), attacks, repeats=2)
write_report(result, "my-report")
```

See [`examples/python_api.py`](examples/python_api.py) for a complete script.

## How detection is measured

A message of *k* bits is embedded, then decoded after each attack. On an image without a watermark, each
decoded bit matches by chance with probability ½, so the number of matching bits follows
Binomial(*k*, ½). markstress takes the smallest threshold *m* such that P[X ≥ *m*] ≤ FPR and counts a trial
as **detected** when at least *m* bits match. With *k* = 32 and FPR = 10⁻⁶, *m* = 30; with *k* = 48, *m* = 41.

Bit accuracy tells how much of the message survives; the detection rate tells whether you could still show
that the content was marked. When a method cannot decode an attacked image at all (for example because it
became too small), the trial counts as not detected, with a bit accuracy of 50%.

## Example results

Five sample photos from scikit-image (CC0 or public domain), four random messages each, FPR 10⁻⁶.
Reports: [images](docs/example-image-report/report.md) and [video](docs/example-video-report/report.md)
(download `report.html` from either folder for the version with example images).

| Detection rate | DCT-QIM (baseline) | invisible-watermark DWT-DCT | LSB (example) |
|---|---:|---:|---:|
| PSNR | 46.5 dB | 37.8 dB | 55.9 dB |
| No edit | 100% | 75% | 100% |
| JPEG q=90 | 100% | 0% | 0% |
| JPEG q=30 | 100% | 0% | 0% |
| Resize ×0.5 | 100% | 0% | 0% |
| Crop 90% | 0% | 0% | 20% |
| Rotation 2° | 0% | 0% | 0% |
| Gaussian noise σ=10 | 100% | 75% | 0% |

What this run shows:

- The DWT-DCT watermark of the SDXL pipelines is no longer detected after a single JPEG compression at
  quality 90, and only 75% of the unedited trials reach the detection threshold.
- The DCT-QIM baseline survives compression, resizing and moderate noise, but any crop or rotation moves its
  block grid and erases it.
- LSB is invisible and gone after almost any edit. It survives a few crops only when the cropped width and
  offset stay multiples of 32, which keeps its bit layout aligned: the kind of corner case a benchmark brings out.
- On video (three synthetic clips of 48 frames, frame-wise methods), DCT-QIM stays detected up to H.264
  CRF 28 and is lost at CRF 33; DWT-DCT is lost from the first re-encoding.

Five images show how the tool works. Use a few hundred to draw conclusions.

## Attack suites

| Suite | Content |
|---|---|
| `none` | no attack: imperceptibility and clean decoding only |
| `quick` | 9 image attacks for a fast check |
| `standard` | 31 image attacks (default for `markstress images`) |
| `video-quick` | 5 video attacks |
| `video` | 13 video attacks (default for `markstress video`) |

`markstress list` prints every attack of every suite.

## Roadmap

- Regeneration attacks with diffusion models and VAE re-encoding.
- LPIPS perceptual distance.
- Batched GPU decoding for large datasets.
- AV1 re-encoding and presets that mimic specific platforms.

## Author

Built by Malek, PhD researcher in deep-learning image and video watermarking. Need a watermark tested,
compared or integrated? Contact me on [Upwork](https://www.upwork.com/freelancers/<your-profile>).

## License

[MIT](LICENSE)

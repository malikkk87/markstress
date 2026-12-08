# Example: three watermarks on five sample photos

5 images · 4 random message(s) each · 31 attacks (standard suite) · false-positive rate 1e-06 · markstress 0.1.0 · 2026-12-07

## Methods

| Method | Bits | Detection rule | PSNR (dB) | SSIM | Detected without attack | False alarms | Embed | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dct-qim | 32 | ≥ 30 | 46.5 | 0.9929 | 100% | 0/5 | 19 ms | 6.6 ms |
| imwatermark-dwtdct | 48 | ≥ 41 | 37.8 | 0.9662 | 75% | 0/5 | 34 ms | 25 ms |
| lsb | 32 | ≥ 30 | 55.9 | 0.9989 | 100% | 0/5 | 2.6 ms | 2.9 ms |

## Results

![Bit accuracy](figures/bit_accuracy.png)

![Detection rate](figures/detection_rate.png)

| Attack | dct-qim bits | dct-qim detected | imwatermark-dwtdct bits | imwatermark-dwtdct detected | lsb bits | lsb detected |
|---|---:|---:|---:|---:|---:|---:|
| No attack | 100.0% | 100% | 92.9% | 75% | 100.0% | 100% |
| JPEG q=90 | 100.0% | 100% | 54.6% | 0% | 51.9% | 0% |
| JPEG q=70 | 100.0% | 100% | 50.7% | 0% | 47.5% | 0% |
| JPEG q=50 | 100.0% | 100% | 49.8% | 0% | 52.3% | 0% |
| JPEG q=30 | 100.0% | 100% | 49.4% | 0% | 49.5% | 0% |
| WebP q=80 | 100.0% | 100% | 50.0% | 0% | 49.8% | 0% |
| WebP q=50 | 100.0% | 100% | 50.8% | 0% | 48.4% | 0% |
| Resize ×0.75 | 100.0% | 100% | 50.1% | 0% | 50.9% | 0% |
| Resize ×0.5 | 100.0% | 100% | 48.6% | 0% | 50.6% | 0% |
| Resize ×0.25 | 99.1% | 100% | 50.0% | 0% | 50.9% | 0% |
| Crop 90% | 47.7% | 0% | 50.3% | 0% | 64.2% | 20% |
| Crop 70% | 50.3% | 0% | 51.0% | 0% | 61.3% | 20% |
| Crop 50% | 49.4% | 0% | 50.8% | 0% | 73.0% | 40% |
| Rotation 2° | 57.7% | 0% | 57.6% | 0% | 50.9% | 0% |
| Rotation 5° | 51.2% | 0% | 51.9% | 0% | 49.4% | 0% |
| Rotation 10° | 47.2% | 0% | 51.3% | 0% | 49.4% | 0% |
| Rotation 30° | 49.5% | 0% | 50.9% | 0% | 49.4% | 0% |
| Gaussian noise σ=5 | 100.0% | 100% | 89.6% | 75% | 49.7% | 0% |
| Gaussian noise σ=10 | 100.0% | 100% | 87.6% | 75% | 51.1% | 0% |
| Gaussian noise σ=20 | 94.7% | 80% | 49.8% | 0% | 51.1% | 0% |
| Gaussian blur r=1 | 100.0% | 100% | 70.7% | 30% | 91.6% | 80% |
| Gaussian blur r=2 | 92.2% | 70% | 52.8% | 0% | 58.1% | 0% |
| Gaussian blur r=3 | 80.9% | 45% | 51.5% | 0% | 58.6% | 0% |
| Median filter 3×3 | 100.0% | 100% | 73.5% | 50% | 75.0% | 5% |
| Median filter 5×5 | 100.0% | 100% | 56.7% | 0% | 63.4% | 0% |
| Brightness ×0.7 | 99.2% | 95% | 50.6% | 25% | 35.2% | 0% |
| Brightness ×1.3 | 95.9% | 80% | 54.3% | 40% | 59.2% | 20% |
| Contrast ×0.7 | 99.1% | 95% | 51.2% | 30% | 75.2% | 25% |
| Contrast ×1.3 | 99.1% | 95% | 60.4% | 40% | 54.4% | 0% |
| Horizontal flip | 47.5% | 0% | 50.5% | 0% | 57.7% | 0% |
| Resize ×0.75 + JPEG q=75 | 100.0% | 100% | 48.8% | 0% | 49.8% | 0% |

Bit accuracy: share of bits decoded correctly (50% is chance). Detected: share of trials with enough matching bits for a false-positive rate of 1e-06.

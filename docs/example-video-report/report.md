# Example: frame-wise watermarks on three synthetic clips

3 videos · 2 random message(s) each · 13 attacks (video suite) · false-positive rate 1e-06 · markstress 0.1.0 · 2026-12-07

## Methods

| Method | Bits | Detection rule | PSNR (dB) | SSIM | Detected without attack | False alarms | Embed | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dct-qim (frame-wise) | 32 | ≥ 30 | 46.3 | 0.9881 | 100% | 0/3 | 234 ms | 99 ms |
| imwatermark-dwtdct (frame-wise) | 48 | ≥ 41 | 37.6 | 0.9614 | 50% | 0/3 | 426 ms | 320 ms |

## Results

![Bit accuracy](figures/bit_accuracy.png)

![Detection rate](figures/detection_rate.png)

| Attack | dct-qim (frame-wise) bits | dct-qim (frame-wise) detected | imwatermark-dwtdct (frame-wise) bits | imwatermark-dwtdct (frame-wise) detected |
|---|---:|---:|---:|---:|
| No attack | 100.0% | 100% | 83.3% | 50% |
| H.264 CRF 18 | 100.0% | 100% | 68.8% | 0% |
| H.264 CRF 23 | 100.0% | 100% | 59.7% | 0% |
| H.264 CRF 28 | 96.9% | 100% | 56.9% | 0% |
| H.264 CRF 33 | 55.7% | 0% | 58.3% | 0% |
| H.264 CRF 38 | 47.9% | 0% | 55.9% | 0% |
| H.265 CRF 23 | 100.0% | 100% | 56.9% | 0% |
| H.265 CRF 28 | 91.7% | 67% | 58.7% | 0% |
| H.265 CRF 33 | 60.9% | 0% | 54.9% | 0% |
| Downscale ×0.5 + H.264 CRF 23 | 82.8% | 17% | 50.0% | 0% |
| Crop 80% + H.264 CRF 23 | 47.4% | 0% | 50.0% | 0% |
| Frame drop (1 of 2 kept) | 100.0% | 100% | 84.4% | 50% |
| Trim (first half kept) | 100.0% | 100% | 85.1% | 50% |

Bit accuracy: share of bits decoded correctly (50% is chance). Detected: share of trials with enough matching bits for a false-positive rate of 1e-06.

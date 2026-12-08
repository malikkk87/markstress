"""Use markstress from Python: build a custom attack list and write a report.

    python examples/python_api.py
"""

from markstress import Attack, get_method, run_image_benchmark, sample_images, write_report
from markstress.attacks.image import chain, center_crop, identity, jpeg, resize

# A suite that mimics what social networks do to an upload.
attacks = [
    Attack("No attack", "", identity),
    *[Attack("JPEG", f"q={q}", jpeg(q), "quality") for q in (85, 70, 50)],
    *[Attack("Resize", f"×{s:g}", resize(s), "scale") for s in (0.75, 0.5)],
    Attack("Crop 90% + JPEG q=80", "", chain(center_crop(0.9), jpeg(80))),
]

methods = [get_method("dct-qim"), get_method("dct-qim", step=40, name="dct-qim strong")]
result = run_image_benchmark(methods, sample_images(), attacks, repeats=2, seed=0)

for row in result.summary():
    print(f"{row['method']:<16} {row['attack']:<22} bits {row['bit_acc_mean']:.1%}  detected {row['detection_rate']:.0%}")

paths = write_report(result, "social-media-report", title="Social media robustness")
print("Report:", paths["html"])

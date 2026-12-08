"""Write a benchmark result as a self-contained HTML report, Markdown, CSV and JSON."""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ._version import __version__
from .plots import SERIES_COLORS, robustness_chart

__all__ = ["write_report"]

# Sequential blue ramp for bit accuracy cells, light (50%) to dark (100%).
_HEAT = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
         "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
_HEAT_DARK_FROM = 6  # white text from this step on

_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #f9f9f9; color: #191919;
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 32px 20px 56px; }
header h1 { font-size: 26px; line-height: 1.2; margin: 0 0 6px; font-weight: 650; }
.meta { color: #666666; margin: 0; font-size: 14px; }
section { background: #ffffff; border: 1px solid rgba(11,11,11,.10); border-radius: 12px;
          padding: 22px 22px 24px; margin-top: 20px; }
h2 { font-size: 18px; margin: 0 0 4px; font-weight: 650; }
h3 { font-size: 15px; margin: 18px 0 10px; font-weight: 600; }
.lead { color: #666666; margin: 0 0 16px; font-size: 14px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; }
.card { border: 1px solid rgba(11,11,11,.10); border-radius: 10px; padding: 14px 16px 16px; }
.card h3 { margin: 0 0 12px; display: flex; align-items: center; gap: 8px; }
.swatch { width: 10px; height: 10px; border-radius: 50%; flex: none; display: inline-block; }
.tiles { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px 16px; margin: 0; }
.tiles dt { color: #666666; font-size: 12.5px; }
.tiles dd { margin: 0; font-size: 18px; font-weight: 600; }
.tiles dd small { font-size: 12.5px; color: #666666; font-weight: 400; }
.warn { color: #191919; font-size: 13px; margin: 12px 0 0; }
figure { margin: 0; }
.chart { overflow-x: auto; }
.chart img { width: 100%; min-width: 760px; height: auto; display: block; }
.chart + .chart { margin-top: 22px; }
.hint { display: none; color: #666666; font-size: 13px; margin: 0 0 10px; }
.scroll { overflow-x: auto; position: relative; }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th, td { padding: 6px 10px; text-align: left; border-bottom: 1px solid #e7e7e7; vertical-align: middle; }
thead th { font-weight: 600; border-bottom: 1px solid #c2c2c2; white-space: nowrap; }
tbody th { font-weight: 500; white-space: nowrap; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.heat { border-bottom: 2px solid #ffffff; }
.muted { color: #666666; font-weight: 400; }
.chips { display: flex; flex-wrap: wrap; gap: 6px 12px; }
.chip { display: inline-flex; align-items: center; gap: 5px; white-space: nowrap; font-size: 13px; }
.status { width: 16px; height: 16px; border-radius: 50%; display: inline-flex; align-items: center;
          justify-content: center; font-size: 10.5px; line-height: 1; font-weight: 700; color: #ffffff; flex: none; }
.status.good { background: #0aac23; }
.status.partial { background: #fbb315; color: #0b0b0b; }
.status.fail { background: #dc3c3d; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; color: #666666; font-size: 13px; margin-top: 14px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 14px; }
.gallery img { width: 100%; height: 140px; object-fit: contain; background: #f3f3f3; border-radius: 6px; display: block; }
.gallery figcaption { font-size: 12.5px; color: #666666; margin-top: 5px; line-height: 1.35; }
.gallery figcaption b { color: #191919; font-weight: 600; }
dl.defs { margin: 0; }
dl.defs dt { font-weight: 600; margin-top: 12px; }
dl.defs dd { margin: 2px 0 0; color: #333333; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
footer { color: #666666; font-size: 13px; margin-top: 24px; text-align: center; }
@media (max-width: 800px) { .hint { display: block; } }
@media (max-width: 560px) { main { padding: 20px 12px 40px; } section { padding: 16px 14px 18px; } }
"""


# -- formatting -------------------------------------------------------------
def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _pct(value: float, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value * 100:.{digits}f}%"


def _db(value: float) -> str:
    if value is None or math.isnan(value):
        return "–"
    return "∞" if math.isinf(value) else f"{value:.1f}"


def _ms(value: float) -> str:
    if value is None or math.isnan(value):
        return "–"
    return f"{value:.0f} ms" if value >= 10 else f"{value:.1f} ms"


def _verdict(rate: float) -> tuple[str, str, str]:
    """(css class, glyph, words) for a detection rate."""
    if rate >= 0.95:
        return "good", "✓", "holds"
    if rate >= 0.5:
        return "partial", "!", "partly detected"
    return "fail", "✕", "breaks"


def _heat_style(acc: float) -> str:
    step = int(round((min(max(acc, 0.5), 1.0) - 0.5) / 0.5 * (len(_HEAT) - 1)))
    color = "#ffffff" if step >= _HEAT_DARK_FROM else "#191919"
    return f"background:{_HEAT[step]};color:{color}"


def _thumb_uri(image: np.ndarray, max_side: int = 320, lossless: bool = False) -> str:
    """Data URI of a thumbnail: JPEG for photos, PNG for the difference map."""
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    pil.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    if lossless:
        pil.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        pil.save(buf, format="JPEG", quality=90)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _diff_image(original: np.ndarray, marked: np.ndarray, gain: float = 10.0) -> np.ndarray:
    diff = marked.astype(np.float64) - original.astype(np.float64)
    return np.clip(np.round(127.5 + gain * diff), 0, 255).astype(np.uint8)


# -- tables shared by the HTML and Markdown outputs -------------------------
def _families(result) -> list[tuple[str, list[dict]]]:
    order: list[str] = []
    groups: dict[str, list[dict]] = {}
    for attack in result.attacks:
        if attack["family"] not in groups:
            order.append(attack["family"])
            groups[attack["family"]] = []
        groups[attack["family"]].append(attack)
    return [(family, groups[family]) for family in order]


def _summary_index(result) -> dict[tuple[str, str], dict]:
    return {(r["method"], r["attack"]): r for r in result.summary()}


def _setup_line(result) -> str:
    s = result.settings
    unit = "images" if result.kind == "image" else "videos"
    n = len(s["items"])
    created = s["created"][:10]
    return (
        f"{n} {unit} · {s['repeats']} random message(s) each · {len(result.attacks)} attacks "
        f"({s['suite']} suite) · false-positive rate {s['fpr']:g} · markstress {s['markstress_version']} · {created}"
    )


# -- HTML -------------------------------------------------------------------
def _method_cards(result) -> str:
    quality = {q["method"]: q for q in result.quality_summary()}
    cards = []
    for i, method in enumerate(result.methods):
        q = quality[method["name"]]
        color = SERIES_COLORS[i] if i < len(SERIES_COLORS) else "#c2c2c2"
        warn = ""
        if not method["fpr_reachable"]:
            warn = (
                f'<p class="warn">⚠ With {method["num_bits"]} bits, even a perfect match happens by chance more '
                f'often than the false-positive rate {result.settings["fpr"]:g}, so nothing can be detected. '
                "Use a longer message or a higher rate.</p>"
            )
        cards.append(
            f"""<div class="card">
  <h3><span class="swatch" style="background:{color}"></span>{_esc(method["name"])}</h3>
  <dl class="tiles">
    <div><dt>PSNR</dt><dd>{_db(q["psnr_mean"])} <small>dB · min {_db(q["psnr_min"])}</small></dd></div>
    <div><dt>SSIM</dt><dd>{q["ssim_mean"]:.4f} <small>min {q["ssim_min"]:.4f}</small></dd></div>
    <div><dt>Detected without attack</dt><dd>{_pct(q["clean_detection"], 0)} <small>{_pct(q["clean_bit_acc"])} bits</small></dd></div>
    <div><dt>False alarms on unmarked content</dt><dd>{q["false_alarms"]} <small>of {q["false_alarm_trials"]}</small></dd></div>
    <div><dt>Detection rule</dt><dd>≥ {min(method["threshold"], method["num_bits"] + 1)} <small>of {method["num_bits"]} bits</small></dd></div>
    <div><dt>Embed · decode time</dt><dd>{_ms(q["embed_ms"])} <small>· {_ms(q["extract_ms"])}</small></dd></div>
  </dl>{warn}
</div>"""
        )
    return '<div class="cards">' + "\n".join(cards) + "</div>"


def _verdict_table(result, index) -> str:
    head = "".join(
        f'<th scope="col"><span class="swatch" style="background:{SERIES_COLORS[i] if i < len(SERIES_COLORS) else "#c2c2c2"}"></span> '
        f"{_esc(m)}</th>"
        for i, m in enumerate(result.method_names)
    )
    body = []
    for family, attacks in _families(result):
        if family == "No attack":
            continue
        cells = []
        for method in result.method_names:
            chips = []
            for attack in attacks:
                row = index.get((method, attack["label"]))
                if row is None:
                    continue
                css, glyph, words = _verdict(row["detection_rate"])
                text = attack["level"] or f"{row['detection_rate'] * 100:.0f}% detected"
                tip = f"{attack['label']}: detected in {row['detection_rate'] * 100:.0f}% of trials"
                if row["errors"]:
                    tip += f", {row['errors']} decoding error(s)"
                chips.append(
                    f'<span class="chip" title="{_esc(tip)}"><span class="status {css}" aria-hidden="true">{glyph}</span>'
                    f'<span class="sr">{words}: </span>{_esc(text)}</span>'
                )
            cells.append(f'<td><div class="chips">{"".join(chips)}</div></td>')
        body.append(f'<tr><th scope="row">{_esc(family)}</th>{"".join(cells)}</tr>')
    legend = (
        '<div class="legend">'
        '<span><span class="status good" aria-hidden="true">✓</span>detected in at least 95% of trials</span>'
        '<span><span class="status partial" aria-hidden="true">!</span>50 to 95%</span>'
        '<span><span class="status fail" aria-hidden="true">✕</span>below 50%</span>'
        "<span>Hover a level for the exact rate.</span></div>"
    )
    return (
        f'<div class="scroll"><table><thead><tr><th scope="col">Attack</th>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>{legend}'
    )


def _results_table(result, index) -> str:
    head_1 = "".join(f'<th scope="colgroup" colspan="2">{_esc(m)}</th>' for m in result.method_names)
    head_2 = "".join('<th class="num" scope="col">Bits</th><th class="num" scope="col">Detected</th>'
                     for _ in result.method_names)
    body = []
    for attack in result.attacks:
        cells = []
        for method in result.method_names:
            row = index.get((method, attack["label"]))
            if row is None:
                cells.append('<td class="num">–</td><td class="num">–</td>')
                continue
            errors = f' <span class="muted">({row["errors"]} err.)</span>' if row["errors"] else ""
            cells.append(
                f'<td class="num heat" style="{_heat_style(row["bit_acc_mean"])}">{_pct(row["bit_acc_mean"])}</td>'
                f'<td class="num">{_pct(row["detection_rate"], 0)}{errors}</td>'
            )
        body.append(f'<tr><th scope="row">{_esc(attack["label"])}</th>{"".join(cells)}</tr>')
    return (
        '<div class="scroll"><table>'
        f'<thead><tr><th scope="col" rowspan="2">Attack</th>{head_1}</tr><tr>{head_2}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>'
        '<p class="lead" style="margin-top:12px">Bits: mean bit accuracy (darker is better, 50% is chance). '
        "Detected: share of trials above the detection threshold.</p>"
    )


def _gallery(result) -> str:
    if not result.examples:
        return ""
    frame_note = " (middle frame)" if result.kind == "video" else ""
    blocks = []
    for name in result.method_names:
        example = result.examples.get(name)
        if not example:
            continue
        original, marked = example["original"], example["marked"]
        figures = [
            ("Original" + frame_note, _thumb_uri(original), ""),
            ("Watermarked" + frame_note, _thumb_uri(marked), ""),
            ("Difference ×10", _thumb_uri(_diff_image(original, marked), lossless=True), "grey means no change"),
        ]
        for item in example["attacked"]:
            status = "detected" if item["detected"] else "not detected"
            figures.append((item["label"], _thumb_uri(item["image"]), f"{_pct(item['bit_acc'], 0)} bits · {status}"))
        cells = "".join(
            f'<figure><img alt="{_esc(title)}" src="{uri}">'
            f"<figcaption><b>{_esc(title)}</b>{'<br>' + _esc(caption) if caption else ''}</figcaption></figure>"
            for title, uri, caption in figures
        )
        blocks.append(f'<h3>{_esc(name)} <span class="muted">on {_esc(example["item"])}</span></h3>'
                      f'<div class="gallery">{cells}</div>')
    return "\n".join(blocks)


def _definitions(result) -> str:
    s = result.settings
    unit = "image" if result.kind == "image" else "video"
    example = result.methods[0]
    k, m = example["num_bits"], example["threshold"]
    return f"""<dl class="defs">
<dt>Trials</dt>
<dd>Each {unit} was watermarked with {s['repeats']} random message(s). Every attack was applied to each
watermarked {unit}, then the message was decoded. Results are averaged over all trials.</dd>
<dt>Bit accuracy</dt>
<dd>The share of message bits decoded correctly. Guessing gives 50%.</dd>
<dt>Detection and false-positive rate</dt>
<dd>A trial counts as detected when at least <i>m</i> of the <i>k</i> bits match. On content without a
watermark, the number of matching bits follows a Binomial(<i>k</i>, ½) law, so <i>m</i> is the smallest
count with a chance below {s['fpr']:g} of happening by accident. For example, {example['name']} uses
<i>k</i> = {k} and <i>m</i> = {m}.</dd>
<dt>False alarms</dt>
<dd>Each method also decoded the original, unwatermarked {unit}s. A detection there is a false alarm.</dd>
<dt>Decoding errors</dt>
<dd>When a method cannot decode an attacked {unit} (for example because it became too small), the trial
counts as not detected, with a bit accuracy of 50%.</dd>
<dt>PSNR and SSIM</dt>
<dd>Measured between the original and the watermarked {unit}, before any attack. Higher is less visible.</dd>
<dt>Times</dt>
<dd>Wall-clock time per {unit} on the machine that ran the benchmark, without batching.</dd>
</dl>"""


def _html(result, title: str, charts: dict[str, bytes]) -> str:
    index = _summary_index(result)
    chart_html = ""
    if charts:
        alts = {
            "bit_accuracy": "Bit accuracy for each attack family and strength, one line per method.",
            "detection_rate": "Detection rate for each attack family and strength, one line per method.",
        }
        chart_html = "\n".join(
            f'<figure class="chart"><img alt="{_esc(alts[key])}" src="data:image/png;base64,'
            f'{base64.b64encode(png).decode("ascii")}"></figure>'
            for key, png in charts.items()
        )
    unit = "image" if result.kind == "image" else "video"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
<header>
<h1>{_esc(title)}</h1>
<p class="meta">{_esc(_setup_line(result))}</p>
</header>
<section>
<h2>Methods at a glance</h2>
<p class="lead">Imperceptibility, decoding without attack, false alarms and speed.</p>
{_method_cards(result)}
</section>
<section>
<h2>Where each method breaks</h2>
<p class="lead">For each attack, from the mildest to the strongest setting.</p>
{_verdict_table(result, index)}
</section>
<section>
<h2>Robustness curves</h2>
<p class="lead">The same results as charts. The full table follows.</p>
<p class="hint">Scroll the charts sideways to see every panel.</p>
{chart_html or '<p class="lead">No attack was run.</p>'}
</section>
<section>
<h2>All results</h2>
<p class="lead">Every attack and every method.</p>
{_results_table(result, index)}
</section>
<section>
<h2>Examples</h2>
<p class="lead">The first {unit} of the run, its watermark and some of the attacks.</p>
{_gallery(result)}
</section>
<section>
<h2>How to read this report</h2>
{_definitions(result)}
</section>
<footer>Generated by markstress {__version__}</footer>
</main>
</body>
</html>
"""


# -- Markdown ---------------------------------------------------------------
def _markdown(result, title: str, has_charts: bool) -> str:
    index = _summary_index(result)
    lines = [f"# {title}", "", _setup_line(result), "", "## Methods", ""]
    lines.append("| Method | Bits | Detection rule | PSNR (dB) | SSIM | Detected without attack | False alarms | Embed | Decode |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    quality = {q["method"]: q for q in result.quality_summary()}
    for method in result.methods:
        q = quality[method["name"]]
        lines.append(
            f"| {method['name']} | {method['num_bits']} | ≥ {method['threshold']} | {_db(q['psnr_mean'])} | "
            f"{q['ssim_mean']:.4f} | {_pct(q['clean_detection'], 0)} | {q['false_alarms']}/{q['false_alarm_trials']} | "
            f"{_ms(q['embed_ms'])} | {_ms(q['extract_ms'])} |"
        )
    lines += ["", "## Results", ""]
    if has_charts:
        lines += ["![Bit accuracy](figures/bit_accuracy.png)", "", "![Detection rate](figures/detection_rate.png)", ""]
    header = "| Attack | " + " | ".join(f"{m} bits | {m} detected" for m in result.method_names) + " |"
    lines += [header, "|---|" + "---:|---:|" * len(result.method_names)]
    for attack in result.attacks:
        cells = []
        for method in result.method_names:
            row = index.get((method, attack["label"]))
            cells.append("– | –" if row is None else f"{_pct(row['bit_acc_mean'])} | {_pct(row['detection_rate'], 0)}")
        lines.append(f"| {attack['label']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Bit accuracy: share of bits decoded correctly (50% is chance). Detected: share of trials with enough "
        f"matching bits for a false-positive rate of {result.settings['fpr']:g}.",
        "",
    ]
    return "\n".join(lines)


# -- CSV / JSON -------------------------------------------------------------
def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def _finite(obj):
    """Replace inf and NaN (not valid JSON) by strings."""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite(v) for v in obj]
    if isinstance(obj, float) and (math.isinf(obj) or math.isnan(obj)):
        return str(obj)
    return obj


def write_report(result, out_dir: str | Path, title: str | None = None) -> dict[str, Path]:
    """Write ``report.html``, ``report.md``, CSV files, ``summary.json`` and charts to ``out_dir``.

    Returns the paths of the files written.
    """
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    kind = "Image" if result.kind == "image" else "Video"
    title = title or f"{kind} watermark robustness report"

    charts: dict[str, bytes] = {}
    if any(a["family"] != "No attack" for a in result.attacks):
        charts["bit_accuracy"] = robustness_chart(result, "bit_acc_mean")
        charts["detection_rate"] = robustness_chart(result, "detection_rate")
    paths: dict[str, Path] = {}
    for key, png in charts.items():
        paths[key] = out / "figures" / f"{key}.png"
        paths[key].write_bytes(png)

    paths["html"] = out / "report.html"
    paths["html"].write_text(_html(result, title, charts), encoding="utf-8")
    paths["markdown"] = out / "report.md"
    paths["markdown"].write_text(_markdown(result, title, bool(charts)), encoding="utf-8")
    paths["results_csv"] = out / "results.csv"
    _write_csv(paths["results_csv"], result.records)
    paths["summary_csv"] = out / "summary.csv"
    _write_csv(paths["summary_csv"], result.summary())
    paths["methods_csv"] = out / "methods.csv"
    _write_csv(paths["methods_csv"], result.quality_summary())
    paths["json"] = out / "summary.json"
    payload = _finite(json.loads(json.dumps(result.to_dict(), default=_json_default)))
    payload["false_positives"] = _finite(result.false_positives)
    paths["json"].write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return paths

"""Robustness charts (small multiples, one panel per attack family)."""

from __future__ import annotations

import io
import math
import textwrap

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

__all__ = ["SERIES_COLORS", "robustness_chart"]

# Categorical slots in fixed order (validated for colour-vision deficiencies).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

_DPI = 200
_WIDTH_IN = 7.5  # shown about 1000 px wide: 1.5 image pixels per screen pixel
_LINE = 1.1  # pt, about 2 screen px
_MARKER = 4.6  # pt, about 8 screen px
_RING = 1.1  # pt, surface-coloured ring around markers

_METRICS = {
    "bit_acc_mean": ("Bit accuracy under each attack", "Bit accuracy (%)"),
    "detection_rate": ("Detection rate under each attack", "Detected (%)"),
}


def _panels(result) -> list[tuple[str, list[dict], bool, str]]:
    families: list[str] = []
    levels: dict[str, list[dict]] = {}
    for attack in result.attacks:
        family = attack["family"]
        if family == "No attack":
            continue
        if family not in levels:
            families.append(family)
            levels[family] = []
        levels[family].append(attack)
    panels = [(f, levels[f], True, levels[f][0]["axis_label"]) for f in families if len(levels[f]) >= 2]
    singles = [levels[f][0] for f in families if len(levels[f]) == 1]
    if singles:
        panels.append(("Other edits", singles, False, ""))
    return panels


def robustness_chart(result, metric: str = "bit_acc_mean", max_methods: int = 8) -> bytes:
    """Return a PNG of ``metric`` per attack family, one line per method.

    ``metric`` is ``"bit_acc_mean"`` or ``"detection_rate"``. At most
    ``max_methods`` methods are drawn (the tables list all of them).
    """
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {list(_METRICS)}")
    title, y_label = _METRICS[metric]
    rows = {(r["method"], r["attack"]): r for r in result.summary()}
    methods = result.method_names[:max_methods]
    panels = _panels(result)
    if not panels:
        raise ValueError("no attack to plot (only 'No attack' was run)")

    settings = result.settings
    unit = "images" if result.kind == "image" else "videos"
    n_items = len(settings["items"])
    who = f"{methods[0]}. " if len(methods) == 1 else ""
    if metric == "bit_acc_mean":
        subtitle = who + (
            f"{y_label}, mean over {n_items} {unit} × {settings['repeats']} random message(s). "
            "50% is chance level."
        )
    else:
        subtitle = who + (
            f"{y_label}: share of trials where the message is detected at a "
            f"false-positive rate of {settings['fpr']:g}."
        )

    values = [
        rows[(m, a["label"])][metric] * 100
        for _, attacks, _, _ in panels
        for a in attacks
        for m in methods
        if (m, a["label"]) in rows
    ]
    if metric == "bit_acc_mean":
        low = min(40.0, math.floor(min(values, default=50.0) / 10.0) * 10.0)
        y_lim, y_ticks = (low, 103.0), [t for t in (0, 25, 50, 75, 100) if t >= low]
    else:
        y_lim, y_ticks = (-4.0, 104.0), [0, 50, 100]

    ncols = 4
    line_panels = [p for p in panels if p[2]]
    other_panels = [p for p in panels if not p[2]]
    line_rows = math.ceil(len(line_panels) / ncols)
    used_in_last = len(line_panels) % ncols
    free = ncols - used_in_last if used_in_last else 0
    other_slots = []  # (row, first column, last column + 1) for the "Other edits" panel
    nrows = line_rows
    for _, attacks, _, _ in other_panels:
        span = min(ncols, max(2, math.ceil(len(attacks) / 2)))
        if free >= min(span, 2) and not other_slots:
            other_slots.append((line_rows - 1, used_in_last, ncols))
        else:
            other_slots.append((nrows, 0, span))
            nrows += 1
    header_in = 1.02 if len(methods) > 1 else 0.8
    panel_in = 1.62
    bottom_in = 0.36
    height = header_in + panel_in * nrows + bottom_in

    with rc_context({"font.family": "DejaVu Sans", "axes.unicode_minus": False}):
        fig = Figure(figsize=(_WIDTH_IN, height), dpi=_DPI, facecolor=SURFACE)
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(
            nrows,
            ncols,
            left=0.07,
            right=0.985,
            top=1.0 - header_in / height,
            bottom=bottom_in / height,
            hspace=0.95,
            wspace=0.14,
        )
        fig.text(0.012, 1.0 - 0.2 / height, title, fontsize=10, color=INK, fontweight="bold", va="center")
        fig.text(0.012, 1.0 - 0.42 / height, subtitle, fontsize=7, color=INK_2, va="center")
        if len(methods) > 1:
            handles = [
                Line2D([0], [0], color=SERIES_COLORS[i], lw=_LINE, marker="o", ms=_MARKER,
                       mfc=SERIES_COLORS[i], mec=SURFACE, mew=_RING)
                for i in range(len(methods))
            ]
            fig.legend(
                handles, methods, loc="center left", bbox_to_anchor=(0.006, 1.0 - 0.66 / height),
                ncol=min(4, len(methods)), frameon=False, fontsize=7, labelcolor=INK,
                handlelength=1.8, columnspacing=1.6, borderaxespad=0.0,
            )

        placed = [(grid[i // ncols, i % ncols], p, i % ncols == 0, 1) for i, p in enumerate(line_panels)]
        placed += [(grid[r, c0:c1], p, c0 == 0, c1 - c0) for (r, c0, c1), p in zip(other_slots, other_panels)]
        for slot, (family, attacks, as_line, axis_label), first_col, span in placed:
            ax = fig.add_subplot(slot)
            x = np.arange(len(attacks), dtype=np.float64)
            for mi, method in enumerate(methods):
                color = SERIES_COLORS[mi]
                y = np.array(
                    [rows[(method, a["label"])][metric] * 100 if (method, a["label"]) in rows else np.nan
                     for a in attacks]
                )
                style = dict(marker="o", ms=_MARKER, mfc=color, mec=SURFACE, mew=_RING, zorder=3 + mi, clip_on=False)
                if as_line:
                    ax.plot(x, y, color=color, lw=_LINE, solid_capstyle="round", solid_joinstyle="round", **style)
                else:
                    dodge = (mi - (len(methods) - 1) / 2.0) * 0.12
                    ax.plot(x + dodge, y, linestyle="none", **style)
            if as_line:
                # "CRF 18" under an axis titled "CRF" reads better as "18".
                prefix = f"{axis_label} " if axis_label else None
                tick_labels = [
                    a["level"][len(prefix):] if prefix and a["level"].startswith(prefix) else a["level"]
                    for a in attacks
                ]
            else:
                width = max(10, int(26 * span / max(1, len(attacks))))
                tick_labels = [textwrap.fill(a["label"], width) for a in attacks]
            ax.set_xticks(x)
            ax.set_xticklabels(tick_labels)
            ax.set_xlim(-0.45, len(attacks) - 0.55)
            ax.set_ylim(*y_lim)
            ax.set_yticks(y_ticks)
            ax.set_title(family, loc="left", fontsize=7.8, color=INK, pad=4)
            if axis_label:
                ax.set_xlabel(axis_label, fontsize=6.3, color=INK_2, labelpad=2)
            ax.yaxis.grid(True, color=GRID, linewidth=0.45)
            ax.set_axisbelow(True)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(AXIS)
            ax.spines["bottom"].set_linewidth(0.45)
            ax.tick_params(axis="both", length=0, labelsize=6.3, labelcolor=INK_2, pad=2.5)
            ax.tick_params(axis="y", labelleft=first_col)
            ax.set_facecolor(SURFACE)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=_DPI, facecolor=SURFACE)
    return buf.getvalue()

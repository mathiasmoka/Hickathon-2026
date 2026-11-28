"""Shared chart style and helpers (matplotlib, static PNG). Figures live in each question's package.

Conventions (one visual system for every figure):
* colour follows the parliament (fixed slot in config.PALETTE), never its rank;
* thin marks, 2 px lines, hairline recessive grid, no top/right spines, one y-axis per chart;
* a legend whenever there are >= 2 series; text in ink colours, never in series colours;
* sequential = one hue light -> dark; diverging = blue <-> red around a neutral grey.

Every `fig_*` function (in the packages) returns (figure, caption, data) so the report can show
the numbers behind each chart as a table. `finish` writes the title block and lays the figure out.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config as C  # noqa: E402

INK = C.INK
SEQ_CMAP = LinearSegmentedColormap.from_list("seq", C.SEQUENTIAL)
DIV_CMAP = LinearSegmentedColormap.from_list("div", C.DIVERGING)


def set_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": INK["surface"], "axes.facecolor": INK["surface"],
        "savefig.facecolor": INK["surface"], "figure.dpi": 110, "savefig.dpi": 150,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK["primary"],
        "axes.edgecolor": INK["axis"], "axes.linewidth": 0.8, "axes.labelcolor": INK["secondary"],
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlecolor": INK["primary"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": INK["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": INK["muted"], "ytick.color": INK["muted"],
        "xtick.labelcolor": INK["secondary"], "ytick.labelcolor": INK["secondary"],
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 9,
        "legend.labelcolor": INK["secondary"],
    })


def parliaments(df: pd.DataFrame) -> list[str]:
    present = set(df[C.SOURCE].unique())
    return [p for p in C.PARLIAMENTS if p in present]


def label(p: str) -> str:
    return C.PARLIAMENT_LABELS.get(p, p)


def finish(fig, title: str, subtitle: str | None = None, bottom: float = 0.0) -> None:
    """Title block in fixed inches above the axes (never overlaps), then tight layout.

    `bottom` (inches) keeps a strip free at the bottom, e.g. for a figure-level legend.
    """
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.14 / h, title, ha="left", va="top", fontsize=13, fontweight="bold",
             color=INK["primary"])
    if subtitle:
        fig.text(0.01, 1 - 0.42 / h, subtitle, ha="left", va="top", fontsize=9.5, color=INK["secondary"])
    fig.tight_layout(rect=(0, bottom / h, 1, 1 - (0.72 if subtitle else 0.48) / h))


def years(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df[C.DATE], errors="coerce").dt.year


def end_labels(ax, items: list[tuple[float, float, str, str]], fontsize: float = 8.5, gap_px: float = 12) -> None:
    """Direct labels at the right end of lines, instead of a legend.

    `items` = (x_last, y_last, text, colour). A coloured dot marks the end of each line; the text (ink colour)
    sits just outside the plot area, nudged vertically in pixels so that labels never overlap.
    """
    import numpy as np

    items = [it for it in items if np.isfinite(it[1])]
    if not items:
        return
    ax.figure.canvas.draw()
    to_px = ax.transData.transform
    ys = np.array([to_px((float(ax.convert_xunits(x)), float(y)))[1] for x, y, _, _ in items])
    order = np.argsort(ys)
    placed = ys.copy()
    for k in range(1, len(order)):                       # push up from the bottom
        a, b = order[k - 1], order[k]
        placed[b] = max(placed[b], placed[a] + gap_px)
    shift = max(0.0, placed.max() - ax.bbox.y1)          # keep the top label inside the axes height
    placed -= shift
    for k in range(len(order) - 2, -1, -1):              # and re-push down if needed
        a, b = order[k], order[k + 1]
        placed[a] = min(placed[a], placed[b] - gap_px)
    for i, (x, y, text, col) in enumerate(items):
        ax.scatter([x], [y], s=22, color=col, edgecolor=INK["surface"], linewidth=1, zorder=5, clip_on=False)
        ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), xytext=(6, placed[i] - ys[i]),
                    textcoords="offset pixels", va="center", fontsize=fontsize,
                    color=INK["primary"], annotation_clip=False)


def place_labels(ax, xs, ys, texts, fontsize: float = 7.5, min_gap_px: float = 11) -> None:
    """Direct labels next to points, nudged vertically so that they never overlap (greedy, in pixels)."""
    import numpy as np

    ax.figure.canvas.draw()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    order = np.argsort(pts[:, 1])
    placed: list[tuple[float, float]] = []
    for i in order:
        x, y = pts[i]
        ty = y
        while any(abs(ty - py) < min_gap_px and abs(x - px) < 70 for px, py in placed):
            ty += min_gap_px / 2
        placed.append((x, ty))
        ax.annotate(texts[i], (xs[i], ys[i]), xytext=(5, ty - y + 2), textcoords="offset points",
                    fontsize=fontsize, color=INK["primary"],
                    arrowprops=None if abs(ty - y) < 1 else {"arrowstyle": "-", "color": INK["axis"], "lw": 0.6})


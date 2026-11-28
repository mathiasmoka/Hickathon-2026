"""Track 5 style figure (length-controlled, before / after ChatGPT), drawn as a heatmap."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...common import config as C
from ...common.loader import parse_dates
from ...common.plotting import DIV_CMAP, INK, finish, label, parliaments

STYLE_FEATURES = ["type_token_ratio", "mean_word_length", "mean_words_per_sentence",
                  "comma_density", "en_hedging_density", "en_additive_density"]
CHATGPT = pd.Timestamp("2022-11-30")


def fig_style_genai(df: pd.DataFrame, words=(50, 300)):
    """Rows = chamber x style indicator, columns = quarter, colour = mean z-score within the chamber."""
    lo, hi = np.log1p(words[0]), np.log1p(words[1])
    sub = df[df["log_n_words"].between(lo, hi)]            # length-controlled
    date = parse_dates(sub)
    sub = sub[date >= "2015-01-01"]
    quarter = parse_dates(sub).dt.to_period("Q").dt.to_timestamp()
    feats = [f for f in STYLE_FEATURES if f in sub]
    rows, names, tables = [], [], {}
    srcs = [p for p in parliaments(sub) if (parse_dates(sub[sub[C.SOURCE] == p]) >= CHATGPT).sum() > 200]
    for p in srcs:
        for f in feats:
            m = sub[C.SOURCE] == p
            z = (sub.loc[m, f] - sub.loc[m, f].mean()) / sub.loc[m, f].std()
            g = z.groupby(quarter[m])
            rows.append(g.mean()[g.size() >= 30])
            names.append((p, f))
            tables[(p, f)] = rows[-1]
    grid = pd.DataFrame(rows).reindex(columns=sorted(quarter.unique()))
    lim = float(np.nanpercentile(np.abs(grid.to_numpy()), 97)) or 1.0
    fig, ax = plt.subplots(figsize=(13, 0.32 * len(grid) + 2.2))
    im = ax.imshow(grid.to_numpy(), aspect="auto", cmap=DIV_CMAP, vmin=-lim, vmax=lim, interpolation="nearest")
    ax.grid(False)
    cols = list(grid.columns)
    years = [i for i, q in enumerate(cols) if q.month == 1 and q.year % 2 == 1]
    ax.set_xticks(years, [cols[i].year for i in years], fontsize=8.5)
    ax.set_yticks(range(len(names)), [f.replace("_", " ") for _, f in names], fontsize=8)
    k = max(i for i, q in enumerate(cols) if q <= CHATGPT)          # quarter that contains ChatGPT
    x = k - 0.5 + (CHATGPT - cols[k]).days / 92
    ax.axvline(x, color=INK["primary"], linewidth=1.2)
    ax.text(x, -0.7, "ChatGPT", ha="center", va="bottom", fontsize=8, color=INK["secondary"])
    for i, p in enumerate(srcs):
        y0 = i * len(feats) - 0.5
        if i:
            ax.axhline(y0, color=INK["surface"], linewidth=3)
        ax.annotate(label(p), (0, y0 + len(feats) / 2 + 0.5), xycoords=("axes fraction", "data"), xytext=(-150, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=9.5, fontweight="bold",
                    color=INK["primary"], annotation_clip=False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("mean z-score within chamber", fontsize=8.5, color=INK["secondary"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5)
    finish(fig, "Writing style before and after ChatGPT",
           f"Quarterly means of six style indicators, speeches of {words[0]}–{words[1]} words only (style metrics "
           "depend on length); blue = below the chamber's mean, red = above; empty = fewer than 30 speeches")
    return (fig, "Read each row left to right: a colour that flips at the black line and stays flipped, in several "
                 "chambers at once, would be a first hint for track 5. Oral speeches are transcribed, so a weak "
                 "effect is expected.", pd.concat(tables, axis=1).round(3))

"""Track 1: Where is emotionality rising, beyond what the topic alone explains?

Strategy
1. Describe: theme prevalence, theme trends, emotion trends per chamber.
2. Trend per theme, two ways (pooled over chambers, chamber fixed effects, HC1 CIs):
     raw    : emotion ~ decade + chamber           (is emotion rising when this theme is discussed?)
     excess : (emotion - chamber-year mean) ~ decade + chamber
              (is it rising FASTER than the chamber's overall speech? = beyond the general trend)
3. Shift-share: does the overall change come from talking about different topics (composition)
   or from talking about the same topics more emotionally (within)?
4. Context: events and election cycles.

Emotion = raw NRC mean of speeches with >= 10 rated words (transparent, model-free).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...common import config as C
from ...common.context import Context
from ...common.plotting import DIV_CMAP, INK, finish, label, parliaments
from ...common.report import Report
from ...common.stats import dummies, emotion, ols, shift_share
from ..eda_general import figures as G
from . import figures as F

MIN_ROWS = 300


def theme_slopes(ctx: Context) -> pd.DataFrame:
    """Raw and excess trend (per decade) of valence / arousal for each theme."""
    E = emotion(ctx.df)
    d = ctx.df.loc[E.index]
    year, theme, src = ctx.year.loc[E.index], ctx.dominant.loc[E.index], d[C.SOURCE]
    rows = []
    for axis in ("valence", "arousal"):
        y = E[axis]
        excess = y - y.groupby([src, year]).transform("mean")
        for t in ["all speeches"] + sorted(theme.unique()):
            mask = np.ones(len(y), bool) if t == "all speeches" else (theme == t).to_numpy()
            if mask.sum() < MIN_ROWS:
                continue
            Xd = pd.concat([((year[mask] - 2000) / 10).rename("decade"),
                            dummies(src[mask], prefix="src")], axis=1)
            for kind, target in (("raw", y), ("excess", excess)):
                if t == "all speeches" and kind == "excess":
                    continue          # zero by construction
                r = ols(target[mask], Xd).loc["decade"]
                rows.append({"axis": axis, "theme": t, "kind": kind, "n": int(mask.sum()),
                             **{k: r[k] * 1000 for k in ("coef", "ci_low", "ci_high")}})
    return pd.DataFrame(rows)


def fig_theme_slopes(slopes: pd.DataFrame):
    themes = (slopes[(slopes.axis == "arousal") & (slopes.kind == "excess")]
              .sort_values("coef")["theme"].tolist())
    order = themes + ["all speeches"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True)
    for ax, axis in zip(axes, ("valence", "arousal")):
        s = slopes[slopes.axis == axis]
        for kind, color, dy, legend in (("raw", INK["muted"], 0.17, "raw trend"),
                                       ("excess", C.AXIS_COLORS["valence"], -0.17, "beyond the chamber trend")):
            k = s[s.kind == kind].set_index("theme").reindex(order)
            ypos = np.arange(len(order)) + dy
            ax.errorbar(k["coef"], ypos, xerr=[k["coef"] - k["ci_low"], k["ci_high"] - k["coef"]], fmt="o",
                        color=color, ecolor=color, elinewidth=1.5, markersize=6, markeredgecolor=INK["surface"],
                        markeredgewidth=1.5, label=legend)
        ax.axvline(0, color=INK["axis"], linewidth=1)
        ax.set_yticks(range(len(order)), [t.replace("_", " ") for t in order])
        ax.set_xlabel("change per decade (×10⁻³ NRC units), 95% CI")
        ax.set_title(axis.capitalize())
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="lower right")
    finish(fig, "Which topics are becoming more emotional?",
            "Grey: trend of speeches on the theme. Blue: trend relative to the chamber's overall speech in the same year")
    return (fig, "Blue to the right of 0: the topic is heating up faster than parliamentary speech in general, i.e. "
                 "beyond what the general trend explains. Chamber fixed effects; robust (HC1) intervals.", slopes.round(3))


def decomposition(ctx: Context) -> pd.DataFrame:
    """Shift-share per chamber: first vs last third of its years."""
    E = emotion(ctx.df)
    d = ctx.df.loc[E.index]
    year, theme = ctx.year.loc[E.index], ctx.dominant.loc[E.index]
    rows = []
    for src in parliaments(d):
        m = (d[C.SOURCE] == src).to_numpy()
        y0, y1 = year[m].quantile([1 / 3, 2 / 3])
        period = pd.Series(np.where(year[m] <= y0, "early", np.where(year[m] >= y1, "late", None)), index=year[m].index)
        for axis in ("valence", "arousal"):
            r = shift_share(E.loc[m, axis], theme[m], period)
            rows.append({"source": src, "axis": axis, "early": f"≤{int(y0)}", "late": f"≥{int(y1)}",
                         **{k: v * 1000 for k, v in r.items()}})
    return pd.DataFrame(rows)


def fig_decomposition(dec: pd.DataFrame):
    parl = [p for p in C.PARLIAMENTS if p in set(dec.source)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    y = np.arange(len(parl))
    for ax, axis in zip(axes, ("valence", "arousal")):
        s = dec[dec.axis == axis].set_index("source").reindex(parl)
        ax.barh(y - 0.18, s["composition"], height=0.34, color=INK["muted"], label="theme mix (composition)")
        ax.barh(y + 0.18, s["within"], height=0.34, color=C.AXIS_COLORS["valence"], label="within themes")
        ax.scatter(s["total"], y, marker="D", s=40, color=INK["primary"], zorder=3, label="total change")
        ax.axvline(0, color=INK["axis"], linewidth=1)
        ax.set_yticks(y, [f"{label(p)}\n{s.loc[p, 'early']} vs {s.loc[p, 'late']}" for p in parl], fontsize=9)
        ax.invert_yaxis()
        ax.set_title(axis.capitalize())
        ax.set_xlabel("change in mean (×10⁻³ NRC units)")
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="lower right", fontsize=8.5)
    finish(fig, "Is the change about new topics, or the same topics said differently?",
            "Shift-share decomposition between the first and last third of each chamber's years")
    return (fig, "When the blue bar carries the total, emotion changed inside topics: the topic mix alone does not "
                 "explain it.", dec.round(3))


def fig_theme_period(ctx: Context, min_n: int = 60):
    E = emotion(ctx.df)
    d = ctx.df.loc[E.index]
    year, theme = ctx.year.loc[E.index], ctx.dominant.loc[E.index]
    period = (year // 5 * 5).astype("Int64").astype(str) + "s"
    keep = (theme != "none").to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    tables = {}
    for ax, axis in zip(axes, ("valence", "arousal")):
        excess = E[axis] - E[axis].groupby([d[C.SOURCE], year]).transform("mean")
        g = excess[keep].groupby([theme[keep], period[keep]])
        m = (g.mean() * 1000).where(g.size() >= min_n).unstack()
        m = m[sorted(m.columns)]
        lim = np.nanmax(np.abs(m.to_numpy())) or 1
        im = ax.imshow(m.to_numpy(), cmap=DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(m.shape[1]), m.columns, rotation=30, ha="right")
        ax.set_yticks(range(m.shape[0]), [t.replace("_", " ") for t in m.index])
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_title(f"{axis.capitalize()} vs chamber-year mean (×10⁻³)")
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.outline.set_visible(False)
        tables[axis] = m.round(2)
    finish(fig, "Excess emotion by theme and period",
            f"All chambers pooled; blank = fewer than {min_n} speeches; red = more than the chamber's usual level")
    return fig, "Reads like a map: where and when each topic was discussed above the chamber's norm.", pd.concat(tables, axis=1)


def build(ctx: Context, out_dir: Path) -> Path:
    df = ctx.df
    rep = Report("Track 1: Where is emotionality rising?",
                 "On which topics is emotionality increasing, beyond what the topic alone explains? "
                 "Emotion = raw NRC lexicon mean of speeches with ≥ 10 rated words.", out_dir)
    rep.text("Note: the Vox Populi dataset mentioned in the brief is not in data/; this report uses the "
             "parliamentary speeches and the 10-theme dictionary only.")

    rep.heading("1. Topics and emotion over time")
    rep.figure("01_themes", *G.fig_themes(df, ctx.themes))
    rep.figure("02_theme_trends", *F.fig_theme_trends(df, ctx.themes))
    E = emotion(df)
    rep.figure("03_emotion_trend", *G.fig_trend(df.loc[E.index], E.set_axis(C.TARGETS, axis=1),
                                                "Emotion over time", "Yearly mean of raw NRC scores, speeches with ≥ 10 rated words"))

    rep.heading("2. Beyond the topic: trend per theme")
    slopes = theme_slopes(ctx)
    rep.figure("04_theme_slopes", *fig_theme_slopes(slopes))
    rep.figure("05_theme_period", *fig_theme_period(ctx))

    rep.heading("3. New topics or same topics said differently?")
    rep.figure("06_decomposition", *fig_decomposition(decomposition(ctx)))

    rep.heading("4. Events and elections")
    rep.figure("07_events", *F.fig_events(df))
    rep.figure("08_elections", *F.fig_elections(df))
    return rep.save()

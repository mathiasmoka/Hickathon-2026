"""Track 4: Do the most charged speeches trigger more interruptions and exclamations?

The French transcripts record the chamber's reactions as stage directions ("(Interruptions)",
"(Applaudissements)", "(Rires)"): a human-recorded outcome that is NOT used to build the
emotion score, hence a genuine external test.

Strategy
1. Where are reactions recorded? Cue rates per chamber.
2. Dose-response at equal length: cue rate by emotion decile within length quintiles.
3. Which kind of charge? Interruption / applause rate on the valence x arousal grid.
4. Controlled test: logistic regression of each cue on arousal and valence, controlling for length,
   year, confrontation and direct address -> odds ratios per +1 SD with bootstrap CIs.
5. Has theatricality changed over time?
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from ...common import config as C
from ...common.context import Context
from ...common.plotting import INK, SEQ_CMAP, finish, label, parliaments
from ...common.report import Report
from ...common.stats import emotion, logit_odds
from . import figures as F

CUES = F.THEATRE_CUES
CONTROLS = ["log_n_words", "en_confrontation_density", "en_pronoun_you_density"]


def _cue_frame(df: pd.DataFrame) -> pd.DataFrame:
    return (df[[c for c in CUES if c in df]] > 0).astype(int)


def fig_cue_rates(df: pd.DataFrame):
    rates = _cue_frame(df).groupby(df[C.SOURCE]).mean().mul(100).reindex(parliaments(df))
    fig, axes = plt.subplots(1, len(rates.columns), figsize=(13, 3.4))
    for ax, c in zip(axes, rates.columns):
        ax.bar(range(len(rates)), rates[c], color=[C.PALETTE[p] for p in rates.index], width=0.7,
               edgecolor=INK["surface"], linewidth=2)
        ax.set_xticks(range(len(rates)), [label(p).replace(" ", "\n", 1) for p in rates.index], fontsize=8)
        ax.set_title(CUES[c], fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% of speeches")
    finish(fig, "Where are the chamber's reactions recorded?", "Share of speeches containing each cue")
    return (fig, "Reactions are recorded mainly in the Assemblée nationale transcripts; other chambers barely note "
                 "them. The analysis therefore focuses on the Assemblée, with exclamation marks as a cross-chamber cue.",
            rates.round(3))


def fig_quadrants(df: pd.DataFrame, source: str = "assemblee"):
    sub = df[(df[C.SOURCE] == source) & df["log_n_words"].between(np.log1p(30), np.log1p(400))]
    E = emotion(sub)
    sub = sub.loc[E.index]
    v = pd.qcut(E["valence"], 3, labels=["negative", "neutral", "positive"])
    a = pd.qcut(E["arousal"], 3, labels=["calm", "medium", "aroused"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    tables = {}
    for ax, cue in zip(axes, ("interruption_cue_present", "native_applause_cue")):
        m = (sub[cue] > 0).groupby([a, v], observed=True).mean().mul(100).unstack()
        m = m.reindex(["aroused", "medium", "calm"])
        ax.imshow(m.to_numpy(), cmap=SEQ_CMAP, vmin=0, aspect="auto")
        ax.set_xticks(range(3), m.columns)
        ax.set_yticks(range(3), m.index)
        ax.set_xlabel("valence tercile")
        ax.set_ylabel("arousal tercile")
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        vmax = np.nanmax(m.to_numpy())
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{m.iat[i, j]:.1f}%", ha="center", va="center", fontsize=10,
                        color="#ffffff" if m.iat[i, j] > 0.6 * vmax else INK["primary"])
        ax.set_title(CUES[cue])
        tables[CUES[cue]] = m.round(2)
    finish(fig, f"Which kind of charge provokes reactions? ({label(source)})",
            "% of speeches (30–400 words) with the cue, by valence × arousal tercile")
    return (fig, "Compare the top-left (negative + aroused) and top-right (positive + aroused) cells: anger-like "
                 "vs enthusiasm-like speeches.", pd.concat(tables, axis=1))


def odds_ratios(df: pd.DataFrame, n_boot: int = 30) -> pd.DataFrame:
    rows = []
    for src in parliaments(df):
        sub = df[df[C.SOURCE] == src]
        E = emotion(sub)
        sub = sub.loc[E.index]
        year = pd.to_datetime(sub[C.DATE], errors="coerce").dt.year.fillna(2010)
        X_ = pd.concat([E, sub[CONTROLS].astype(np.float64), year.rename("year")], axis=1)
        for cue in CUES:
            if cue not in sub:
                continue
            y = (sub[cue] > 0).astype(int)
            if y.mean() < 0.005 or y.sum() < 80:
                continue
            r = logit_odds(y, X_, n_boot=n_boot)
            for var in ("arousal", "valence"):
                rows.append({"source": src, "cue": CUES[cue], "variable": var, "rate %": round(y.mean() * 100, 2),
                             **r.loc[var].to_dict()})
    return pd.DataFrame(rows)


def fig_odds(res: pd.DataFrame):
    labels = [f"{label(s)} · {c}" for s, c in res[["source", "cue"]].drop_duplicates().itertuples(index=False)]
    keys = list(res[["source", "cue"]].drop_duplicates().itertuples(index=False, name=None))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(keys) + 2.2), sharey=True)
    for ax, var in zip(axes, ("arousal", "valence")):
        for i, (s, c) in enumerate(keys):
            r = res[(res.source == s) & (res.cue == c) & (res.variable == var)].iloc[0]
            ax.errorbar(r["odds_ratio"], i, xerr=[[r["odds_ratio"] - r["ci_low"]], [r["ci_high"] - r["odds_ratio"]]],
                        fmt="o", color=C.PALETTE[s], ecolor=C.PALETTE[s], markersize=7, elinewidth=1.5,
                        markeredgecolor=INK["surface"], markeredgewidth=1.5)
        ax.axvline(1, color=INK["axis"], linewidth=1)
        ax.set_xscale("log")
        ticks = [0.5, 0.67, 0.8, 0.9, 1, 1.25, 1.5, 2, 3]
        lo, hi = res["ci_low"].min() * 0.95, res["ci_high"].max() * 1.05
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(range(len(keys)), labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(f"odds ratio per +1 SD of lexicon {var} (log), 95% bootstrap CI")
        ax.set_title(var.capitalize())
        ax.grid(axis="y", visible=False)
    finish(fig, "Controlled test: does emotion predict the chamber's reaction?",
            "Logistic regression per chamber and cue; controls: length, year, confrontation, direct address (you)")
    return (fig, "Odds ratio > 1: more charged speeches are more likely to trigger the cue, at equal length, year and "
                 "confrontational style. Only cues present in ≥ 0.5 % of a chamber's speeches are tested.", res.round(3))


def fig_cue_trend(ctx: Context, source: str = "assemblee"):
    m = (ctx.df[C.SOURCE] == source).to_numpy()
    rates = _cue_frame(ctx.df[m]).groupby(ctx.year[m]).mean().mul(100)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for (c, lab), col in zip(CUES.items(), [C.PALETTE[p] for p in ("assemblee", "senat", "uk_commons", "us_congress")]):
        if c in rates:
            ax.plot(rates.index, rates[c], color=col, marker="o", markersize=4, markeredgecolor=INK["surface"], label=lab)
    ax.set_yscale("log")
    ax.set_ylabel("% of speeches (log)")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=8.5)
    finish(fig, f"Theatricality over time ({label(source)})", "Yearly share of speeches with each recorded reaction")
    return fig, "Changes here can also reflect transcription practice, not only behaviour.", rates.round(3)


def theatre_by_theme(ctx: Context, source: str = "assemblee", n_boot: int = 20) -> pd.DataFrame:
    """Per theme: interruption / applause rates and the arousal odds ratio (controls: length, year)."""
    m = (ctx.df[C.SOURCE] == source).to_numpy()
    sub = ctx.df[m]
    E = emotion(sub)
    sub = sub.loc[E.index]
    theme = ctx.dominant.loc[E.index]
    year = ctx.year.loc[E.index].fillna(2010)
    rows = []
    for t in sorted(theme.unique()):
        k = (theme == t).to_numpy()
        if k.sum() < 200:
            continue
        row = {"theme": t, "n": int(k.sum())}
        for cue in ("interruption_cue_present", "native_applause_cue"):
            y = (sub.loc[k, cue] > 0).astype(int)
            row[f"{CUES[cue]} %"] = y.mean() * 100
            if y.sum() >= 15:
                Xc = pd.concat([E.loc[k, ["arousal", "valence"]], sub.loc[k, ["log_n_words"]].astype(float),
                                year[k].rename("year")], axis=1)
                r = logit_odds(y, Xc, n_boot=n_boot).loc["arousal"]
                row.update({f"{CUES[cue]} OR": r["odds_ratio"], f"{CUES[cue]} lo": r["ci_low"],
                            f"{CUES[cue]} hi": r["ci_high"]})
        rows.append(row)
    return pd.DataFrame(rows).set_index("theme")


def fig_theatre_by_theme(res: pd.DataFrame, source: str = "assemblee"):
    order = res.sort_values("interruption cue %").index
    res = res.reindex(order)
    y = np.arange(len(res))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.45 * len(res) + 2.4), sharey=True)
    colors = {"interruption cue": C.AXIS_COLORS["valence"], "applause": C.AXIS_COLORS["arousal"]}
    for i, cue in enumerate(colors):
        axes[0].barh(y + (i - 0.5) * 0.36, res[f"{cue} %"], height=0.34, color=colors[cue], label=cue)
        if f"{cue} OR" in res:
            r = res.dropna(subset=[f"{cue} OR"])
            yy = np.array([list(res.index).index(t) for t in r.index]) + (i - 0.5) * 0.3
            axes[1].errorbar(r[f"{cue} OR"], yy, xerr=[r[f"{cue} OR"] - r[f"{cue} lo"], r[f"{cue} hi"] - r[f"{cue} OR"]],
                             fmt="o", color=colors[cue], ecolor=colors[cue], markersize=6, elinewidth=1.4,
                             markeredgecolor=INK["surface"], label=cue)
    axes[0].set_yticks(y, [t.replace("_", " ") for t in res.index])
    axes[0].set_xlabel("% of the theme's speeches with the cue")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="y", visible=False)
    axes[1].axvline(1, color=INK["axis"], linewidth=1)
    axes[1].set_xscale("log")
    axes[1].xaxis.set_major_locator(FixedLocator([0.5, 0.75, 1, 1.5, 2, 3, 4]))
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].set_xlabel("odds ratio per +1 SD of arousal (log), 95% bootstrap CI")
    axes[1].grid(axis="y", visible=False)
    finish(fig, f"Theatricality topic by topic ({label(source)})",
           "Left: how often each topic's speeches trigger a reaction. Right: does arousal still predict it within the topic?")
    return (fig, "If the odds ratio stays above 1 inside most topics, the arousal effect is not a topic effect "
                 "(e.g. defence debates being both tense and interrupted).", res.round(3))


def build(ctx: Context, out_dir: Path) -> Path:
    df = ctx.df
    rep = Report("Track 4: Emotion & theatricality in the chamber",
                 "Do the most charged speeches trigger more interruptions and exclamations? Stage directions are "
                 "recorded by the chamber's reporters, independently of our emotion score.", out_dir)
    rep.heading("1. Where are reactions recorded?")
    rep.figure("01_cue_rates", *fig_cue_rates(df))
    rep.heading("2. Dose-response at equal length")
    rep.figure("02_deciles", *F.fig_theatricality(df))
    rep.figure("03_quadrants", *fig_quadrants(df))
    rep.heading("3. Controlled test")
    rep.figure("04_odds", *fig_odds(odds_ratios(df)))
    rep.heading("4. Over time")
    rep.figure("05_trend", *fig_cue_trend(ctx))
    rep.heading("5. Topic by topic")
    rep.figure("06_by_theme", *fig_theatre_by_theme(theatre_by_theme(ctx)))
    return rep.save()

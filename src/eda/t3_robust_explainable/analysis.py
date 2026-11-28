"""Track 3: How can predicted emotionality be made robust and explainable?

Strategy
1. Robust = know the uncertainty: how much lexicon evidence each speech has.
2. Explainable = interpretable drivers: a standardised ridge of lexicon valence / arousal on
   human-readable markers (pronouns, hedging, framing, punctuation...) with bootstrap CIs.
3. Do the drivers hold in every chamber? (same model fitted per parliament)
4. Do conclusions survive analyst choices? Trend estimates under several reliability thresholds.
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
from ...common.stats import emotion, ols, ridge_coefs
from ..eda_general import figures as G

DRIVERS = [
    "log_n_words", "mean_words_per_sentence", "type_token_ratio", "question_density", "exclamation_density",
    "en_pronoun_i_density", "en_pronoun_we_density", "en_pronoun_you_density", "en_pronoun_they_density",
    "en_negation_density", "en_hedging_density", "en_certainty_density", "en_obligation_density",
    "en_permission_density", "en_future_density", "en_past_density", "en_conditional_density",
    "en_contrast_density", "en_causal_density", "en_positive_frame_density", "en_negative_frame_density",
    "en_thanks_density", "en_confrontation_density", "en_cooperation_density", "en_evidence_density",
    "en_comparison_density", "en_polite_address_density", "en_emphasis_density", "en_intensifier_density",
    "en_downtoner_density",
]


def _pretty(f: str) -> str:
    return f.removeprefix("en_").removesuffix("_density").replace("_", " ")


def drivers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    E = emotion(df)
    Xd = df.loc[E.index, [f for f in DRIVERS if f in df.columns]].astype(np.float64)
    coefs, r2 = {}, {}
    for axis in ("valence", "arousal"):
        r = ridge_coefs(E[axis], Xd)
        coefs[axis], r2[axis] = r, r.attrs["r2"]
    return pd.concat(coefs, axis=1), r2


def fig_drivers(table: pd.DataFrame, r2: dict, top: int = 14):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    for ax, axis in zip(axes, ("valence", "arousal")):
        t = table[axis].reindex(table[axis]["coef"].abs().sort_values().index[-top:])
        colors = [C.DIVERGING[5] if c > 0 else C.DIVERGING[0] for c in t["coef"]]
        ax.errorbar(t["coef"], range(len(t)), xerr=[t["coef"] - t["ci_low"], t["ci_high"] - t["coef"]],
                    fmt="none", ecolor=INK["axis"], elinewidth=1.5)
        ax.scatter(t["coef"], range(len(t)), c=colors, s=45, edgecolor=INK["surface"], linewidth=1.5, zorder=3)
        ax.set_yticks(range(len(t)), [_pretty(f) for f in t.index], fontsize=9)
        ax.axvline(0, color=INK["axis"], linewidth=1)
        ax.set_xlabel("effect of +1 SD (in SD of the score), 95% bootstrap CI")
        ax.set_title(f"{axis.capitalize()}  (R² = {r2[axis]:.2f})")
        ax.grid(axis="y", visible=False)
    finish(fig, "What drives lexicon emotion? Interpretable markers",
            "Standardised ridge on human-readable markers (English text); red raises, blue lowers the score")
    return (fig, "These markers are not part of the lexicon score, so they explain it from the outside: e.g. thanks "
                 "and positive framing go with higher valence, confrontation and negative framing with lower.",
            table.round(3))


def fig_driver_consistency(df: pd.DataFrame, table: pd.DataFrame, top: int = 12):
    E = emotion(df)
    d = df.loc[E.index]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    tables = {}
    for ax, axis in zip(axes, ("valence", "arousal")):
        feats = table[axis]["coef"].abs().sort_values(ascending=False).index[:top].tolist()
        per = {p: ridge_coefs(E.loc[d[C.SOURCE] == p, axis], d.loc[d[C.SOURCE] == p, feats], n_boot=2)["coef"]
               for p in parliaments(d)}
        m = pd.DataFrame(per)
        lim = float(np.nanmax(np.abs(m.to_numpy()))) or 1
        im = ax.imshow(m.to_numpy(), cmap=DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_yticks(range(len(feats)), [_pretty(f) for f in feats], fontsize=9)
        ax.set_xticks(range(m.shape[1]), [label(p) for p in m.columns], rotation=25, ha="right")
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_title(axis.capitalize())
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.outline.set_visible(False)
        tables[axis] = m.round(3)
    finish(fig, "Do the drivers hold in every chamber?", "Same standardised model fitted separately per parliament")
    return (fig, "A driver with the same colour across a row is a robust, chamber-independent explanation; a sign flip "
                 "flags a context-specific (or translation-specific) effect.", pd.concat(tables, axis=1))


def fig_threshold_robustness(ctx: Context, thresholds=(1, 5, 10, 30, 60)):
    rows = []
    for h in thresholds:
        E = emotion(ctx.df, min_hits=h)
        d = ctx.df.loc[E.index]
        year = ctx.year.loc[E.index]
        for p in parliaments(d):
            m = (d[C.SOURCE] == p).to_numpy()
            for axis in ("valence", "arousal"):
                r = ols(E.loc[m, axis], ((year[m] - 2000) / 10).rename("decade").to_frame()).loc["decade"]
                rows.append({"min_hits": h, "source": p, "axis": axis,
                             **{k: r[k] * 1000 for k in ("coef", "ci_low", "ci_high")}})
    res = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for ax, axis in zip(axes, ("valence", "arousal")):
        for p in parliaments(ctx.df):
            s = res[(res.axis == axis) & (res.source == p)]
            if len(s):
                ax.plot(s["min_hits"], s["coef"], color=C.PALETTE[p], marker="o", markersize=5,
                        markeredgecolor=INK["surface"], label=label(p))
                ax.fill_between(s["min_hits"], s["ci_low"], s["ci_high"], color=C.PALETTE[p], alpha=0.12, linewidth=0)
        ax.axhline(0, color=INK["axis"], linewidth=1)
        ax.set_xscale("log")
        ax.set_xticks(thresholds, [str(t) for t in thresholds])
        ax.set_xlabel("minimum number of rated words to keep a speech")
        ax.set_title(f"{axis.capitalize()}: trend per decade (×10⁻³)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5)
    finish(fig, "Does the trend conclusion depend on the analyst's threshold?",
            "Linear trend per chamber, estimated with different reliability filters (bands: 95% CI)")
    return (fig, "Flat lines = the conclusion is robust to the choice of filter. A sign change means the trend is "
                 "driven by short, unreliable speeches.", res.round(3))


def build(ctx: Context, out_dir: Path) -> Path:
    df = ctx.df[ctx.df["split"] != "italia"]   # drivers are measured on the English text: FR/EN chambers
    rep = Report("Track 3: Robust & explainable emotionality",
                 "How can predicted emotionality be made robust and explainable, to understand what really drives "
                 "the evolution of public speech?", out_dir)
    rep.heading("1. Robustness starts with uncertainty")
    rep.figure("01_funnel", *G.fig_lexicon_funnel(df))
    rep.heading("2. Interpretable drivers")
    table, r2 = drivers(df)
    rep.figure("03_drivers", *fig_drivers(table, r2))
    rep.figure("04_consistency", *fig_driver_consistency(df, table))
    rep.heading("3. Do conclusions survive analyst choices?")
    rep.figure("05_threshold", *fig_threshold_robustness(ctx))
    return rep.save()

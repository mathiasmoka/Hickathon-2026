"""Track 2: What are the notable differences in emotionality between parliaments?

Strategy
1. Raw differences in valence / arousal (distributions, means with CIs).
2. Are they real or contextual? Gap vs UK Commons before and after controlling for speech length,
   lexicon coverage, theme and year (OLS, chamber dummies, HC1 CIs).
3. Contextual factors: length, boilerplate, transcription conventions, translation.
4. Lexical factors: the linguistic profile of each chamber (z-scores of interpretable markers)
   and its semantic position (GloVe map).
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
from ...common.stats import dummies, emotion, ols
from ..eda_general import figures as G
from . import figures as F

REFERENCE = "uk_commons"
PROFILE_FEATURES = [
    "log_n_words", "mean_words_per_sentence", "type_token_ratio", "question_density",
    "en_pronoun_i_density", "en_pronoun_we_density", "en_pronoun_you_density", "en_pronoun_they_density",
    "en_negation_density", "en_hedging_density", "en_certainty_density", "en_obligation_density",
    "en_future_density", "en_past_density", "en_positive_frame_density", "en_negative_frame_density",
    "en_thanks_density", "en_confrontation_density", "en_cooperation_density", "en_evidence_density",
    "en_polite_address_density", "en_intensifier_density", "en_emphasis_density", "nrc_word_coverage",
]


def adjusted_gaps(ctx: Context) -> pd.DataFrame:
    E = emotion(ctx.df)
    d = ctx.df.loc[E.index]
    src = d[C.SOURCE]
    fe = dummies(src, reference=REFERENCE, prefix="src")
    controls = pd.concat([d[["log_n_words", "nrc_word_coverage"]].astype(np.float64),
                          dummies(ctx.dominant.loc[E.index], reference="none", prefix="theme"),
                          dummies(ctx.year.loc[E.index].fillna(0).astype(int), prefix="year")], axis=1)
    rows = []
    for axis in ("valence", "arousal"):
        for kind, Xd in (("raw", fe), ("adjusted", pd.concat([fe, controls], axis=1))):
            r = ols(E[axis], Xd)
            for col in fe.columns:
                rows.append({"axis": axis, "kind": kind, "source": col.removeprefix("src_"),
                             **{k: r.loc[col, k] * 1000 for k in ("coef", "ci_low", "ci_high")}})
    return pd.DataFrame(rows)


def fig_adjusted_gaps(gaps: pd.DataFrame):
    parl = [p for p in C.PARLIAMENTS if p in set(gaps.source)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    y = np.arange(len(parl))
    for ax, axis in zip(axes, ("valence", "arousal")):
        for kind, dy, filled in (("raw", -0.15, False), ("adjusted", 0.15, True)):
            s = gaps[(gaps.axis == axis) & (gaps.kind == kind)].set_index("source").reindex(parl)
            for i, p in enumerate(parl):
                ax.errorbar(s.loc[p, "coef"], i + dy, xerr=[[s.loc[p, "coef"] - s.loc[p, "ci_low"]],
                                                            [s.loc[p, "ci_high"] - s.loc[p, "coef"]]],
                            fmt="o", markersize=7, color=C.PALETTE[p], ecolor=C.PALETTE[p], elinewidth=1.5,
                            markerfacecolor=C.PALETTE[p] if filled else INK["surface"], markeredgewidth=1.8)
        ax.axvline(0, color=INK["axis"], linewidth=1)
        ax.set_yticks(y, [label(p) for p in parl])
        ax.invert_yaxis()
        ax.set_xlabel(f"difference vs {label(REFERENCE)} (×10⁻³ NRC units), 95% CI")
        ax.set_title(axis.capitalize())
        ax.grid(axis="y", visible=False)
    axes[1].plot([], [], "o", color=INK["secondary"], markerfacecolor=INK["surface"], label="raw")
    axes[1].plot([], [], "o", color=INK["secondary"], label="adjusted (length, coverage, theme, year)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5)
    finish(fig, "Chamber differences: real or contextual?",
            f"Hollow: raw gap vs {label(REFERENCE)}. Filled: same gap at equal length, lexicon coverage, theme and year")
    return (fig, "A gap that shrinks after adjustment is explained by context (shorter speeches, other topics, other "
                 "years); what remains is a chamber 'style' effect (or a translation effect for FR/IT).", gaps.round(3))


def fig_profile(df: pd.DataFrame):
    feats = [f for f in PROFILE_FEATURES if f in df.columns]
    z = (df[feats] - df[feats].mean()) / df[feats].std()
    prof = z.groupby(df[C.SOURCE]).mean().reindex(parliaments(df))
    fig, ax = plt.subplots(figsize=(13, 4.2))
    lim = float(np.nanmax(np.abs(prof.to_numpy()))) or 1
    im = ax.imshow(prof.to_numpy(), cmap=DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(feats)), [f.removeprefix("en_").removesuffix("_density") for f in feats],
                  rotation=40, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(prof)), [label(p) for p in prof.index])
    ax.grid(False)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            v = prof.iat[i, j]
            if abs(v) >= 0.3:
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if abs(v) > 0.6 * lim else INK["primary"])
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.outline.set_visible(False)
    cb.set_label("mean z-score", color=INK["secondary"])
    finish(fig, "Linguistic profile of each chamber",
            "Mean z-score of interpretable markers (English text); values shown where |z| ≥ 0.3")
    return (fig, "How each chamber speaks: pronouns (I / we / you), hedging vs certainty, framing, politeness. "
                 "These lexical factors are candidate explanations of the emotion gaps.", prof.T.round(3))


def fig_theme_gaps(ctx: Context, min_n: int = 30):
    """Per theme: each chamber's mean emotion minus the all-chamber mean on that theme."""
    E = emotion(ctx.df)
    d = ctx.df.loc[E.index]
    theme = ctx.dominant.loc[E.index]
    keep = (theme != "none").to_numpy()
    parl = parliaments(d)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    tables = {}
    for ax, axis in zip(axes, ("valence", "arousal")):
        y = E.loc[keep, axis]
        t, s = theme[keep], d.loc[keep, C.SOURCE]
        g = y.groupby([t, s])
        rel = ((g.mean() - y.groupby(t).mean().reindex(g.mean().index, level=0)) * 1000).where(g.size() >= min_n)
        m = rel.unstack().reindex(columns=parl)
        lim = np.nanmax(np.abs(m.to_numpy())) or 1
        im = ax.imshow(m.to_numpy(), cmap=DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=8,
                            color="#ffffff" if abs(v) > 0.6 * lim else INK["primary"])
        ax.set_xticks(range(len(parl)), [label(p) for p in parl], rotation=25, ha="right")
        ax.set_yticks(range(len(m.index)), [x.replace("_", " ") for x in m.index])
        ax.grid(False)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_title(f"{axis.capitalize()} vs all chambers on the same theme (×10⁻³)")
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.outline.set_visible(False)
        tables[axis] = m.round(2)
    finish(fig, "Chamber differences topic by topic",
           f"Each cell: the chamber's mean on the theme minus all chambers' mean on it (blank: < {min_n} speeches)")
    return (fig, "A column of one colour = a chamber-wide style (e.g. one chamber more positive on every topic); "
                 "mixed colours = the gap depends on the subject.", pd.concat(tables, axis=1))


def build(ctx: Context, out_dir: Path) -> Path:
    df = ctx.df
    rep = Report("Track 2: Comparing parliaments",
                 "What are the notable differences in emotionality between parliaments, and which contextual "
                 "and lexical factors explain them?", out_dir)
    rep.heading("1. Raw differences")
    rep.figure("01_nrc_by_parliament", *G.fig_nrc_by_parliament(df))
    rep.figure("02_va_plane", *G.fig_va_plane(df))
    rep.heading("2. Real or contextual?")
    rep.figure("03_adjusted_gaps", *fig_adjusted_gaps(adjusted_gaps(ctx)))
    rep.heading("3. Contextual factors")
    rep.figure("04_length", *G.fig_length(df))
    rep.figure("05_duplicates", *G.fig_duplicates(df))
    rep.figure("06_transcription", *G.fig_artifacts(df))
    rep.figure("07_translation", *F.fig_translation(df))
    rep.heading("4. Lexical factors")
    rep.figure("08_profile", *fig_profile(df))
    rep.figure("09_glove_map", *G.fig_glove_map(df))
    rep.figure("10_themes", *G.fig_themes(df, ctx.themes))
    rep.heading("5. Topic by topic")
    rep.figure("11_theme_gaps", *fig_theme_gaps(ctx))
    return rep.save()

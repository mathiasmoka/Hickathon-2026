"""Theme atlas: one fact sheet per parliamentary theme (the 10 themes of the organisers' dictionary).

Overview
    * theme map: where each theme sits in the valence x arousal plane, per chamber
    * theme x chamber heatmaps of excess valence / arousal
Per theme
    * share of speeches on the theme over time, per chamber
    * excess valence and arousal over time (speech emotion minus its chamber-year mean)
    * distinctive vocabulary of the theme's most vs least aroused speeches (EN and FR chambers),
      weighted log-odds with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008)

Emotion = raw NRC mean of speeches with >= 10 rated words; a speech belongs to its dominant theme
(>= 2 dictionary terms).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from ...common import config as C
from ...common.context import Context
from ...common.plotting import DIV_CMAP, INK, finish, label, parliaments, place_labels
from ...common.report import Report
from ...common.stats import emotion

MIN_N = 20
LANG_SOURCES = {"English (UK + US)": ["uk_commons", "us_congress"], "French (Assemblée + Sénat)": ["assemblee", "senat"]}
FRENCH_STOPWORDS = set("""
au aux avec ce ces dans de des du elle en et eux il ils je la le les leur lui ma mais me même mes moi mon ne nos notre
nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous c d j l à m n s t y été
étée étées étés étant suis es est sommes êtes sont serai sera serons seront serais serait serions seraient étais était
étions étaient fus fut fûmes furent ai as avons avez ont aurai aura aurons auront aurais aurait aurions auraient avais
avait avions avaient eut eûmes eurent cette cet ceux celle celles celui ceci cela ça plus moins très aussi bien tout tous
toute toutes comme donc alors car si sans sous entre vers chez dont où quand ainsi encore déjà fait faire faut peut doit
monsieur madame mme président ministre collègues amendement article projet loi texte gouvernement commission rapporteur
avis favorable défavorable également afin non oui deux trois cas notamment aujourd hui
""".split())
ENGLISH_EXTRA_STOPWORDS = {"mr", "mrs", "hon", "speaker", "president", "gentleman", "lady", "member", "members", "house",
                           "senate", "bill", "amendment", "minister", "government", "secretary", "state", "time", "chairman",
                           "madam", "friend", "right", "said", "say", "make", "people", "year", "years", "like", "just",
                           "know", "think", "want", "going", "today", "need", "new", "act", "committee", "law"}


def _excess(ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Emotion minus its chamber-year mean, with the speeches' frame, dominant theme and year."""
    E = emotion(ctx.df)
    d = ctx.df.loc[E.index]
    year = ctx.year.loc[E.index]
    X = E - E.groupby([d[C.SOURCE], year]).transform("mean")
    return X, d, ctx.dominant.loc[E.index], year


def _themes(ctx: Context) -> list[str]:
    return [t.removeprefix("theme_") for t in ctx.themes.columns]


def _pretty(t: str) -> str:
    return t.replace("_", " ")


# ------------------------------------------------------------ overview ---
def fig_theme_map(ctx: Context):
    X, d, theme, _ = _excess(ctx)
    parl = parliaments(d)
    fig, axes = plt.subplots(1, len(parl), figsize=(16, 4.2), sharex=True, sharey=True)
    tables, labelled = {}, []
    for ax, p in zip(np.atleast_1d(axes), parl):
        m = (d[C.SOURCE] == p).to_numpy() & (theme != "none").to_numpy()
        g = X[m].groupby(theme[m])
        means = (g.mean() * 1000)[g.size() >= MIN_N]
        ax.axvline(0, color=INK["axis"], linewidth=1)
        ax.axhline(0, color=INK["axis"], linewidth=1)
        ax.scatter(means["valence"], means["arousal"], s=36, color=C.PALETTE[p], edgecolor=INK["surface"],
                   linewidth=1.5, zorder=3)
        ax.margins(x=0.18, y=0.12)   # room for the direct labels
        ax.set_title(label(p), fontsize=10)
        tables[p] = means.round(2)
        labelled.append((ax, means))
        ax.set_xlabel("excess valence (×10⁻³)")
    np.atleast_1d(axes)[0].set_ylabel("excess arousal (×10⁻³)")
    finish(fig, "Theme map: how each topic is discussed, per chamber",
           "Mean emotion of the theme's speeches minus the chamber's same-year mean. Top-left = tense / negative")
    for ax, means in labelled:   # labels last, once the layout is final
        place_labels(ax, means["valence"].to_numpy(), means["arousal"].to_numpy(),
                     [_pretty(t).split()[0] for t in means.index])
    return (fig, "Themes in the top-left quadrant are discussed more negatively and more intensely than the chamber's "
                 "usual speech; bottom-right = calmer and more positive.", pd.concat(tables, axis=1))


def fig_theme_heatmaps(ctx: Context):
    X, d, theme, _ = _excess(ctx)
    parl = parliaments(d)
    keep = (theme != "none").to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    tables = {}
    for ax, axis in zip(axes, ("valence", "arousal")):
        g = X.loc[keep, axis].groupby([theme[keep], d.loc[keep, C.SOURCE]])
        m = (g.mean() * 1000).where(g.size() >= MIN_N).unstack().reindex(columns=parl)
        lim = np.nanmax(np.abs(m.to_numpy())) or 1
        im = ax.imshow(m.to_numpy(), cmap=DIV_CMAP, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=8,
                            color="#ffffff" if abs(v) > 0.6 * lim else INK["primary"])
        ax.set_xticks(range(len(parl)), [label(p) for p in parl], rotation=25, ha="right")
        ax.set_yticks(range(len(m.index)), [_pretty(t) for t in m.index])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"Excess {axis} (×10⁻³)")
        cb = fig.colorbar(im, ax=ax, shrink=0.85)
        cb.outline.set_visible(False)
        tables[axis] = m.round(2)
    finish(fig, "Every theme in every chamber", f"Blank = fewer than {MIN_N} speeches in the sample")
    return fig, "Read across a row: is a topic tense everywhere, or only in some chambers?", pd.concat(tables, axis=1)


# ----------------------------------------------------- per-theme sheet ---
def distinctive_words(high: pd.Series, low: pd.Series, stop: set[str], top: int = 10) -> pd.DataFrame:
    """Weighted log-odds ratio with informative Dirichlet prior: words of `high` vs `low` texts."""
    vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b", min_df=3, max_features=20_000)
    counts = vec.fit_transform(pd.concat([high, low]).fillna(""))
    vocab = vec.get_feature_names_out()
    keep = np.array([w not in stop for w in vocab])
    y_high = np.asarray(counts[: len(high)].sum(axis=0)).ravel()[keep]
    y_low = np.asarray(counts[len(high):].sum(axis=0)).ravel()[keep]
    vocab = vocab[keep]
    prior = (y_high + y_low) + 0.01
    a0, n_h, n_l = prior.sum(), y_high.sum(), y_low.sum()
    delta = (np.log((y_high + prior) / (n_h + a0 - y_high - prior))
             - np.log((y_low + prior) / (n_l + a0 - y_low - prior)))
    z = delta / np.sqrt(1 / (y_high + prior) + 1 / (y_low + prior))
    order = np.argsort(z)
    pick = np.r_[order[-top:][::-1], order[:top]]
    return pd.DataFrame({"word": vocab[pick], "z": z[pick], "side": ["aroused"] * top + ["calm"] * top})


def fig_theme_sheet(ctx: Context, theme_name: str):
    X, d, theme, year = _excess(ctx)
    in_theme = (theme == theme_name).to_numpy()
    all_year = ctx.year
    on_theme = (ctx.dominant == theme_name)
    fig = plt.figure(figsize=(15, 8.4))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.55, wspace=0.9)
    ax_share, ax_v, ax_a = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])
    tables, word_tables = {}, {}

    share = on_theme.groupby([ctx.df[C.SOURCE], all_year]).mean().mul(100)
    n_year = ctx.df.groupby([C.SOURCE, all_year]).size()
    share = share[n_year.reindex(share.index).fillna(0) >= 150]
    share = share.groupby(level=0, group_keys=False).apply(lambda x: x.rolling(3, center=True, min_periods=2).mean())
    bins = (year // 5 * 5).rename("period")
    for p in parliaments(ctx.df):
        if p in share.index.get_level_values(0):
            s = share.loc[p]
            ax_share.plot(s.index, s.values, color=C.PALETTE[p], linewidth=1.6, label=label(p))
        m = in_theme & (d[C.SOURCE] == p).to_numpy()
        for ax, axis in ((ax_v, "valence"), (ax_a, "arousal")):
            g = X.loc[m, axis].groupby(bins[m])
            s = (g.mean() * 1000)[g.size() >= MIN_N]
            if len(s):
                ax.plot(s.index + 2.5, s.values, color=C.PALETTE[p], marker="o", markersize=4,
                        markeredgecolor=INK["surface"], linewidth=1.6)
                tables[(axis, p)] = s.round(2)
    for ax, axis in ((ax_v, "valence"), (ax_a, "arousal")):   # all chambers pooled: the robust signal
        g = X.loc[in_theme, axis].groupby(bins[in_theme])
        s = (g.mean() * 1000)[g.size() >= MIN_N]
        if len(s):
            ax.plot(s.index + 2.5, s.values, color=INK["primary"], linewidth=2.4, label="all chambers")
            tables[(axis, "all")] = s.round(2)
        ax.axhline(0, color=INK["axis"], linewidth=1)
        ax.set_title(f"Excess {axis} (×10⁻³), 5-year bins", fontsize=10)
        ax.legend(fontsize=7.5, loc="best")
    ax_share.set_title("Share of speeches on the theme (%, 3-year avg)", fontsize=10)
    ax_share.legend(fontsize=7.5, loc="upper left")

    for k, (lang, srcs) in enumerate(LANG_SOURCES.items()):
        ax = fig.add_subplot(gs[1, 3 * k: 3 * k + 3])
        m = in_theme & d[C.SOURCE].isin(srcs).to_numpy()
        sub = X.loc[m, "arousal"]
        src = d.loc[m, C.SOURCE]
        if m.sum() < 120:
            ax.text(0.5, 0.5, "not enough speeches", ha="center", va="center", color=INK["muted"], transform=ax.transAxes)
            ax.set_axis_off()
            continue
        # terciles within each chamber, so a more aroused chamber does not dominate the vocabulary
        hi = sub.groupby(src).transform(lambda x: x.quantile(2 / 3)).to_numpy()
        lo = sub.groupby(src).transform(lambda x: x.quantile(1 / 3)).to_numpy()
        texts = d.loc[m, C.TEXT]
        stop = FRENCH_STOPWORDS if "French" in lang else ENGLISH_EXTRA_STOPWORDS | set(CountVectorizer(stop_words="english").get_stop_words())
        words = distinctive_words(texts[sub.to_numpy() >= hi], texts[sub.to_numpy() <= lo], stop)
        colors = [C.DIVERGING[5] if s == "aroused" else C.DIVERGING[1] for s in words["side"]]
        ax.barh(range(len(words)), words["z"], color=colors, height=0.7, edgecolor=INK["surface"], linewidth=1)
        ax.set_yticks(range(len(words)), words["word"], fontsize=8.5)
        ax.invert_yaxis()
        ax.axvline(0, color=INK["axis"], linewidth=1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("log-odds z-score (right: most aroused third; left: calmest third)", fontsize=8.5)
        ax.set_title(f"Vocabulary of tense vs calm debates: {lang}", fontsize=10)
        word_tables[lang] = words.round(2).reset_index(drop=True)
    n = pd.Series(in_theme).groupby(d[C.SOURCE].to_numpy()).sum()
    finish(fig, f"Theme: {_pretty(theme_name)}",
           f"{int(n.sum()):,} reliable speeches in the sample (" + ", ".join(f"{label(p)} {int(v)}" for p, v in n.items() if v) + ")")
    caption = ("Excess emotion = the theme's speeches minus the chamber's same-year mean, so the general trend is removed. "
               "Vocabulary: words that distinguish the theme's most aroused speeches from its calmest ones "
               "(descriptive; partly lexicon words by construction).")
    trends = pd.concat(tables, axis=1) if tables else None
    words = pd.concat(word_tables, axis=1) if word_tables else None
    return fig, caption, trends, words


def build(ctx: Context, out_dir: Path) -> Path:
    rep = Report("Theme atlas: emotion topic by topic",
                 "One fact sheet per theme of the organisers' dictionary. Emotion = raw NRC lexicon mean of speeches "
                 "with ≥ 10 rated words, relative to the chamber's same-year mean.", out_dir)
    rep.heading("Overview")
    rep.figure("00_theme_map", *fig_theme_map(ctx))
    rep.figure("00_theme_heatmaps", *fig_theme_heatmaps(ctx))
    for i, t in enumerate(_themes(ctx), start=1):
        rep.heading(_pretty(t).capitalize())
        fig, caption, trends, words = fig_theme_sheet(ctx, t)
        rep.figure(f"{i:02d}_{t}", fig, caption, trends)
        if words is not None:
            rep.table(words, "Distinctive words (log-odds z-scores), top 10 per side and language.")
    return rep.save()

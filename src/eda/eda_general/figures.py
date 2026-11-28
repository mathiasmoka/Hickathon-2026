"""General EDA figures: volumes, lengths, lexicon reliability, correlations, train/test."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.stats import ks_2samp

from ...common import config as C
from ...common.loader import lexicon_hits, numeric_columns
from ...common.plotting import DIV_CMAP, INK, SEQ_CMAP, finish, label, parliaments, years


def fig_volume(df: pd.DataFrame, frac: float):
    """Speeches per year and parliament (estimated from a random sample)."""
    counts = df.groupby([years(df).rename("year"), C.SOURCE]).size().unstack().div(frac).round()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for p in parliaments(df):
        s = counts[p].dropna()
        ax.plot(s.index, s.values, color=C.PALETTE[p], label=label(p))
    ax.set_ylabel("speeches per year (estimated)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v >= 1000 else f"{v:.0f}"))
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.02))
    finish(fig, "How many speeches, when", f"All splits combined, estimated from a {frac:.0%} random sample")
    return fig, "Coverage differs by chamber: UK Commons stops in 2019, Italy covers 2006–2022 only, Assemblée nationale starts in 2007.", counts


def fig_length(df: pd.DataFrame):
    """Speech length distribution, one panel per parliament."""
    parl = parliaments(df)
    fig, axes = plt.subplots(1, len(parl), figsize=(12, 3.2), sharex=True, sharey=True)
    words = np.expm1(df["log_n_words"])
    bins = np.logspace(0, np.log10(max(words.max(), 10)), 40)
    stats = {}
    for ax, p in zip(np.atleast_1d(axes), parl):
        w = words[df[C.SOURCE] == p]
        ax.hist(w, bins=bins, color=C.PALETTE[p], edgecolor=INK["surface"], linewidth=0.6,
                weights=np.full(len(w), 100 / len(w)))
        ax.axvline(w.median(), color=INK["primary"], linewidth=1)
        ax.text(w.median() * 1.15, ax.get_ylim()[1] * 0.92, f"median {w.median():.0f}", fontsize=8.5,
                color=INK["secondary"])
        ax.set_xscale("log")
        ax.set_title(label(p), fontsize=10)
        ax.set_xlabel("words (log scale)")
        stats[p] = w.describe(percentiles=[.1, .5, .9]).round(0)
    np.atleast_1d(axes)[0].set_ylabel("% of speeches")
    finish(fig, "Speech length", "Many speeches are very short (procedural interventions)")
    return fig, "Short speeches carry few lexicon words, so their raw emotion score is unreliable (see the next figure).", pd.DataFrame(stats)


def fig_lexicon_funnel(df: pd.DataFrame):
    """Raw NRC mean vs number of rated words: the reason for shrinkage."""
    n = lexicon_hits(df)
    ok = n > 0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    edges = np.unique(np.round(np.logspace(0, np.log10(max(n.max(), 2)), 25)))
    table = {}
    for ax, (axis, (L, _)) in zip(axes, C.AXES.items()):
        y = df[f"nrc_{L}_mean"].to_numpy()
        ax.hexbin(n[ok], y[ok], xscale="log", gridsize=45, cmap=SEQ_CMAP, mincnt=1, bins="log",
                  linewidths=0.2, edgecolors=INK["surface"])
        bin_id = np.digitize(n[ok], edges)
        g = pd.DataFrame({"b": bin_id, "y": y[ok], "n": n[ok]}).groupby("b")
        q = g["y"].quantile([0.05, 0.5, 0.95]).unstack()
        x = g["n"].median()
        ax.plot(x, q[0.5], color=INK["primary"], linewidth=2, label="median")
        ax.plot(x, q[0.05], color=INK["primary"], linewidth=1, linestyle=(0, (1, 2)), label="5th / 95th percentile")
        ax.plot(x, q[0.95], color=INK["primary"], linewidth=1, linestyle=(0, (1, 2)))
        ax.set_xlabel("number of NRC-rated words in the speech (log)")
        ax.set_ylabel(f"raw nrc_{L}_mean")
        ax.set_title(axis.capitalize())
        table[axis] = pd.DataFrame({"median_hits": x, "p05": q[0.05], "median": q[0.5], "p95": q[0.95]}).round(3)
    axes[0].legend(loc="lower right")
    finish(fig, "The raw lexicon score is noisy for short speeches",
           "Each hexagon counts speeches (darker = more). The 5–95% band narrows as rated words accumulate")
    return (fig, "With 1–2 rated words the score spans almost the whole scale; past ~30 words it stabilises. "
                 "Short speeches need to be shrunk toward a prior, or excluded.",
            pd.concat(table, axis=1))


def fig_coverage(df: pd.DataFrame):
    """Share of speeches per lexicon-evidence bin, per parliament (100% stacked bars)."""
    labels = ["0", "1–2", "3–5", "6–10", "11–30", "31–100", "100+"]
    bins = pd.cut(lexicon_hits(df), [-1, 0, 2, 5, 10, 30, 100, np.inf], labels=labels)
    share = pd.crosstab(df[C.SOURCE], bins, normalize="index").mul(100).reindex(parliaments(df))
    colors = C.ORDINAL  # ordinal ramp: lightest step still visible on the surface
    fig, ax = plt.subplots(figsize=(10, 3.6))
    left = np.zeros(len(share))
    for lab, col in zip(labels, colors):
        ax.barh([label(p) for p in share.index], share[lab], left=left, color=col,
                edgecolor=INK["surface"], linewidth=2, height=0.62, label=lab)
        left += share[lab].to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of speeches")
    ax.grid(axis="y", visible=False)
    ax.legend(title="NRC-rated words", ncol=7, loc="upper left", bbox_to_anchor=(0, -0.22),
              title_fontsize=9)
    finish(fig, "How much lexicon evidence each speech has")
    return fig, "French chambers have markedly less lexicon evidence per speech (shorter speeches, translated text).", share.round(1)


def fig_nrc_by_parliament(df: pd.DataFrame, min_hits: int = 30):
    """Distribution of raw valence / arousal per parliament, reliable speeches only."""
    sub = df[lexicon_hits(df) >= min_hits]
    parl = parliaments(sub)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    stats = {}
    for ax, (axis, (L, _)) in zip(axes, C.AXES.items()):
        data = [sub.loc[sub[C.SOURCE] == p, f"nrc_{L}_mean"].to_numpy() for p in parl]
        bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops={"color": INK["primary"], "linewidth": 1.5},
                        whiskerprops={"color": INK["axis"]}, capprops={"color": INK["axis"]})
        for patch, p in zip(bp["boxes"], parl):
            patch.set(facecolor=C.PALETTE[p], edgecolor=INK["surface"], linewidth=1.5)
        ax.set_yticks(range(1, len(parl) + 1), [label(p) for p in parl])
        ax.axvline(0.5, color=INK["muted"], linewidth=1)
        ax.text(0.5, 0.45, " neutral", ha="left", va="bottom", fontsize=8.5, color=INK["muted"])
        ax.set_title(axis.capitalize())
        ax.set_xlabel(f"raw nrc_{L}_mean (speeches with ≥ {min_hits} rated words)")
        stats[axis] = pd.Series({p: np.median(d) for p, d in zip(parl, data)})
    axes[0].invert_yaxis()
    finish(fig, "Raw lexicon emotion by parliament", "Boxes: interquartile range; line: median; whiskers: 1.5 × IQR")
    return fig, "All chambers sit slightly on the positive side of neutral; differences between chambers are small next to the within-chamber spread.", pd.DataFrame(stats).round(3)


def fig_va_plane(df: pd.DataFrame, min_hits: int = 30):
    """Valence-arousal plane: density of speeches (left) and zoom on parliament means (right)."""
    sub = df[lexicon_hits(df) >= min_hits]
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    ax.hexbin(sub["nrc_V_mean"], sub["nrc_A_mean"], gridsize=55, cmap=SEQ_CMAP, mincnt=1,
              bins="log", linewidths=0.2, edgecolors=INK["surface"])
    for a in (ax.axvline(0.5), ax.axhline(0.5)):
        a.set(color=INK["muted"], linewidth=1)
    ax.set_xlabel("valence (raw nrc_V_mean)")
    ax.set_ylabel("arousal (raw nrc_A_mean)")
    ax.set_title("All speeches (darker = more speeches)")

    g = sub.groupby(C.SOURCE)[["nrc_V_mean", "nrc_A_mean"]]
    means, sem = g.mean().reindex(parliaments(sub)), (g.std() / np.sqrt(g.size().to_numpy()[:, None])).reindex(parliaments(sub))
    for p, (v, a) in means.iterrows():
        zoom.errorbar(v, a, xerr=1.96 * sem.loc[p, "nrc_V_mean"], yerr=1.96 * sem.loc[p, "nrc_A_mean"],
                      fmt="o", markersize=9, color=C.PALETTE[p], ecolor=C.PALETTE[p], elinewidth=1.5,
                      markeredgecolor=INK["surface"], markeredgewidth=2, label=label(p))
        zoom.annotate(label(p), (v, a), xytext=(9, 6), textcoords="offset points", fontsize=9,
                      color=INK["primary"])
    zoom.margins(0.25)
    zoom.set_xlabel("mean valence")
    zoom.set_ylabel("mean arousal")
    zoom.set_title("Parliament means (± 95% CI), zoomed")
    rho = sub["nrc_V_mean"].corr(sub["nrc_A_mean"], method="spearman")
    finish(fig, "Valence and arousal are two different dimensions",
            f"Speeches with ≥ {min_hits} rated words; Spearman ρ(valence, arousal) = {rho:.2f}")
    return (fig, "The two axes are almost unrelated, so they are scored separately. Chamber means differ by "
                 "a few hundredths: small next to the spread between speeches, but statistically clear.",
            means.round(4))


ARTIFACT_FEATURES = ["exclamation_density", "question_density", "interruption_cue_present",
                     "native_applause_cue", "native_laughter_cue", "uppercase_word_fraction"]


def fig_artifacts(df: pd.DataFrame):
    """Punctuation / stage-direction features by parliament: transcription conventions differ."""
    feats = [f for f in ARTIFACT_FEATURES if f in df.columns]
    parl = parliaments(df)
    means = df.groupby(C.SOURCE)[feats].mean().reindex(parl)
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.4))
    for ax, f in zip(axes.ravel(), feats):
        ax.bar(range(len(parl)), means[f], color=[C.PALETTE[p] for p in parl], width=0.7,
               edgecolor=INK["surface"], linewidth=2)
        ax.set_xticks(range(len(parl)), [label(p).replace(" ", "\n", 1) for p in parl], fontsize=8)
        ax.set_title(f, fontsize=9.5)
        ax.grid(axis="x", visible=False)
    for ax in axes.ravel()[len(feats):]:
        ax.set_visible(False)
    finish(fig, "Transcription conventions differ between parliaments",
           "Mean value per speech. French transcripts record stage directions that UK/US records omit")
    return (fig, "Raw punctuation and stage-direction features are not comparable across chambers, "
                 "so every indicator is standardised within its parliament before being combined.",
            means.T.round(4))


CORR_FEATURES = ["nrc_V_mean", "nrc_A_mean", "nrc_D_mean", "nrc_word_coverage", "log_n_words",
                 "ctx_extreme_negative_fraction", "ctx_extreme_positive_fraction", "ctx_high_arousal_fraction",
                 "en_positive_frame_density", "en_negative_frame_density", "en_confrontation_density",
                 "en_cooperation_density", "en_thanks_density", "en_intensifier_density",
                 "en_hedging_density", "en_pronoun_we_density", "en_pronoun_you_density",
                 "exclamation_density", "question_density", "negation_word_fraction"]


def fig_correlation(df: pd.DataFrame, min_hits: int = 10):
    """Spearman correlations between key companion measures (diverging scale)."""
    feats = [f for f in CORR_FEATURES if f in df.columns]
    corr = df.loc[lexicon_hits(df) >= min_hits, feats].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(corr, cmap=DIV_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(feats)), feats, rotation=90, fontsize=8)
    ax.set_yticks(range(len(feats)), feats, fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(feats)):
        for j in range(len(feats)):
            if i != j and abs(corr.iat[i, j]) >= 0.3:
                ax.text(j, i, f"{corr.iat[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if abs(corr.iat[i, j]) > 0.6 else INK["primary"])
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.outline.set_visible(False)
    cb.set_label("Spearman ρ", color=INK["secondary"])
    finish(fig, "Which companion measures move together",
           f"Speeches with ≥ {min_hits} rated words; values shown where |ρ| ≥ 0.3")
    return fig, "Framing and confrontation markers correlate with lexicon valence, which supports using them as extra indicators.", corr.round(2)


def fig_themes(df: pd.DataFrame, theme_counts: pd.DataFrame, min_hits: int = 2):
    """Theme prevalence per parliament (sequential heatmap)."""
    share = (theme_counts >= min_hits).groupby(df[C.SOURCE]).mean().mul(100).reindex(parliaments(df))
    share.columns = [c.removeprefix("theme_").replace("_", " ") for c in share.columns]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    im = ax.imshow(share.to_numpy(), cmap=SEQ_CMAP, aspect="auto", vmin=0)
    ax.set_xticks(range(share.shape[1]), share.columns, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(share.shape[0]), [label(p) for p in share.index])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    vmax = share.to_numpy().max()
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.iat[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if v > 0.55 * vmax else INK["primary"])
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.outline.set_visible(False)
    cb.set_label("% of speeches", color=INK["secondary"])
    finish(fig, "What parliaments talk about",
           f"% of speeches with ≥ {min_hits} terms of the theme (organisers' FR/EN/IT dictionary)")
    return fig, "Theme prevalence varies by chamber, so 'emotion beyond the topic' must control for theme.", share.round(1)


def fig_trend(df: pd.DataFrame, values: pd.DataFrame, title: str, subtitle: str, min_count: int = 50):
    """Yearly mean of valence and arousal per parliament (two panels, one y-axis each)."""
    year = years(df)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    table = {}
    for ax, (axis, (_, target)) in zip(axes, C.AXES.items()):
        g = values[target].groupby([df[C.SOURCE], year])
        mean, count = g.mean(), g.size()
        mean = mean[count >= min_count]
        for p in parliaments(df):
            if p in mean.index.get_level_values(0):
                s = mean.loc[p]
                ax.plot(s.index, s.values, color=C.PALETTE[p], label=label(p))
        ax.set_title(axis.capitalize())
        ax.set_xlabel("year")
        table[axis] = mean.unstack(0)
    axes[0].set_ylabel("mean score")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    finish(fig, title, subtitle)
    return fig, f"Years with fewer than {min_count} sampled speeches are hidden.", pd.concat(table, axis=1).round(4)


def fig_glove_map(df: pd.DataFrame, n_max: int = 4000):
    """2-D PCA of the GloVe mean vectors: one panel per parliament on a grey background."""
    cols = [c for c in df.columns if c.startswith("glove_mean_")]
    sub = df.sample(frac=1, random_state=0).groupby(C.SOURCE).head(n_max)   # <= n_max per parliament
    X = sub[cols].to_numpy(np.float64)
    X = X - X.mean(axis=0)
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    xy = X @ vt[:2].T
    explained = (s[:2] ** 2 / (s ** 2).sum() * 100).round(1)
    parl = parliaments(sub)
    fig, axes = plt.subplots(1, len(parl), figsize=(13, 3.2), sharex=True, sharey=True)
    for ax, p in zip(np.atleast_1d(axes), parl):
        mask = (sub[C.SOURCE] == p).to_numpy()
        ax.scatter(xy[~mask, 0], xy[~mask, 1], s=3, color=INK["grid"], linewidths=0)
        ax.scatter(xy[mask, 0], xy[mask, 1], s=3, color=C.PALETTE[p], linewidths=0, alpha=0.6)
        ax.set_title(label(p), fontsize=10)
        ax.set_xlabel(f"PC1 ({explained[0]}%)")
    np.atleast_1d(axes)[0].set_ylabel(f"PC2 ({explained[1]}%)")
    finish(fig, "Semantic map of speeches (GloVe, 2-D PCA)", "Coloured: the parliament; grey: all others")
    centroids = pd.DataFrame(xy, columns=["pc1", "pc2"]).groupby(sub[C.SOURCE].to_numpy()).mean()
    return fig, "Chambers occupy partly different semantic regions (topics, translation), a source of distribution shift.", centroids.round(3)


def fig_duplicates(df: pd.DataFrame, top: int = 12):
    text = df[C.TEXT].fillna("").str.strip()
    counts = text.groupby([df[C.SOURCE], text]).transform("size")
    share = (counts >= 3).groupby(df[C.SOURCE]).mean().mul(100).reindex(parliaments(df))
    frequent = (pd.DataFrame({"source": df[C.SOURCE], "text": text}).value_counts().head(top)
                .rename("count").reset_index())
    frequent["text"] = frequent["text"].str[:90]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.barh([label(p) for p in share.index], share, color=[C.PALETTE[p] for p in share.index],
            height=0.6, edgecolor=INK["surface"], linewidth=2)
    for y, v in enumerate(share):
        ax.text(v, y, f" {v:.1f}%", va="center", fontsize=9, color=INK["secondary"])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of speeches whose exact text appears ≥ 3 times in the sample")
    finish(fig, "Boilerplate: identical speeches", "Procedural formulas repeated word for word")
    return (fig, "Repeated formulas carry no individual emotion; they set the emotional 'floor' of each chamber. "
                 "Lower bound: computed within the sample. Most frequent texts in the data table.", frequent)


def fig_shift(df: pd.DataFrame, top: int = 15):
    cols = [c for c in numeric_columns(df) if not c.startswith("glove_")]
    train, test, italia = (df[df["split"] == s] for s in ("train", "test", "italia"))
    rows = []
    for c in cols:
        a = train[c].dropna()
        rows.append({"feature": c,
                     "train vs test": ks_2samp(a, test[c].dropna()).statistic if len(test) else np.nan,
                     "train vs Italy": ks_2samp(a, italia[c].dropna()).statistic if len(italia) else np.nan})
    ks = pd.DataFrame(rows).set_index("feature").sort_values("train vs Italy", ascending=False)
    show = ks.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(show))
    ax.barh(y + 0.2, show["train vs Italy"], height=0.38, color=C.PALETTE["italia"], label="train vs Italy")
    ax.barh(y - 0.2, show["train vs test"], height=0.38, color=INK["muted"], label="train vs test (control)")
    ax.set_yticks(y, show.index, fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Kolmogorov–Smirnov statistic (0 = same distribution, 1 = disjoint)")
    ax.legend(loc="lower right")
    finish(fig, "Distribution shift", f"Top {top} features that differ most between train and Italy")
    return (fig, "Train vs test is small but not zero (KS ≤ 0.05), and comes from the French chambers (Sénat up to "
                 "0.1): same dates, but fewer repeated boilerplate texts in test, as if identical texts were grouped "
                 "in one split. Italy differs strongly on surface and native-language features.", ks.round(3))

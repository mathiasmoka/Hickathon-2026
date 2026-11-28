"""Figures of the detector report. Each returns (figure, caption, data), as everywhere in the project."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import config as C
from src.common.plotting import INK, SEQ_CMAP, end_labels, finish, label

from . import config as K

LANG_COLORS = {"en": C.PALETTE["us_congress"], "fr": C.PALETTE["assemblee"]}
LANG_NAMES = {"en": "English", "fr": "French"}


def _post_band(ax) -> None:
    from src.eda.t5_generative_ai.analysis import release_marks
    release_marks(ax)


# ------------------------------------------------------------ zero-shot ---
def fig_perplexity(res: pd.DataFrame, scorer: str):
    """Median log-perplexity / burstiness / Binoculars per half-year and chamber, AI versions as reference."""
    metrics = [("log_ppl", "log-perplexity (mean token NLL)"), ("burstiness", "burstiness (std of token NLL)")]
    if "binoculars" in res and res["binoculars"].notna().any():
        metrics.append(("binoculars", "Binoculars score"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.5 * len(metrics), 4.4))
    tables = {}
    for ax, (metric, ylabel) in zip(np.atleast_1d(axes), metrics):
        real = res[res["kind"] == "real"]
        for p in K.SOURCES:
            s = real[real[C.SOURCE] == p].groupby("half")[metric]
            med, lo, hi, n = s.median(), s.quantile(0.25), s.quantile(0.75), s.size()
            med = med[n >= 40]
            ax.plot(med.index + 0.25, med.values, color=C.PALETTE[p], linewidth=2, label=label(p))
            ax.fill_between(med.index + 0.25, lo[med.index], hi[med.index], color=C.PALETTE[p], alpha=0.10, linewidth=0)
            tables[(p, metric)] = med.round(3)
        for kind, style in (("AI version", "--"), ("AI paraphrase", "--"), ("human original", ":")):
            for lang, col in LANG_COLORS.items():
                v = res[(res["kind"] == kind) & (res[C.SOURCE].map(K.LANG) == lang)][metric].median()
                if np.isfinite(v):
                    ax.axhline(v, color=col, linestyle=style, linewidth=1.1)
                    ax.annotate(f"{kind}, {lang.upper()}", (0.01, v), xycoords=("axes fraction", "data"),
                                xytext=(0, 2), textcoords="offset points", va="bottom", fontsize=7.5,
                                color=INK["secondary"])
        _post_band(ax)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("half-year")
    np.atleast_1d(axes)[0].legend(loc="lower left", fontsize=8.5)
    finish(fig, "Do speeches become more predictable to a language model?",
           f"{scorer} scores 256 tokens of each sampled speech; lines = median (band: IQR); "
           "dashed = AI versions of the training pairs, dotted = their human originals")
    return (fig, "LLM-written text is more predictable to a language model (lower perplexity), more uniform "
                 "(lower burstiness) and has a lower Binoculars score (perplexity relative to what a second model "
                 "expects). A chamber drifting toward the dashed lines after ChatGPT would be a trace of AI "
                 "drafting that needs no training data. Transcription noise keeps real speeches above them.",
            pd.DataFrame(tables))


def fig_zero_shot(res: pd.DataFrame, fpr: float = 0.01):
    """Zero-shot detectors on the labelled pairs (ROC), and the share of real speeches they flag."""
    from sklearn.metrics import roc_auc_score, roc_curve

    pairs = res[res["kind"].isin(["AI version", "AI paraphrase", "human original"])].copy()
    pairs["y"] = (pairs["kind"] != "human original").astype(int)
    pairs["lang"] = pairs[C.SOURCE].map(K.LANG)
    metrics = [m for m in ("binoculars", "log_ppl") if m in pairs and pairs[m].notna().any()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 2.2]})
    aucs, tables, ends = {}, {}, []
    for metric, style in zip(metrics, ("-", "--")):
        for lang, col in LANG_COLORS.items():
            s = pairs[pairs["lang"] == lang].dropna(subset=[metric])
            if s["y"].nunique() < 2:
                continue
            fp, tp, _ = roc_curve(s["y"], -s[metric])            # lower = AI
            aucs[(metric, lang)] = roc_auc_score(s["y"], -s[metric])
            axes[0].plot(fp, tp, color=col, linestyle=style, linewidth=1.8,
                         label=f"{metric}, {LANG_NAMES[lang]}  AUC {aucs[(metric, lang)]:.3f}")
    axes[0].plot([0, 1], [0, 1], color=INK["axis"], linewidth=1)
    axes[0].set_xlabel("false-positive rate")
    axes[0].set_ylabel("true-positive rate")
    axes[0].set_title("Labelled pairs, no training", fontsize=10)
    axes[0].legend(loc="lower right", fontsize=7.5)
    m = metrics[0] if metrics else None
    real = res[res["kind"] == "real"].dropna(subset=[m]) if m else pd.DataFrame()
    for p in K.SOURCES:
        r = real[real[C.SOURCE] == p] if len(real) else real
        if r.empty:
            continue
        thr = np.quantile(r.loc[r["half"] < 2022, m], fpr)       # lower tail = AI-like
        g = (r[m] < thr).groupby(r["half"])
        share, n = g.mean() * 100, g.size()
        share = share[n >= 40]
        axes[1].plot(share.index + 0.25, share.values, color=C.PALETTE[p], linewidth=2)
        if len(share):
            ends.append((share.index[-1] + 0.25, share.values[-1], label(p), C.PALETTE[p]))
        tables[p] = share.round(2)
    axes[1].axhline(fpr * 100, color=INK["axis"], linewidth=1)
    _post_band(axes[1])
    end_labels(axes[1], ends)
    axes[1].set_ylabel(f"% of sampled speeches below the 2016-21 {fpr:.0%} quantile")
    axes[1].set_xlabel("half-year")
    finish(fig, "Zero-shot detection: no training, no label",
           f"{m or 'no score'} of the scorer LM; threshold = {fpr:.0%} quantile of the same chamber's 2016-21 speeches")
    table = pd.DataFrame(tables)
    return (fig, "AUC on the labelled pairs: " + ", ".join(f"{k[0]} {k[1].upper()} {v:.3f}" for k, v in aucs.items())
            + ". Zero-shot detectors need no training data, so they do not overfit one generator's style, but "
              "they are sensitive to the genre: transcribed oral speech is far from the web text the scorer LM "
              "was trained on.", table)


# ---------------------------------------------------------------- detector ---
def fig_detector(oof: pd.DataFrame, prev: pd.DataFrame, run: str, fpr: float = 0.01):
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 2.2]})
    ax = axes[0]
    aucs = {}
    for lang, col in LANG_COLORS.items():
        s = oof[oof["lang"] == lang]
        if s["y"].nunique() < 2:
            continue
        fp, tp, _ = roc_curve(s["y"], s["score"])
        aucs[lang] = roc_auc_score(s["y"], s["score"])
        ax.plot(fp, tp, color=col, linewidth=2, label=f"{LANG_NAMES[lang]}  AUC {aucs[lang]:.3f}")
    ax.plot([0, 1], [0, 1], color=INK["axis"], linewidth=1)
    ax.axvline(fpr, color=INK["muted"], linewidth=0.8, linestyle="--")
    ax.set_xlabel("false-positive rate (human flagged as AI)")
    ax.set_ylabel("true-positive rate")
    ax.set_title("Held-out pairs (folds by speech)", fontsize=10)
    ax.legend(loc="lower right", fontsize=8.5)
    ax = axes[1]
    ends = []
    for p in K.SOURCES:
        s = prev[prev[C.SOURCE] == p].set_index("half")
        if s.empty:
            continue
        ax.plot(s.index + 0.25, s["flagged_pct"], color=C.PALETTE[p], linewidth=2)
        ax.fill_between(s.index + 0.25, s["ci_low"], s["ci_high"], color=C.PALETTE[p], alpha=0.12, linewidth=0)
        ends.append((s.index[-1] + 0.25, s["flagged_pct"].iloc[-1], label(p), C.PALETTE[p]))
    ax.axhline(fpr * 100, color=INK["axis"], linewidth=1)
    _post_band(ax)
    end_labels(ax, ends)
    ax.set_ylabel("% of speeches flagged as AI-like")
    ax.set_xlabel("half-year")
    ax.set_title(f"Real speeches, threshold = {fpr:.0%} false positives on held-out 2016–21 speeches", fontsize=10)
    finish(fig, "A speech-level detector trained on AI versions of real speeches", f"run {run}")
    table = prev.pivot(index="half", columns=C.SOURCE, values="flagged_pct").round(2)
    return (fig, "Held-out AUC: " + ", ".join(f"{LANG_NAMES[k]} {v:.3f}" for k, v in aucs.items())
            + f". The right panel is {fpr:.0%} before 2022 by construction; a lasting rise after ChatGPT estimates "
              "the share of speeches that look like the generators' drafting. A flag is never a judgement about "
              "one speech or member.", table)


def fig_generalization(m: dict, logo: pd.DataFrame):
    """AUC per generator and per task (out-of-fold), and on generators never seen in training."""
    by_gen, by_task = pd.DataFrame(m["auc_by_generator"]), pd.DataFrame(m["auc_by_task"])
    n = 2 + (not logo.empty)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2))
    tables = []
    for ax, df, col, title in ((axes[0], by_gen, "generator", "AUC by generator"),
                               (axes[1], by_task, "task", "AUC by task")):
        if df.empty:
            ax.set_visible(False)
            continue
        piv = df.pivot(index=col, columns="lang", values="auc")
        ax.imshow(piv.values, cmap=SEQ_CMAP, vmin=0.5, vmax=1, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [LANG_NAMES.get(c, c) for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=8)
        ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.5,
                            color="white" if v > 0.8 else INK["primary"])
        ax.set_title(title, fontsize=10)
        tables.append(piv.add_prefix(f"{col}: "))
    if not logo.empty:
        ax = axes[2]
        piv = logo.pivot(index="held_out_generator", columns="model", values="auc")
        y = np.arange(len(piv))
        h = 0.8 / piv.shape[1]
        for k, c in enumerate(piv.columns):
            ax.barh(y + k * h, piv[c], height=h, color=LANG_COLORS.get(c, INK["secondary"]),
                    label=LANG_NAMES.get(c, c))
        ax.set_yticks(y + 0.4 - h / 2, piv.index, fontsize=8)
        ax.set_xlim(0.5, 1)
        ax.set_xlabel("AUC")
        ax.set_title("Generator never seen in training", fontsize=10)
        ax.legend(fontsize=8)
        tables.append(piv.add_prefix("unseen: "))
    finish(fig, "Does the detector generalise?", "out-of-fold AUC, human originals vs each slice of AI text")
    return (fig, "A light polish is the hardest case (closest to the human text), a full draft the easiest. The "
                 "unseen-generator panel is the honest estimate for AI tools we did not simulate: a detector that "
                 "only knows one model's style drops there.", pd.concat(tables, axis=1) if tables else None)


def fig_mixture(scored: pd.DataFrame, mix: pd.DataFrame):
    """US Congress: supervised detector vs unsupervised Poisson mixture, per half-year, and their agreement."""
    from scipy.stats import spearmanr

    us = scored[(scored[C.SOURCE] == "us_congress") & ~scored["calib"]]
    det = us.groupby("half")["flag"].agg(["mean", "size"])
    det = det[det["size"] >= 100]["mean"] * 100
    mx = mix.groupby("half")["p_ai"].agg(["mean", "size"])
    mx = mx[mx["size"] >= 50]["mean"] * 100
    both = us.merge(mix[[C.ID, "p_ai", "post"]], on=C.ID)
    rho = spearmanr(both["score"], both["p_ai"]).statistic if len(both) > 30 else np.nan
    post = both[both["post"]]
    rho_post = spearmanr(post["score"], post["p_ai"]).statistic if len(post) > 30 else np.nan
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    ax.plot(det.index + 0.25, det.values, color=C.PALETTE["us_congress"], linewidth=2, label="detector: % flagged")
    ax.plot(mx.index + 0.25, mx.values, color=INK["secondary"], linewidth=2, linestyle="--",
            label="Poisson mixture: mean P(AI)")
    ax.axhline(mix.attrs.get("floor", np.nan) * 100, color=INK["axis"], linewidth=1)
    _post_band(ax)
    ax.set_ylabel("%")
    ax.set_xlabel("half-year")
    ax.legend(fontsize=8.5, loc="upper left")
    ax = axes[1]
    if len(post):
        bins = pd.qcut(post["score"].rank(method="first"), 10, labels=False) + 1
        g = post.groupby(bins)["p_ai"].mean() * 100
        ax.bar(g.index, g.values, color=C.PALETTE["us_congress"])
        ax.set_xlabel("detector score decile (after ChatGPT)")
        ax.set_ylabel("mean P(AI), mixture (%)")
    finish(fig, "Two independent detectors on US Congress speeches",
           "supervised (synthetic pairs) vs unsupervised (marker counts, no generated text); test split")
    table = pd.DataFrame({"detector % flagged": det, "mixture mean P(AI) %": mx}).round(2)
    table.attrs.update(spearman_all=rho, spearman_post=rho_post)
    return (fig, f"Spearman correlation of the two speech-level scores: {rho:.2f} overall, {rho_post:.2f} after "
                 "ChatGPT. The mixture never sees a generated text and the detector never sees a marker list: if "
                 "both rise in the same half-years and rank the same speeches high, the signal is not an "
                 "artefact of one method. The grey line is the mixture's false-positive floor (pre-release mean).",
            table)


def fig_crossings(cross: pd.DataFrame):
    dims = [d for d in ("genre", "length", "theme") if (cross["dimension"] == d).any()]
    fig, axes = plt.subplots(len(dims), 3, figsize=(14, 2.6 + 2.2 * len(dims)), squeeze=False)
    for i, dim in enumerate(dims):
        for j, p in enumerate(K.SOURCES):
            ax = axes[i, j]
            d = cross[(cross["dimension"] == dim) & (cross[C.SOURCE] == p)]
            piv = d.pivot(index="category", columns="period", values="flagged_pct")
            if piv.empty:
                ax.set_visible(False)
                continue
            piv = piv.sort_values(piv.columns[-1])
            y = np.arange(len(piv))
            for period, mk, col in (("before", "o", INK["muted"]), ("after", "D", C.PALETTE[p])):
                if period in piv:
                    ax.scatter(piv[period], y, marker=mk, color=col, s=24, zorder=3, label=period)
            if {"before", "after"} <= set(piv.columns):
                ax.hlines(y, piv["before"], piv["after"], color=INK["axis"], linewidth=1)
            ax.set_yticks(y, piv.index, fontsize=7.5)
            ax.set_title(f"{label(p)} · {dim}", fontsize=9.5)
            ax.set_xlabel("% flagged")
            if i == 0 and j == 0:
                ax.legend(fontsize=7.5)
    finish(fig, "Where are the AI-like speeches?", "share flagged before (2016–mid-2022) vs after (2023+) ChatGPT")
    return (fig, "Detector flags by genre, length and dominant theme. A rise concentrated in written genres "
                 "(tributes, recognitions) and in prepared lengths points to staff drafting; a rise everywhere would "
                 "rather suggest a detector drift.", cross.round(2))

"""Share of AI-like speeches among LONG speeches only, and how it moves with the length threshold.

    python -m src.t5_llm_detector long        # needs reports/t5_detector/baselines/scores.parquet (baselines step)

Why: a short reply ("I yield back", "Très bien !") is almost never drafted with a chatbot, and it carries too few
words for any detector. Prepared statements are where AI drafting is plausible and detectable, so the share of
AI-like speeches is re-estimated on speeches of at least `MAIN_THRESHOLD` words (and, as a sensitivity check, on
every threshold of `THRESHOLDS`).

Each detector is RE-CALIBRATED inside each length subset: its threshold is the 99th percentile of that chamber's
pre-ChatGPT speeches of the same length class, so "1 % flagged before ChatGPT" still holds by construction and a
rise after 2023 cannot come from long speeches simply scoring higher. The Poisson mixture keeps its P(AI) > 0.5
rule (it is a probability, not a score to threshold), so its pre-release level is shown as its floor.

Outputs in reports/t5_detector/baselines/:
    long_prevalence.csv   detector, min_words, source, half, n, flagged_pct, ci_low, ci_high
    long_summary.csv      detector, min_words, source, before (2019 - mid-2022), after (2023+), ratio, n_after
    01_long_speeches.png  share flagged per half-year, all speeches vs long speeches, per chamber (lexicon)
    02_length_sensitivity.png  after / before ratio as a function of the length threshold, per detector
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import config as C
from src.common.plotting import INK, finish, set_style

from . import config as K
from .baselines import OUT_DIR

MAIN_THRESHOLD = 300                     # words: "prepared speech" cut used in the EDA diff-in-diff (fig. 12)
THRESHOLDS = [100, 200, 300, 400, 500, 700]
DETECTORS = {"lexicon": ("density", 2019, 2022, "Lexicon threshold"),
             "tfidf_v0": ("v0_score", 2016, 2022, "TF-IDF v0"),
             "mixture": ("p_ai", None, None, "Poisson mixture")}
MIN_CELL = 80


def _flags(sub: pd.DataFrame, det: str) -> pd.Series:
    col, y0, y1, _ = DETECTORS[det]
    if det == "mixture":
        return sub[col] > 0.5
    ref = sub[(sub["half"] >= y0) & (sub["half"] < y1)]
    thr = ref.groupby(C.SOURCE)[col].quantile(0.99)
    return sub[col] > sub[C.SOURCE].map(thr)


def compute(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prev, summ = [], []
    for det, (col, *_r) in DETECTORS.items():
        if col not in scores:
            continue
        base = scores.dropna(subset=[col])
        for t in THRESHOLDS:
            sub = base[base["n_words"] >= t].copy()
            if sub.empty:
                continue
            sub["flag"] = _flags(sub, det)
            for (src, half), g in sub.groupby([C.SOURCE, "half"]):
                if len(g) < MIN_CELL:
                    continue
                p = g["flag"].mean()
                se = np.sqrt(p * (1 - p) / len(g))
                prev.append({"detector": det, "min_words": t, C.SOURCE: src, "half": half, "n": len(g),
                             "flagged_pct": 100 * p, "ci_low": 100 * max(p - 1.96 * se, 0), "ci_high": 100 * (p + 1.96 * se)})
            for src, g in sub.groupby(C.SOURCE):
                b = g[(g["half"] >= 2019) & (g["half"] < 2022.5)]
                a = g[g["half"] >= 2023]
                if len(b) < MIN_CELL or len(a) < MIN_CELL:
                    continue
                pb, pa = b["flag"].mean() * 100, a["flag"].mean() * 100
                # 95 % CI of the difference in shares (independent periods)
                se = np.sqrt(pb * (100 - pb) / len(b) + pa * (100 - pa) / len(a))
                summ.append({"detector": det, "min_words": t, C.SOURCE: src, "before": pb, "after": pa,
                             "ratio": pa / max(pb, 0.05), "diff": pa - pb, "diff_lo": pa - pb - 1.96 * se,
                             "diff_hi": pa - pb + 1.96 * se, "n_before": len(b), "n_after": len(a)})
    return pd.DataFrame(prev), pd.DataFrame(summ)


def figures(prev: pd.DataFrame, summ: pd.DataFrame) -> None:
    from src.eda.t5_generative_ai.analysis import release_marks

    set_style()
    lex = prev[prev["detector"] == "lexicon"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, src in zip(axes, K.SOURCES):
        for t, style in ((100, ":"), (MAIN_THRESHOLD, "-")):
            s = lex[(lex[C.SOURCE] == src) & (lex["min_words"] == t)].sort_values("half")
            if s.empty:
                continue
            ax.plot(s["half"] + 0.25, s["flagged_pct"], style, color=C.PALETTE[src], linewidth=2,
                    label=f"≥ {t} words")
            if t == MAIN_THRESHOLD:
                ax.fill_between(s["half"] + 0.25, s["ci_low"], s["ci_high"], color=C.PALETTE[src], alpha=0.12, linewidth=0)
        ax.axhline(1, color=INK["axis"], linewidth=1)
        release_marks(ax, labels=False)
        ax.set_title(C.PARLIAMENT_LABELS[src], fontsize=10)
        ax.set_xlabel("half-year")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("% of speeches flagged (lexicon threshold)")
    finish(fig, f"Share of AI-like speeches, all vs long (≥ {MAIN_THRESHOLD} words) speeches",
           "threshold re-calibrated inside each length class: 1 % of pre-ChatGPT speeches flagged by construction")
    fig.savefig(OUT_DIR / "01_long_speeches.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, src in zip(axes, K.SOURCES):
        for det, (_c, _a, _b, name), in DETECTORS.items():
            s = summ[(summ["detector"] == det) & (summ[C.SOURCE] == src)].sort_values("min_words")
            if len(s):
                ax.plot(s["min_words"], s["ratio"], "o-", linewidth=2, label=name)
        ax.axhline(1, color=INK["axis"], linewidth=1)
        ax.axvline(MAIN_THRESHOLD, color=INK["muted"], linewidth=0.8, linestyle="--")
        ax.set_title(C.PARLIAMENT_LABELS[src], fontsize=10)
        ax.set_xlabel("minimum speech length (words)")
    axes[0].set_ylabel("% flagged after / before ChatGPT")
    axes[0].legend(fontsize=8)
    finish(fig, "Does the rise grow when short replies are left out?",
           "after = 2023+, before = 2019 – mid-2022; dashed line = the main threshold")
    fig.savefig(OUT_DIR / "02_length_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run() -> None:
    path = OUT_DIR / "scores.parquet"
    if not path.exists():
        raise SystemExit("[t5 long] run `python -m src.t5_llm_detector baselines` first")
    scores = pd.read_parquet(path)
    prev, summ = compute(scores)
    prev.to_csv(OUT_DIR / "long_prevalence.csv", index=False)
    summ.to_csv(OUT_DIR / "long_summary.csv", index=False)
    (OUT_DIR / "long_meta.json").write_text(json.dumps({"main_threshold": MAIN_THRESHOLD, "thresholds": THRESHOLDS,
                                                         "max_words": 1500}))
    figures(prev, summ)
    main = summ[summ["min_words"] == MAIN_THRESHOLD]
    print(f"[t5 long] speeches >= {MAIN_THRESHOLD} words, % flagged before -> after:")
    for _, r in main.iterrows():
        print(f"   {r['detector']:<9} {r[C.SOURCE]:<12} {r['before']:.2f} -> {r['after']:.2f} (x{r['ratio']:.2f}, n after {r['n_after']})")
    print(f"[t5 long] -> {OUT_DIR}")


if __name__ == "__main__":
    run()

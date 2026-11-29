"""The same detectors as on the "Detectors compared" page, restricted to LONG speeches.

    python -m src.t5_llm_detector long        # needs reports/t5_detector/baselines/scores.parquet (baselines step)

Why: a short reply ("I yield back", "Très bien !") is almost never drafted with a chatbot, and it carries too few
words to be detected. Prepared statements are where AI drafting is most likely and most detectable, so we look at
the share of AI-like speeches among speeches of at least `MAIN_THRESHOLD` words.

Nothing about the detectors changes: each speech keeps the flag it received in the baselines step (lexicon
threshold, Poisson mixture P(AI) > 0.5, TF-IDF v0 threshold, all set on the full set of 100-1,500-word speeches).
Only the population changes. So the pre-ChatGPT share among long speeches is no longer 1 % by construction: it
shows whether long speeches were already flagged more often, and the before / after comparison is made within the
same length class. Other thresholds (`THRESHOLDS`) are a sensitivity check; `min_words = 100` reproduces the
"Detectors compared" page exactly. Trained runs (reports/t5_detector/runs/*/scored.parquet) are added the same way;
they only scored speeches of 120-350 words, so their thresholds stop at 300 (`RUN_THRESHOLDS`).

Outputs in reports/t5_detector/baselines/:
    long_prevalence.csv   detector, min_words, source, half, n, flagged_pct, ci_low, ci_high
    long_summary.csv      detector, min_words, source, before (2019 - mid-2022), after (2023+), ratio, diff + 95 % CI
    01_long_speeches.png  share flagged per half-year: all speeches vs long speeches, per chamber (lexicon)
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
from .baselines import OUT_DIR, WORDS

MAIN_THRESHOLD = 300                     # words: "prepared speech" cut used in the EDA diff-in-diff (fig. 12)
THRESHOLDS = [100, 200, 300, 400, 500, 700]
DETECTORS = {"lexicon": "Lexicon threshold", "tfidf_v0": "TF-IDF v0", "mixture": "Poisson mixture"}
MIN_CELL = 80


RUN_THRESHOLDS = [100, 200, 300]       # trained runs score speeches of 120-350 words only (TrainConfig.apply_words)


def run_scores() -> pd.DataFrame:
    """Flags of every trained run (reports/t5_detector/runs/<run>/scored.parquet), calibration speeches left out,
    as extra `flag_run:<name>` columns keyed by speech id."""
    out = None
    for path in sorted(K.RUNS_DIR.glob("*/scored.parquet")):
        d = pd.read_parquet(path, columns=[C.ID, C.SOURCE, "half", "n_words", "calib", "flag"])
        d = d[~d["calib"]].drop(columns="calib").rename(columns={"flag": f"flag_run:{path.parent.name}"})
        out = d if out is None else out.merge(d, on=[C.ID, C.SOURCE, "half", "n_words"], how="outer")
    return out if out is not None else pd.DataFrame()


def compute(scores: pd.DataFrame, runs: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    prev, summ = [], []
    if runs is not None and len(runs):
        scores = pd.concat([scores, runs], ignore_index=True)        # different speech sets: each column keeps its own
    dets = list(DETECTORS) + [c.removeprefix("flag_") for c in scores.columns if c.startswith("flag_run:")]
    for det in dets:
        col = f"flag_{det}"
        if col not in scores:
            continue
        base = scores.dropna(subset=[col])
        for t in (RUN_THRESHOLDS if det.startswith("run:") else THRESHOLDS):
            sub = base[base["n_words"] >= t]
            flag = sub[col].astype(bool)
            for (src, half), g in flag.groupby([sub[C.SOURCE], sub["half"]]):
                if len(g) < MIN_CELL:
                    continue
                p = g.mean()
                se = np.sqrt(p * (1 - p) / len(g))
                prev.append({"detector": det, "min_words": t, C.SOURCE: src, "half": half, "n": len(g),
                             "flagged_pct": 100 * p, "ci_low": 100 * max(p - 1.96 * se, 0), "ci_high": 100 * (p + 1.96 * se)})
            for src, g in sub.groupby(C.SOURCE):
                f = g[col].astype(bool)
                b, a = f[(g["half"] >= 2019) & (g["half"] < 2022.5)], f[g["half"] >= 2023]
                if len(b) < MIN_CELL or len(a) < MIN_CELL:
                    continue
                pb, pa = b.mean() * 100, a.mean() * 100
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
                    label="all speeches (>= 100 words)" if t == 100 else f">= {t} words")
            if t == MAIN_THRESHOLD:
                ax.fill_between(s["half"] + 0.25, s["ci_low"], s["ci_high"], color=C.PALETTE[src], alpha=0.12, linewidth=0)
        ax.axhline(1, color=INK["axis"], linewidth=1)
        release_marks(ax, labels=False)
        ax.set_title(C.PARLIAMENT_LABELS[src], fontsize=10)
        ax.set_xlabel("half-year")
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel("% of speeches flagged (lexicon threshold)")
    finish(fig, f"Share of AI-like speeches: all speeches vs long speeches (>= {MAIN_THRESHOLD} words)",
           "same detector and threshold for both lines; only the speeches counted change")
    fig.savefig(OUT_DIR / "01_long_speeches.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, src in zip(axes, K.SOURCES):
        for det, name in DETECTORS.items():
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
    if "flag_lexicon" not in scores:
        raise SystemExit("[t5 long] scores.parquet has no flags: rerun `python -m src.t5_llm_detector baselines`")
    prev, summ = compute(scores, run_scores())
    prev.to_csv(OUT_DIR / "long_prevalence.csv", index=False)
    summ.to_csv(OUT_DIR / "long_summary.csv", index=False)
    (OUT_DIR / "long_meta.json").write_text(json.dumps({"main_threshold": MAIN_THRESHOLD, "thresholds": THRESHOLDS,
                                                         "max_words": WORDS[1], "recalibrated": False,
                                                         "run_thresholds": RUN_THRESHOLDS, "run_words": [120, 350]}))
    figures(prev, summ)
    for t in (100, MAIN_THRESHOLD):
        print(f"[t5 long] speeches >= {t} words, % flagged before -> after:")
        for _, r in summ[summ["min_words"] == t].iterrows():
            print(f"   {r['detector']:<9} {r[C.SOURCE]:<12} {r['before']:.2f} -> {r['after']:.2f} "
                  f"(x{r['ratio']:.2f}, diff {r['diff']:+.2f} [{r['diff_lo']:+.2f}, {r['diff_hi']:+.2f}], n after {r['n_after']})")
    print(f"[t5 long] -> {OUT_DIR}")


if __name__ == "__main__":
    run()

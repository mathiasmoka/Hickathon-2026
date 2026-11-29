"""Label-free detectors that run on CPU, with no generated text: the reference points for the trained detectors.

    python -m src.t5_llm_detector baselines      # ~5-10 min on a laptop -> reports/t5_detector/baselines/

Two speech-level detectors are applied to every cached speech (artifacts/t5_recent_v2.parquet, templates once):

    lexicon   LLM-marker words per 1,000 words (EDA marker list, EN / FR); flag = above the 99th percentile of
              the same chamber's 2019-21 speeches (so 1 % flagged before ChatGPT, by construction).
    mixture   Poisson mixture over 19 US style markers (mixture.py), fitted on the US train split, posterior
              P(AI) on the US test split; flag = P(AI) > 0.5. US Congress only.

Outputs (population shares only: no text and no name is written):

    prevalence.csv   detector, source, half, n, flagged_pct, ci_low, ci_high, mean_score
    crossings.csv    detector, source, dimension (theme / genre / length), category, period, n, flagged_pct
    summary.json     thresholds, mixture fits, agreement of the two detectors on US test speeches
    scores.parquet   per-speech scores (id, chamber, half-year, length, theme, genre; no text) for long_speeches.py
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd

from src.common import config as C

from . import config as K
from . import data as D

OUT_DIR = K.RESULTS_DIR / "baselines"
WORDS = (100, 1500)
LENGTH_BINS = [0, 150, 250, 400, 700, 100_000]
LENGTH_LABELS = ["100-150", "150-250", "250-400", "400-700", "700+"]


def _shares(df: pd.DataFrame, detector: str, score: str, min_n: int = 150) -> pd.DataFrame:
    rows = []
    for (src, half), g in df.groupby([C.SOURCE, "half"]):
        n = len(g)
        if n < min_n:
            continue
        p = g["flag"].mean()
        se = np.sqrt(p * (1 - p) / n)
        rows.append({"detector": detector, C.SOURCE: src, "half": half, "n": n, "flagged_pct": 100 * p,
                     "ci_low": 100 * max(p - 1.96 * se, 0), "ci_high": 100 * (p + 1.96 * se),
                     "mean_score": g[score].mean()})
    return pd.DataFrame(rows)


def _crossings(df: pd.DataFrame, detector: str, min_n: int = 60) -> pd.DataFrame:
    ev = df[(df["half"] < 2022.5) | (df["half"] >= 2023)].copy()
    ev = ev[ev["half"] >= 2019]                      # before = 2019 - mid-2022, after = 2023+
    ev["period"] = np.where(ev["half"] >= 2023, "after", "before")
    rows = []
    for dim in ("theme", "genre", "length"):
        g = ev.groupby([C.SOURCE, dim, "period"])["flag"].agg(["size", "mean"]).reset_index()
        g = g[g["size"] >= min_n]
        rows.append(g.rename(columns={dim: "category", "size": "n", "mean": "flagged_pct"}).assign(dimension=dim))
    out = pd.concat(rows, ignore_index=True)
    out["flagged_pct"] *= 100
    out["detector"] = detector
    return out[["detector", C.SOURCE, "dimension", "category", "period", "n", "flagged_pct"]]


def v0_scores(df: pd.DataFrame, per_cell: int = 2500, seed: int = 0) -> pd.DataFrame | None:
    """Score a sample of speeches (<= per_cell per chamber x half-year) with the first TF-IDF detector.

    Threshold per chamber = 99th percentile of its 2016-21 speeches (1 % false positives by construction).
    """
    import warnings

    import joblib

    models = {}
    for lang in ("en", "fr"):
        path = K.RESULTS_DIR / "models" / f"detector_{lang}.joblib"
        if path.exists():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    models[lang] = joblib.load(path)
            except Exception as err:          # pickled with another scikit-learn version
                print(f"[t5 baselines] tfidf_v0 {lang} skipped: {err}")
    if not models:
        return None
    s = df[df["half"] >= 2016].sample(frac=1, random_state=seed).groupby([C.SOURCE, "half"]).head(per_cell).copy()
    s["score"] = np.nan
    for lang, m in models.items():
        idx = s.index[s[C.SOURCE].map(K.LANG) == lang]
        try:
            s.loc[idx, "score"] = m.predict_proba(D.normalize(s.loc[idx, C.TEXT], 300))[:, 1]
        except Exception as err:
            print(f"[t5 baselines] tfidf_v0 {lang} scoring failed: {err}")
    s = s.dropna(subset=["score"])
    thr = {src: float(g.loc[g["half"] < 2022, "score"].quantile(0.99)) for src, g in s.groupby(C.SOURCE)}
    s["flag"] = s["score"] > s[C.SOURCE].map(thr)
    print(f"[t5 baselines] tfidf_v0: {len(s):,} speeches scored, thresholds {thr}")
    return s


def run() -> None:
    from src.common.themes import ThemeCounter
    from src.eda.t5_generative_ai.analysis import TRIBUTE
    from src.eda.t5_generative_ai.vocabulary import marker_table

    from .mixture import mixture_scores

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = D.recent()
    df = df[(df["_date"].dt.year >= 2015) & df["n_words"].between(*WORDS) & df[C.SOURCE].isin(K.SOURCES)]
    df = df.reset_index(drop=True)
    print(f"[t5 baselines] {len(df):,} speeches of {WORDS[0]}-{WORDS[1]} words since 2015")

    # shared covariates for the crossings
    text = df[C.TEXT].fillna("")
    try:
        df["theme"] = ThemeCounter().dominant(text)
    except Exception as err:                       # theme dictionary missing (docs/)
        print(f"[t5 baselines] themes skipped: {err}")
        df["theme"] = "n/a"
    df["genre"] = np.where(text.str.lower().str.contains(TRIBUTE, regex=True), "tribute / recognition", "other")
    df["length"] = pd.cut(df["n_words"], LENGTH_BINS, labels=LENGTH_LABELS).astype(str)
    print("[t5 baselines] themes, genre and length done")

    # 1. lexicon threshold
    mt = marker_table(df)
    df["density"] = (mt["n_markers"] / mt["n_words"].clip(lower=1) * 1000).to_numpy()
    thresholds = {}
    for src, g in df.groupby(C.SOURCE):
        ref = g[g["_date"].between("2019-01-01", "2021-12-31")]["density"]
        thresholds[src] = float(ref.quantile(0.99))
    df["flag"] = df["density"] > df[C.SOURCE].map(thresholds)
    prev = [_shares(df, "lexicon", "density")]
    cross = [_crossings(df, "lexicon")]
    print(f"[t5 baselines] lexicon thresholds (markers / 1k words): {thresholds}")

    # 2. Poisson mixture (US)
    mix, fits, _ = mixture_scores(df.drop(columns=["flag"]))
    agreement = {}
    if not mix.empty:
        us = df[df[C.SOURCE] == "us_congress"].merge(mix[[C.ID, "p_ai"]], on=C.ID)
        us["flag_lex"] = us["flag"]
        us["flag"] = us["p_ai"] > 0.5
        prev.append(_shares(us, "mixture", "p_ai", min_n=100))
        cross.append(_crossings(us, "mixture", min_n=40))
        from scipy.stats import spearmanr

        post = us[us["half"] >= 2023]
        agreement = {
            "n_us_test": len(us), "spearman_all": spearmanr(us["density"], us["p_ai"]).statistic,
            "spearman_post": spearmanr(post["density"], post["p_ai"]).statistic if len(post) > 30 else None,
            "both_flagged": int((us["flag"] & us["flag_lex"]).sum()), "only_mixture": int((us["flag"] & ~us["flag_lex"]).sum()),
            "only_lexicon": int((~us["flag"] & us["flag_lex"]).sum()), "neither": int((~us["flag"] & ~us["flag_lex"]).sum()),
            "floor": mix.attrs.get("floor"),
        }
        print(f"[t5 baselines] mixture: {len(us):,} US test speeches, agreement {agreement}")

    # 3. first supervised detector (char TF-IDF + logistic regression on Qwen2.5-0.5B rewrites, reports/t5_detector/models)
    v0 = v0_scores(df)
    if v0 is not None:
        prev.append(_shares(v0, "tfidf_v0", "score"))
        cross.append(_crossings(v0, "tfidf_v0"))
        if "density" in v0:
            from scipy.stats import spearmanr

            agreement["v0_vs_lexicon_spearman"] = {src: spearmanr(g["score"], g["density"]).statistic
                                                   for src, g in v0.groupby(C.SOURCE)}

    # per-speech scores (no text) for the length analysis (long_speeches.py)
    # each detector's own flag, with the thresholds used everywhere else on the site (long_speeches.py only filters)
    scores = df[[C.ID, C.SOURCE, "half", "n_words", "density", "theme", "genre"]].copy()
    scores["flag_lexicon"] = df["flag"].to_numpy()
    if not mix.empty:
        scores = scores.merge(mix[[C.ID, "p_ai"]], on=C.ID, how="left")
        scores["flag_mixture"] = scores["p_ai"].gt(0.5).where(scores["p_ai"].notna())
    if v0 is not None:
        scores = scores.merge(v0[[C.ID, "score", "flag"]].rename(columns={"score": "v0_score", "flag": "flag_tfidf_v0"}),
                              on=C.ID, how="left")
    scores.to_parquet(OUT_DIR / "scores.parquet", index=False)

    pd.concat(prev).to_csv(OUT_DIR / "prevalence.csv", index=False)
    pd.concat(cross).to_csv(OUT_DIR / "crossings.csv", index=False)
    summary = {"generated": f"{datetime.now():%Y-%m-%d %H:%M}", "n_speeches": len(df), "words": WORDS,
               "lexicon_thresholds": thresholds, "agreement": agreement,
               "mixture_fits": fits.reset_index().rename(columns={"index": "fit"}).to_dict(orient="records")}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"[t5 baselines] -> {OUT_DIR}")


if __name__ == "__main__":
    run()

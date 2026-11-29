"""Cross-validation, generalisation tests and application of a detector to the real speeches.

* Out-of-fold scores with GroupKFold by original speech: a human speech and all its AI versions are always
  in the same fold, so the detector is never evaluated on a speech whose twin it has seen.
* Leave-one-generator-out: train on the AI text of every generator but one, test on the one left out
  (and on held-out humans). This is the honest number for "an LLM we did not train on".
* Application: threshold = `fpr` false positives on half of the held-out 2016-21 human speeches (never used
  for training); share of real speeches flagged per chamber and half-year, and its correction for the
  detector's sensitivity (Rogan-Gladen: (flagged - fpr) / (tpr - fpr)).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.common import config as C

from . import config as K
from . import data as D
from .detectors import Encoder, make_detector


def _groups(cfg: K.TrainConfig, table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{'en': rows, 'fr': rows} per language, or {'all': rows} for one multilingual detector. A language the
    encoder does not cover (camembert -> fr only) is skipped."""
    if not cfg.per_lang:
        return {"all": table}
    langs = ("en", "fr")
    if not cfg.detector.startswith("tfidf"):
        langs = tuple(lg for lg in langs if lg in K.encoder_spec(cfg.encoder).langs)
    return {lg: table[table["lang"] == lg] for lg in langs if (table["lang"] == lg).any()}


def _shared_encoder(cfg: K.TrainConfig):
    return Encoder(K.encoder_spec(cfg.encoder)) if cfg.detector == "embed_lr" else None


def _fit_predict(cfg, enc, X_tr, y_tr, X_te) -> np.ndarray:
    det = make_detector(cfg, enc).fit(X_tr, y_tr)
    score = det.predict_proba(X_te, memo=True) if cfg.detector == "embed_lr" else det.predict_proba(X_te)
    if hasattr(det, "release"):
        det.release()
    return score


def cross_validate(cfg: K.TrainConfig, table: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Out-of-fold scores, then the final detector(s) fitted on all rows. Returns ({group: detector}, oof)."""
    from sklearn.model_selection import GroupKFold

    models, oof = {}, []
    for key, t in _groups(cfg, table).items():
        X = np.array(D.normalize(t["text"], cfg.max_words, cfg.strip_stage), dtype=object)
        y, g = t["y"].to_numpy(), t["group"].to_numpy()
        enc = _shared_encoder(cfg)
        score = np.full(len(t), np.nan)
        t0 = time.time()
        for k, (tr, te) in enumerate(GroupKFold(cfg.cv_folds).split(X, y, g)):
            score[te] = _fit_predict(cfg, enc, X[tr], y[tr], X[te])
            print(f"[t5 cv] {key}: fold {k + 1}/{cfg.cv_folds} ({time.time() - t0:.0f}s)", flush=True)
        oof.append(t.drop(columns="text").assign(score=score, model=key))
        models[key] = make_detector(cfg, enc).fit(X, y)
        print(f"[t5 cv] {key}: final detector fitted on {len(t):,} texts ({int(y.sum()):,} AI)")
    return models, pd.concat(oof, ignore_index=True)


def leave_one_generator_out(cfg: K.TrainConfig, table: pd.DataFrame, folds: int = 3) -> pd.DataFrame:
    """AUC on each generator's AI text when that generator is absent from training (needs >= 2 generators)."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    gens = sorted(set(table["generator"]) - {"human"})
    if len(gens) < 2:
        return pd.DataFrame()
    rows = []
    for key, t in _groups(cfg, table).items():
        X = np.array(D.normalize(t["text"], cfg.max_words, cfg.strip_stage), dtype=object)
        y, g, gen = t["y"].to_numpy(), t["group"].to_numpy(), t["generator"].to_numpy()
        enc = _shared_encoder(cfg)
        for held in gens:
            ys, ss = [], []
            for tr, te in GroupKFold(folds).split(X, y, g):
                tr = tr[gen[tr] != held]
                te = te[(gen[te] == held) | (gen[te] == "human")]
                ss.append(_fit_predict(cfg, enc, X[tr], y[tr], X[te]))
                ys.append(y[te])
            ys, ss = np.concatenate(ys), np.concatenate(ss)
            rows.append({"model": key, "held_out_generator": held, "auc": roc_auc_score(ys, ss),
                         "n_ai": int(ys.sum())})
            print(f"[t5 logo] {key}: unseen {held} AUC {rows[-1]['auc']:.3f}")
    return pd.DataFrame(rows)


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean())


def metrics(oof: pd.DataFrame, fpr: float = 0.01) -> dict:
    """AUC and TPR at `fpr` per detector group, and AUC per (lang, generator) and (lang, task)."""
    from sklearn.metrics import roc_auc_score

    out = {"auc": {}, "tpr_at_fpr": {}, "auc_by_generator": [], "auc_by_task": []}
    for lang, s in oof.groupby("lang"):
        y, sc = s["y"].to_numpy(), s["score"].to_numpy()
        out["auc"][lang] = float(roc_auc_score(y, sc))
        out["tpr_at_fpr"][lang] = tpr_at_fpr(y, sc, fpr)
        human = s[s["y"] == 0]
        for col, key in (("generator", "auc_by_generator"), ("task", "auc_by_task")):
            for val, ai in s[s["y"] == 1].groupby(col):
                both = pd.concat([human, ai])
                out[key].append({"lang": lang, col: val, "auc": float(roc_auc_score(both["y"], both["score"])),
                                 "tpr_at_fpr": tpr_at_fpr(both["y"].to_numpy(), both["score"].to_numpy(), fpr),
                                 "n_ai": len(ai)})
    return out


def score_real(cfg: K.TrainConfig, models: dict, pp: pd.DataFrame) -> pd.DataFrame:
    """Detector score of real speeches since 2016 (originals of the training pairs excluded).

    Columns: id, source, split, half, n_words, score, calib (True = used for the threshold), flag.
    """
    df = D.recent()
    words = cfg.speech_words or cfg.apply_words
    df = df[(df["_date"].dt.year >= 2016) & df["n_words"].between(*words) & ~df[C.ID].isin(pp[C.ID])]
    df = df[df[C.SOURCE].isin(K.SOURCES)]
    if cfg.apply_max_per_cell:
        df = df.sample(frac=1, random_state=cfg.seed).groupby([C.SOURCE, "half"]).head(cfg.apply_max_per_cell)
    rows, thresholds = [], {}
    rng = np.random.default_rng(cfg.seed)
    for lang in ("en", "fr"):
        key = lang if lang in models else ("all" if "all" in models else None)
        if key is None:
            continue
        sub = df[df[C.SOURCE].map(K.LANG) == lang]
        t0 = time.time()
        score = models[key].predict_proba(D.normalize(sub[C.TEXT], cfg.max_words, cfg.strip_stage))
        print(f"[t5 apply] {lang}: {len(sub):,} real speeches scored in {time.time() - t0:.0f}s")
        cal = np.flatnonzero(sub["_date"].dt.year.between(*K.TRAIN_YEARS).to_numpy())
        cal = rng.choice(cal, size=len(cal) // 2, replace=False)   # half of 2016-21 calibrates, the rest is evaluated
        thr = float(np.quantile(score[cal], 1 - cfg.fpr))
        thresholds[lang] = thr
        calib = np.zeros(len(sub), bool)
        calib[cal] = True
        rows.append(pd.DataFrame({C.ID: sub[C.ID].to_numpy(), C.SOURCE: sub[C.SOURCE].to_numpy(),
                                  "split": sub["split"].to_numpy(), "half": sub["half"].to_numpy(),
                                  "n_words": sub["n_words"].to_numpy(), "score": score, "calib": calib,
                                  "flag": score > thr}))
    out = pd.concat(rows, ignore_index=True)
    out.attrs["thresholds"] = thresholds
    return out


def prevalence(scored: pd.DataFrame, tpr: dict, fpr: float = 0.01, min_n: int = 200) -> pd.DataFrame:
    """Per chamber and half-year: share flagged (95 % CI) and the share corrected for sensitivity.

    The correction uses the detector's TPR on held-out synthetic pairs. Real AI-assisted speeches are
    probably harder to detect than our synthetic ones (lower real TPR), so the corrected share is a lower
    bound on the share of speeches whose drafting looks like the generators'.
    """
    rows = []
    ev = scored[~scored["calib"]]
    for (src, half), g in ev.groupby([C.SOURCE, "half"]):
        n = len(g)
        if n < min_n:
            continue
        p = g["flag"].mean()
        se = np.sqrt(p * (1 - p) / n)
        t = tpr.get(K.LANG[src], tpr.get("all", np.nan))
        corr = np.clip((p - fpr) / max(t - fpr, 1e-6), 0, 1) if np.isfinite(t) else np.nan
        rows.append({C.SOURCE: src, "half": half, "n": n, "flagged_pct": 100 * p,
                     "ci_low": 100 * (p - 1.96 * se), "ci_high": 100 * (p + 1.96 * se),
                     "corrected_pct": 100 * corr, "mean_score": g["score"].mean()})
    return pd.DataFrame(rows, columns=[C.SOURCE, "half", "n", "flagged_pct", "ci_low", "ci_high", "corrected_pct",
                                       "mean_score"])

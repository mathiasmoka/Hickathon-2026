"""Small statistics toolkit for the track analyses (numpy / sklearn only).

* `ols`           : least squares with heteroskedasticity-robust (HC1) standard errors
* `dummies`       : fixed-effect dummies with an explicit reference level
* `logit_odds`    : logistic regression odds ratios with bootstrap confidence intervals
* `ridge_coefs`   : standardised ridge coefficients with bootstrap confidence intervals
* `shift_share`   : split a change in mean emotion into "theme mix" vs "within-theme" parts
* `emotion`       : the transparent emotion measure used by the EDA (raw NRC, reliable speeches)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from .loader import lexicon_hits

Z95 = 1.96


def emotion(df: pd.DataFrame, min_hits: int = 10) -> pd.DataFrame:
    """Raw NRC valence / arousal of speeches with >= `min_hits` rated words.

    The EDA deliberately uses this simple, model-free measure: every conclusion can be traced
    back to the lexicon, and short (unreliable) speeches are excluded rather than shrunk.
    """
    keep = lexicon_hits(df) >= min_hits
    return pd.DataFrame({"valence": df.loc[keep, "nrc_V_mean"].astype(np.float64),
                         "arousal": df.loc[keep, "nrc_A_mean"].astype(np.float64)})


def reliable(df: pd.DataFrame, min_hits: int = 10) -> pd.DataFrame:
    """Speeches with at least `min_hits` NRC-rated words."""
    return df[lexicon_hits(df) >= min_hits]


def dummies(values: pd.Series, reference=None, prefix: str = "") -> pd.DataFrame:
    """One-hot fixed effects, dropping `reference` (default: most frequent level)."""
    values = values.astype(str)
    reference = str(reference) if reference is not None else values.value_counts().idxmax()
    d = pd.get_dummies(values, prefix=prefix, dtype=np.float64)
    return d.drop(columns=f"{prefix}_{reference}" if prefix else reference, errors="ignore")


def ols(y: pd.Series, X: pd.DataFrame, add_const: bool = True) -> pd.DataFrame:
    """OLS with HC1 robust standard errors. Returns coef / se / ci_low / ci_high per column."""
    X = X.astype(np.float64)
    if add_const:
        X = X.assign(const=1.0)
    ok = y.notna().to_numpy() & np.isfinite(X.to_numpy()).all(axis=1)
    A, b = X.to_numpy()[ok], y.to_numpy(np.float64)[ok]
    n, k = A.shape
    XtX_inv = np.linalg.pinv(A.T @ A)
    beta = XtX_inv @ A.T @ b
    resid = b - A @ beta
    meat = (A * resid[:, None] ** 2).T @ A
    cov = XtX_inv @ meat @ XtX_inv * n / max(n - k, 1)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return pd.DataFrame({"coef": beta, "se": se, "ci_low": beta - Z95 * se, "ci_high": beta + Z95 * se,
                         "n": n}, index=X.columns)


def _bootstrap(fit, X: np.ndarray, y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([fit(X[idx], y[idx]) for idx in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))])


def logit_odds(y: pd.Series, X: pd.DataFrame, n_boot: int = 40, seed: int = 0) -> pd.DataFrame:
    """Odds ratio per 1 SD of each (standardised) column, with bootstrap 95% CI."""
    Xs = ((X - X.mean()) / X.std().replace(0, 1)).to_numpy(np.float64)
    yv = y.to_numpy().astype(int)

    def fit(A, b):
        return LogisticRegression(C=1e4, max_iter=500).fit(A, b).coef_[0]

    point = fit(Xs, yv)
    boot = _bootstrap(fit, Xs, yv, n_boot, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame({"odds_ratio": np.exp(point), "ci_low": np.exp(lo), "ci_high": np.exp(hi)},
                        index=X.columns)


def ridge_coefs(y: pd.Series, X: pd.DataFrame, alpha: float = 1.0, n_boot: int = 30,
                seed: int = 0) -> pd.DataFrame:
    """Coefficients of a ridge on standardised X and y (= effect of +1 SD, in SD of y)."""
    Xs = ((X - X.mean()) / X.std().replace(0, 1)).fillna(0).to_numpy(np.float64)
    ys = ((y - y.mean()) / y.std()).to_numpy(np.float64)

    def fit(A, b):
        return Ridge(alpha=alpha).fit(A, b).coef_

    point = fit(Xs, ys)
    boot = _bootstrap(fit, Xs, ys, n_boot, seed)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    r2 = Ridge(alpha=alpha).fit(Xs, ys).score(Xs, ys)
    out = pd.DataFrame({"coef": point, "ci_low": lo, "ci_high": hi}, index=X.columns)
    out.attrs["r2"] = r2
    return out


def shift_share(value: pd.Series, group: pd.Series, period: pd.Series) -> dict[str, float]:
    """Δ mean between period 'early' and 'late' = composition + within (+ interaction).

    composition: how much the change in theme mix alone moves the mean (early within-theme means)
    within     : how much emotion changed inside themes (weighted by the late theme mix)
    """
    t = pd.DataFrame({"v": value, "g": group, "p": period}).dropna()
    early, late = t[t["p"] == "early"], t[t["p"] == "late"]
    s0, s1 = early["g"].value_counts(normalize=True), late["g"].value_counts(normalize=True)
    m0, m1 = early.groupby("g")["v"].mean(), late.groupby("g")["v"].mean()
    groups = s0.index.union(s1.index)
    s0, s1 = s0.reindex(groups, fill_value=0), s1.reindex(groups, fill_value=0)
    m0, m1 = m0.reindex(groups), m1.reindex(groups)
    m0, m1 = m0.fillna(m1), m1.fillna(m0)
    return {"total": float(late["v"].mean() - early["v"].mean()),
            "composition": float(((s1 - s0) * m0).sum()),
            "within": float((s1 * (m1 - m0)).sum())}

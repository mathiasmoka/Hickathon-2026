"""An unsupervised, label-free second opinion: a Poisson mixture over LLM-style marker counts.

Taken from the team's first draft (IDEAS/ai_detection.py, notebook section 6) and plugged into the detector
report, so the supervised detector (trained on synthetic pairs) can be checked against a model that never
sees a generated text.

    Human speeches:        x_w ~ Poisson(lambda_w * n)        lambda: pre-release rate per word token
    AI-assisted speeches:  x_w ~ Poisson(mu_w * n)
    Period mixture:        rho_w = (1 - alpha) lambda_w + alpha mu_w

Given lambda (reference period) and rho (target period), mu is tied to alpha, so alpha is the only free
parameter, fitted by maximum likelihood (identified by the over-dispersion of marker counts). The same fit on
a placebo period (no ChatGPT yet) measures the false-positive floor. US Congress only: the French chambers
show no style marker in discovery (EDA part B).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.common import config as C

TOKEN = re.compile(r"(?u)\b[^\W\d_][^\W\d_'-]+\b")
# Discovered on the train split by the team's draft (excess after the release, z >= 3.5, ratio >= 1.5, absent
# at the 2019 / 2021 placebo dates) and annotated STYLE (no topic, event, person or procedure).
US_STYLE_MARKERS = ["testament", "unwavering", "crucial", "journey", "promising", "bright", "demonstrating",
                    "remarkable", "ensuring", "inspire", "strive", "achieving", "dedicated", "commitment",
                    "impact", "skills", "success", "spirit", "encourage"]
REF_YEARS, MIN_WORDS = [2019, 2020, 2021, 2022], 40


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower().replace("’", "'").replace("'", " "))


def ai_era_year(dates: pd.Series) -> pd.Series:
    """Calendar year, December 2022 (first post-release month) counted with 2023."""
    y = dates.dt.year
    return y.where(~((y == 2022) & (dates.dt.month == 12)), 2023)


def marker_counts(texts: pd.Series, markers=US_STYLE_MARKERS) -> sp.csr_matrix:
    from sklearn.feature_extraction.text import CountVectorizer

    cv = CountVectorizer(lowercase=False, token_pattern=None, tokenizer=tokenize, vocabulary=list(markers),
                         dtype=np.int32)
    return cv.transform(texts.fillna("")).tocsr()


class PoissonMixture:
    def __init__(self, grid: np.ndarray | None = None):
        self.grid = np.geomspace(1e-4, 0.5, 120) if grid is None else grid

    @staticmethod
    def rates(X: sp.csr_matrix, n: np.ndarray) -> np.ndarray:
        return (np.asarray(X.sum(axis=0)).ravel() + 0.5) / (n.sum() + 1.0)

    @staticmethod
    def _llr(X, n, lam, mu):
        """log Pois(x; mu n) - log Pois(x; lam n), summed over words (x! cancels)."""
        return np.asarray(X.multiply(np.log(mu / lam)[None, :]).sum(axis=1)).ravel() - n * (mu - lam).sum()

    def fit(self, X_ref, n_ref, X_per, n_per):
        self.lam_, self.rho_ = self.rates(X_ref, n_ref), self.rates(X_per, n_per)
        best, self.profile_ = (-np.inf, None), []
        for a in self.grid:
            mu = np.maximum(self.lam_ + (self.rho_ - self.lam_) / a, 1e-9)
            ll = np.logaddexp(np.log1p(-a), np.log(a) + self._llr(X_per, n_per, self.lam_, mu)).sum()
            self.profile_.append(ll)
            if ll > best[0]:
                best = (ll, a)
        self.alpha_ = best[1]
        self.mu_ = np.maximum(self.lam_ + (self.rho_ - self.lam_) / self.alpha_, 1e-9)
        self.lr_stat_ = 2 * best[0]                     # vs alpha = 0 (all human)
        return self

    def posterior(self, X, n, alpha: float | None = None) -> np.ndarray:
        """P(AI-assisted | marker counts, length) per speech."""
        a = self.alpha_ if alpha is None else alpha
        logit = np.log(a) - np.log1p(-a) + self._llr(X, n, self.lam_, self.mu_)
        return 1 / (1 + np.exp(-np.clip(logit, -50, 50)))


def mixture_scores(recent: pd.DataFrame, target: int = 2024) -> tuple[pd.DataFrame, pd.DataFrame, PoissonMixture | None]:
    """Fit on the US train split (reference 2019-22 vs `target`, and a placebo), posterior on the test split.

    Returns (scores of test speeches: id, half, yr, post, p_ai; table of fits; the fitted mixture).
    """
    us = recent[(recent[C.SOURCE] == "us_congress") & (recent["n_words"] >= MIN_WORDS)
                & (recent["_date"].dt.year >= 2015)].copy()
    if us.empty or "split" not in us:
        return pd.DataFrame(), pd.DataFrame(), None
    us["yr"] = ai_era_year(us["_date"])
    X = marker_counts(us[C.TEXT])
    n = us["n_words"].to_numpy(float)
    yr, train = us["yr"].to_numpy(), (us["split"] == "train").to_numpy()

    def fit(ref, per):
        a, b = train & np.isin(yr, ref), train & np.isin(yr, per)
        if a.sum() < 50 or b.sum() < 50:
            return None
        return PoissonMixture().fit(X[np.flatnonzero(a)], n[a], X[np.flatnonzero(b)], n[b])

    fits = {"placebo 2021-22 vs 2017-20": fit([2017, 2018, 2019, 2020], [2021, 2022]),
            "2023 vs 2019-22": fit(REF_YEARS, [2023]),
            f"{target} vs 2019-22": fit(REF_YEARS, [target])}
    table = pd.DataFrame({k: {"alpha (MLE)": f.alpha_, "likelihood-ratio stat vs all-human": f.lr_stat_}
                          for k, f in fits.items() if f is not None}).T
    mix = fits.get(f"{target} vs 2019-22")
    if mix is None:
        return pd.DataFrame(), table, None
    te = ~train
    scores = pd.DataFrame({C.ID: us[C.ID].to_numpy()[te], "half": us["half"].to_numpy()[te], "yr": yr[te],
                           "post": (us["_date"] >= pd.Timestamp("2022-11-30")).to_numpy()[te],
                           "p_ai": mix.posterior(X[np.flatnonzero(te)], n[te])})
    floor = scores.loc[~scores["post"], "p_ai"].mean()
    scores.attrs["floor"] = float(floor)
    print(f"[t5 mixture] alpha {target} = {mix.alpha_:.3f}; false-positive floor (pre-release mean) {floor:.3f}")
    return scores, table, mix

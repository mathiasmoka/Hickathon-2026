"""LLM vocabulary in parliamentary speech: marker counting, trend counterfactual, replicated discovery.

Design choices
    * The marker lists are fixed before looking at our data (taken from the papers above). The French
      list is our translation of the same style words: a hypothesis, tested by the data-driven discovery.
    * Each marker is a regular expression on lower-cased text, so one entry covers inflected forms.
    * Control words are counted but never enter the index; topic phrases are blanked before counting
      ("critical race theory" is a policy topic, not a style change).
    * Counterfactual = linear trend of the pre-ChatGPT years, extended to the target year, with the
      prediction interval of the regression (baseline noise + distance to the baseline), plus counting
      noise -> z-score. Kobak's rule (last value + last positive increase) is kept as a robustness check.
    * Discovery runs on the TRAIN split over the whole lower-case vocabulary and is replicated on the TEST
      split, so no word is picked after looking. Capitalised tokens never enter the vocabulary: names of
      members (and places) cannot appear in the results (rules, art. 7 bis iv).
    * Copy-paste templates (two tributes differing only by a name or a date) are detected by masking
      capitalised tokens and digits; a robustness variant counts each template once.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from ...common import config as C

# --------------------------------------------------------------- lists ---
MARKERS = {
    "en": {
        "delve": r"\bdelv(?:e|es|ed|ing)\b", "showcase": r"\bshowcas(?:e|es|ed|ing)\b",
        "underscore": r"\bunderscor(?:e|es|ed|ing)\b", "intricate": r"\bintricate(?:ly)?\b",
        "meticulous": r"\bmeticulous(?:ly)?\b", "commendable": r"\bcommendabl[ey]\b",
        "pivotal": r"\bpivotal\b", "crucial": r"\bcrucial(?:ly)?\b", "notably": r"\bnotably\b",
        "comprehensive": r"\bcomprehensive(?:ly)?\b", "realm": r"\brealms?\b",
        "tapestry": r"\btapestr(?:y|ies)\b", "testament": r"\btestaments?\b",
        "navigate": r"\bnavigat(?:e|es|ed|ing)\b", "landscape": r"\blandscapes?\b",
        "seamless": r"\bseamless(?:ly)?\b", "multifaceted": r"\bmulti-?faceted\b", "nuanced": r"\bnuanced\b",
        "unwavering": r"\bunwavering(?:ly)?\b", "vibrant": r"\bvibrant\b", "paramount": r"\bparamount\b",
        "bolster": r"\bbolster(?:s|ed|ing)?\b", "embark": r"\bembark(?:s|ed|ing)?\b",
        "resonate": r"\bresonat(?:e|es|ed|ing)\b", "transformative": r"\btransformative\b",
        "holistic": r"\bholistic(?:ally)?\b", "foster": r"\bfoster(?:s|ed|ing)?\b",
        "invaluable": r"\binvaluable\b", "robust": r"\brobust(?:ly)?\b",
    },
    "fr": {
        "crucial": r"\bcruci(?:al|ale|aux|ales)\b", "primordial": r"\bprimordi(?:al|ale|aux|ales)\b",
        "incontournable": r"\bincontournables?\b", "indéfectible": r"\bindéfectible(?:s|ment)?\b",
        "indéniable": r"\bindéniable(?:s|ment)?\b", "minutieux": r"\bminutieu(?:x|se|ses|sement)\b",
        "méticuleux": r"\bméticuleu(?:x|se|ses|sement)\b", "naviguer": r"\bnavigu(?:er|e|ent|ons|ez)\b",
        "paysage": r"\bpaysages?\b", "robuste": r"\brobustes?\b", "holistique": r"\bholistiques?\b",
        "transformateur": r"\btransformat(?:eur|eurs|rice|rices)\b", "nuancé": r"\bnuancé(?:e|s|es)?\b",
        "pilier": r"\bpiliers?\b", "levier": r"\bleviers?\b", "mosaïque": r"\bmosaïques?\b",
        "approfondi": r"\bapprofondi(?:r|e|es|s)?\b", "favoriser": r"\bfavoris(?:er|e|ent|ons)\b",
        "souligner": r"\bsoulign(?:er|e|ent|ons)\b",
    },
    # Italian: our translation of the same style words, used only for the false-positive control (Italy has no
    # post-ChatGPT speech). A hypothesis, like the French list.
    "it": {
        "cruciale": r"\bcrucial[ei]\b", "imprescindibile": r"\bimprescindibil[ei]\b",
        "approfondire": r"\bapprofondi(?:re|to|ta|ti|te|sce|amo)\b", "sottolineare": r"\bsottoline(?:are|a|ano|iamo)\b",
        "favorire": r"\bfavori(?:re|sce|scono|amo)\b", "robusto": r"\brobust[oaie]\b", "olistico": r"\bolistic[oaih]e?\b",
        "sfaccettato": r"\b(?:multi)?sfaccettat[oaie]\b", "navigare": r"\bnavig(?:are|a|ano|hiamo)\b",
        "panorama": r"\bpanorami?\b", "pilastro": r"\bpilastr[oi]\b", "leva": r"\blev[ae]\b",
        "incrollabile": r"\bincrollabil[ei]\b", "meticoloso": r"\bmeticolos[oaie]\b",
        "trasformativo": r"\btrasformativ[oaie]\b", "inestimabile": r"\binestimabil[ei]\b",
        "intricato": r"\bintricat[oaie]\b", "testimonianza": r"\btestimonianz[ae]\b",
        "encomiabile": r"\bencomiabil[ei]\b",
    },
}
# Counted and plotted for comparison, never in the index (generic words with their own trends).
CONTROLS = {"en": {"critical": r"\bcritical(?:ly)?\b", "important": r"\bimportant\b"},
            "fr": {"important": r"\bimportant(?:e|s|es)?\b"},
            "it": {"importante": r"\bimportant[ei]\b"}}
# Topic phrases blanked before counting.
CONFOUNDS = {"en": [r"\bcritical (?:race|minerals?|infrastructure|care|access)\b",
                    r"\b(?:political|media) landscape\b"],
             "fr": [r"\bpaysages? (?:audiovisuel|politique|naturels?)\b"],
             "it": [r"\bpanorama (?:politico|internazionale)\b", r"\blev[ae] (?:fiscal[ei]|militar[ei]|obbligatori[ae])\b"]}
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en", "italia": "it"}
LOWERCASE_WORD = r"(?u)\b[a-zàâäéèêëïîìíôöòóùúûüÿçœæ]{3,}\b"   # capitalised tokens (names) never match


# ------------------------------------------------------------ counting ---
def template_key(text: pd.Series) -> pd.Series:
    """Text with capitalised tokens and digits masked: copy-paste templates share one key."""
    key = text.fillna("").str.replace(r"\b[A-ZÀ-ÖØ-ÞŒ][\w'’.-]*", "X", regex=True)
    key = key.str.replace(r"\d+", "0", regex=True)
    return key.str.replace(r"\s+", " ", regex=True).str.strip()


def marker_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per speech: counts of every marker and control of its language, totals and template flag.

    Columns: lang, n_words, <marker>... , <control>..., n_markers (markers only), any_marker,
    first_of_template (True for the first speech of each template, per chamber and year).
    """
    parts = []
    for lang in MARKERS:
        sub = df[df[C.SOURCE].map(LANG).eq(lang)]
        if sub.empty:
            continue
        text = sub[C.TEXT].fillna("").str.lower()
        for pattern in CONFOUNDS[lang]:
            text = text.str.replace(pattern, " ", regex=True)
        counts = pd.DataFrame(index=sub.index)
        for name, pattern in {**MARKERS[lang], **CONTROLS[lang]}.items():
            counts[f"{lang}:{name}"] = text.str.count(pattern).astype(np.int32)
        counts["n_markers"] = counts[[f"{lang}:{m}" for m in MARKERS[lang]]].sum(axis=1)
        counts["lang"] = lang
        parts.append(counts)
    table = pd.concat(parts).reindex(df.index)
    table["n_words"] = np.expm1(df["log_n_words"].to_numpy(np.float64)).round()
    table["any_marker"] = (table["n_markers"] > 0).astype(np.int8)
    keys = pd.DataFrame({"s": df[C.SOURCE], "y": df["_date"].dt.year, "k": template_key(df[C.TEXT])})
    table["first_of_template"] = ~keys.duplicated()
    return table


# ------------------------------------------------------ counterfactual ---
def trend_counterfactual(years: np.ndarray, values: np.ndarray, target: float) -> tuple[np.ndarray, np.ndarray]:
    """OLS trend of the baseline years extended to `target`, with the prediction standard error.

    `values` is (n_years, n_series). The SE of a new observation is sigma * sqrt(1 + 1/n + (x0 - xbar)^2 / Sxx):
    it grows with the baseline noise and with the distance to the baseline years.
    """
    years = np.asarray(years, float)
    values = np.asarray(values, float)
    values = values[:, None] if values.ndim == 1 else values
    n = len(years)
    if n < 3:
        raise ValueError("a trend needs at least 3 baseline years")
    xc = years - years.mean()
    sxx = (xc ** 2).sum()
    slope = xc @ (values - values.mean(axis=0)) / sxx
    fitted = values.mean(axis=0) + np.outer(xc, slope)
    sigma2 = ((values - fitted) ** 2).sum(axis=0) / (n - 2)
    expected = np.clip(values.mean(axis=0) + slope * (target - years.mean()), 0, None)
    se = np.sqrt(sigma2 * (1 + 1 / n + (target - years.mean()) ** 2 / sxx))
    return expected, se


def kobak_counterfactual(years: np.ndarray, values: np.ndarray, target: float) -> np.ndarray:
    """Last baseline value plus the last yearly increase (never a decrease), extended to `target`."""
    values = np.asarray(values, float)
    values = values[:, None] if values.ndim == 1 else values
    return values[-1] + np.clip(values[-1] - values[-2], 0, None) * (target - years[-1])


def excess(counts: pd.DataFrame, totals: pd.Series, baseline: tuple[int, int], target: int, kind: str) -> pd.DataFrame:
    """Observed vs counterfactual usage in `target` for every column of `counts` (index = years).

    kind="rate": counts are occurrences, totals are words (Poisson counting noise).
    kind="share": counts are numbers of speeches containing the item, totals are speeches (binomial noise).
    """
    rates = counts.div(totals, axis=0)
    base = rates.loc[(rates.index >= baseline[0]) & (rates.index <= baseline[1])]
    expected, se_trend = trend_counterfactual(base.index.values, base.values, target)
    expected_k = kobak_counterfactual(base.index.values, base.values, target)
    n = float(totals.loc[target])
    observed = rates.loc[target].to_numpy(float)
    count = counts.loc[target].to_numpy(float)
    se_obs = np.sqrt(count) / n if kind == "rate" else np.sqrt(observed * (1 - observed) / n)
    floor = 0.5 / n   # half an occurrence: a word absent before gets a large but finite ratio
    se = np.sqrt(se_obs ** 2 + se_trend ** 2 + floor ** 2)
    return pd.DataFrame({"count": count, "observed": observed, "expected": expected, "expected_kobak": expected_k,
                         "ratio": observed / np.maximum(expected, floor),
                         "ratio_kobak": observed / np.maximum(expected_k, floor),
                         "gap": observed - expected, "z": (observed - expected) / se}, index=counts.columns)


# ------------------------------------------------------------ discovery ---
def yearly_doc_counts(df: pd.DataFrame, min_df: int = 50) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Per split: (year x word table of the number of speeches containing the word, speeches per year)."""
    vec = CountVectorizer(token_pattern=LOWERCASE_WORD, lowercase=False, binary=True, min_df=min_df,
                          dtype=np.int32)
    M = vec.fit_transform(df[C.TEXT].fillna(""))
    vocab = vec.get_feature_names_out()
    out = {}
    for split in ("train", "test"):
        mask = (df["split"] == split).to_numpy()
        years = df.loc[mask, "_date"].dt.year.to_numpy()
        uniq, pos = np.unique(years, return_inverse=True)
        onehot = sparse.csr_matrix((np.ones(len(years), np.int32), (np.arange(len(years)), pos)),
                                   shape=(len(years), len(uniq)))
        out[split] = (pd.DataFrame((onehot.T @ M[mask]).toarray(), index=uniq, columns=vocab),
                      pd.Series(np.bincount(pos), index=uniq))
    return out


def discover(df: pd.DataFrame, baseline: tuple[int, int], target: int, min_docs: int = 30,
             min_ratio: float = 2.0, min_z: float = 4.0, counts: dict | None = None) -> pd.DataFrame:
    """Words whose share of speeches jumps in `target` on TRAIN, then re-measured on TEST.

    `replicated` = still above trend on test (ratio > 1 and z > 2). `literature` = belongs to the a
    priori marker list of the chamber's language.
    """
    counts = counts or yearly_doc_counts(df)
    train_c, train_n = counts["train"]
    found = excess(train_c, train_n, baseline, target, "share")
    found = found[(found["count"] >= min_docs) & (found["ratio"] >= min_ratio) & (found["z"] >= min_z)]
    test_c, test_n = counts["test"]
    check = excess(test_c[found.index], test_n, baseline, target, "share")
    found = found.join(check[["ratio", "z"]].add_suffix("_test"))
    found["replicated"] = (found["ratio_test"] > 1) & (found["z_test"] > 2)
    lang = LANG[df[C.SOURCE].iloc[0]]
    patterns = list(MARKERS[lang].values())
    found["literature"] = [any(re.search(p, w) for p in patterns) for w in found.index]
    found.index.name = "word"
    return found.sort_values("gap", ascending=False)

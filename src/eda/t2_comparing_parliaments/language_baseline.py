"""Cross-parliament comparison with the structural LANGUAGE effect removed (Strasbourg / European Parliament baseline).

    python -m src.eda.t2_comparing_parliaments.language_baseline      # -> reports/eda/t2/12_* ... 15_*

Problem. Emotion is scored with the NRC-VAD lexicon in each speech's own language (French and Italian through the
lexicon's word-by-word translations). A French speech can score lower than an English one for the same underlying
sentiment simply because the French lexicon rates its words differently, or covers fewer of them. A raw "UK vs
Assemblée" gap mixes politics and language.

Baseline. The European Parliament publishes every sitting in all official languages: in Europarl v7 (Koehn 2005) the
same EP debates, the same day, the same speakers, are aligned sentence by sentence in English, French and Italian.
Scoring the SAME passages in each language isolates the language effect:

    offset_L = mean over EP passages of [ score(passage in L) - score(same passage in English) ]

The offset is then subtracted from the national chambers of language L (English: offset 0), so that what remains
compares politics, not dictionaries. English chambers (UK Commons vs US Congress) need no adjustment at all.

Residual bias (stated on the site): Europarl texts are partly translations (translationese), the NRC translations are
word by word (polysemy), and national debating cultures differ from the EP's consensual style; the adjustment removes
the lexicon / language component only.

Inputs: data/europarl/ (europarl-v7.{fr,it}-en.*, NRC-VAD-Lexicon/), artifacts/sample_site_15.parquet (loader).
Outputs in reports/eda/t2/:
    12_scorer_validation.csv   our NRC scorer vs the provided nrc_V_mean / nrc_A_mean (Pearson r per chamber)
    13_language_offsets.csv    EP offsets per language and metric, with 95 % CI and the EP standard deviations
    14_debiased_chambers.csv   chamber means 2010-19: raw, language-adjusted, with 95 % CI
    15_debiased.png            raw vs adjusted chamber means (valence, arousal, anger proxy)
    language_baseline.json     the same numbers for the web page
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from src.common import config as C
from src.common.loader import cached_sample, parse_dates
from src.common.plotting import INK, finish, set_style

EP_DIR = C.DATA_DIR / "europarl"
NRC_DIR = EP_DIR / "NRC-VAD-Lexicon"
OUT = C.REPORTS_DIR / "eda" / "t2"
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en", "italia": "it"}
METRICS = {"valence": "mean valence of rated words (0-1)", "arousal": "mean arousal of rated words (0-1)",
           "anger": "share of rated words that are negative and aroused (V < 0.4, A > 0.6): an anger / hostility proxy"}
YEARS = (2010, 2019)              # common window: UK ends 2019, Italy starts 2006, Assemblée series from 2007
MIN_HITS = 10
BLOCK = 10                        # EP sentences per passage (~ 250 words, the size of a prepared speech)
TOKEN = r"(?u)\b[^\W\d_]{2,}\b"


# ---------------------------------------------------------------- scorer ---
class NRCScorer:
    """Mean valence / arousal and the anger proxy of a text, with the NRC-VAD lexicon of its language."""

    def __init__(self, lang: str):
        if lang == "en":
            lex = pd.read_csv(NRC_DIR / "NRC-VAD-Lexicon.txt", sep="\t", header=None, names=["word", "V", "A", "D"],
                              keep_default_na=False)
        else:
            name = {"fr": "French", "it": "Italian"}[lang]
            raw = pd.read_csv(NRC_DIR / "OneFilePerLanguage" / f"{name}-NRC-VAD-Lexicon.txt", sep="\t", keep_default_na=False)
            lex = raw.rename(columns={f"{name} Word": "word", "Valence": "V", "Arousal": "A", "Dominance": "D"})
        lex["word"] = lex["word"].astype(str).str.lower().str.strip()
        lex = lex[lex["word"].str.fullmatch(r"[^\W\d_]{2,}")]          # single words (the vectorizer's tokens)
        lex = lex.groupby("word")[["V", "A"]].mean()                    # several English entries -> one translation
        self.lang, self.words = lang, lex.index.tolist()
        self.v, self.a = lex["V"].to_numpy(), lex["A"].to_numpy()
        self.angry = ((self.v < 0.4) & (self.a > 0.6)).astype(float)
        self.cv = CountVectorizer(lowercase=True, token_pattern=TOKEN, vocabulary=self.words, dtype=np.float32)

    def score(self, texts) -> pd.DataFrame:
        X = self.cv.transform(pd.Series(texts).fillna("").str.replace("’", "'", regex=False))
        hits = np.asarray(X.sum(axis=1)).ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            out = pd.DataFrame({"hits": hits, "valence": X @ self.v / hits, "arousal": X @ self.a / hits,
                                "anger": X @ self.angry / hits})
        return out


# ------------------------------------------------------------- europarl ---
def _passages(path: Path, block: int = BLOCK, max_blocks: int = 60_000) -> list[str]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    n = len(lines) // block
    step = max(1, n // max_blocks)                                     # spread evenly over 1996-2011
    return [" ".join(lines[i * block:(i + 1) * block]) for i in range(0, n, step)]


def language_offsets(scorers: dict) -> pd.DataFrame:
    rows = []
    for lang in ("fr", "it"):
        en_p, l_p = EP_DIR / f"europarl-v7.{lang}-en.en", EP_DIR / f"europarl-v7.{lang}-en.{lang}"
        if not en_p.exists():
            print(f"[t2 lang] missing {en_p}")
            continue
        en, other = scorers["en"].score(_passages(en_p)), scorers[lang].score(_passages(l_p))
        ok = (en["hits"] >= MIN_HITS) & (other["hits"] >= MIN_HITS)
        en, other = en[ok], other[ok]
        print(f"[t2 lang] EP {lang}-en: {ok.sum():,} aligned passages, hits/passage EN {en['hits'].mean():.0f}, "
              f"{lang.upper()} {other['hits'].mean():.0f}")
        for m in METRICS:
            d = (other[m] - en[m]).to_numpy()
            se = d.std(ddof=1) / np.sqrt(len(d))
            rows.append({"lang": lang, "metric": m, "offset": d.mean(), "ci_low": d.mean() - 1.96 * se,
                         "ci_high": d.mean() + 1.96 * se, "ep_mean_en": en[m].mean(), "ep_mean_lang": other[m].mean(),
                         "ep_sd_en": en[m].std(), "ep_sd_lang": other[m].std(),
                         "corr_same_passage": np.corrcoef(en[m], other[m])[0, 1], "n_passages": int(len(d)),
                         "coverage_ratio": other["hits"].mean() / en["hits"].mean()})
    for m in METRICS:
        rows.append({"lang": "en", "metric": m, "offset": 0.0, "ci_low": 0.0, "ci_high": 0.0})
    return pd.DataFrame(rows)


# --------------------------------------------------------------- chambers ---
def chamber_scores(df: pd.DataFrame, scorers: dict) -> pd.DataFrame:
    parts = []
    for src, g in df.groupby(C.SOURCE):
        s = scorers[LANG[src]].score(g[C.TEXT]).set_index(g.index)
        parts.append(pd.concat([g[[C.SOURCE, "year", "nrc_V_mean", "nrc_A_mean"]], s], axis=1))
    return pd.concat(parts)


def validation(sc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for src, g in sc[sc["hits"] >= MIN_HITS].groupby(C.SOURCE):
        rows.append({C.SOURCE: src, "lang": LANG[src], "n": len(g),
                     "r_valence": g["valence"].corr(g["nrc_V_mean"]), "r_arousal": g["arousal"].corr(g["nrc_A_mean"])})
    return pd.DataFrame(rows)


def debias(sc: pd.DataFrame, offsets: pd.DataFrame) -> pd.DataFrame:
    win = sc[(sc["hits"] >= MIN_HITS) & sc["year"].between(*YEARS)]
    off = offsets.set_index(["lang", "metric"])
    rows = []
    for src, g in win.groupby(C.SOURCE):
        lang = LANG[src]
        for m in METRICS:
            x = g[m].dropna()
            se = x.std(ddof=1) / np.sqrt(len(x))
            o = off.loc[(lang, m)] if (lang, m) in off.index else None
            oo = float(o["offset"]) if o is not None else np.nan
            ose = (float(o["ci_high"]) - float(o["ci_low"])) / 3.92 if o is not None else 0.0
            adj_se = np.sqrt(se ** 2 + ose ** 2)                   # chamber noise + uncertainty of the offset
            rows.append({C.SOURCE: src, "lang": lang, "metric": m, "n": len(x), "raw": x.mean(),
                         "raw_lo": x.mean() - 1.96 * se, "raw_hi": x.mean() + 1.96 * se, "offset": oo,
                         "adjusted": x.mean() - oo, "adj_lo": x.mean() - oo - 1.96 * adj_se,
                         "adj_hi": x.mean() - oo + 1.96 * adj_se})
    return pd.DataFrame(rows)


def figure(deb: pd.DataFrame) -> None:
    set_style()
    order = ["uk_commons", "us_congress", "assemblee", "senat", "italia"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, m in zip(axes, METRICS):
        d = deb[deb["metric"] == m].set_index(C.SOURCE).reindex(order).dropna(subset=["raw"])
        y = np.arange(len(d))
        ax.errorbar(d["raw"], y + 0.12, xerr=[d["raw"] - d["raw_lo"], d["raw_hi"] - d["raw"]], fmt="o", mfc="white",
                    color=INK["muted"], label="raw")
        for i, (src, r) in enumerate(d.iterrows()):
            ax.errorbar(r["adjusted"], i - 0.12, xerr=[[r["adjusted"] - r["adj_lo"]], [r["adj_hi"] - r["adjusted"]]],
                        fmt="o", color=C.PALETTE[src])
        ax.set_yticks(y, [C.PARLIAMENT_LABELS[s] for s in d.index])
        ax.invert_yaxis()
        ax.set_title(m, fontsize=10)
    axes[0].legend(fontsize=8, loc="lower right")
    finish(fig, "Chamber emotion, raw vs corrected for the language effect",
           f"{YEARS[0]}-{YEARS[1]}, speeches with >= {MIN_HITS} rated words; offsets estimated on the same European "
           "Parliament passages in EN / FR / IT (Europarl)")
    fig.savefig(OUT / "15_debiased.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scorers = {lang: NRCScorer(lang) for lang in ("en", "fr", "it")}
    print("[t2 lang] lexicons: " + ", ".join(f"{k} {len(v.words):,} words" for k, v in scorers.items()))
    offsets = language_offsets(scorers)
    offsets.to_csv(OUT / "13_language_offsets.csv", index=False)
    df = cached_sample()
    df["year"] = parse_dates(df).dt.year
    sc = chamber_scores(df, scorers)
    val = validation(sc)
    val.to_csv(OUT / "12_scorer_validation.csv", index=False)
    print("[t2 lang] scorer vs provided features:\n" + val.round(3).to_string(index=False))
    deb = debias(sc, offsets)
    deb.to_csv(OUT / "14_debiased_chambers.csv", index=False)
    figure(deb)
    (OUT / "language_baseline.json").write_text(json.dumps({
        "years": YEARS, "min_hits": MIN_HITS, "block": BLOCK, "metrics": METRICS,
        "offsets": offsets.replace({np.nan: None}).to_dict(orient="records"),
        "validation": val.to_dict(orient="records"), "chambers": deb.to_dict(orient="records")}, default=float))
    print(offsets[["lang", "metric", "offset", "ci_low", "ci_high", "corr_same_passage"]].round(4).to_string(index=False))
    print(deb[["source", "metric", "raw", "adjusted"]].round(4).to_string(index=False))
    print(f"[t2 lang] -> {OUT}")


if __name__ == "__main__":
    run()

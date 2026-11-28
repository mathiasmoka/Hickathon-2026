"""The 10 parliamentary themes of `docs/dictionnaire_thematiques_parlement.xlsx`.

Each theme lists ~50 terms in French, English and Italian (words and multi-word
expressions). `ThemeCounter` counts them per speech with a fixed-vocabulary n-gram
CountVectorizer: one tokenisation per speech, whole tokens only ("IA" won't match "social").
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from . import config as C

TOKEN_PATTERN = r"(?u)\b\w+\b"


def _slug(sheet_name: str) -> str:
    """'01 Économie & emploi' -> 'economie_emploi'."""
    name = unicodedata.normalize("NFKD", sheet_name.lower().split(" ", 1)[1])
    return re.sub(r"[^a-z]+", "_", name.encode("ascii", "ignore").decode()).strip("_")


def load_theme_lexicon(path: Path = C.THEMES_XLSX) -> dict[str, list[str]]:
    """{theme_slug: [FR, EN, IT terms]}; empty dict if the dictionary file is missing."""
    if not Path(path).exists():
        return {}
    themes = {}
    for sheet, raw in pd.read_excel(path, sheet_name=None, header=None).items():
        header = raw.index[raw.iloc[:, 1].astype(str).str.contains("Terme", na=False)][0]
        terms = raw.iloc[header + 1:, 1:4].values.ravel()   # FR / EN / IT columns
        themes[_slug(sheet)] = sorted({t.strip() for t in terms
                                       if isinstance(t, str) and len(t.strip()) > 1})
    return themes


def is_acronym(term: str) -> bool:
    return term.isupper() and len(term.replace(" ", "")) <= 6


class ThemeCounter:
    """Per-speech hit counts for every theme."""

    def __init__(self, lexicon: dict[str, list[str]] | None = None):
        lexicon = lexicon if lexicon is not None else load_theme_lexicon()
        self.names = [f"theme_{t}" for t in lexicon]
        # two matchers: case-insensitive for ordinary terms, case-sensitive for acronyms
        self.matchers = [self._build(lexicon, acronyms=False), self._build(lexicon, acronyms=True)]

    def _build(self, lexicon: dict[str, list[str]], acronyms: bool):
        analyzer = CountVectorizer(token_pattern=TOKEN_PATTERN, lowercase=not acronyms).build_analyzer()
        vocab, rows, cols = {}, [], []
        for j, terms in enumerate(lexicon.values()):
            for term in terms:
                if is_acronym(term) != acronyms:
                    continue
                key = " ".join(analyzer(term))
                if key:
                    rows.append(vocab.setdefault(key, len(vocab)))
                    cols.append(j)
        if not vocab:
            return None
        vectorizer = CountVectorizer(token_pattern=TOKEN_PATTERN, lowercase=not acronyms,
                                     vocabulary=vocab, dtype=np.float32,
                                     ngram_range=(1, max(len(k.split()) for k in vocab)))
        # term x theme incidence (a term may belong to several themes)
        incidence = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                                  shape=(len(vocab), len(self.names)))
        return vectorizer, incidence

    def transform(self, text: pd.Series) -> pd.DataFrame:
        text = text.fillna("").astype(str)
        counts = sum(vec.transform(text) @ inc for vec, inc in filter(None, self.matchers))
        return pd.DataFrame(counts.toarray(), columns=self.names, index=text.index)

    def dominant(self, text: pd.Series, min_hits: int = 2) -> pd.Series:
        """Main theme of each speech ('none' if fewer than `min_hits` theme terms)."""
        counts = self.transform(text)
        main = counts.idxmax(axis=1).str.removeprefix("theme_")
        return main.where(counts.max(axis=1) >= min_hits, "none")

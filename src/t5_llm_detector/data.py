"""Data of the detector: real speeches, sampled originals, prompts, cleaning, and the labelled pairs."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.common import config as C

from . import config as K

PREAMBLE = (r"^\s*(?:sure|certainly|of course|here(?: is|'s)|d'accord|bien sûr|voici|voilà|certainement)\b[^\n]*\n+"
            r"|^\s*\*\*[^\n]*\*\*\s*\n+|^\s*(?:title|titre)\s*:[^\n]*\n+")
# Transcription artefacts that only human records contain: removed on BOTH sides before training and scoring,
# otherwise the detector learns "has (Applause) -> human".
STAGE = r"\([^()]{0,80}\)|\[[^\[\]]{0,80}\]"


def clean_ai(text: str) -> str:
    """Drop a chatty first line or a markdown title, markdown emphasis and a trailing note from generated text."""
    prev = None
    while prev != text:
        prev, text = text, re.sub(PREAMBLE, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\*\*|__|^#+\s*|^\s*[-*]\s+", "", text, flags=re.MULTILINE)
    text = re.split(r"\n\s*(?:note|remarque)\s*:", text, flags=re.IGNORECASE)[0]
    return text.strip()


def normalize(texts, max_words: int | None = 300, strip_stage: bool = True) -> list[str]:
    """Same preprocessing for human and AI text: stage directions out, whitespace collapsed, same length cap."""
    out = []
    for t in pd.Series(texts).fillna("").astype(str):
        if strip_stage:
            t = re.sub(STAGE, " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        if max_words:
            t = " ".join(t.split(" ")[:max_words])
        out.append(t)
    return out


# ------------------------------------------------------------ real data ---
def recent(columns=(C.ID, C.TEXT, C.SOURCE, "_date", "log_n_words", "split")) -> pd.DataFrame:
    """All train + test speeches since 2010 of the three post-ChatGPT chambers (cache shared with the t5 EDA,
    built from data/ on first use)."""
    from src.eda.t5_generative_ai.analysis import load_recent

    df = load_recent()
    df = df[[c for c in columns if c in df.columns]].copy()
    df["n_words"] = np.expm1(df["log_n_words"].astype(float)).round()
    df["half"] = df["_date"].dt.year + (df["_date"].dt.month > 6) * 0.5
    return df.drop_duplicates(C.TEXT)          # copy-paste templates once (exact duplicates)


def sample_originals(df: pd.DataFrame, n_per_lang: int = 500, words=(120, 350), seed: int = 0) -> pd.DataFrame:
    """Human speeches from 2016-2021 of prepared length, balanced over the chambers of each language.

    The same seed gives the same originals for every generator: several AI versions of one human speech,
    which the cross-generator evaluation uses.
    """
    y = df["_date"].dt.year
    pool = df[y.between(*K.TRAIN_YEARS) & df["n_words"].between(*words) & df[C.SOURCE].isin(K.SOURCES)]
    parts = []
    for lang in ("en", "fr"):
        srcs = [s for s in K.SOURCES if K.LANG[s] == lang]
        for s in srcs:
            g = pool[pool[C.SOURCE] == s]
            parts.append(g.sample(min(len(g), n_per_lang // len(srcs)), random_state=seed))
    out = pd.concat(parts)
    out["lang"] = out[C.SOURCE].map(K.LANG)
    return out[[C.ID, C.SOURCE, "lang", "_date", "n_words", C.TEXT]].reset_index(drop=True)


def notes_of(text: str, n_sentences: int = 3, max_words: int = 60) -> str:
    """'Notes' for the draft task: the first sentences of the speech, as bullet points (topic and stance)."""
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    notes, n = [], 0
    for s in sents[:n_sentences]:
        w = s.split()
        notes.append("- " + " ".join(w[:max_words - n]))
        n += len(w)
        if n >= max_words:
            break
    return "\n".join(notes)


def messages(task: str, lang: str, n_words: int, text: str, system_in_user: bool = False) -> list[dict]:
    """Chat messages for one generation."""
    prompt = K.TASKS[task][lang].format(n=int(n_words), text=text, notes=notes_of(text))
    if system_in_user:
        return [{"role": "user", "content": K.SYSTEM[lang] + "\n\n" + prompt}]
    return [{"role": "system", "content": K.SYSTEM[lang]}, {"role": "user", "content": prompt}]


# --------------------------------------------------------- labelled pairs ---
def available_generators() -> list[str]:
    """Names of the paraphrase caches found (artifacts/t5_detector/paraphrases/*.parquet, + the legacy file)."""
    names = sorted(p.stem for p in K.PARAPHRASE_DIR.glob("*.parquet"))
    if K.LEGACY_PARAPHRASES.exists() and "qwen2.5-0.5b-instruct" not in names:
        names.append("legacy")
    return names


def load_pairs(generators=("all",), tasks=("all",)) -> pd.DataFrame:
    """Labelled pairs: one row per (original, generator, task) with columns human / ai.

    Columns: id, source, lang, _date, n_words, human, ai, generator, task.
    """
    names = available_generators() if "all" in generators else [K.lm_spec(g).name for g in generators]
    parts = []
    for name in names:
        path = K.LEGACY_PARAPHRASES if name == "legacy" else K.PARAPHRASE_DIR / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `python -m src.t5_llm_detector generate --generator ...`")
        p = pd.read_parquet(path)
        if "generator" not in p:
            p["generator"] = "qwen2.5-0.5b-instruct"
        if "task" not in p:
            p["task"] = "rewrite"
        parts.append(p)
    if not parts:
        return pd.DataFrame(columns=[C.ID, C.SOURCE, "lang", "_date", "n_words", "human", "ai", "generator", "task"])
    pp = pd.concat(parts, ignore_index=True)
    if "n_words" not in pp or pp["n_words"].isna().any():          # first-version cache
        pp["n_words"] = pp["n_words"].fillna(pp["human"].str.split().str.len()) if "n_words" in pp \
            else pp["human"].str.split().str.len()
    pp = pp[pp["ai"].fillna("").str.split().str.len() >= 30]          # failed / truncated generations out
    if "all" not in tasks:
        pp = pp[pp["task"].isin(tasks)]
    return pp.reset_index(drop=True)


def training_table(pp: pd.DataFrame) -> pd.DataFrame:
    """Long table for the detector: each human original ONCE (label 0) + every AI version (label 1).

    `group` = original id, so cross-validation keeps a speech and all its AI versions in the same fold.
    """
    human = pp.drop_duplicates(C.ID).assign(text=lambda d: d["human"], y=0, generator="human", task="human")
    ai = pp.assign(text=pp["ai"], y=1)
    cols = [C.ID, C.SOURCE, "lang", "text", "y", "generator", "task"]
    out = pd.concat([human[cols], ai[cols]], ignore_index=True)
    out["group"] = out[C.ID]
    return out

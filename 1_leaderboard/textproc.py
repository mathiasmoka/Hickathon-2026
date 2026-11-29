"""
Traitement du texte : découpage en phrases et en morceaux de 120 mots, tokenisation, vocabulaire, n-grammes.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Tout est déterministe et appris sur le train uniquement (vocabulaire). Aucune ressource linguistique externe.
"""
import re
import zlib
from collections import Counter

import numpy as np

from config import CHAR_BUCKETS, CHAR_NGRAMS, CHAR_PER_WORD, CHUNK_WORDS, VOCAB_MAX, VOCAB_MIN_COUNT

SENT_SPLIT = re.compile(r"(?<=[.!?;:])\s+")
TOKEN = re.compile(r"[^\W\d_]+|\d+|[!?.,;:…«»\"()]")
PAD, UNK, NUM = "<pad>", "<unk>", "<num>"


def chunks(text: str, size: int = CHUNK_WORDS) -> list[str]:
    """Phrases (coupure après . ! ? ; :) regroupées en morceaux d'au plus `size` mots (mots = séparés par des
    espaces) ; une phrase plus longue est coupée. Renvoie la liste des morceaux (texte)."""
    out, cur = [], []
    for sent in SENT_SPLIT.split(str(text).strip()):
        words = sent.split()
        while len(words) > size:                     # phrase trop longue : coupée en blocs de `size` mots
            if cur:
                out.append(cur); cur = []
            out.append(words[:size]); words = words[size:]
        if len(cur) + len(words) > size:
            out.append(cur); cur = []
        cur = cur + words
    if cur or not out:
        out.append(cur)
    return [" ".join(c) for c in out]


def tokenize(text: str) -> list[str]:
    """Minuscules ; mots (lettres), nombres remplacés par <num>, ponctuation expressive gardée comme jeton."""
    return [NUM if t.isdigit() else t for t in TOKEN.findall(text.lower())]


def chunk_stats(chunk: str) -> tuple[int, int, int, int]:
    """Mesures internes d'un morceau : nombre de mots, présence de « ! », présence de « ? », phrases
    exclamatives. Elles imitent la granularité de la cible (un morceau = une prédiction)."""
    sents = [s for s in SENT_SPLIT.split(chunk) if s]
    return (len(chunk.split()), int("!" in chunk), int("?" in chunk), sum(s.rstrip().endswith("!") for s in sents))


def count_tokens(texts) -> Counter:
    c = Counter()
    for t in texts:
        c.update(tokenize(str(t)))
    return c


def build_vocab(counter: Counter) -> dict[str, int]:
    """Vocabulaire appris sur le train : PAD=0, UNK=1, puis les jetons fréquents (>= VOCAB_MIN_COUNT)."""
    keep = [w for w, n in counter.most_common(VOCAB_MAX) if n >= VOCAB_MIN_COUNT and w not in (PAD, UNK)]
    return {w: i for i, w in enumerate([PAD, UNK] + keep)}


def encode_speeches(texts, vocab: dict[str, int]):
    """Encode une liste de discours. Renvoie (ids jetons à plat, bornes des morceaux en jetons, nombre de
    morceaux par discours, mots par morceau, mesures internes par morceau)."""
    ids, chunk_len, n_chunks, words, stats = [], [], [], [], []
    for text in texts:
        cs = chunks(text)
        n_chunks.append(len(cs))
        for c in cs:
            tok = [vocab.get(t, 1) for t in tokenize(c)] or [1]
            ids.extend(tok); chunk_len.append(len(tok))
            st = chunk_stats(c); words.append(max(st[0], 1)); stats.append(st[1:])
    return (np.asarray(ids, np.int32), np.asarray(chunk_len, np.int32), np.asarray(n_chunks, np.int32),
            np.asarray(words, np.int32), np.asarray(stats, np.int16).reshape(-1, 3))


def stable_hash(s: str, buckets: int) -> int:
    return zlib.crc32(s.encode("utf-8")) % buckets


def char_ngram_table(vocab: dict[str, int]) -> np.ndarray:
    """Pour chaque mot du vocabulaire, ses n-grammes de caractères (3 à 5, avec bornes < >) hachés, complétés
    par -1. Sert aux familles A (sous-mots à la fastText) et B/C (représentation des mots rares)."""
    T = np.full((len(vocab), CHAR_PER_WORD), -1, np.int32)
    for w, i in vocab.items():
        if i < 2:
            continue
        s, grams = f"<{w}>", []
        for n in range(CHAR_NGRAMS[0], CHAR_NGRAMS[1] + 1):
            grams += [s[k:k + n] for k in range(len(s) - n + 1)]
        h = [stable_hash(g, CHAR_BUCKETS) for g in grams[:CHAR_PER_WORD]]
        T[i, :len(h)] = h
    return T

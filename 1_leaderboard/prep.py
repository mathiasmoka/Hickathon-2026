"""
Étape 0 : lecture des fichiers organisateurs, mise en cache, vocabulaire et encodage du texte en morceaux.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Usage (depuis 1_leaderboard/) :
    python prep.py --split train --fit-vocab      # apprend le vocabulaire sur le train
    python prep.py --split test
    python prep.py --split sample                 # les 10 000 lignes de l'évaluation en direct
Sorties : cache/<split>_meta.parquet (id, source, date, année, mesures internes, règles textuelles),
          cache/<split>_feats.parquet (214 mesures),
          cache/<split>_tokens.npz (jetons, morceaux, mots par morceau, mesures internes),
          models/vocab.json et models/char_table.npy (appris sur le train).
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import rules
import textproc as tp
from config import CACHE, FILES, MODELS

_VOCAB = None


def _init(vocab):
    global _VOCAB
    _VOCAB = vocab


def _encode(texts):
    return tp.encode_speeches(texts, _VOCAB)


def read_split(split: str, path=None) -> pd.DataFrame:
    """Lit un fichier organisateur (CSV) ; `path` permet de pointer vers un autre fichier au même format."""
    df = pd.read_csv(path or FILES[split], engine="pyarrow")
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    return df


def split_frame(df: pd.DataFrame):
    """Sépare métadonnées, 214 mesures et texte."""
    meta = df[["id", "source", "date"]].copy()
    meta["year"] = pd.to_datetime(meta["date"], errors="coerce").dt.year.fillna(2000).astype(int)
    feat_cols = [c for c in df.columns if c not in ("id", "clean_text", "date", "source")]
    feats = df[["id"] + feat_cols].copy()
    feats[feat_cols] = feats[feat_cols].astype(np.float32)
    return meta, feats, df["clean_text"].tolist()


def encode_all(texts, vocab, workers=8, block=20000):
    """Encodage parallèle par blocs ; concatène les résultats dans l'ordre."""
    blocks = [texts[i:i + block] for i in range(0, len(texts), block)]
    with Pool(workers, initializer=_init, initargs=(vocab,)) as pool:
        parts = pool.map(_encode, blocks)
    return [np.concatenate([p[k] for p in parts]) for k in range(5)]


def rule_features(texts, workers=8, block=20000) -> pd.DataFrame:
    """Règles textuelles (rules.py), calculées en parallèle."""
    blocks = [texts[i:i + block] for i in range(0, len(texts), block)]
    with Pool(workers) as pool:
        return pd.concat(pool.map(rules.text_rules, blocks), ignore_index=True)


def internal_features(n_chunks, words, stats) -> pd.DataFrame:
    """Mesures internes au niveau du discours, à la granularité de la cible : moyenne sur les morceaux, pondérée
    par leurs mots, de « le morceau contient ! », « contient ? », et part des phrases exclamatives."""
    sp = np.repeat(np.arange(len(n_chunks)), n_chunks)
    w = words.astype(np.float64)
    tot = np.bincount(sp, w, len(n_chunks))
    out = {}
    for j, name in enumerate(("iv_excl_chunk", "iv_quest_chunk", "iv_excl_sents")):
        out[name] = np.bincount(sp, w * stats[:, j], len(n_chunks)) / tot
    out["iv_n_chunks"] = n_chunks.astype(np.float64)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["train", "test", "sample"])
    ap.add_argument("--path", help="autre fichier au format organisateur (ex. 10 000 lignes de démonstration)")
    ap.add_argument("--fit-vocab", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rules-only", action="store_true", help="ajouter seulement les règles textuelles au cache")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    t0 = time.time()
    meta, feats, texts = split_frame(read_split(a.split, a.path))
    print(f"{a.split}: {len(meta):,} discours lus ({time.time() - t0:.0f}s)", flush=True)
    if a.rules_only:
        old = pd.read_parquet(CACHE / f"{a.split}_meta.parquet")
        old = old.drop(columns=[c for c in old.columns if c.startswith("rule_")])
        assert (old.id.values == meta.id.values).all()
        pd.concat([old, rule_features(texts, a.workers)], axis=1).to_parquet(CACHE / f"{a.split}_meta.parquet")
        print(f"{a.split}: règles ajoutées ({time.time() - t0:.0f}s)")
        return
    if a.fit_vocab:
        blocks = [texts[i:i + 20000] for i in range(0, len(texts), 20000)]
        with Pool(a.workers) as pool:
            counter = sum(pool.map(tp.count_tokens, blocks), start=tp.Counter())
        vocab = tp.build_vocab(counter)
        (MODELS / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
        np.save(MODELS / "char_table.npy", tp.char_ngram_table(vocab))
        print(f"vocabulaire : {len(vocab):,} jetons ({time.time() - t0:.0f}s)", flush=True)
    vocab = json.loads((MODELS / "vocab.json").read_text())
    ids, chunk_len, n_chunks, words, stats = encode_all(texts, vocab, a.workers)
    np.savez(CACHE / f"{a.split}_tokens.npz", ids=ids, chunk_len=chunk_len, n_chunks=n_chunks, words=words,
             stats=stats)
    iv = internal_features(n_chunks, words, stats)
    meta = pd.concat([meta.reset_index(drop=True), iv, rule_features(texts, a.workers)], axis=1)
    meta.to_parquet(CACHE / f"{a.split}_meta.parquet")
    feats.to_parquet(CACHE / f"{a.split}_feats.parquet")
    print(f"{a.split}: {len(ids):,} jetons, {len(chunk_len):,} morceaux ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

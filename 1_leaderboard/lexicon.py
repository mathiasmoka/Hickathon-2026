"""
Composante lexicale : lexique NRC-VAD appliqué au texte d'origine, morceau par morceau, agrégé comme la cible.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Le lexique (config.LEXICON_FILES, autorisé pour la tâche) est projeté sur le vocabulaire du pipeline
(models/vocab.json) : une valeur V, A par identifiant de jeton et par langue (anglais : lexique d'origine ;
Assemblée et Sénat : traduction française fournie avec la v1). Pour chaque morceau de ≤ 120 mots (ceux de prep.py) :
  * portée de négation : les mots qui suivent un négateur (fenêtre de 3 jetons, sans franchir une ponctuation)
    sont ramenés à 0.5 en valence ;
  * mots neutralisés (config.LEX_NEUTRAL) : titres, adresses, institutions, formules de séance, non couverts ;
  * mV, mA (moyennes), q10V (quantile 10 de V), lowV (part des mots couverts avec V < 0.4), maxA, cov.
Agrégation comme la cible : Σ n_k s_k / Σ n_k (n_k = mots du morceau). Vues lexV (mV +, q10V +, lowV −) et lexA
(mA +, maxA +) : 1re composante principale apprise sur le train (models/lex.json).

Usage : python lexicon.py --diag        # quelle version reproduit les mesures nrc_* (20 000 discours anglais)
        python lexicon.py --contrib     # outputs/lex_top_contrib.csv (300 mots qui pèsent le plus)
        python lexicon.py               # cache/<split>_lex.parquet + models/lex.json (train, test, sample)
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

import textproc as tp
from config import (CACHE, LEX_NEGATORS, LEX_NEUTRAL, LEX_VERSION, LEXICON_FILES, MODELS, OUTPUTS, SOURCES)

LANG = {"assemblee": 1, "senat": 1, "uk_commons": 0, "us_congress": 0}      # 0 anglais, 1 français
ELISION = ("l'", "d'", "qu'", "n'", "j'", "c'", "s'", "m'", "t'")
PUNCT = list("!?.,;:…«»\"()")
COLS = ["mV", "mA", "q10V", "lowV", "maxA"]
TITLES = ["mr", "mrs", "ms", "dr", "miss", "messrs"]
VIEWS = {"V": [("mV", 1), ("q10V", 1), ("lowV", -1)], "A": [("mA", 1), ("maxA", 1)]}


def read_lexicon(version: str, lang: str = "EN") -> dict:
    """{mot: (V, A)} sur l'échelle 0-1. Termes de plusieurs jetons ignorés ; doublons (traductions) moyennés."""
    if lang == "FR":                      # traduction française de la v1 ; notes du mot anglais dans `version`
        d = pd.read_csv(LEXICON_FILES["v1_fr"], sep="\t", keep_default_na=False)
        words, V, A = d["French Word"], d["Valence"].astype(float), d["Arousal"].astype(float)
        if version == "v2":
            en = read_lexicon("v2", "EN")
            va = [en.get(str(w).strip().lower()) for w in d["English Word"]]
            V = pd.Series([x[0] if x else v for x, v in zip(va, V)]); A = pd.Series([x[1] if x else v for x, v in zip(va, A)])
    elif version == "v1":
        d = pd.read_csv(LEXICON_FILES["v1"], sep="\t", header=None, names=["w", "V", "A", "D"], keep_default_na=False)
        words, V, A = d.w, d.V, d.A
    else:
        d = pd.read_csv(LEXICON_FILES["v2"], sep="\t", keep_default_na=False)
        words, V, A = d.term, (d.valence + 1) / 2, (d.arousal + 1) / 2
    acc = {}
    for w, v, a in zip(words.astype(str), V.astype(float), A.astype(float)):
        w = w.strip().lower()
        for e in ELISION:
            if lang == "FR" and w.startswith(e):
                w = w[len(e):]
        t = tp.tokenize(w)
        if len(t) == 1 and t[0] != tp.NUM:
            acc.setdefault(t[0], []).append((v, a))
    return {w: tuple(np.mean(x, axis=0)) for w, x in acc.items()}


def by_id(lex: dict, vocab: dict):
    """Projection sur le vocabulaire : V, A (0.5 si absent), hit ; part des entrées absentes du vocabulaire."""
    V, A, hit = np.full(len(vocab), 0.5, np.float32), np.full(len(vocab), 0.5, np.float32), np.zeros(len(vocab), bool)
    miss = 0
    for w, (v, a) in lex.items():
        i = vocab.get(w)
        if i is None:
            miss += 1
            continue
        V[i], A[i], hit[i] = v, a, True
    return V, A, hit, miss / max(len(lex), 1)


def tables(vocab: dict, version: str = LEX_VERSION, neutral=LEX_NEUTRAL):
    """Tables par langue (0 anglais, 1 français), mots neutralisés retirés."""
    neu = np.zeros(len(vocab), bool)
    for w in neutral:
        if w in vocab:
            neu[vocab[w]] = True
    out, info = [], {}
    for lang in ("EN", "FR"):
        V, A, hit, miss = by_id(read_lexicon(version, lang), vocab)
        info[lang] = {"entries_in_vocab": int(hit.sum()), "share_absent_from_vocab": round(miss, 3)}
        out.append((V, A, hit & ~neu))
    neg = np.zeros((2, len(vocab)), bool)
    for k, lang in enumerate(("EN", "FR")):
        for w in LEX_NEGATORS[lang]:
            if w in vocab:
                neg[k, vocab[w]] = True
    pun = np.zeros(len(vocab), bool)
    for p in PUNCT:
        if p in vocab:
            pun[vocab[p]] = True
    title = np.zeros(len(vocab), bool)                  # « Mr. Slaughter » : le mot suivant est un nom propre
    for w in TITLES:
        if w in vocab:
            title[vocab[w]] = True
    return out, neg, (pun, title, vocab.get(".", -1)), info


def shift(x, j, fill):
    y = np.empty_like(x); y[:j] = fill; y[j:] = x[:-j]
    return y


def chunk_scores(z: dict, lang_speech: np.ndarray, tabs, neg, pun, negation=True) -> pd.DataFrame:
    """Scores lexicaux par morceau puis par discours (Σ n_k s_k / Σ n_k). z : contenu de cache/<split>_tokens.npz."""
    ids, chunk_len, n_chunks, words = z["ids"], z["chunk_len"], z["n_chunks"], z["words"].astype(np.float64)
    K, S = len(chunk_len), len(n_chunks)
    cid = np.repeat(np.arange(K, dtype=np.int32), chunk_len)
    spk_c = np.repeat(np.arange(S, dtype=np.int32), n_chunks)
    fr = lang_speech[spk_c][cid].astype(bool)
    (Ve, Ae, He), (Vf, Af, Hf) = tabs
    V = np.where(fr, Vf[ids], Ve[ids]); A = np.where(fr, Af[ids], Ae[ids]); hit = np.where(fr, Hf[ids], He[ids])
    pun, title, dot = pun
    t = title[ids]                                      # noms d'orateurs après un titre : non couverts
    hit &= ~(shift(t, 1, False) | (shift(t, 2, False) & shift(ids == dot, 1, False)))
    if negation:
        isneg = np.where(fr, neg[1][ids], neg[0][ids]); p = pun[ids]
        scope, blk = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
        for j in (1, 2, 3):
            if j > 1:
                blk |= shift(p, j - 1, True)
            scope |= shift(isneg, j, False) & (shift(cid, j, -1) == cid) & ~blk
        V = np.where(scope & hit, np.float32(0.5), V)
    h = hit.astype(np.float64)
    cov = np.bincount(cid, h, K)
    safe = np.maximum(cov, 1)
    mV = np.where(cov > 0, np.bincount(cid, V * h, K) / safe, 0.5)
    mA = np.where(cov > 0, np.bincount(cid, A * h, K) / safe, 0.5)
    lowV = np.where(cov > 0, np.bincount(cid, (V < 0.4) * h, K) / safe, 0.0)
    starts = np.concatenate([[0], np.cumsum(chunk_len)[:-1]])
    maxA = np.maximum.reduceat(np.where(hit, A, -np.inf), starts)
    maxA = np.where(cov > 0, maxA, 0.5)
    hp = np.flatnonzero(hit)                                        # quantile 10 de V par morceau
    o = np.lexsort((V[hp], cid[hp])); sv = V[hp][o].astype(np.float64)
    c = cov.astype(np.int64); cs = np.cumsum(c) - c
    pos = 0.1 * np.maximum(c - 1, 0); lo = np.floor(pos).astype(np.int64); hi = np.ceil(pos).astype(np.int64)
    q10V = np.full(K, 0.5)
    ok = c > 0
    q10V[ok] = sv[cs[ok] + lo[ok]] + (pos[ok] - lo[ok]) * (sv[cs[ok] + hi[ok]] - sv[cs[ok] + lo[ok]])
    tot = np.bincount(spk_c, words, S)
    out = {k: np.bincount(spk_c, words * v, S) / tot for k, v in
           (("mV", mV), ("mA", mA), ("q10V", q10V), ("lowV", lowV), ("maxA", maxA))}
    out["cov_total"] = np.bincount(spk_c, cov, S)
    return pd.DataFrame(out)


class LexModel:
    """Vues lexV, lexA : signes fixés, 1re composante principale apprise sur le train (discours couverts)."""

    def fit(self, df: pd.DataFrame) -> "LexModel":
        d = df[df.cov_total > 0]
        self.views = {}
        for t, items in VIEWS.items():
            cols = [c for c, _ in items]; s = np.array([x for _, x in items], float)
            mu, sd = d[cols].mean().to_numpy(), d[cols].std().to_numpy() + 1e-9
            X = (d[cols].to_numpy() - mu) / sd * s
            _, U = np.linalg.eigh(np.cov(X.T)); u = U[:, -1] * np.sign(U[0, -1] or 1.0)
            f = X @ u
            self.views[t] = {"cols": cols, "signs": s.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "u": u.tolist(),
                             "fmu": float(f.mean()), "fsd": float(f.std())}
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for t, v in self.views.items():
            X = (df[v["cols"]].to_numpy() - np.array(v["mu"])) / np.array(v["sd"]) * np.array(v["signs"])
            out[f"lex{t}"] = (X @ np.array(v["u"]) - v["fmu"]) / v["fsd"]
        return out

    def save(self, path, **extra):
        json.dump({"views": self.views, **extra}, open(path, "w"), indent=1, ensure_ascii=False)

    @classmethod
    def load(cls, path) -> "LexModel":
        m = cls(); m.views = json.load(open(path))["views"]
        return m


def lang_of(split: str) -> np.ndarray:
    src = pd.read_parquet(CACHE / f"{split}_meta.parquet", columns=["source"]).source
    return src.map(LANG).to_numpy(np.int8)


def diag(vocab):
    """Moyennes V, A des mots couverts (sans négation ni neutralisation) avec v1 puis v2, sur 20 000 discours
    anglais du train, corrélées aux mesures nrc_* fournies."""
    z = dict(np.load(CACHE / "train_tokens.npz"))
    lang = lang_of("train")
    feats = pd.read_parquet(CACHE / "train_feats.parquet", columns=["nrc_V_mean", "nrc_A_mean", "nrc_V_q10",
                                                                    "nrc_V_fraction_below_040", "nrc_A_max",
                                                                    "nrc_word_coverage"])
    rng = np.random.default_rng(0); en = np.flatnonzero(lang == 0); pick = np.sort(rng.choice(en, 20000, replace=False))
    res = {}
    for ver in ("v1", "v2"):
        tabs, neg, pun, info = tables(vocab, ver, neutral=[])
        d = chunk_scores(z, lang, tabs, neg, pun, negation=False).iloc[pick]
        f = feats.iloc[pick]
        res[ver] = {"info": info["EN"],
                    "r(mV, nrc_V_mean)": d.mV.corr(f.nrc_V_mean), "r(mA, nrc_A_mean)": d.mA.corr(f.nrc_A_mean),
                    "r(q10V, nrc_V_q10)": d.q10V.corr(f.nrc_V_q10),
                    "r(lowV, nrc_V_fraction_below_040)": d.lowV.corr(f.nrc_V_fraction_below_040),
                    "r(maxA, nrc_A_max)": d.maxA.corr(f.nrc_A_max),
                    "mean mV / nrc_V_mean": (float(d.mV.mean()), float(f.nrc_V_mean.mean()))}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--contrib", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["train", "test", "sample"])
    a = ap.parse_args()
    t0 = time.time()
    vocab = json.loads((MODELS / "vocab.json").read_text())
    if a.diag:
        print(json.dumps(diag(vocab), indent=1, default=float)); return
    if a.contrib:                                           # fréquence × |V − 0.5| sur le train, par langue
        z = np.load(CACHE / "train_tokens.npz"); ids = z["ids"]
        lang = lang_of("train"); spk = np.repeat(np.arange(len(z["n_chunks"])), z["n_chunks"])
        tok_fr = np.repeat(lang[spk], z["chunk_len"]).astype(bool)
        tabs, _, _, _ = tables(vocab, neutral=[])
        inv = {i: w for w, i in vocab.items()}; rows = []
        for k, lg in enumerate(("EN", "FR")):
            V, _, hit = tabs[k]
            freq = np.bincount(ids[tok_fr == bool(k)], minlength=len(vocab))
            c = freq * np.abs(V - 0.5) * hit
            for i in np.argsort(-c)[:300]:
                rows.append({"langue": lg, "mot": inv[i], "freq": int(freq[i]), "V": float(V[i]), "contribution": float(c[i]),
                             "neutralisé": inv[i] in LEX_NEUTRAL})
        OUTPUTS.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(OUTPUTS / "lex_top_contrib.csv", index=False)
        print(pd.DataFrame(rows).groupby("langue").head(60).to_string()); return
    tabs, neg, pun, info = tables(vocab)
    print("lexique", LEX_VERSION, info, flush=True)
    lm = None
    for split in a.splits:
        z = dict(np.load(CACHE / f"{split}_tokens.npz"))
        ids = pd.read_parquet(CACHE / f"{split}_meta.parquet", columns=["id", "source"])
        d = chunk_scores(z, lang_of(split), tabs, neg, pun)
        if lm is None:
            lm = LexModel().fit(d) if split == "train" else LexModel.load(MODELS / "lex.json")
            if split == "train":
                lm.save(MODELS / "lex.json", version=LEX_VERSION, neutral=LEX_NEUTRAL, negators=LEX_NEGATORS, info=info)
        d = lm.transform(d); d.insert(0, "id", ids.id.values)
        d.to_parquet(CACHE / f"{split}_lex.parquet")
        cov = d.assign(source=ids.source.values).groupby("source").cov_total.agg(lambda x: float((x > 0).mean()))
        print(f"{split}: {len(d):,} discours ; part couverte par chambre {cov.round(3).to_dict()} ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()

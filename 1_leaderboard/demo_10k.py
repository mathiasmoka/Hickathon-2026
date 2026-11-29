"""
Démonstration de bout en bout (évaluation du code en direct) : prétraitement + inférence sur un fichier au
format organisateur, par défaut data/sample_x_test.csv (10 000 lignes).

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Tout part du CSV brut : découpage en morceaux de 120 mots et encodage (vocabulaire appris sur le train), cibles
latentes directes (paramètres appris sur le train), prédictions des trois familles de réseaux (models/A.pt,
B.pt, C.pt, entraînés de zéro sur le train) et fusion. Aucune ressource externe.

Usage : python demo_10k.py [--csv data/sample_x_test.csv] [--out submissions/DEMO_10k.csv] [--cpu]
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import lexicon
import prep
import textproc as tp
from config import FILES, MODELS, SUBMISSIONS, TARGETS
from fuse import fuse
from latent import LatentModel
from train import Speeches, device, load_model, predict


def run(csv_path, out_path, dev, workers=8) -> pd.DataFrame:
    t0 = time.time()
    meta, feats, texts = prep.split_frame(prep.read_split("sample", csv_path))
    vocab = json.loads((MODELS / "vocab.json").read_text())
    blocks = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    with Pool(workers, initializer=prep._init, initargs=(vocab,)) as pool:
        parts = pool.map(prep._encode, blocks)
    keys = ("ids", "chunk_len", "n_chunks", "words", "stats")
    arrays = {k: np.concatenate([p[j] for p in parts]) for j, k in enumerate(keys)}
    data = Speeches(arrays=arrays)
    print(f"prétraitement : {len(texts):,} discours, {len(data.chunk_len):,} morceaux ({time.time() - t0:.1f}s)")
    rules_df = prep.rule_features(texts, workers)
    feats = pd.concat([feats.reset_index(drop=True), rules_df], axis=1)
    latent = LatentModel.load(MODELS / "latent.json").transform(feats)
    preds = {}
    for fam in "ABC":
        paths = sorted(MODELS.glob(f"{fam}.pt")) + sorted(MODELS.glob(f"{fam}_s*.pt"))   # graines, moyennées
        outs = []
        for path in paths:
            model, kind = load_model(path, dev)
            outs.append(np.concatenate(predict(model, kind, data, np.arange(data.n), dev, bsz=256), axis=1))
        if outs:
            m = np.mean(outs, axis=0)
            preds[fam] = pd.DataFrame({"mu_V": m[:, 0], "mu_A": m[:, 1], "lv_V": m[:, 2], "lv_A": m[:, 3]})
            print(f"famille {fam} : {len(outs)} graine(s), {data.n:,} discours prédits ({time.time() - t0:.1f}s)")
    tabs, neg, pun, _ = lexicon.tables(vocab)                      # composante lexicale NRC-VAD, par morceau
    lex = lexicon.LexModel.load(MODELS / "lex.json").transform(
        lexicon.chunk_scores(arrays, meta.source.map(lexicon.LANG).to_numpy(np.int8), tabs, neg, pun))
    print(f"composante lexicale : {(lex.cov_total > 0).mean():.1%} des discours couverts ({time.time() - t0:.1f}s)")
    n_words = np.expm1(feats["log_n_words"].to_numpy(np.float64))
    scores = fuse(latent, n_words, preds, rules=rules_df, lex=lex)
    sub = pd.DataFrame({"id": meta.id.values, TARGETS["V"]: scores["V"], TARGETS["A"]: scores["A"]})
    out_path.parent.mkdir(exist_ok=True)
    sub.to_csv(out_path, index=False)
    print(f"écrit {out_path} : {len(sub):,} lignes, total {time.time() - t0:.1f}s")
    return sub


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(FILES["sample"]))
    ap.add_argument("--out", default=str(SUBMISSIONS / "DEMO_10k.csv"))
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    run(a.csv, __import__("pathlib").Path(a.out), torch.device("cpu") if a.cpu else device())


if __name__ == "__main__":
    main()

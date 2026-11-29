"""
Étape 2 : entraînement d'une famille de réseaux (A, B ou C) texte -> cibles latentes + 214 mesures, avec
validation croisée sans fuite.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Schémas (--cv) :
  none        ajustement sur tout le train ; prédit le test et les 10 000 lignes ; sauve le modèle
  parliament  4 blocs : chaque parlement est prédit par un modèle entraîné sur les 3 autres
  time        5 blocs d'années consécutives : chaque période est prédite par un modèle entraîné sur les autres
Masquage de vues (--mask nrc|ctx|en|native|glove) : la famille de mesures est retirée des cibles latentes ET des
tâches auxiliaires ; on vérifie ensuite que les prédictions retrouvent le signal de la vue masquée (validate.py).
Le test n'est jamais utilisé pour l'entraînement : il n'est que prédit.

Usage : python train.py --family A --cv none          (sorties dans outputs/<run>/)
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

import nets
from config import CACHE, DERIVED, FAMILIES, MAX_TOKENS, MODELS, NGRAM_BUCKETS, OUTPUTS, SEED, VIEW_FAMILIES
from latent import LatentModel, load_inputs


def device():
    if os.environ.get("PURE_DEVICE"):                      # ex. PURE_DEVICE=cpu
        return torch.device(os.environ["PURE_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def char_id_table(vocab: dict, width: int = 16) -> np.ndarray:
    """Caractères de chaque mot du vocabulaire (CNN de caractères de la famille B), appris sur le vocabulaire."""
    from collections import Counter
    cnt = Counter(ch for w in vocab for ch in w)
    cmap = {c: i + 2 for i, (c, _) in enumerate(cnt.most_common(300))}
    T = np.zeros((len(vocab), width), np.int64)
    for w, i in vocab.items():
        if i >= 2:
            ids = [cmap.get(c, 1) for c in w[:width]]
            T[i, :len(ids)] = ids
    return T


class Speeches:
    """Discours encodés (cache/<split>_tokens.npz) ; fabrique les lots pour les trois familles."""

    def __init__(self, split: str = None, arrays: dict = None):
        z = arrays if arrays is not None else np.load(CACHE / f"{split}_tokens.npz")
        self.ids, self.chunk_len, self.n_chunks, self.words = z["ids"], z["chunk_len"], z["n_chunks"], z["words"]
        self.chunk_start = np.concatenate([[0], np.cumsum(self.chunk_len)[:-1]])
        self.first_chunk = np.concatenate([[0], np.cumsum(self.n_chunks)[:-1]])
        spk = np.repeat(np.arange(len(self.n_chunks)), self.n_chunks)
        self.ntok = np.bincount(spk, self.chunk_len, len(self.n_chunks)).astype(np.int64)
        self.start = self.chunk_start[self.first_chunk]
        self.n = len(self.n_chunks)

    def batch(self, idx: np.ndarray, kind: str) -> dict:
        L = int(min(self.ntok[idx].max(), MAX_TOKENS))
        tok = np.zeros((len(idx), L), np.int64)
        for r, i in enumerate(idx):
            s = self.ids[self.start[i]:self.start[i] + min(self.ntok[i], L)]
            tok[r, :len(s)] = s
        uniq, inv = np.unique(tok, return_inverse=True)
        b = {"tok": tok, "uniq": uniq, "inv": inv.reshape(tok.shape)}
        if kind == "ngram":
            a, c = tok[:, :-1], tok[:, 1:]
            b["bi"] = np.where((a > 0) & (c > 0), (a * 1_000_003 + c) % NGRAM_BUCKETS + 1, 0)
            a2, c2, d2 = tok[:, :-2], tok[:, 1:-1], tok[:, 2:]
            b["tri"] = np.where((a2 > 0) & (d2 > 0), ((a2 * 1_000_003 + c2) * 998_244_353 + d2) % NGRAM_BUCKETS + 1, 0)
            if L < 3:
                b["tri"] = np.zeros((len(idx), 1), np.int64)
        if kind == "hier":
            rows, spk, cw = [], [], []
            for r, i in enumerate(idx):
                for k in range(self.first_chunk[i], self.first_chunk[i] + self.n_chunks[i]):
                    rows.append(self.ids[self.chunk_start[k]:self.chunk_start[k] + self.chunk_len[k]])
                    spk.append(r); cw.append(self.words[k])
            T = max(len(x) for x in rows)
            ctok = np.zeros((len(rows), T), np.int64)
            for j, x in enumerate(rows):
                ctok[j, :len(x)] = x
            pos = np.searchsorted(uniq, ctok)
            missing = uniq[np.minimum(pos, len(uniq) - 1)] != ctok           # morceaux au-delà de MAX_TOKENS
            if missing.any():
                uniq = np.union1d(uniq, ctok[missing]); b["uniq"] = uniq
                b["inv"] = np.searchsorted(uniq, tok); pos = np.searchsorted(uniq, ctok)
            b.update(ctok=ctok, cinv=pos, cspk=np.asarray(spk), cw=np.asarray(cw))
        return b


def to_dev(b, dev):
    return {k: torch.as_tensor(v).to(dev) for k, v in b.items()}


def batches(data: Speeches, idx: np.ndarray, size: int, rng=None):
    """Lots de longueurs voisines (moins de remplissage), dans un ordre aléatoire à l'entraînement."""
    if rng is None:
        order = idx[np.argsort(data.ntok[idx], kind="stable")]
        return [order[i:i + size] for i in range(0, len(order), size)]
    noisy = data.ntok[idx] + rng.uniform(0, 8, len(idx))
    order = idx[np.argsort(noisy)]
    bs = [order[i:i + size] for i in range(0, len(order), size)]
    rng.shuffle(bs)
    return bs


def loss_fn(mu, lv, aux, y, yaux, aux_weight):
    """NLL gaussienne sur les cibles latentes (la variance prédite sert d'incertitude) + MSE auxiliaire."""
    nll = 0.5 * (lv + (y - mu) ** 2 * torch.exp(-lv)).mean()
    return nll + aux_weight * ((aux - yaux) ** 2).mean(), nll


def new_model(fam: str, n_aux: int):
    """Réseau de la famille `fam`, poids initialisés au hasard. Renvoie (modèle, type, hyperparamètres restants)."""
    hp = dict(FAMILIES[fam]); kind = hp.pop("kind")
    train_hp = {k: hp.pop(k) for k in ("epochs", "lr", "batch", "aux_weight")}
    vocab = json.loads((MODELS / "vocab.json").read_text())
    model = nets.build(kind, n_vocab=len(vocab), n_aux=n_aux, char_ngrams=np.load(MODELS / "char_table.npy"),
                       char_ids=char_id_table(vocab), ngram_buckets=NGRAM_BUCKETS, **hp)
    return model, kind, train_hp


def load_model(path, dev):
    """Recharge un réseau entraîné (outputs/<run>/model.pt ou models/<famille>.pt)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model, kind, _ = new_model(ck["family"], len(ck["aux_cols"]))
    model.load_state_dict(ck["state"])
    return model.to(dev).eval(), kind


def fit(fam: str, data: Speeches, idx, Y, AUX, dev, log, epochs=None, seed=SEED):
    """Entraîne un réseau de la famille `fam` sur les discours `idx`."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model, kind, thp = new_model(fam, AUX.shape[1])
    model = model.to(dev)
    epochs, lr, bsz, aux_w = epochs or thp["epochs"], thp["lr"], thp["batch"], thp["aux_weight"]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_steps = epochs * math.ceil(len(idx) / bsz)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / (0.03 * n_steps)) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s / n_steps, 1)))))
    step, t0 = 0, time.time()
    for ep in range(epochs):
        model.train(); tot = 0.0
        for k, bi in enumerate(batches(data, idx, bsz, rng)):
            b = to_dev(data.batch(bi, kind), dev)
            y = torch.as_tensor(Y[bi], device=dev); ya = torch.as_tensor(AUX[bi].astype(np.float32), device=dev)
            mu, lv, aux = model(b)
            loss, nll = loss_fn(mu, lv, aux, y, ya, aux_w)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1; tot += nll.item()
            if k % 500 == 0:
                log(f"  ep {ep} lot {k} nll {nll.item():.3f} ({time.time() - t0:.0f}s)")
        log(f"époque {ep}: nll moyenne {tot / (k + 1):.4f} ({time.time() - t0:.0f}s)")
    return model, kind


PRED_BATCH = {"ngram": 1024, "cnn": 512, "hier": 128}     # le GRU de C sur des lots longs sature un T4


@torch.no_grad()
def predict(model, kind, data: Speeches, idx, dev, bsz=None):
    model.eval()
    bsz = bsz or PRED_BATCH[kind]
    mu, lv = np.zeros((len(idx), 2), np.float32), np.zeros((len(idx), 2), np.float32)
    pos = {i: j for j, i in enumerate(idx)}
    for bi in batches(data, np.asarray(idx), bsz):
        m, v, _ = model(to_dev(data.batch(bi, kind), dev))
        j = [pos[i] for i in bi]
        mu[j], lv[j] = m.float().cpu().numpy(), v.float().cpu().numpy()
    return mu, lv


def folds(meta: pd.DataFrame, scheme: str):
    if scheme == "parliament":
        return [(s, np.where(meta.source.values == s)[0]) for s in sorted(meta.source.unique())]
    q = np.quantile(meta.year.values, [0.2, 0.4, 0.6, 0.8])
    blk = np.searchsorted(q, meta.year.values, side="right")
    return [(f"bloc{b}_{meta.year.values[blk == b].min()}-{meta.year.values[blk == b].max()}", np.where(blk == b)[0])
            for b in range(5)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--cv", default="none", choices=["none", "parliament", "time"])
    ap.add_argument("--mask", choices=list(VIEW_FAMILIES))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--subsample", type=int, help="nombre de discours du train (test rapide)")
    ap.add_argument("--only-fold", help="ne calculer qu'un bloc (répartition sur plusieurs GPU)")
    ap.add_argument("--predict-only", help="modèle déjà entraîné (model.pt) : seulement prédire test et sample")
    ap.add_argument("--latent", default=str(MODELS / "latent.json"), help="paramètres de la cible latente")
    a = ap.parse_args()
    if a.predict_only:
        dev = device(); model, kind = load_model(a.predict_only, dev)
        out = OUTPUTS / (f"{a.family}_none" + (f"_s{a.seed}" if a.seed != SEED else ""))
        out.mkdir(parents=True, exist_ok=True)
        for split in ("test", "sample"):
            d = Speeches(split); m = pd.read_parquet(CACHE / f"{split}_meta.parquet")
            mu, lv = predict(model, kind, d, np.arange(d.n), dev)
            pd.DataFrame({"id": m.id.values, "mu_V": mu[:, 0], "mu_A": mu[:, 1], "lv_V": lv[:, 0],
                          "lv_A": lv[:, 1]}).to_parquet(out / f"pred_{split}.parquet")
            print(f"{split}: prédit ({d.n:,} discours)", flush=True)
        return
    run = f"{a.family}_{a.cv}" + (f"_mask-{a.mask}" if a.mask else "") + (f"_s{a.seed}" if a.seed != SEED else "") \
        + (f"_sub{a.subsample}" if a.subsample else "") + (f"_{a.only_fold}" if a.only_fold else "")
    out = OUTPUTS / run; out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    dev = device(); log(f"run {run} sur {dev}")
    lm = LatentModel.load(a.latent)
    tr_feats = load_inputs("train")
    drop = (VIEW_FAMILIES[a.mask],) if a.mask else ()
    lat = lm.transform(tr_feats, drop)
    Y = lat[["latent_V", "latent_A"]].to_numpy(np.float32)
    base_cols = [c for c in lm.cols if c not in DERIVED]                 # les 214 mesures fournies
    aux_cols = [i for i, c in enumerate(base_cols) if not (drop and c.startswith(drop))]
    AUX = np.load(CACHE / "train_aux.npy")[:, aux_cols]
    meta = pd.read_parquet(CACHE / "train_meta.parquet")
    data = Speeches("train")
    all_idx = np.arange(data.n)
    if a.subsample:
        all_idx = np.sort(np.random.default_rng(0).choice(data.n, a.subsample, replace=False))
    metrics = {"run": run, "family": a.family, "cv": a.cv, "mask": a.mask, "hp": FAMILIES[a.family]}
    if a.cv == "none":
        model, kind = fit(a.family, data, all_idx, Y, AUX, dev, log, a.epochs, a.seed)
        torch.save({"state": model.state_dict(), "family": a.family, "aux_cols": aux_cols}, out / "model.pt")
        for split in ("test", "sample"):
            if (CACHE / f"{split}_tokens.npz").exists():
                d = Speeches(split); m = pd.read_parquet(CACHE / f"{split}_meta.parquet")
                mu, lv = predict(model, kind, d, np.arange(d.n), dev)
                pd.DataFrame({"id": m.id.values, "mu_V": mu[:, 0], "mu_A": mu[:, 1], "lv_V": lv[:, 0],
                              "lv_A": lv[:, 1]}).to_parquet(out / f"pred_{split}.parquet")
                log(f"{split}: prédit ({d.n:,} discours)")
    else:
        oof_mu, oof_lv = np.full((data.n, 2), np.nan, np.float32), np.full((data.n, 2), np.nan, np.float32)
        metrics["folds"] = {}
        for name, held in folds(meta, a.cv):
            if a.only_fold and name != a.only_fold and not name.startswith(a.only_fold):
                continue
            held = np.intersect1d(held, all_idx); train_idx = np.setdiff1d(all_idx, held)
            log(f"bloc {name}: entraînement {len(train_idx):,}, validation {len(held):,}")
            model, kind = fit(a.family, data, train_idx, Y, AUX, dev, log, a.epochs, a.seed)
            mu, lv = predict(model, kind, data, held, dev)
            oof_mu[held], oof_lv[held] = mu, lv
            metrics["folds"][name] = {t: float(np.corrcoef(mu[:, k], Y[held, k])[0, 1]) for k, t in enumerate("VA")}
            log(f"bloc {name}: corrélation hors bloc avec la cible latente {metrics['folds'][name]}")
            del model
        keep = ~np.isnan(oof_mu[:, 0])
        pd.DataFrame({"id": meta.id.values[keep], "mu_V": oof_mu[keep, 0], "mu_A": oof_mu[keep, 1],
                      "lv_V": oof_lv[keep, 0], "lv_A": oof_lv[keep, 1]}).to_parquet(out / "pred_oof.parquet")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False))
    log("TERMINÉ")


if __name__ == "__main__":
    main()

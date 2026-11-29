"""
Étape 1 : cibles latentes multi-vues (valence, arousal) apprises sur le train, sans aucun label.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Modèle : chaque « vue » (groupe de mesures fournies décrivant un même construit, cf. config.GROUPS) est résumée
par sa 1re composante principale (analyse factorielle à un facteur par vue), après imputation par la médiane,
standardisation et écrêtage, tous appris sur le train. Le signe de chaque mesure est fixé par son sens (ex. part
de mots négatifs : -1 pour la valence). La cible latente d'une dimension est la somme pondérée des facteurs de
vue (config.LATENT_WEIGHTS), standardisée sur le train.

Usage : python latent.py                 # apprend sur le train, écrit les cibles pour train / test / sample
Sorties : models/latent.json (paramètres), cache/<split>_latent.parquet (facteurs de vue, latent_V, latent_A),
          cache/<split>_aux.npy (214 mesures standardisées, float16 : tâches auxiliaires des réseaux)
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import CACHE, DERIVED, GROUPS, LATENT_PROCEDURE, LATENT_RULES, LATENT_WEIGHTS, MODELS

CLIP = 6.0


def with_derived(feats: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les mesures dérivées (config.DERIVED) : valence lexicale corrigée de la négation, où les mots sous
    la portée d'une négation voient leur écart à la neutralité inversé. Sans négation, la portée vaut 0.5."""
    f = feats.copy()
    hit = f["ctx_negation_scope_hit_fraction"].astype(np.float64).fillna(0.0)
    neg_val = f["ctx_negation_scope_valence_mean"].astype(np.float64).fillna(0.5)
    f["nrc_V_negadj"] = (f["nrc_V_mean"].astype(np.float64) - 2.0 * hit * (neg_val - 0.5)).astype(np.float32)
    return f


def load_inputs(split: str) -> pd.DataFrame:
    """Mesures fournies du discours + règles textuelles (colonnes rule_* des métadonnées, calculées par prep.py)."""
    feats = pd.read_parquet(CACHE / f"{split}_feats.parquet")
    meta = pd.read_parquet(CACHE / f"{split}_meta.parquet")
    assert (feats.id.values == meta.id.values).all()
    rules = [c for c in meta.columns if c.startswith("rule_")]
    return pd.concat([feats, meta[rules].reset_index(drop=True)], axis=1)


class LatentModel:
    """Standardisation des 214 mesures + facteurs de vue + cibles latentes. `fit` sur le train uniquement."""

    def __init__(self, groups=GROUPS, weights=LATENT_WEIGHTS):
        self.groups, self.weights = groups, weights

    def fit(self, feats: pd.DataFrame) -> "LatentModel":
        feats = with_derived(feats)
        self.cols = [c for c in feats.columns if c != "id" and not c.startswith("rule_")]
        X = feats[self.cols].astype(np.float64)
        self.median = X.median().to_dict()
        X = X.fillna(self.median)
        self.mu, self.sd = X.mean().to_dict(), (X.std() + 1e-9).to_dict()
        Z = self._standardize(feats)
        self.loadings, self.fstats = {}, {}
        for g, items in self.groups.items():
            names = [n for n, _ in items]
            S = Z[names].to_numpy() * np.array([s for _, s in items], float)   # signe sémantique appliqué
            if S.shape[1] == 1:                                                # vue à une seule mesure
                w, U = np.ones(1), np.ones((1, 1))
            else:
                w, U = np.linalg.eigh(np.cov(S.T))
            u = U[:, -1] * np.sign(U[0, -1] or 1.0)                            # orientée par la mesure d'ancrage
            f = S @ u
            self.loadings[g] = dict(zip(names, (u * np.array([s for _, s in items])).round(6).tolist()))
            self.fstats[g] = (float(f.mean()), float(f.std()))
            self.explained = getattr(self, "explained", {}); self.explained[g] = float(w[-1] / w.sum())
        L = self._latent_raw(self._factors(Z))
        self.lstats = {t: (float(L[t].mean()), float(L[t].std())) for t in L}
        rule_cols = sorted({f"rule_{r}" for t in LATENT_RULES for r in LATENT_RULES[t]} | {"rule_procedure"})
        self.rule_weights, self.rule_procedure = LATENT_RULES, LATENT_PROCEDURE
        self.rstats = {c: (float(feats[c].mean()), float(feats[c].std() + 1e-9)) for c in rule_cols if c in feats}
        self.l2stats = {}
        for t in L:
            x = self._with_rules(t, (L[t] - self.lstats[t][0]) / self.lstats[t][1], feats, stage=1)
            self.l2stats[t] = (float(x.mean()), float(x.std()))
            y = self._with_rules(t, x, feats, stage=2)
            self.l2stats[t + "_final"] = (float(y.mean()), float(y.std()))
        L = {t: self._apply_rules(t, (L[t] - self.lstats[t][0]) / self.lstats[t][1], feats) for t in L}
        # vue croisée : régression (moindres carrés, apprise sur le train) des mesures glove_* fournies (plongement
        # moyen du discours) vers chaque cible latente standardisée ; capte le contenu sémantique associé à la
        # cible, vu par une autre famille de mesures
        G = np.c_[Z[[c for c in self.cols if c.startswith("glove_")]].to_numpy(), np.ones(len(Z))]
        self.glove_view = {t: np.linalg.lstsq(G, np.asarray(L[t]), rcond=None)[0].tolist() for t in L}
        return self

    def _with_rules(self, t, x, feats, stage):
        """Étape 1 : x + Σ w · règle standardisée ; étape 2 : formules de procédure ramenées vers c."""
        if not getattr(self, "rule_weights", None) or "rule_procedure" not in feats:
            return x
        if stage == 1:
            for r, w in self.rule_weights.get(t, {}).items():
                m, sd = self.rstats[f"rule_{r}"]
                x = x + w * (feats[f"rule_{r}"].to_numpy(np.float64) - m) / sd
            return x
        m, sd = self.l2stats[t]
        a, c = self.rule_procedure.get(t, (0.0, 0.0))
        p = a * feats["rule_procedure"].to_numpy(np.float64)
        return (1 - p) * (x - m) / sd + p * c

    def _apply_rules(self, t, x, feats):
        if not getattr(self, "rule_weights", None) or "rule_procedure" not in feats:
            return np.asarray(x)
        y = self._with_rules(t, self._with_rules(t, np.asarray(x), feats, 1), feats, 2)
        m, sd = self.l2stats[t + "_final"]
        return (y - m) / sd

    def _standardize(self, feats: pd.DataFrame) -> pd.DataFrame:
        if any(c not in feats.columns for c in self.cols):
            feats = with_derived(feats)
        X = feats[self.cols].astype(np.float64).fillna(self.median)
        return ((X - pd.Series(self.mu)) / pd.Series(self.sd)).clip(-CLIP, CLIP)

    def _factors(self, Z: pd.DataFrame, drop: tuple = ()) -> pd.DataFrame:
        out = {}
        for g, load in self.loadings.items():
            names = [n for n in load if not n.startswith(drop)] if drop else list(load)
            if not names:
                continue
            f = Z[names].to_numpy() @ np.array([load[n] for n in names])
            out[g] = (f - self.fstats[g][0]) / self.fstats[g][1]
        return pd.DataFrame(out, index=Z.index)

    def _latent_raw(self, F: pd.DataFrame) -> dict:
        return {t: sum(w * F[g] for g, w in ws.items() if g in F) for t, ws in self.weights.items()}

    def transform(self, feats: pd.DataFrame, drop: tuple = ()) -> pd.DataFrame:
        """Facteurs de vue et cibles latentes. `drop` : préfixes de familles masquées (validation par masquage)."""
        Z = self._standardize(feats)
        F = self._factors(Z, drop)
        L = self._latent_raw(F)
        for t, x in L.items():
            m, s = self.lstats[t]
            F[f"latent_{t}"] = self._apply_rules(t, (x - m) / s, feats) if not drop else (x - x.mean()) / x.std()
            if hasattr(self, "glove_view") and not drop:
                G = np.c_[Z[[c for c in self.cols if c.startswith("glove_")]].to_numpy(), np.ones(len(Z))]
                F[f"glove_view_{t}"] = G @ np.asarray(self.glove_view[t])
        F.insert(0, "id", feats["id"].values)
        return F

    def aux(self, feats: pd.DataFrame) -> np.ndarray:
        """Les 214 mesures standardisées (tâches auxiliaires des réseaux)."""
        return self._standardize(feats)[[c for c in self.cols if c not in DERIVED]].to_numpy(np.float16)

    def save(self, path):
        json.dump({k: getattr(self, k) for k in ("cols", "median", "mu", "sd", "loadings", "fstats", "lstats",
                                                  "weights", "explained", "glove_view", "rule_weights",
                                                  "rule_procedure", "rstats", "l2stats")}, open(path, "w"), indent=1)

    @classmethod
    def load(cls, path) -> "LatentModel":
        d = json.load(open(path)); m = cls(weights=d["weights"])
        for k, v in d.items():
            setattr(m, k, v)
        m.fstats = {g: tuple(v) for g, v in m.fstats.items()}
        m.lstats = {t: tuple(v) for t, v in m.lstats.items()}
        for k in ("rstats", "l2stats"):
            if hasattr(m, k):
                setattr(m, k, {a: tuple(v) for a, v in getattr(m, k).items()})
        if hasattr(m, "rule_procedure"):
            m.rule_procedure = {t: tuple(v) for t, v in m.rule_procedure.items()}
        return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "test", "sample"])
    ap.add_argument("--no-fit", action="store_true", help="réutiliser models/latent.json (démo 10 000 lignes)")
    a = ap.parse_args()
    if a.no_fit:
        lm = LatentModel.load(MODELS / "latent.json")
    else:
        lm = LatentModel().fit(load_inputs("train"))
        lm.save(MODELS / "latent.json")
        print("variance expliquée par vue :", {g: round(v, 3) for g, v in lm.explained.items()})
    for split in a.splits:
        feats = load_inputs(split)
        lat = lm.transform(feats)
        lat.to_parquet(CACHE / f"{split}_latent.parquet")
        np.save(CACHE / f"{split}_aux.npy", lm.aux(feats))
        print(split, lat[["latent_V", "latent_A"]].describe().loc[["mean", "std"]].round(3).to_dict())


if __name__ == "__main__":
    main()

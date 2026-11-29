"""
Étape 3 : fusion des prédictions -> fichier de soumission.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Règle (config.FUSION) : pour chaque cible t, moyenne pondérée, discours par discours, des scores standardisés
  * de la cible latente directe (mesures fournies du discours), poids w_latent · n_mots / (n_mots + k), et
    éventuellement de facteurs de vue supplémentaires (clés « view:<groupe> », même pondération par la couverture) ;
  * des prédictions texte de chaque famille f, poids w_f (· précision prédite normalisée si activée).
Puis règles textuelles (rules.py, config.FUSION["rules"] / ["procedure"]) : score + Σ w_r · règle r standardisée ;
en option, pour la part procédurale p d'un discours, score <- (1 - a·p) · score + a·p · c (formules de séance
ramenées vers un ton neutre c). Aucune information sur les cibles n'est utilisée.

Usage : python fuse.py [--runs A=outputs/A_none,outputs/A_none_s7 B=… C=…] [--name PURE_final]
Sortie : submissions/<nom>.csv (format de data/y_test_zero.csv) + submissions/<nom>_report.json
"""
import argparse
import json

import numpy as np
import pandas as pd

from config import CACHE, FUSION, OUTPUTS, SUBMISSIONS, TARGETS, TEMPLATE


def z(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean()) / (x.std() + 1e-12)


def zmask(x, m):
    """Standardisation sur les seuls discours m (couverts par le lexique) ; 0 ailleurs."""
    x = np.asarray(x, np.float64); out = np.zeros(len(x))
    if m.any():
        out[m] = (x[m] - x[m].mean()) / (x[m].std() + 1e-12)
    return out


def fuse(latent: pd.DataFrame, n_words: np.ndarray, preds: dict, fusion: dict = FUSION,
         rules: pd.DataFrame = None, lex: pd.DataFrame = None) -> dict:
    """latent : cibles latentes directes ; preds : famille -> DataFrame (id, mu_V, mu_A, lv_V, lv_A) ;
    rules : règles textuelles (rules.py) ; lex : composante lexicale (lexicon.py : lexV, lexA, cov_total) ;
    mêmes lignes partout. Renvoie {t: score fusionné}."""
    out = {}
    for t in TARGETS:
        k = fusion["coverage_k"][t] if isinstance(fusion["coverage_k"], dict) else fusion["coverage_k"]
        cov = n_words / (n_words + k) if k > 0 else np.ones(len(n_words))
        w = fusion["weights"][t]
        num = w.get("latent", 0) * cov * z(latent[f"latent_{t}"])
        den = w.get("latent", 0) * cov
        for k, wk in w.items():                       # vues supplémentaires tirées des mesures : « view:<groupe> »
            if k.startswith("view:") and wk:
                col = f"{k[5:]}_{t}" if f"{k[5:]}_{t}" in latent else k[5:]          # ex. view:glove_view
                num = num + wk * cov * z(latent[col]); den = den + abs(wk) * cov
        if lex is not None and w.get("lex", 0):     # composante lexicale, pondérée par sa couverture
            c = lex["cov_total"].to_numpy(np.float64); c = c / (c + fusion.get("lex_k", 5.0))
            num = num + w["lex"] * c * zmask(lex[f"lex{t}"], c > 0); den = den + abs(w["lex"]) * c
        for f, p in preds.items():
            wf = w.get(f, 0) * np.ones(len(p))
            if fusion["use_uncertainty"]:
                prec = np.exp(-p[f"lv_{t}"].to_numpy(np.float64)); wf = wf * prec / prec.mean()
            num = num + wf * z(p[f"mu_{t}"]); den = den + wf
        s = z(num / np.maximum(den, 1e-12))
        if rules is not None:
            for r, wr in fusion.get("rules", {}).get(t, {}).items():          # règles additives (ex. éloge)
                s = s + wr * z(rules[f"rule_{r}"])
            a, c = fusion.get("procedure", {}).get(t, (0.0, 0.0))            # formules de procédure -> neutre
            p = a * rules["rule_procedure"].to_numpy(np.float64)
            s = (1 - p) * z(s) + p * c
        out[t] = s
    return out


def write_submission(ids, scores: dict, name: str) -> pd.DataFrame:
    """Écrit le CSV dans l'ordre et au format du gabarit organisateur."""
    sub = pd.DataFrame({"id": ids, TARGETS["V"]: scores["V"], TARGETS["A"]: scores["A"]})
    tpl = pd.read_csv(TEMPLATE)
    sub = tpl[["id"]].merge(sub, on="id", how="left")[tpl.columns]
    SUBMISSIONS.mkdir(exist_ok=True)
    sub.to_csv(SUBMISSIONS / f"{name}.csv", index=False)
    return sub


DEFAULT_RUNS = [f"{f}=outputs/{f}_none,outputs/{f}_none_s7" for f in "ABC"]


def load_test(runs=DEFAULT_RUNS):
    """Composantes du test : métadonnées (règles), cibles latentes, nombre de mots, réseaux (graines moyennées),
    composante lexicale (cache/test_lex.parquet, si présente)."""
    meta = pd.read_parquet(CACHE / "test_meta.parquet")
    latent = pd.read_parquet(CACHE / "test_latent.parquet")
    n_words = pd.read_parquet(CACHE / "test_feats.parquet", columns=["log_n_words"]).log_n_words.pipe(np.expm1).to_numpy()
    preds = {}
    for r in runs:                                    # « F=dossier1,dossier2 » : moyenne des graines
        f, paths = r.split("=")
        ps = [pd.read_parquet(OUTPUTS.parent / q / "pred_test.parquet") for q in paths.split(",")]
        assert all((p.id.values == meta.id.values).all() for p in ps)
        p = ps[0].copy(); cols = ["mu_V", "mu_A", "lv_V", "lv_A"]
        p[cols] = np.mean([q[cols].to_numpy() for q in ps], axis=0); preds[f] = p
    lex_path = CACHE / "test_lex.parquet"
    lex = pd.read_parquet(lex_path) if lex_path.exists() else None
    if lex is not None:
        assert (lex.id.values == meta.id.values).all()
    return meta, latent, n_words, preds, lex


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--name", default="PURE_final")
    ap.add_argument("--out", help="nom du fichier de sortie (défaut : --name)")
    ap.add_argument("--lex-weight", type=float, help="poids de la composante lexicale (V et A), sinon config.FUSION")
    ap.add_argument("--lex-weight-V", type=float); ap.add_argument("--lex-weight-A", type=float)
    a = ap.parse_args()
    name = (a.out or a.name).removesuffix(".csv")
    fusion = json.loads(json.dumps(FUSION))
    for t in TARGETS:
        wl = getattr(a, f"lex_weight_{t}") if getattr(a, f"lex_weight_{t}") is not None else a.lex_weight
        if wl is not None:
            fusion["weights"][t]["lex"] = wl
    meta, latent, n_words, preds, lex = load_test(a.runs)
    scores = fuse(latent, n_words, preds, fusion, rules=meta, lex=lex)
    sub = write_submission(meta.id.values, scores, name)
    rep = {"runs": a.runs, "fusion": fusion, "rows": len(sub),
           "stats": {t: {"mean": float(sub[c].mean()), "std": float(sub[c].std(ddof=0))} for t, c in TARGETS.items()},
           "corr_components": {t: {f: float(np.corrcoef(scores[t], p[f"mu_{t}"])[0, 1]) for f, p in preds.items()}
                               | {"latent": float(np.corrcoef(scores[t], latent[f"latent_{t}"])[0, 1])}
                               | ({"lex": float(np.corrcoef(scores[t], lex[f"lex{t}"])[0, 1])} if lex is not None else {})
                               for t in TARGETS}}
    (SUBMISSIONS / f"{name}_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["stats"] | {"corr_components": rep["corr_components"]}, indent=1))


if __name__ == "__main__":
    main()

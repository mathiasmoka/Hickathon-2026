"""
Étape 4 : rapport de validation interne (sans label) à partir des prédictions hors bloc de train.py.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Il n'y a pas de label : la validation mesure (1) la capacité des réseaux à prédire, depuis le texte seul, la cible
latente de discours jamais vus, d'un autre parlement (--cv parliament) ou d'une autre période (--cv time) ;
(2) par masquage de vues : un réseau entraîné SANS une famille de mesures (ni dans la cible, ni dans les tâches
auxiliaires) retrouve-t-il, depuis le texte, le signal émotionnel de cette famille ? On compare la corrélation de
ses prédictions avec les facteurs de la vue masquée à celle de la cible latente masquée elle-même (ce que l'on
obtiendrait en se contentant de recopier les autres mesures).

Usage : python validate.py            -> outputs/validation_report.md et outputs/validation.json
"""
import json
import re

import numpy as np
import pandas as pd

from config import CACHE, MODELS, OUTPUTS, VIEW_FAMILIES
from latent import LatentModel, load_inputs


def r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1])


def collect():
    """Regroupe les prédictions hors bloc par expérience (les blocs calculés séparément sont réunis)."""
    runs = {}
    for d in sorted(OUTPUTS.glob("**/pred_oof.parquet")):
        name = d.parent.name
        key = re.sub(r"_(assemblee|senat|uk_commons|us_congress|bloc\d)$", "", name)
        runs.setdefault(key, []).append(pd.read_parquet(d))
    return {k: pd.concat(v).drop_duplicates("id") for k, v in runs.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latent", default=str(MODELS / "latent.json"), help="paramètres latents des expériences")
    ap.add_argument("--only", help="ne garder que les expériences dont le nom contient ce motif")
    a = ap.parse_args()
    lm = LatentModel.load(a.latent)
    feats = load_inputs("train")
    meta = pd.read_parquet(CACHE / "train_meta.parquet")[["id", "source", "year"]]
    full = lm.transform(feats).merge(meta, on="id")
    report, lines = {}, ["# Validation interne (sans label)", "",
                         "Corrélation des prédictions hors bloc (texte seul) avec la cible latente des discours "
                         "retenus.", "",
                         "| expérience | discours | r V | r A | r V par parlement | r A par parlement |",
                         "|---|---|---|---|---|---|"]
    mask_lines = ["", "## Masquage de vues", "",
                  "Sur la période tenue à l'écart (bloc4). `copie` : la cible latente recalculée SANS la famille "
                  "masquée (ce que donnent les autres mesures). `réseau masqué` : réseau entraîné sans la famille "
                  "(ni cible, ni tâches auxiliaires). `réseau complet` : réseau de référence, qui ne lit que le texte. "
                  "Colonne de droite : corrélation avec les facteurs de la vue masquée, réseau complet / copie : si "
                  "le réseau, qui ne voit aucune mesure, porte davantage le signal de la vue que les autres mesures, "
                  "il le reconstitue depuis le texte au lieu de le recopier.", "",
                  "| masque | cible | r(copie, latent) | r(réseau masqué, latent) | r(réseau complet, latent) | "
                  "facteurs de la vue : réseau complet / copie |", "|---|---|---|---|---|---|"]
    runs = {k: v for k, v in collect().items() if not a.only or a.only in k}
    for key, p in runs.items():
        d = full.merge(p, on="id")
        mask = re.search(r"mask-([a-z]+)", key)
        rep = {"n": len(d)}
        for t in "VA":
            rep[f"r_{t}"] = r(d[f"mu_{t}"], d[f"latent_{t}"])
            rep[f"r_{t}_by_source"] = {s: r(g[f"mu_{t}"], g[f"latent_{t}"]) for s, g in d.groupby("source")}
        if not mask:
            lines.append(f"| {key} | {len(d):,} | {rep['r_V']:.3f} | {rep['r_A']:.3f} | "
                         + ", ".join(f"{s} {v:.2f}" for s, v in rep["r_V_by_source"].items()) + " | "
                         + ", ".join(f"{s} {v:.2f}" for s, v in rep["r_A_by_source"].items()) + " |")
        else:
            fam = mask.group(1); prefix = VIEW_FAMILIES[fam]
            ref_key = key.replace(f"_mask-{fam}", "")
            masked = lm.transform(feats[feats.id.isin(d.id)], drop=(prefix,))
            dd = d.merge(masked[["id", "latent_V", "latent_A"]], on="id", suffixes=("", "_masked"))
            ref = runs.get(ref_key)
            if ref is not None:
                dd = dd.merge(ref[["id", "mu_V", "mu_A"]], on="id", suffixes=("", "_ref"))
            groups = [g for g, load in lm.loadings.items() if any(n.startswith(prefix) for n in load)]
            for t in "VA":
                rr = {"copy_vs_full": r(dd[f"latent_{t}_masked"], dd[f"latent_{t}"]),
                      "masked_net_vs_full": r(dd[f"mu_{t}"], dd[f"latent_{t}"])}
                fac = []
                if ref is not None:
                    rr["full_net_vs_full"] = r(dd[f"mu_{t}_ref"], dd[f"latent_{t}"])
                    fac = [f"{g} {r(dd[f'mu_{t}_ref'], dd[g]):+.2f} / {r(dd[f'latent_{t}_masked'], dd[g]):+.2f}"
                           for g in groups if g in lm.weights[t]]
                rr["factors_fullnet_vs_copy"] = fac
                rep[f"mask_{t}"] = rr
                mask_lines.append(f"| {fam} ({key.split('_')[0]}) | {t} | {rr['copy_vs_full']:.3f} | "
                                  f"{rr['masked_net_vs_full']:.3f} | {rr.get('full_net_vs_full', float('nan')):.3f} | "
                                  f"{'; '.join(fac) or '-'} |")
        report[key] = rep
    (OUTPUTS / "validation.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    (OUTPUTS / "validation_report.md").write_text("\n".join(lines + mask_lines) + "\n")
    print("\n".join(lines + mask_lines))


if __name__ == "__main__":
    main()

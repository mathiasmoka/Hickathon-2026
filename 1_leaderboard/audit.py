"""
Audit automatique avant livraison : conformité du code, exécution de la démonstration, intégrité de la
soumission.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

1. Conformité statique de tous les .py de ce dossier (sauf ce fichier, qui contient les motifs recherchés) :
   seuls numpy, pandas, torch et la bibliothèque standard sont importés ; aucun accès réseau, aucun chargement de
   poids qui ne soient produits par ce pipeline, aucune lecture hors de data/ et de ce dossier.
2. Artefacts : models/ ne contient que des fichiers produits par ce pipeline.
3. Démonstration : demo_10k.py exécuté dans un processus neuf sur data/sample_x_test.csv.
4. Soumission : colonnes et ordre des ids du gabarit, nombre de lignes, aucune valeur manquante ou infinie,
   distributions par parlement.
Usage : python audit.py [--submission submissions/PURE_final.csv] [--skip-demo]
Sortie : outputs/audit_report.json (+ console) ; code de sortie 1 si un contrôle échoue.
"""
import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from config import CACHE, FILES, HERE, MODELS, OUTPUTS, SUBMISSIONS, TARGETS, TEMPLATE

ALLOWED_IMPORTS = {"argparse", "ast", "collections", "glob", "json", "math", "multiprocessing", "os", "pathlib",
                   "re", "shutil", "subprocess", "sys", "threading", "time", "zlib", "numpy", "pandas", "torch",
                   "config", "textproc", "prep", "latent", "nets", "train", "fuse", "validate", "demo_10k",
                   "kaggle_run", "audit", "rules", "lexicon"}
# motifs interdits dans le code (construits par morceaux pour que ce fichier ne se signale pas lui-même)
FORBIDDEN = [r"from_" + "pretrained", "hugging" + "face", "transfor" + "mers", "sentence_" + "transformers",
             "gen" + "sim", "spa" + "cy", "fast" + "text\\.load", "glo" + "ve\\.", "word2" + "vec",
             "emo" + "bank", "nrc_" + "vad", "lexi" + "con\\.(csv|txt)", "fork_" + "scratch(?!_pure)",
             r"\.\./submissions", r"\.\./features", "fork_scratch_pure_" + "rnd", "requests\\.", "urllib",
             "openai", "anthro" + "pic", "torch\\.hub", "vad" + "x", "xlm", "rob" + "erta", "ber" + "t-"]
EXPECTED_MODELS = {"vocab.json", "char_table.npy", "latent.json", "lex.json", "A.pt", "B.pt", "C.pt", "A_s7.pt", "B_s7.pt",
                   "C_s7.pt"}
# Lexique NRC-VAD, autorisé par les organisateurs pour la tâche : seuls ces fichiers (extraits des archives
# officielles dans data/Lexicon/), identifiés par leur empreinte SHA-256, peuvent être lus.
LEXICON_WHITELIST = {
    "NRC-VAD-Lexicon.txt": "fd49023f760155c8377424d96ca18d57c6685891d78ba381e47af6f4a1b148a7",
    "French-NRC-VAD-Lexicon.txt": "96aaa52c03f6430c68a9f18175c08d67714ab3a253b32ce36f6f85c5c3786b0e",
    "unigrams-NRC-VAD-Lexicon-v2.1.txt": "71518ac0e3cea299b43714190b4fc3ec55acf4302eb04b9c36d148aaffbe9d81",
    "mwe-NRC-VAD-Lexicon-v2.1.txt": "3b356929a63374f1a5b86c15c88fc5887e966ee1681313a2e88e8db3fd37a31e"}
LEXICON_FILE_PATTERN = "lexi" + "con\\.(csv|txt)"


def check_code() -> dict:
    res = {"files": [], "violations": []}
    for p in sorted(HERE.glob("*.py")):
        if p.name == "audit.py":
            continue
        src = p.read_text(); res["files"].append(p.name)
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for n in names:
                    if n.split(".")[0] not in ALLOWED_IMPORTS:
                        res["violations"].append(f"{p.name}: import {n}")
        for pat in FORBIDDEN:
            for m in re.finditer(pat, src, flags=re.IGNORECASE):
                if pat == LEXICON_FILE_PATTERN:         # fichier de lexique : autorisé s'il est sur la liste blanche
                    name = re.search(r"[\w.-]*$", src[:m.start()]).group(0) + m.group(0)
                    if name in LEXICON_WHITELIST:
                        continue
                line = src[:m.start()].count("\n") + 1
                res["violations"].append(f"{p.name}:{line}: motif interdit « {m.group(0)} »")
        for m in re.finditer(r"torch\.load\(([^)]*)\)", src):
            if "path" not in m.group(1):
                res["violations"].append(f"{p.name}: torch.load hors des modèles du pipeline : {m.group(0)}")
    res["ok"] = not res["violations"]
    return res


def check_data_paths() -> dict:
    """Les seules entrées externes au dossier sont les fichiers organisateurs de data/ et les fichiers du lexique
    NRC-VAD de la liste blanche, dont l'empreinte SHA-256 est vérifiée."""
    import config
    ext = [str(v) for v in list(config.FILES.values()) + [config.TEMPLATE]]
    ok = all("/data/" in e and e.endswith(".csv") for e in ext)
    lex = {}
    for p in config.LEXICON_FILES.values():
        digest = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        lex[str(p)] = {"whitelisted": LEXICON_WHITELIST.get(p.name) == digest, "sha256": digest}
    ok = ok and all(v["whitelisted"] for v in lex.values()) and all("/data/Lexicon/" in k for k in lex)
    return {"external_inputs": ext, "lexicon": lex, "ok": ok}


def check_models() -> dict:
    present = {p.name for p in MODELS.iterdir() if not p.name.startswith(".")}
    return {"present": sorted(present), "unexpected": sorted(present - EXPECTED_MODELS),
            "missing": sorted(EXPECTED_MODELS - present), "ok": present <= EXPECTED_MODELS and EXPECTED_MODELS <= present}


def check_demo() -> dict:
    t0 = time.time()
    out = SUBMISSIONS / "DEMO_10k_audit.csv"
    r = subprocess.run([sys.executable, "demo_10k.py", "--out", str(out)], cwd=HERE, capture_output=True, text=True)
    res = {"returncode": r.returncode, "seconds": round(time.time() - t0, 1), "log": r.stdout[-1500:] + r.stderr[-1500:]}
    if r.returncode == 0:
        d = pd.read_csv(out); src = pd.read_csv(FILES["sample"], usecols=["id"])
        res.update(rows=len(d), same_ids=bool((d.id.values == src.id.values).all()),
                   finite=bool(np.isfinite(d[list(TARGETS.values())].to_numpy()).all()))
    res["ok"] = r.returncode == 0 and res.get("same_ids", False) and res.get("finite", False)
    return res


def check_submission(path) -> dict:
    sub, tpl = pd.read_csv(path), pd.read_csv(TEMPLATE)
    res = {"path": str(path), "rows": len(sub), "expected_rows": len(tpl),
           "columns_ok": list(sub.columns) == list(tpl.columns),
           "ids_ok": len(sub) == len(tpl) and bool((sub.id.values == tpl.id.values).all())}
    vals = sub[list(TARGETS.values())].to_numpy(np.float64)
    res["no_nan_inf"] = bool(np.isfinite(vals).all())
    meta = pd.read_parquet(CACHE / "test_meta.parquet")[["id", "source"]]
    d = sub.merge(meta, on="id")
    res["stats"] = {}
    for t, c in TARGETS.items():
        res["stats"][t] = {"mean": float(sub[c].mean()), "std": float(sub[c].std(ddof=0)),
                           "min": float(sub[c].min()), "max": float(sub[c].max()),
                           "q01": float(sub[c].quantile(.01)), "q99": float(sub[c].quantile(.99)),
                           "by_source": d.groupby("source")[c].agg(["mean", "std"]).round(4).to_dict("index")}
    res["corr_V_A"] = float(np.corrcoef(vals[:, 0], vals[:, 1])[0, 1])
    res["ok"] = res["columns_ok"] and res["ids_ok"] and res["no_nan_inf"]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", default=str(SUBMISSIONS / "PURE_final.csv"))
    ap.add_argument("--skip-demo", action="store_true")
    a = ap.parse_args()
    rep = {"code": check_code(), "inputs": check_data_paths(), "models": check_models()}
    if not a.skip_demo:
        rep["demo_10k"] = check_demo()
    rep["submission"] = check_submission(a.submission)
    rep["ok"] = all(v["ok"] for v in rep.values() if isinstance(v, dict))
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "audit_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    print("AUDIT", "RÉUSSI" if rep["ok"] else "ÉCHOUÉ")
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()

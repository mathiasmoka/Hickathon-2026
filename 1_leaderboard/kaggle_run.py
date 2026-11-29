"""
Orchestration Kaggle : jeu de données PRIVÉ + notebooks PRIVÉS (GPU T4 x2) qui exécutent train.py.

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Le calcul sur Kaggle exécute exactement le code de ce dossier (embarqué dans le notebook) sur les fichiers
préparés par prep.py / latent.py ; il ne lit rien d'autre. Chaque notebook reçoit deux files de commandes
train.py, une par GPU, exécutées en parallèle ; les sorties (outputs/<run>/) sont rapatriées par `fetch`.

Jetons : variable d'environnement KAGGLE_API_TOKEN, lue dans ~/.kaggle/access_token (compte principal) ou
~/.kaggle_<compte>/access_token. CLI Kaggle : --kaggle <chemin du binaire>.
Usage :
    python kaggle_run.py dataset <compte> <utilisateur>
    python kaggle_run.py meta <compte> <utilisateur>        # métadonnées avec règles textuelles (petit)
    python kaggle_run.py push <compte> <utilisateur> <nom> "<commandes GPU0>" "<commandes GPU1>"
    python kaggle_run.py status <compte> <utilisateur>/<noyau>
    python kaggle_run.py fetch <compte> <utilisateur>/<noyau>
(les commandes d'une file sont séparées par « ; », ex. "--family C --cv none; --family C --cv time")
"""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from config import CACHE, HERE, MODELS, OUTPUTS

BUILD = HERE / "kaggle_build"
CODE = ["config.py", "textproc.py", "prep.py", "latent.py", "nets.py", "train.py"]
DATA = ["train_tokens.npz", "test_tokens.npz", "sample_tokens.npz", "train_meta.parquet", "test_meta.parquet",
        "sample_meta.parquet", "train_feats.parquet", "test_feats.parquet", "sample_feats.parquet"]
MODEL_FILES = ["latent.json", "vocab.json", "char_table.npy"]
SLUG = "hickathon7-pure-data"
SLUG_META = "hickathon7-pure-meta"          # petit jeu de données : métadonnées avec les règles textuelles


def env(account: str) -> dict:
    e = dict(os.environ)
    tok = Path.home() / (".kaggle" if account == "main" else f".kaggle_{account}") / "access_token"
    e["KAGGLE_API_TOKEN"] = tok.read_text().strip()
    e["KAGGLE_CONFIG_DIR"] = str(BUILD / "cfg")                      # aucun autre identifiant n'est lu
    (BUILD / "cfg").mkdir(parents=True, exist_ok=True)
    return e


def kaggle(cli, account, *args):
    r = subprocess.run([cli, *args], env=env(account), capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


def make_meta_dataset(cli, account, user):
    """Jeu de données privé des seules métadonnées (règles textuelles comprises), quelques Mo."""
    d = BUILD / f"meta_{account}"; d.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test", "sample"):
        shutil.copy(CACHE / f"{split}_meta.parquet", d / f"{split}_meta.parquet")
    (d / "dataset-metadata.json").write_text(json.dumps({"title": SLUG_META, "id": f"{user}/{SLUG_META}",
                                                         "licenses": [{"name": "other"}]}))
    print(kaggle(cli, account, "datasets", "create", "-p", str(d), "--dir-mode", "skip"))


def make_dataset(cli, account, user):
    d = BUILD / f"dataset_{account}"                                   # un dossier par compte (envois parallèles)
    if not d.exists():
        d.mkdir(parents=True)
        for f in DATA:
            os.link(CACHE / f, d / f)
        for f in MODEL_FILES:
            shutil.copy(MODELS / f, d / f)
    for f in CODE:                                                    # code toujours à jour
        shutil.copy(HERE / f, d / f)
    (d / "dataset-metadata.json").write_text(json.dumps({"title": SLUG, "id": f"{user}/{SLUG}",
                                                         "licenses": [{"name": "other"}]}))
    print(kaggle(cli, account, "datasets", "create", "-p", str(d), "--dir-mode", "skip"))


KERNEL = '''"""Hi!ckathon #7 (1_leaderboard) : notebook Kaggle PRIVÉ, exécute train.py sur 2 GPU. LGPL v3."""
import glob, os, shutil, subprocess, sys, threading
src = os.path.dirname(glob.glob("/kaggle/input/**/train_tokens.npz", recursive=True)[0])
work = "/kaggle/working/pure"; os.makedirs(work + "/cache", exist_ok=True); os.makedirs(work + "/models", exist_ok=True)
for f in os.listdir(src):
    if f.endswith(".py") or f == "dataset-metadata.json":
        continue
    dst = work + ("/models/" if f in {models!r} else "/cache/") + f
    if not os.path.exists(dst) and f != "latent.json":
        (shutil.copy if f.endswith(".json") else os.symlink)(os.path.join(src, f), dst)
for f in glob.glob("/kaggle/input/**/*_meta.parquet", recursive=True):   # métadonnées à jour (règles textuelles)
    if os.path.dirname(f) != src:
        dst = work + "/cache/" + os.path.basename(f)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(f, dst)
for name, code in {code!r}.items():                    # code du pipeline (+ latent.json), embarqué dans le notebook
    open(os.path.join(work, name), "w").write(code)
subprocess.run([sys.executable, "latent.py", "--no-fit"], cwd=work, check=True)
QUEUES = {queues!r}
import torch
N_GPU = max(torch.cuda.device_count(), 1)
print("GPU visibles :", torch.cuda.device_count(), flush=True)
def run(gpu, cmds):
    for c in cmds:
        e = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % N_GPU), PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        with open(f"/kaggle/working/gpu{{gpu}}.log", "a") as log:
            subprocess.run([sys.executable, "train.py", *c.split()], cwd=work, env=e, stdout=log, stderr=subprocess.STDOUT)
ts = [threading.Thread(target=run, args=(g, q)) for g, q in enumerate(QUEUES)]
[t.start() for t in ts]; [t.join() for t in ts]
for p in glob.glob(work + "/outputs/*/model.pt"):
    if "_none" not in p:
        os.remove(p)
shutil.move(work + "/outputs", "/kaggle/working/outputs")
print("TERMINÉ")
'''


def push(cli, account, user, name, queues):
    d = BUILD / f"kernel_{account}_{name}"; d.mkdir(parents=True, exist_ok=True)
    qs = [[c.strip() for c in q.split(";") if c.strip()] for q in queues]
    code = {f: (HERE / f).read_text() for f in CODE} | {"models/latent.json": (MODELS / "latent.json").read_text()}
    (d / "run.py").write_text(KERNEL.format(models=MODEL_FILES, queues=qs, code=code))
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/hickathon7-pure-{name}", "title": f"hickathon7-pure-{name}", "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": False, "dataset_sources": [f"{user}/{SLUG}", f"{user}/{SLUG_META}"], "competition_sources": [],
        "kernel_sources": []}, indent=1))
    print(kaggle(cli, account, "kernels", "push", "-p", str(d), "--accelerator", "NvidiaTeslaT4"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["dataset", "meta", "push", "status", "fetch"])
    ap.add_argument("account"); ap.add_argument("target")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--kaggle", default=shutil.which("kaggle") or "kaggle")
    a = ap.parse_args()
    if a.action == "dataset":
        make_dataset(a.kaggle, a.account, a.target)
    elif a.action == "meta":
        make_meta_dataset(a.kaggle, a.account, a.target)
    elif a.action == "push":
        push(a.kaggle, a.account, a.target, a.rest[0], a.rest[1:])
    elif a.action == "status":
        print(kaggle(a.kaggle, a.account, "kernels", "status", a.target).splitlines()[-1])
    else:
        dst = OUTPUTS / "kaggle" / a.target.replace("/", "_"); dst.mkdir(parents=True, exist_ok=True)
        print(kaggle(a.kaggle, a.account, "kernels", "output", a.target, "-p", str(dst)).splitlines()[-1])


if __name__ == "__main__":
    main()

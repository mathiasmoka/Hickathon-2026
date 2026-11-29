"""Moving the GPU steps to Google Colab and back, by hand (no git, no sync service).

    local:  python -m src.t5_llm_detector bundle            -> exports/t5_colab_bundle.zip   (upload to Drive)
    Colab:  notebooks/t5_detector_colab.ipynb runs generate / perplexity / train, then
            python -m src.t5_llm_detector pack --out <drive> -> t5_colab_results_<time>.zip (download)
    local:  python -m src.t5_llm_detector unpack <zip>      -> files back in place + runs_log / index rebuilt
                                                               (a differing pairs file is kept apart, never merged)

The bundle carries the code, the speeches cache (artifacts/t5_recent_v2.parquet, so Colab samples exactly the
same originals: no 3.6 GB of CSV to upload) and every track 5 cache already computed (generation resumes).
The results zip only holds repo-relative paths under artifacts/t5_detector/ and reports/t5_detector/;
`unpack` refuses anything else.
"""
from __future__ import annotations

import json
import platform
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.common import config as C

from . import config as K

EXPORTS = C.ROOT / "exports"
BUNDLE = EXPORTS / "t5_colab_bundle.zip"
RECENT_CACHE = C.ARTIFACTS_DIR / "t5_recent_v2.parquet"
ALLOWED = ("artifacts/t5_detector/", "reports/t5_detector/")
SKIP_PARTS = {"__pycache__", "IDEAS", ".DS_Store", ".ipynb_checkpoints"}


def _rel(p: Path) -> str:
    return p.relative_to(C.ROOT).as_posix()


def _files(base: Path, pattern: str = "**/*") -> list[Path]:
    return sorted(p for p in base.glob(pattern) if p.is_file() and not SKIP_PARTS & set(p.parts)
                  and not p.name.startswith("~$"))


def _write_zip(path: Path, files: list[Path], manifest: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(path, "w") as z:
        for f in files:
            # parquet / images are already compressed: store them, deflate the rest
            kind = zipfile.ZIP_STORED if f.suffix in {".parquet", ".png", ".joblib", ".safetensors", ".bin"} \
                else zipfile.ZIP_DEFLATED
            z.write(f, _rel(f), compress_type=kind)
            total += f.stat().st_size
        manifest["files"] = [{"path": _rel(f), "bytes": f.stat().st_size} for f in files]
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=2))
    print(f"[t5 colab] {len(files)} files, {total / 1e6:.0f} MB -> {path} ({path.stat().st_size / 1e6:.0f} MB zipped)")
    return path


# ------------------------------------------------------------------ local ---
def bundle(out: Path = BUNDLE) -> Path:
    """Code + speeches cache + existing track 5 caches, for the Colab notebook."""
    if not RECENT_CACHE.exists():
        print(f"[t5 colab] building the speeches cache {RECENT_CACHE} from data/ (one time, a few minutes)")
        from src.eda.t5_generative_ai.analysis import load_recent

        load_recent()
    files = _files(C.ROOT / "src", "**/*.py") + _files(C.ROOT / "src", "**/*.md")
    files = [f for f in files if "leaderboard" not in f.parts]
    files += _files(C.DOCS_DIR, "*.xlsx") + _files(C.ROOT / "notebooks", "*.ipynb")
    files += [p for p in (C.ROOT / "requirements.txt", RECENT_CACHE, K.LEGACY_PARAPHRASES) if p.exists()]
    files += _files(K.PARAPHRASE_DIR, "*.parquet") + _files(K.ARTIFACTS, "perplexity_*.parquet")
    files += _files(K.LOGS_DIR, "*.log")
    print(f"[t5 colab] paraphrase caches included: {[p.stem for p in _files(K.PARAPHRASE_DIR, '*.parquet')] or 'none'}")
    return _write_zip(out, files, {"kind": "bundle", "created": f"{datetime.now():%Y-%m-%d %H:%M}"})


# ------------------------------------------------------------------ Colab ---
def pack(out_dir: Path | None = None, with_models: bool = False, runs: list[str] | None = None) -> Path:
    """Everything Colab produced, ready to download. Fine-tuned weights (models/*/hf/) only with `with_models`."""
    files = _files(K.PARAPHRASE_DIR, "*.parquet") + _files(K.ARTIFACTS, "perplexity_*.parquet")
    files += _files(K.LOGS_DIR, "*.log")
    for run in sorted(p for p in K.RUNS_DIR.glob("*") if p.is_dir()):
        if runs and run.name not in runs:
            continue
        files += [f for f in _files(run) if with_models or "hf" not in f.relative_to(run).parts]
    gpu = ""
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 - informative only
        pass
    out = Path(out_dir or EXPORTS) / f"t5_colab_results_{datetime.now():%Y%m%d-%H%M}.zip"
    return _write_zip(out, files, {"kind": "results", "created": f"{datetime.now():%Y-%m-%d %H:%M}",
                                   "host": platform.node(), "gpu": gpu})


# ------------------------------------------------------------- local again ---
def _pairs(data: bytes | Path) -> pd.DataFrame:
    import io

    return pd.read_parquet(io.BytesIO(data) if isinstance(data, bytes) else data)


def _same_pairs(local: Path, incoming: bytes) -> bool:
    """Every incoming pair (speech id + AI text) is already in the local file, whatever the row order: the same
    file, or an earlier save of the same Colab session (generation only ever adds rows)."""
    a, b = _pairs(local), _pairs(incoming)
    have = set(zip(a[C.ID], a["ai"]))
    return all(k in have for k in zip(b[C.ID], b["ai"]))


def _separate_name(dest: Path, zip_path: Path, created: str | None) -> Path:
    """qwen2.5-0.5b-instruct.parquet -> qwen2.5-0.5b-instruct-20261129-1318.parquet (stamp of the zip).
    Hyphens only, so `--generators <stem>` finds it again (names are slugged)."""
    import re

    m = re.search(r"\d{8}-\d{4}", zip_path.name)
    stamp = m.group(0) if m else re.sub(r"[^0-9]+", "", created or "")[:12] or "colab"
    return dest.with_name(f"{dest.stem}-{stamp}{dest.suffix}")


RUNS_PREFIX = "reports/t5_detector/runs/"


def _old_run_renames(z: zipfile.ZipFile) -> dict[str, tuple[str, list[str]]]:
    """Runs made before run names listed their generators ("<det>__all..."): {old: (new, generators)}, the
    generators read from the run's own out-of-fold table, as `__all` was renamed by hand."""
    import io

    out = {}
    for n in z.namelist():
        if n.startswith(RUNS_PREFIX) and n.endswith("/oof.parquet"):
            old = n[len(RUNS_PREFIX):].split("/")[0]
            if "__all" not in old:
                continue
            gens = sorted(set(pd.read_parquet(io.BytesIO(z.read(n)), columns=["generator"])["generator"]) - {"human"})
            out[old] = (old.replace("__all", "__" + "+".join(K.short_generator(g) for g in gens), 1), gens)
    return out


def _renamed(rel: str, data: bytes, old: str, new: str, gens: list[str]) -> bytes:
    """A file of a renamed run, with the run name inside it updated too (same edits as the manual rename)."""
    fname = rel.rsplit("/", 1)[-1]
    if fname == "summary.json":
        d = json.loads(data); d["run"], d["generators"] = new, "+".join(gens)
        return json.dumps(d, indent=2).encode()
    if fname == "config.json" and rel.count("/") == 0:
        d = json.loads(data); d["generators"] = gens
        return json.dumps(d, indent=2).encode()
    if fname == "web_data.json":
        d = json.loads(data); d["run"] = new
        if isinstance(d.get("config"), dict):
            d["config"]["generators"] = gens
        return json.dumps(d).encode()
    if fname == "index.html":
        return data.decode().replace(old, new).encode()
    return data


def _merge_pairs(local: Path, incoming: bytes) -> str:
    """A paraphrase cache present on both sides: union by speech id, the Colab rows win."""
    import io

    new = pd.read_parquet(io.BytesIO(incoming))
    old = pd.read_parquet(local)
    both = pd.concat([new, old[~old[C.ID].isin(new[C.ID])]], ignore_index=True)
    both.to_parquet(local, index=False)
    return f"merged ({len(old)} local + {len(new)} Colab -> {len(both)} pairs)"


def unpack(path: Path, dry_run: bool = False, merge: bool = False) -> None:
    """Put a results zip back at its repo-relative paths, then rebuild runs_log.csv and the comparison page.

    A labelled-pairs file that already exists locally is never overwritten: identical pairs (any row order) are
    skipped; different pairs are kept as a SEPARATE file named with the zip's time stamp (a run trained on "all"
    then sees both). `merge=True` instead merges them into the local file (union by speech id, Colab rows win).
    A run of an older bundle named "<det>__all..." is renamed after its generators on the way in.
    """
    with zipfile.ZipFile(path) as z:
        members = [m for m in z.infolist() if not m.is_dir() and m.filename != "MANIFEST.json"]
        man = {}
        if "MANIFEST.json" in z.namelist():
            man = json.loads(z.read("MANIFEST.json"))
            print(f"[t5 colab] {path.name}: {man.get('kind')} made {man.get('created')} on {man.get('gpu') or '?'}")
        counts = {"new": 0, "replaced": 0, "merged": 0, "separate": 0, "same": 0}
        renames = _old_run_renames(z)
        for old, (new, _) in renames.items():
            print(f"[t5 colab]   run {old} -> {new} (named after its generators)")
        older = set()                    # runs whose local copy is newer: never downgraded
        for n in z.namelist():
            if n.startswith(RUNS_PREFIX) and n.endswith("/summary.json") and n.count("/") == 4:
                run = n[len(RUNS_PREFIX):].split("/")[0]
                local = K.RUNS_DIR / renames.get(run, (run,))[0] / "summary.json"
                if local.exists():
                    t_zip, t_local = json.loads(z.read(n)).get("time", ""), json.loads(local.read_text()).get("time", "")
                    if t_local > t_zip:
                        older.add(run)
                        print(f"[t5 colab]   run {local.parent.name}: the local copy is newer ({t_local} vs "
                              f"{t_zip} in the zip), kept")
        for m in members:
            name = m.filename
            if name.startswith("/") or ".." in Path(name).parts or not name.startswith(ALLOWED):
                print(f"[t5 colab]   skipped (outside {ALLOWED}): {name}")
                continue
            data = z.read(m)
            if name.startswith(RUNS_PREFIX):
                run, _, rel = name[len(RUNS_PREFIX):].partition("/")
                if run in older:
                    counts["same"] += 1
                    continue
                if run in renames:
                    new, gens = renames[run]
                    data = _renamed(rel, data, run, new, gens)
                    name = f"{RUNS_PREFIX}{new}/{rel}"
            dest = C.ROOT / name
            if dest.exists() and dest.read_bytes() == data:
                counts["same"] += 1
                continue
            if dest.suffix == ".log" and dest.exists():
                local_log = dest.read_bytes()
                if not data.strip() or data.strip() in local_log:
                    counts["same"] += 1       # logs are appended: the local one already holds this one
                    continue
                if local_log.strip() in data:
                    pass                      # the zip's log continues the local one: replace it (below)
                else:                         # another session wrote a log of the same name: keep both
                    print(f"[t5 colab]   {name}: {'would append' if dry_run else 'appended'} to the local log "
                          f"(another session)")
                    if not dry_run:
                        dest.write_bytes(local_log.rstrip(b"\n") + b"\n" + data)
                    counts["appended"] = counts.get("appended", 0) + 1
                    continue
            if dest.exists() and dest.parent == K.PARAPHRASE_DIR and not merge:
                if _same_pairs(dest, data):
                    print(f"[t5 colab]   {name}: all its pairs are already in the local file, skipped")
                    counts["same"] += 1
                    continue
                sep = _separate_name(dest, path, man.get("created"))
                if sep.exists() and _same_pairs(sep, data):
                    counts["same"] += 1
                    continue
                n_new = len(_pairs(data))
                print(f"[t5 colab]   {name}: differs from the local file -> "
                      f"{'would keep' if dry_run else 'kept'} apart as {sep.name} ({n_new} pairs)")
                if not dry_run:
                    sep.write_bytes(data)
                counts["separate"] += 1
                continue
            if dry_run:
                print(f"[t5 colab]   would {'update' if dest.exists() else 'add'}: {name}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.parent == K.PARAPHRASE_DIR:
                print(f"[t5 colab]   {name}: {_merge_pairs(dest, data)}")
                counts["merged"] += 1
                continue
            counts["replaced" if dest.exists() else "new"] += 1
            dest.write_bytes(data)
    print(f"[t5 colab] {'dry run: ' if dry_run else ''}{counts}")
    if not dry_run:
        from .report import compare

        print(f"[t5 colab] comparison page -> {compare()}")

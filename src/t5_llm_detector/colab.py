"""Moving the GPU steps to Google Colab and back, by hand (no git, no sync service).

    local:  python -m src.t5_llm_detector bundle            -> exports/t5_colab_bundle.zip   (upload to Drive)
    Colab:  notebooks/t5_detector_colab.ipynb runs generate / perplexity / train, then
            python -m src.t5_llm_detector pack --out <drive> -> t5_colab_results_<time>.zip (download)
    local:  python -m src.t5_llm_detector unpack <zip>      -> files back in place + runs_log / index rebuilt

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
def _merge_pairs(local: Path, incoming: bytes) -> str:
    """A paraphrase cache present on both sides: union by speech id, the Colab rows win."""
    import io

    new = pd.read_parquet(io.BytesIO(incoming))
    old = pd.read_parquet(local)
    both = pd.concat([new, old[~old[C.ID].isin(new[C.ID])]], ignore_index=True)
    both.to_parquet(local, index=False)
    return f"merged ({len(old)} local + {len(new)} Colab -> {len(both)} pairs)"


def unpack(path: Path, dry_run: bool = False) -> None:
    """Put a results zip back at its repo-relative paths, then rebuild runs_log.csv and the comparison page."""
    with zipfile.ZipFile(path) as z:
        members = [m for m in z.infolist() if not m.is_dir() and m.filename != "MANIFEST.json"]
        if "MANIFEST.json" in z.namelist():
            man = json.loads(z.read("MANIFEST.json"))
            print(f"[t5 colab] {path.name}: {man.get('kind')} made {man.get('created')} on {man.get('gpu') or '?'}")
        counts = {"new": 0, "replaced": 0, "merged": 0, "same": 0}
        for m in members:
            name = m.filename
            if name.startswith("/") or ".." in Path(name).parts or not name.startswith(ALLOWED):
                print(f"[t5 colab]   skipped (outside {ALLOWED}): {name}")
                continue
            dest = C.ROOT / name
            data = z.read(m)
            if dest.exists() and dest.read_bytes() == data:
                counts["same"] += 1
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

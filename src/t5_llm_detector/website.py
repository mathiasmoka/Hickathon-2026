"""Build the public web page of track 5 (GitHub Pages): `site/` = index.html + app.js + style.css + data.js.

    python -m src.t5_llm_detector site            # -> site/data.js, site/img/  (open site/index.html)

Everything the page shows is read from files the other steps already write; nothing is recomputed here:

    reports/eda/t5/*.csv                         population-level study, figures 01-21 (python -m src.eda --only t5)
    reports/t5_detector/runs/<run>/web_data.json  speech-level detector, one per run (train step, or unpack)
    reports/t5_detector/runs_log.csv             comparison of the runs
    reports/t5_detector/02_detector.csv          first version of the detector (llm.py), shown if no run exists

The data goes into `data.js` (`window.SITE = {...}`) rather than a JSON file so that index.html also works
when opened straight from disk (file://, where fetch() is blocked). No text of a speech is exported except
the synthetic training pairs (pre-2022 originals and their AI versions); no member's name is exported.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import config as C

from . import config as K

EDA_DIR = C.REPORTS_DIR / "eda" / "t5"
SITE_DIR = C.ROOT / "site"
SOURCES = ["assemblee", "senat", "us_congress"]
CONTROLS = ["uk_commons", "italia"]
RELEASES = {"ChatGPT": 2022 + 333 / 365, "GPT-4": 2023 + 72 / 365, "GPT-4o": 2024 + 133 / 365}
THEMES = {
    "climat_energie": "Climate & energy", "economie_emploi": "Economy & jobs",
    "europe_souverainete": "Europe & sovereignty", "finances_publiques": "Public finances",
    "immigration_asile": "Immigration & asylum", "institutions_democratie": "Institutions & democracy",
    "international_defense": "International & defence", "numerique_ia_info": "Digital, AI & media",
    "retraites_social": "Pensions & welfare", "sante_crise_sanitaire": "Health & COVID",
    "no policy theme": "No policy theme (tributes, procedure…)",
    "none": "No policy theme (tributes, procedure…)",          # detector crossings (themes.ThemeCounter.dominant)
}
MAX_EXAMPLES = 12


# ------------------------------------------------------------------ utils ---
def _clean(obj):
    """JSON-safe: NaN / inf -> None, numpy scalars -> Python, floats rounded."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 4)
    return obj


def _csv(name: str, **kw) -> pd.DataFrame | None:
    path = EDA_DIR / name
    if not path.exists():
        print(f"[site] missing {path} (run python -m src.eda --only t5)")
        return None
    return pd.read_csv(path, **kw)


def _wide_series(df: pd.DataFrame, x_name: str) -> dict:
    """{column: [[x, y], ...]} from a wide table indexed by x, dropping missing values."""
    out = {}
    for col in df.columns:
        s = df[col].dropna()
        out[str(col)] = [[float(x), float(y)] for x, y in s.items()]
    return out


# ------------------------------------------------------------ EDA (t5) ---
def eda_data() -> dict:
    d: dict = {}

    df = _csv("07_marker_index.csv", header=[0, 1], index_col=0, skiprows=[2])
    if df is not None:
        d["marker_index"] = {src: {"all": _wide_series(df[[(src, "all speeches")]], "t")[str((src, "all speeches"))],
                                   "dedup": _wide_series(df[[(src, "templates once")]], "t")[str((src, "templates once"))]}
                             for src in SOURCES if (src, "all speeches") in df.columns}

    df = _csv("08_marker_words.csv", header=[0, 1], index_col=0, skiprows=[2])
    if df is not None:
        words: dict = {}
        for (src, word), s in df.items():
            lang, w = word.split(":", 1)
            s = s.dropna()
            words.setdefault(f"{w} ({lang.upper()})", {})[src] = [[int(x), float(y)] for x, y in s.items()]
        d["marker_words"] = words

    df = _csv("01_excess_vocabulary.csv", index_col=0)
    if df is not None:
        df = df.dropna(subset=["ratio"])
        df = df[(df.iloc[:, 2] > 0) | (df.iloc[:, 3] > 0)]
        d["excess_vocabulary"] = df.rename(columns={df.columns[2]: "before", df.columns[3]: "after"}) \
                                   .to_dict(orient="records")

    df = _csv("14_event_study.csv", index_col=0)
    if df is not None:
        d["event_study"] = {src: g[["year", "ratio", "lo", "hi", "z", "in baseline"]].to_dict(orient="records")
                            for src, g in df.groupby("source")}

    df = _csv("09_marker_excess.csv", index_col=0)
    if df is not None:
        d["marker_excess"] = df.to_dict(orient="records")

    df = _csv("11_llm_prevalence.csv", index_col=0)
    if df is not None:
        d["llm_prevalence"] = _wide_series(df, "half")

    df = _csv("21_themes.csv", index_col=0)
    if df is not None:
        df["theme_label"] = df["theme"].map(THEMES).fillna(df["theme"])
        d["themes"] = df.rename(columns={"speeches pre": "n_pre", "speeches post": "n_post",
                                         "chamber raw ratio": "chamber_raw",
                                         "chamber standardised ratio": "chamber_std"}).to_dict(orient="records")

    df = _csv("19_patterns.csv", index_col=0)
    if df is not None:
        d["patterns"] = df.to_dict(orient="records")

    df = _csv("17_false_positive.csv", index_col=0)
    if df is not None:
        d["false_positive"] = df.rename(columns={"rate z": "z", "rate ratio": "ratio",
                                                 "literature markers replicated": "markers"}).to_dict(orient="records")

    df = _csv("16_power.csv", index_col=0)
    if df is not None:
        d["power"] = df.rename(columns={"target year": "year", "minimum detectable share %": "mds"}) \
                       .drop(columns=["power at 0 (false alarm)"], errors="ignore").to_dict(orient="records")

    df = _csv("15_tribute_slope.csv", index_col=0)
    if df is not None:
        d["tributes"] = df.rename(columns={"pre %": "pre", "post %": "post"}).to_dict(orient="records")

    df = _csv("05_placebo_emotion.csv", index_col=0)
    if df is not None:
        d["placebo_emotion"] = df.rename(columns={"delta at ChatGPT": "delta", "placebo p": "p"}) \
                                 .to_dict(orient="records")

    df = _csv("06_discriminability.csv", index_col=0)
    if df is not None:
        d["discriminability"] = df.to_dict(orient="records")

    df = _csv("20_homogeneity.csv")
    if df is not None:
        d["homogeneity"] = _wide_series(df.set_index("half"), "half")

    df = _csv("02_coverage.csv")
    if df is not None:
        df["year"] = pd.to_datetime(df["_date"]).dt.year
        d["coverage"] = _wide_series(df.groupby("year")[SOURCES].sum().replace(0, np.nan), "year")
    return d


# ------------------------------------------------------- detector runs ---
def _run_summary(web: dict) -> dict:
    """The subset of a run's web_data.json the page uses."""
    m = web.get("metrics", {})
    cfg = web.get("config", {})
    return {
        "run": web.get("run"), "generated": web.get("generated"),
        "detector": cfg.get("detector"), "encoder": cfg.get("encoder"),
        "detector_label": K.DETECTORS.get(cfg.get("detector"), cfg.get("detector")),
        "generators": cfg.get("generators"), "tasks": cfg.get("tasks"), "fpr": cfg.get("fpr", 0.01),
        "auc": m.get("auc", {}), "tpr_at_fpr": m.get("tpr_at_fpr", {}),
        "auc_by_generator": m.get("auc_by_generator", []), "auc_by_task": m.get("auc_by_task", []),
        "unseen_generator": m.get("unseen_generator", []),
        "flagged_before_pct": m.get("flagged_before_pct", {}), "flagged_after_pct": m.get("flagged_after_pct", {}),
        "corrected_after_pct": m.get("corrected_after_pct", {}),
        "prevalence": web.get("prevalence", []), "mixture": web.get("mixture"),
        "crossings": web.get("crossings", []), "zero_shot": web.get("zero_shot", []),
        "top_features": m.get("top_features"),
    }


def detector_data() -> dict:
    runs, examples = [], []
    for path in sorted(K.RUNS_DIR.glob("*/web_data.json")):
        try:
            web = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as err:
            print(f"[site] skipped {path}: {err}")
            continue
        runs.append(_run_summary(web))
        examples += web.get("examples", [])
        print(f"[site] detector run {web.get('run')}")

    def key(r):          # best = highest mean unseen-generator AUC, else highest in-distribution AUC
        unseen = [u["auc"] for u in r["unseen_generator"] if u.get("auc") is not None]
        auc = [v for v in r["auc"].values() if v is not None]
        return (np.mean(unseen) if unseen else -1, np.mean(auc) if auc else -1)

    runs.sort(key=key, reverse=True)
    seen, uniq = set(), []
    for e in examples:   # one example per (lang, task, generator), short
        k = (e.get("lang"), e.get("task"), e.get("generator"))
        if k not in seen:
            seen.add(k)
            uniq.append(e)
    out = {"runs": runs, "examples": uniq[:MAX_EXAMPLES]}
    log = K.RUNS_LOG
    if log.exists():
        out["runs_log"] = pd.read_csv(log).to_dict(orient="records")
    v0 = K.RESULTS_DIR / "02_detector.csv"
    if v0.exists():   # first version (llm.py): flagged % per half-year, held-out 2016-21 threshold
        out["v0_prevalence"] = _wide_series(pd.read_csv(v0).set_index("half"), "half")
    out["presets"] = {
        "generators": [{"name": k, "id": v.model_id, "note": v.note, "four_bit": v.load_in_4bit} for k, v in K.GENERATORS.items()],
        "encoders": [{"name": k, "id": v.model_id, "note": v.note, "langs": list(v.langs)} for k, v in K.ENCODERS.items()],
        "scorers": [{"name": k, "base": b, "instruct": i} for k, (b, i) in K.SCORERS.items()],
        "detectors": K.DETECTORS, "tasks": list(K.TASKS),
    }
    out["baselines"] = baselines_data()
    return out


def baselines_data() -> dict | None:
    """Label-free CPU detectors (python -m src.t5_llm_detector baselines)."""
    d = K.RESULTS_DIR / "baselines"
    if not (d / "prevalence.csv").exists():
        print("[site] no baselines yet (python -m src.t5_llm_detector baselines)")
        return None
    prev = pd.read_csv(d / "prevalence.csv")
    out = {"prevalence": prev.to_dict(orient="records"),
           "crossings": pd.read_csv(d / "crossings.csv").to_dict(orient="records") if (d / "crossings.csv").exists() else [],
           "summary": json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}}
    print(f"[site] baselines: {sorted(prev['detector'].unique())}")
    return out


def logs_data(max_lines: int = 80) -> list[dict]:
    """Tail of the latest run in every log of the detector pipeline, local paths made relative (the page is public)."""
    home, root = str(Path.home()), str(C.ROOT)
    paths = sorted(K.LOGS_DIR.glob("*.log")) + sorted(K.RUNS_DIR.glob("*/run.log"))
    out = []
    for p in paths:
        try:
            lines = p.read_text(errors="replace").splitlines()
        except OSError:
            continue
        starts = [i for i, ln in enumerate(lines) if ln.startswith("=====") and not ln.startswith("===== end")]   # tee_log header of each run
        if starts:                                                             # keep the latest run only
            lines = lines[starts[-1]:]
        tail = "\n".join(lines[-max_lines:]).replace(root, ".").replace(home, "~")
        out.append({"name": str(p.relative_to(K.RESULTS_DIR)), "lines": len(lines), "tail": tail})
    return out


# ------------------------------------------- tracks 1-2 and long speeches ---
def compare_data() -> dict:
    """Theme shares + events (t1), language baseline and institutions (t2), AI share in long speeches (t5)."""
    eda, out = C.REPORTS_DIR / "eda", {}
    p = eda / "t1" / "09_theme_share.csv"
    if p.exists():
        out["theme_share"] = pd.read_csv(p).to_dict(orient="records")
        out["theme_events"] = pd.read_csv(eda / "t1" / "10_theme_events.csv").to_dict(orient="records")
    for key, name in (("language", "language_baseline.json"), ("institutions", "institutions.json")):
        p = eda / "t2" / name
        if p.exists():
            out[key] = json.loads(p.read_text())
    b = K.RESULTS_DIR / "baselines"
    if (b / "long_summary.csv").exists():
        out["long"] = {"prevalence": pd.read_csv(b / "long_prevalence.csv").to_dict(orient="records"),
                       "summary": pd.read_csv(b / "long_summary.csv").to_dict(orient="records"),
                       "meta": json.loads((b / "long_meta.json").read_text())}
    missing = [k for k in ("theme_share", "language", "institutions", "long") if k not in out]
    if missing:
        print(f"[site] not computed yet: {missing} (see the commands on the Reproduce page)")
    return out


# -------------------------------------------------------------- figures ---
def copy_figures(site: Path) -> list[dict]:
    """Static PNGs of the reports (gallery at the bottom of the page)."""
    img = site / "img"
    if img.exists():
        shutil.rmtree(img)
    figs = []
    eda = C.REPORTS_DIR / "eda"
    sets = [(EDA_DIR, "*.png", "eda", "Track 5 · population-level study (EDA, figures 01–21)"),
            (K.RESULTS_DIR / "baselines", "*.png", "baselines", "Track 5 · label-free detectors, long speeches"),
            (eda / "t1", "09_theme_share.png", "t1", "Track 1 · themes over time"),
            (eda / "t2", "1[5-6]_*.png", "t2", "Track 2 · parliaments compared (language baseline, institutions)")]
    for src_dir, pattern, sub, group in sets:
        for p in sorted(src_dir.glob(pattern)):
            dst = img / sub / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            figs.append({"group": group, "src": f"img/{sub}/{p.name}", "name": p.stem})
    for run_dir in sorted(K.RUNS_DIR.glob("*")):
        for p in sorted(run_dir.glob("0*.png")):
            dst = img / "runs" / run_dir.name / p.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            figs.append({"group": f"Detector run {run_dir.name}", "src": f"img/runs/{run_dir.name}/{p.name}",
                         "name": p.stem})
    return figs


def build(site: Path = SITE_DIR) -> Path:
    site.mkdir(parents=True, exist_ok=True)
    data = {
        "generated": f"{datetime.now():%Y-%m-%d %H:%M}",
        "labels": {**C.PARLIAMENT_LABELS},
        "palette": {**C.PALETTE},
        "releases": RELEASES,
        "theme_labels": THEMES,
        "eda": eda_data(),
        "detector": detector_data(),
        "figures": copy_figures(site),
        "logs": logs_data(),
        "compare": compare_data(),
    }
    out = site / "data.js"
    out.write_text("// generated by python -m src.t5_llm_detector site — do not edit\nwindow.SITE = "
                   + json.dumps(_clean(data), ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"[site] {out} ({out.stat().st_size / 1e3:.0f} kB), {len(data['figures'])} figures, "
          f"{len(data['detector']['runs'])} detector runs, {len(data['logs'])} logs -> open {site / 'index.html'}")
    return out


if __name__ == "__main__":
    build()

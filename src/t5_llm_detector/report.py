"""Step 3: train one detector configuration, apply it, and write its run folder; plus the comparison page.

    reports/t5_detector/runs/<run>/
        run.log          everything printed during the run (appended on reruns)
        config.json      the TrainConfig
        metrics.json     AUC, TPR at the FPR, per generator / task, unseen-generator AUC, thresholds
        oof.parquet      out-of-fold scores of the labelled pairs
        scored.parquet   detector score of real speeches (id, chamber, half-year, score, flag: no text, no name)
        prevalence.csv   share flagged per chamber and half-year (+ corrected share)
        summary.json     this run's line of runs_log.csv
        index.html       the report (figures 01-07 with their data tables)
        web_data.json    the numbers the web page needs
        models/<lang>/   the trained detector (load with detectors.load_detector)
    reports/t5_detector/runs_log.csv   one line per run (rebuilt from runs/*/summary.json)
    reports/t5_detector/index.html     comparison of all runs
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import config as C
from src.common.plotting import set_style
from src.common.report import Report
from src.common.runlog import tee_log

from . import config as K
from . import data as D
from . import evaluate as E
from . import figures as F


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 5)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _records(df: pd.DataFrame | None):
    return [] if df is None or df.empty else _jsonable(df.reset_index().to_dict(orient="records"))


def train_run(cfg: K.TrainConfig, logo: bool = True, mixture: bool = True, crossings: bool = True) -> Path:
    """Train, evaluate and apply one detector configuration; returns the path of its report."""
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)
    with tee_log(out / "run.log", header=json.dumps(cfg.__dict__, default=list)):
        print(f"[t5 run] {cfg.run_name} -> {out}")
        cfg.save(out / "config.json")
        pp = D.load_pairs(cfg.generators, cfg.tasks)
        if cfg.speech_words:
            lo, hi = cfg.speech_words
            n0 = len(pp)
            pp = pp[pp["n_words"].between(lo, hi)]
            print(f"[t5 run] speeches of {lo}-{hi} words only: {len(pp):,} of {n0:,} pairs "
                  f"(more with `generate --long`); real speeches scored in the same range")
        if len(pp) < 100:
            raise SystemExit(f"[t5 run] only {len(pp)} labelled pairs: run the generate step first "
                             f"(found caches: {D.available_generators()})")
        table = D.training_table(pp)
        print(f"[t5 run] {len(table):,} texts ({int(table['y'].sum()):,} AI, {int((table['y'] == 0).sum()):,} human); "
              f"generators {sorted(pp['generator'].unique())}, tasks {pp['task'].value_counts().to_dict()}")

        models, oof = E.cross_validate(cfg, table)
        oof.to_parquet(out / "oof.parquet", index=False)
        m = E.metrics(oof, cfg.fpr)
        print(f"[t5 run] out-of-fold AUC {m['auc']}, TPR at {cfg.fpr:.0%} FPR {m['tpr_at_fpr']}")
        logo_res = E.leave_one_generator_out(cfg, table) if logo else pd.DataFrame()
        m["unseen_generator"] = _records(logo_res)
        for key, det in models.items():
            det.save(out / "models" / key)
            if hasattr(det, "top_features"):
                m.setdefault("top_features", {})[key] = det.top_features()
        print(f"[save] {out / 'models'}")

        scored = E.score_real(cfg, models, pp)
        m["thresholds"] = scored.attrs["thresholds"]
        scored.to_parquet(out / "scored.parquet", index=False)
        # long speeches only: ~200 per chamber x half-year after 2023, so smaller cells are kept (wider CI)
        prev = E.prevalence(scored, m["tpr_at_fpr"], cfg.fpr, min_n=100 if cfg.speech_words else 200)
        if prev.empty:
            raise SystemExit(f"[t5 run] no chamber x half-year cell with enough real speeches in "
                             f"{cfg.speech_words or cfg.apply_words} words: widen the range")
        prev.to_csv(out / "prevalence.csv", index=False)
        post = prev[prev["half"] >= 2023].groupby(C.SOURCE)[["flagged_pct", "corrected_pct"]].mean()
        pre = prev[prev["half"] < 2022.5].groupby(C.SOURCE)["flagged_pct"].mean()
        m["flagged_before_pct"], m["flagged_after_pct"] = pre.to_dict(), post["flagged_pct"].to_dict()
        m["corrected_after_pct"] = post["corrected_pct"].to_dict()
        print(f"[t5 run] % flagged before {pre.round(2).to_dict()} -> after {post['flagged_pct'].round(2).to_dict()}")

        set_style()
        rep = Report(f"Track 5 detector · {cfg.run_name}",
                     f"{K.DETECTORS.get(cfg.detector, cfg.detector)}"
                     + ("" if cfg.detector.startswith("tfidf") else f" ({K.encoder_spec(cfg.encoder).model_id})")
                     + f"; trained on {len(pp):,} human / AI pairs from {', '.join(sorted(pp['generator'].unique()))}. "
                       "Outputs are shares of speeches per chamber and half-year, never a judgement about a speech "
                       "or a member.", out)
        web = {"run": cfg.run_name, "config": _jsonable(cfg.__dict__), "metrics": _jsonable(m),
               "generated": f"{datetime.now():%Y-%m-%d %H:%M}"}

        from .perplexity import latest_perplexity

        rep.heading("Zero-shot scores under a language model")
        ppl_path = latest_perplexity(long=bool(cfg.speech_words))
        if ppl_path is not None:
            res = pd.read_parquet(ppl_path)
            scorer = res.attrs.get("scorer", ppl_path.stem.removeprefix("perplexity_").removesuffix("_long"))
            rep.figure("01_perplexity", *F.fig_perplexity(res, scorer))
            fig, cap, tab = F.fig_zero_shot(res, cfg.fpr)
            rep.figure("02_zero_shot", fig, cap, tab)
            web["zero_shot"] = _records(tab)
        else:
            rep.text("Not computed yet: python -m src.t5_llm_detector perplexity (needs torch).")

        rep.heading("Supervised detector: human vs AI versions of the same speeches")
        rep.figure("03_detector", *F.fig_detector(oof, prev, cfg.run_name, cfg.fpr))
        rep.figure("04_generalization", *F.fig_generalization(m, logo_res))
        rep.table(prev.pivot(index="half", columns=C.SOURCE, values="corrected_pct").round(2),
                  "Share of speeches corrected for the detector's sensitivity, (flagged − FPR) / (TPR − FPR), with "
                  "TPR measured on held-out synthetic pairs: a lower bound if real AI-assisted speeches are harder "
                  "to detect than ours.")
        if "top_features" in m:
            feats = pd.DataFrame({f"{k} {side}": v[side][:20] for k, v in m["top_features"].items()
                                  for side in ("ai", "human")})
            rep.table(feats, "Most AI-like / most human-like character n-grams (logistic regression weights).")
        web["prevalence"] = _records(prev)

        recent = D.recent() if (mixture or crossings) else None
        if mixture:
            from .mixture import mixture_scores

            rep.heading("An independent check: unsupervised Poisson mixture (US Congress)")
            mix, fits, _ = mixture_scores(recent)
            if not mix.empty:
                rep.table(fits.round(3), "Mixture fits on the train split: the placebo (no ChatGPT yet) gives the "
                                         "scale of ordinary drift.")
                fig, cap, tab = F.fig_mixture(scored, mix)
                rep.figure("05_mixture", fig, cap, tab)
                m["mixture"] = {"fits": _records(fits), "floor": mix.attrs.get("floor"),
                                "spearman_all": tab.attrs.get("spearman_all"),
                                "spearman_post": tab.attrs.get("spearman_post")}
                web["mixture"] = {"by_half": _records(tab), **_jsonable(m["mixture"])}
        if crossings:
            from .crossings import crossings as cross_fn

            rep.heading("Where are the AI-like speeches?")
            cross = cross_fn(scored, recent)
            rep.figure("06_crossings", *F.fig_crossings(cross))
            web["crossings"] = _records(cross)

        web["examples"] = _examples(pp)
        (out / "metrics.json").write_text(json.dumps(_jsonable(m), indent=2))
        (out / "web_data.json").write_text(json.dumps(_jsonable(web)))
        _append_runs_log(cfg, m, len(pp))
        path = rep.save()
        print(f"[t5 run] done: {path}")
    compare()
    return path


def _examples(pp: pd.DataFrame, k: int = 2) -> list[dict]:
    """A few synthetic pairs for the web page (pre-2022 human speech and its AI version, first 80 words)."""
    rows = []
    for (lang, task), g in pp.groupby(["lang", "task"]):
        for _, r in g.sample(min(k, len(g)), random_state=0).iterrows():
            rows.append({"lang": lang, "task": task, "generator": r["generator"],
                         "human": " ".join(str(r["human"]).split()[:80]), "ai": " ".join(str(r["ai"]).split()[:80])})
    return rows


def _append_runs_log(cfg: K.TrainConfig, m: dict, n_pairs: int) -> None:
    """Write runs/<run>/summary.json (one line of the comparison table), then rebuild runs_log.csv."""
    row = {"time": f"{datetime.now():%Y-%m-%d %H:%M}", "run": cfg.run_name, "detector": cfg.detector,
           "encoder": "" if cfg.detector.startswith("tfidf") else cfg.encoder,
           "generators": "+".join(cfg.generator_names()), "tasks": "+".join(cfg.tasks), "n_pairs": n_pairs}
    for lang in ("en", "fr"):
        row[f"auc_{lang}"] = m["auc"].get(lang)
        row[f"tpr1_{lang}"] = m["tpr_at_fpr"].get(lang)
    unseen = pd.DataFrame(m.get("unseen_generator", []))
    row["auc_unseen_mean"] = unseen["auc"].mean() if len(unseen) else None
    for src in K.SOURCES:
        row[f"after_{src}"] = m["flagged_after_pct"].get(src)
    (cfg.run_dir / "summary.json").write_text(json.dumps(_jsonable(row), indent=2))
    rebuild_runs_log()


def rebuild_runs_log() -> pd.DataFrame:
    """runs_log.csv from every runs/*/summary.json: a run folder copied back from Colab shows up on its own."""
    rows = [json.loads(p.read_text()) for p in sorted(K.RUNS_DIR.glob("*/summary.json"))]
    log = pd.DataFrame(rows)
    if len(log):
        K.RUNS_LOG.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(K.RUNS_LOG, index=False)
        print(f"[t5 run] runs log ({len(log)} runs) -> {K.RUNS_LOG}")
    return log


def compare() -> Path | None:
    """reports/t5_detector/index.html: every run side by side, with links to their reports."""
    log = rebuild_runs_log()
    if log.empty:
        return None
    log = log.sort_values([c for c in ("auc_en", "auc_fr") if c in log], ascending=False)
    rep = Report("Track 5: speech-level AI detectors compared",
                 "One line per detector configuration (generator(s) of the labelled pairs × detector). AUC = "
                 "out-of-fold on held-out pairs; unseen = mean AUC on a generator left out of training; after_* = % "
                 "of real speeches flagged since 2023 at 1 % false positives before 2022.", K.RESULTS_DIR)
    rep.heading("Runs")
    rep.table(log.set_index("run").round(3))
    links = "".join(f'<li><a href="runs/{html.escape(r)}/index.html">{html.escape(r)}</a></li>' for r in log["run"])
    rep.blocks.append(f"<section><ul>{links}</ul></section>")
    return rep.save()

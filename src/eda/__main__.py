"""Exploratory analysis, one HTML report per question -> reports/eda/<report>/index.html

    python -m src.eda                          # all reports, 15 % random sample (~4 min)
    python -m src.eda --only t1 t4             # some reports only
    python -m src.eda --sample-frac 0.05       # quicker, noisier time series

Reports
    general  data and what matters for the leaderboard model
    t1       Where is emotionality rising (beyond the topic)?
    t2       Comparing parliaments
    t3       Robust & explainable emotionality
    t4       Emotion & theatricality in the chamber
    t5       Legislatures & generative AI (parts A-C; the speech-level detector is src/t5_llm_detector)
    themes   Theme atlas: one fact sheet per parliamentary theme

The data is loaded once; every report writes PNG + CSV files and a self-contained index.html.
A landing page reports/eda/index.html links them all.
"""
from __future__ import annotations

import argparse
import html
import sys
import time
from pathlib import Path
from pathlib import Path as _Path

if __package__ in (None, ""):   # allow `python src/eda/__main__.py` as well as `python -m src.eda`
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

from src.eda import (
    eda_general,
    t1_rising_emotion,
    t2_comparing_parliaments,
    t3_robust_explainable,
    t4_theatricality,
    t5_generative_ai,
    theme_atlas,
)
from src.common import config as C
from src.common.context import Context
from src.common.loader import load_all
from src.common.plotting import set_style
from src.common.report import CSS

REPORTS = {
    "general": (eda_general.analysis, "General: data & leaderboard model",
                "What the data contains, how reliable the lexicon signal is, train/test differences."),
    "t1": (t1_rising_emotion.analysis, "Track 1: Where is emotionality rising?",
           "Which topics heat up beyond the general trend; new topics vs same topics said differently."),
    "t2": (t2_comparing_parliaments.analysis, "Track 2: Comparing parliaments",
           "Raw vs adjusted chamber gaps; contextual (length, transcription, translation) and lexical factors."),
    "t3": (t3_robust_explainable.analysis, "Track 3: Robust & explainable emotionality",
           "Uncertainty of each score, interpretable drivers, robustness to analyst choices."),
    "t4": (t4_theatricality.analysis, "Track 4: Emotion & theatricality",
           "Do charged speeches trigger interruptions, applause, laughter? Controlled tests."),
    "t5": (t5_generative_ai.analysis, "Track 5: Legislatures & generative AI",
           "Part A: style break, placebo, excess vocabulary (15 % sample). Part B: all recent speeches, marker trend "
           "z-scores, replicated word discovery, template deduplication, US written tributes. Part C: power, false "
           "positives on UK / Italy, sentence patterns, themes, and a detector built with a local LLM."),
    "themes": (theme_atlas.analysis, "Theme atlas: emotion topic by topic",
               "One fact sheet per theme: prevalence, excess valence / arousal over time, tense vs calm vocabulary."),
}


def landing_page(out: Path, built: dict[str, Path], ctx: Context) -> Path:
    items = "".join(
        f'<section><h2><a href="{key}/index.html">{html.escape(REPORTS[key][1])}</a></h2>'
        f'<p class="caption">{html.escape(REPORTS[key][2])}</p></section>' for key in built)
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>EDA reports</title>"
            f"<style>{CSS} a{{color:inherit}}</style></head><body><main><h1>Parliamentary emotion: EDA</h1>"
            f"<p class='lead'>{len(ctx.df):,} speeches ({ctx.frac:.0%} random sample of train, test and Italy). "
            f"No labels: emotion is measured with the NRC-VAD lexicon features.</p>{items}</main></body></html>")
    path = out / "index.html"
    path.write_text(page, encoding="utf-8")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=C.DATA_DIR)
    p.add_argument("--sample-frac", type=float, default=0.15)
    p.add_argument("--only", nargs="+", choices=list(REPORTS), default=list(REPORTS))
    p.add_argument("--out", type=Path, default=C.REPORTS_DIR / "eda")
    args = p.parse_args()

    set_style()
    t0 = time.time()
    ctx = Context(load_all(args.data_dir, sample_frac=args.sample_frac), args.sample_frac)
    print(f"[eda] data + themes ready in {time.time() - t0:.0f}s")
    built = {}
    for key in args.only:
        t = time.time()
        built[key] = REPORTS[key][0].build(ctx, args.out / key)
        print(f"[eda] {key} done in {time.time() - t:.0f}s")
    # the landing page lists every report present on disk, not only the ones rebuilt now
    present = {key: args.out / key / "index.html" for key in REPORTS if (args.out / key / "index.html").exists()}
    print(f"[eda] landing page {landing_page(args.out, present, ctx)}")


if __name__ == "__main__":
    main()

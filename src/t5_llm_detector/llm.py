"""Compatibility layer: the first version of the detector lived in this single file. The pipeline is now the
package (see __main__.py); what other modules still import from here is kept:

* `PARAPHRASES`, `load_paraphrases()`, `ai_marker_lift()`: used by the t5 EDA power test (figure 16).
* `python -m src.t5_llm_detector.llm generate|perplexity|report|all` maps to the new CLI with the
  first version's settings (Qwen2.5-0.5B, tf-idf detector).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common import config as C  # noqa: E402
from src.t5_llm_detector import config as K  # noqa: E402
from src.t5_llm_detector.data import clean_ai, load_pairs  # noqa: E402,F401  (clean_ai: old import path)

MODEL = K.GENERATORS["qwen0.5b"].model_id
PARAPHRASES = K.LEGACY_PARAPHRASES          # first-version cache; load_paraphrases() reads every cache
RESULTS_DIR = K.RESULTS_DIR


def load_paraphrases() -> pd.DataFrame | None:
    """Every labelled pair available (all generators, all tasks), or None."""
    try:
        pp = load_pairs()
    except FileNotFoundError:
        return None
    return pp if len(pp) else None


def ai_marker_lift(pp: pd.DataFrame) -> dict[str, float]:
    """Extra LLM-marker words per 1,000 words in the AI versions vs their human originals, per language."""
    from src.eda.t5_generative_ai import vocabulary as V

    out = {}
    for lang, g in pp.groupby("lang"):
        rows = []
        for kind in ("human", "ai"):
            text = g[kind].fillna("")
            n = text.str.split().str.len().clip(lower=1)
            rows.append(pd.DataFrame({C.TEXT: text, C.SOURCE: g[C.SOURCE], "_date": g["_date"],
                                      "log_n_words": np.log1p(n), "kind": kind}))
        d = pd.concat(rows, ignore_index=True)
        mt = V.marker_table(d)
        dens = mt.groupby(d["kind"])["n_markers"].sum() / mt.groupby(d["kind"])["n_words"].sum() * 1000
        out[lang] = float(dens["ai"] - dens["human"])
    return out


def main() -> None:
    from src.t5_llm_detector.__main__ import main as cli

    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {"generate": [["generate", "--generator", "qwen0.5b", "--n-per-lang", "300", "--tasks", "rewrite"]],
             "perplexity": [["perplexity", "--scorer", "qwen0.5b"]],
             "report": [["train", "--detector", "tfidf_lr"]]}
    steps["all"] = steps["generate"] + steps["perplexity"] + steps["report"]
    for argv in steps[step]:
        cli(argv)


if __name__ == "__main__":
    main()

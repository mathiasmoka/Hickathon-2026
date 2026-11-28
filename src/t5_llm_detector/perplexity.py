"""Step 2 (optional): zero-shot scores of real speeches and of the labelled pairs under a scorer LM.

log-perplexity and burstiness (DetectGPT / GPTZero-style) and, with an observer / performer pair, the
Binoculars score (Hans et al., ICML 2024), a strong zero-shot detector that needs no training data.

    python -m src.t5_llm_detector perplexity --scorer qwen1.5b            # Binoculars on (2 models)
    python -m src.t5_llm_detector perplexity --scorer qwen1.5b --no-binoculars
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import config as C

from . import config as K
from . import data as D
from .lm import load_causal, token_stats


def perplexity_path(scorer: str) -> Path:
    return K.ARTIFACTS / f"perplexity_{K.slug(scorer)}.parquet"


def perplexity(scorer: str = "qwen1.5b", binoculars: bool = True, per_cell: int = 150, words=(100, 600),
               max_tokens: int = 256, batch: int = 4, seed: int = 0, offline: bool | None = None) -> pd.DataFrame:
    """Stratified sample of real speeches (chamber x half-year, 2016+) + every labelled pair, scored."""
    base, instruct = K.SCORERS.get(scorer, (None, scorer))
    df = D.recent()
    df = df[(df["_date"].dt.year >= 2016) & df["n_words"].between(*words)]
    sample = df.sample(frac=1, random_state=seed).groupby([C.SOURCE, "half"]).head(per_cell)
    parts = [pd.DataFrame({"kind": "real", C.SOURCE: sample[C.SOURCE].to_numpy(), "half": sample["half"].to_numpy(),
                           "generator": "", "task": "", "text": sample[C.TEXT].to_numpy()})]
    pp = D.load_pairs()
    if len(pp):
        h = pp.drop_duplicates(C.ID)
        parts.append(pd.DataFrame({"kind": "human original", C.SOURCE: h[C.SOURCE], "half": np.nan,
                                   "generator": "human", "task": "human", "text": h["human"]}))
        parts.append(pd.DataFrame({"kind": "AI version", C.SOURCE: pp[C.SOURCE], "half": np.nan,
                                   "generator": pp["generator"], "task": pp["task"], "text": pp["ai"]}))
    data = pd.concat(parts, ignore_index=True)
    data["text"] = D.normalize(data["text"], max_words=None)

    tok, performer, device = load_causal(instruct, offline=offline)
    observer = None
    if binoculars and base:
        _, observer, _ = load_causal(base, offline=offline)
    t0 = time.time()
    scores = token_stats(data["text"].tolist(), tok, performer, device, observer, max_tokens, batch)
    print(f"[t5 ppl] {len(data)} texts scored in {time.time() - t0:.0f}s "
          f"({'binoculars ' + base + ' / ' if observer is not None else ''}{instruct})")
    data["log_ppl"], data["burstiness"], data["binoculars"] = scores[:, 0], scores[:, 1], scores[:, 2]
    data = data.drop(columns="text")
    data.attrs["scorer"] = instruct
    out = perplexity_path(scorer)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out, index=False)
    print(f"[t5 ppl] -> {out}")
    return data


def latest_perplexity() -> Path | None:
    """Most recent perplexity cache (new layout first, then the first-version file)."""
    found = sorted(K.ARTIFACTS.glob("perplexity_*.parquet"), key=lambda p: p.stat().st_mtime)
    if found:
        return found[-1]
    legacy = C.ARTIFACTS_DIR / "t5_perplexity.parquet"
    return legacy if legacy.exists() else None

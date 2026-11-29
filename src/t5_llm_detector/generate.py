"""Step 1: an instruct LLM writes the AI side of the labelled dataset.

Each sampled pre-2022 human speech gets one AI version per generator, produced by one task (rewrite,
polish or draft, drawn at random per speech with a fixed seed). Checkpointed after every batch: a rerun
(or a Colab session that dies) continues where it stopped.

    python -m src.t5_llm_detector generate --generator qwen7b --n-per-lang 500 --batch 8
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.common import config as C

from . import config as K
from . import data as D
from .lm import chat_generate, load_causal


def generate(cfg: K.GenConfig, offline: bool | None = None) -> pd.DataFrame:
    spec = K.lm_spec(cfg.generator)
    path = K.paraphrase_path(cfg.generator)
    path.parent.mkdir(parents=True, exist_ok=True)

    orig = D.sample_originals(D.recent(), cfg.n_per_lang, words=cfg.words, seed=cfg.seed)
    rng = np.random.default_rng(cfg.seed + 1)
    orig["task"] = rng.choice(list(cfg.tasks), size=len(orig))
    done = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=[C.ID])
    todo = orig[~orig[C.ID].isin(done[C.ID])].sort_values("n_words")
    print(f"[t5 gen] {spec.model_id}: originals of {cfg.words[0]}-{cfg.words[1]} words, {len(done)} pairs already "
          f"in the cache, {len(todo)} to generate -> {path}")
    print(f"[t5 gen] tasks {pd.Series(orig['task']).value_counts().to_dict()}, languages "
          f"{orig['lang'].value_counts().to_dict()}")
    if todo.empty:
        return done

    import torch

    tok, model, device = load_causal(spec, offline=offline)
    torch.manual_seed(cfg.seed)
    rows, t0 = [], time.time()
    for i in range(0, len(todo), cfg.batch):
        b = todo.iloc[i:i + cfg.batch]
        msgs = [D.messages(task, lg, n, t, spec.system_in_user)
                for task, lg, n, t in zip(b["task"], b["lang"], b["n_words"], b[C.TEXT])]
        cap = max(spec.max_new_tokens, int(cfg.words[1] * 2.5) + 40)      # long originals need > 800 tokens
        max_new = int(min(cap, b["n_words"].max() * 2.2 + 40))
        try:
            texts = chat_generate(tok, model, device, msgs, max_new, cfg.temperature, cfg.top_p)
        except RuntimeError as err:            # torch.cuda.OutOfMemoryError is a RuntimeError
            if "out of memory" not in str(err).lower():
                raise
            print(f"[t5 gen] out of memory on a batch of {len(b)}: one by one (lower --batch)")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            texts = [chat_generate(tok, model, device, [m], max_new, cfg.temperature, cfg.top_p)[0] for m in msgs]
        rows.append(b.assign(ai=[D.clean_ai(t) for t in texts], generator=spec.name, temperature=cfg.temperature)
                     .rename(columns={C.TEXT: "human"}))
        new = pd.concat([done, *rows], ignore_index=True)
        new.to_parquet(path, index=False)
        rate = (i + len(b)) / (time.time() - t0)
        eta = (len(todo) - i - len(b)) / max(rate, 1e-9)
        print(f"[t5 gen] {len(new)}/{len(orig)} AI versions, {time.time() - t0:.0f}s, ~{eta / 60:.0f} min left",
              flush=True)
    out = pd.read_parquet(path)
    n_ai = out["ai"].fillna("").str.split().str.len()
    print(f"[t5 gen] done: {len(out)} pairs, AI length median {n_ai.median():.0f} words vs human "
          f"{out['n_words'].median():.0f}; {(n_ai < 30).sum()} too short (dropped at training)")
    return out

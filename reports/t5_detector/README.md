# Track 5 detector: where to find what

State on 29 November 2026, after unpacking the Colab results zips (last: `t5_colab_results_20261129-1318.zip`). Paths are relative to the repo root.

## Labelled pairs (human speech + its AI version)

`artifacts/t5_detector/paraphrases/`

| File | Pairs | Generator |
|---|---|---|
| `qwen2.5-3b-instruct.parquet` | 680 | Qwen 3B (the run that stopped at 624, then went a bit further) |
| `qwen2.5-1.5b-instruct.parquet` | 999 | Qwen 1.5B |
| `qwen2.5-0.5b-instruct.parquet` | 352 | Qwen 0.5B, long originals only (250-450 words) |

## Detector runs

`reports/t5_detector/runs/<run>/`, one folder per run, named `<detector>[-<encoder>]__<generators>[_w250-450]`:

| Run | Pairs | AUC en / fr | Caught at 1 % false positives, en / fr |
|---|---|---|---|
| `tfidf_lr__qwen2.5-3b` | 680 | 0.89 / 0.93 | 50 % / 65 % |
| `embed_lr-xlm-roberta-base__qwen2.5-3b` | 680 | 0.94 / 0.92 | 57 % / 53 % |
| `tfidf_word_char_lr__qwen2.5-1.5b` | 999 | 0.98 / 0.97 | 89 % / 88 % |
| `embed_lr-multilingual-e5-base__qwen2.5-1.5b` | 999 | 0.96 / 0.91 | 71 % / 51 % |
| `tfidf_lr__qwen2.5-0.5b_w250-450` | 335 | 0.85 / 0.99 | 57 % / 95 % |
| `embed_lr-xlm-roberta-base__qwen2.5-0.5b_w250-450` | 335 | 0.89 / 0.98 | 64 % / 89 % |

`_w250-450` = long speeches only (250-450 words), for training and for the real speeches scored.

Each run saw only one generator, so the numbers do not compare cleanly: smaller models write text that is
easier to spot, and the long runs have fewer pairs (wider uncertainty).

### Inside a run folder

| File | Content |
|---|---|
| `index.html` | the report, with figures and tables (open this first) |
| `03_detector` (.png/.csv) | scores and share flagged over time |
| `04_generalization` | results per task and per generator |
| `05_mixture` | comparison with the style-marker (Poisson mixture) model |
| `06_crossings` | flags by genre, length and theme |
| `prevalence.csv` | share flagged per chamber and half-year, plus the corrected share |
| `metrics.json`, `summary.json` | the numbers |
| `scored.parquet` | the score of each real speech |
| `run.log` | everything the run printed |
| `web_data.json` | the data for the website |
| `models/` | the trained detector |

## Comparison of all runs

`reports/t5_detector/index.html`, built from `reports/t5_detector/runs_log.csv`:

```bash
open "reports/t5_detector/index.html"
```

## Logs

`reports/t5_detector/logs/`

| Log | What |
|---|---|
| `generate_qwen2.5-3b-instruct.log`, `generate_qwen2.5-1.5b-instruct.log` | the two generations |
| `generate_qwen2.5-0.5b-instruct_long.log` | the long-originals generation |
| `generate_phi-3.5-mini-instruct.log` | a Phi attempt: no Phi pairs file, so it produced nothing |
| `perplexity_qwen1.5b.log`, `perplexity_qwen1.5b_long.log`, `perplexity_qwen0.5b_long.log` | perplexity attempts, all stopped by hand (`KeyboardInterrupt`), not crashed |

There is no `perplexity_*.parquet`, so figures 01–02 (zero-shot scores) say "Not computed yet" in every report.
These three logs still show `torch.bfloat16`: Colab ran a bundle from before the fp16 fix, which is why it was
so slow. Re-upload the latest bundle before trying again.

The other entries in `reports/t5_detector/` (`baselines/`, `generator_examples/`, `models/`, `02_detector.*`,
and the `baselines.log` and `long.log` logs) come from other steps described in
[`src/t5_llm_detector/README.md`](../../src/t5_llm_detector/README.md), not from the Colab zips.

## What is missing for the final numbers

A run trained on **several** generators. It gives the unseen-generator test (`auc_unseen_mean`, empty in all six
runs) and a fairer comparison. All pairs files are on the laptop, so tf-idf runs locally in a few minutes:

```bash
~/.venvs/global_env/bin/python -m src.t5_llm_detector train --detector tfidf_word_char_lr
```

It trains on every pairs file found, so its folder will be `tfidf_word_char_lr__qwen2.5-0.5b+qwen2.5-1.5b+qwen2.5-3b`:
run names now list their generators, so no existing run is replaced.

# Track 5: speech-level LLM detector

*Has the spread of generative AI had an impact? How can we detect a speech written by AI?* The track 5 EDA
(population-level traces, figures 01–21, `reports/eda/t5/`) is in [`../eda/t5_generative_ai/`](../eda/t5_generative_ai/README.md).
This folder works at the **speech level**:

1. **Build a labelled dataset with LLMs.** Instruct LLMs write an AI version of real pre-2022 speeches
   (English and French). Each speech is processed by one of three **tasks**: `rewrite` (paraphrase),
   `polish` (light edit, the hardest case) or `draft` (written from notes taken from its first sentences).
   Several **generators** can be stacked (Qwen 0.5B→7B, Phi-3.5, Mistral, Llama), with the same originals
   for each one.
2. **Zero-shot scores** (optional). Perplexity, burstiness and **Binoculars** (Hans et al. 2024) under a
   base/instruct pair of models. No training needed.
3. **Train a detector** (human vs AI versions of the **same** speeches, so the topic is held fixed). You
   choose the detector:
   - `tfidf_lr`, `tfidf_word_char_lr`: TF-IDF trained from scratch, runs on CPU.
   - `embed_lr`: a frozen BERT-type encoder plus logistic regression.
   - `finetune`: an encoder fine-tuned end to end.

   Evaluation uses folds by speech, AUC per generator and per task, and a **leave-one-generator-out** test
   (honest accuracy on an LLM we did not simulate).
4. **Apply it** to the real speeches. The threshold is set at 1 % false positives on held-out 2016–21
   speeches. The output is the share of speeches flagged per chamber and half-year, plus a share corrected
   for sensitivity. It is never a judgement about one speech or member.
5. **Cross-checks.**
   - an **unsupervised Poisson mixture** over LLM-style marker counts (US Congress), compared with the
     detector;
   - **crossings** of the flags with genre (tributes), length and theme.

## Commands

```bash
python -m src.t5_llm_detector presets                       # every generator / scorer / encoder preset
# GPU steps (Colab T4): cached in artifacts/t5_detector/, resumable
python -m src.t5_llm_detector generate --generator qwen7b --n-per-lang 500      # 4-bit, ~6 GB
python -m src.t5_llm_detector generate --generator phi3.5 --n-per-lang 500      # a 2nd family for the unseen-generator test
python -m src.t5_llm_detector perplexity --scorer qwen1.5b                       # + Binoculars
# detectors: one run folder each
python -m src.t5_llm_detector train --detector tfidf_lr                          # CPU, minutes
python -m src.t5_llm_detector train --detector embed_lr --encoder xlmr
python -m src.t5_llm_detector train --detector finetune --encoder mdeberta --no-per-lang --epochs 3
python -m src.t5_llm_detector train --detector tfidf_lr --generators qwen7b --tasks polish --tag polish_only
python -m src.t5_llm_detector generate --generator qwen3b --long          # + originals of 250-450 words (same cache)
python -m src.t5_llm_detector train --detector tfidf_lr --long             # long speeches only, training and application
python -m src.t5_llm_detector compare                                            # all runs side by side
python -m src.t5_llm_detector baselines                                          # label-free CPU detectors (lexicon, Poisson mixture, TF-IDF v0)
python -m src.t5_llm_detector long                                               # AI-like share among long speeches (>= 300 words) + length sensitivity
python -m src.t5_llm_detector site                                               # public web page -> site/ (GitHub Pages)
# to Colab and back (step by step: COLAB.md, notebook: notebooks/t5_detector_colab.ipynb)
python -m src.t5_llm_detector bundle                    # local -> exports/t5_colab_bundle.zip, upload to Drive
python -m src.t5_llm_detector pack --out <drive dir>    # on Colab -> t5_colab_results_<time>.zip
python -m src.t5_llm_detector unpack <zip>              # local: files back in place, runs log rebuilt
```

Useful flags for `train`:

| Flag | Effect |
|---|---|
| `--generators` | which paraphrase caches to train on (default: all of them) |
| `--tasks` | restrict to some tasks |
| `--no-per-lang` | one multilingual model instead of one per language |
| `--long`, `--speech-words MIN MAX` | (`perplexity` and `generate` take `--long` too) only speeches of 250-450 words (or your range): the pairs used for training AND the real speeches scored. The run name gets `_w250-450` |
| `--max-words` | both sides are truncated to the same length (default 300; the range's max with `--long`) |
| `--keep-stage` | keep stage directions such as "(Applause)" (removed by default: only human records have them) |
| `--cv-folds` | number of cross-validation folds |
| `--apply-max-per-cell` | real speeches scored per chamber × half-year |
| `--epochs`, `--lr`, `--batch-size`, `--grad-accum` | fine-tuning settings |

`python -m src.t5_llm_detector.llm generate|perplexity|report|all` still works: it runs the first version
(Qwen2.5-0.5B, tf-idf).

## Code

| File | Role |
|---|---|
| `config.py` | presets (generators, scorers, encoders, detectors), prompts / tasks, `GenConfig`, `TrainConfig`, every path |
| `data.py` | real speeches (shared cache with the EDA), originals sampling, prompts, `clean_ai`, `normalize`, labelled pairs |
| `lm.py` | causal LM loading (CUDA / MPS / CPU, fp16, 4-bit), batched chat generation, perplexity / Binoculars |
| `generate.py`, `perplexity.py` | the two GPU steps (checkpointed) |
| `detectors.py` | `TfidfLR`, `EmbedLR` (+ `Encoder`), `FineTune`; `make_detector`, `load_detector` |
| `evaluate.py` | cross-validation by speech, leave-one-generator-out, metrics, application, corrected prevalence |
| `mixture.py` | Poisson mixture over marker counts (from `IDEAS/ai_detection.py`) |
| `crossings.py` | flags × genre / length / theme |
| `figures.py`, `report.py` | figures 01–06, run folder, `web_data.json` for the website, comparison page |
| `baselines.py` | `baselines`: label-free detectors on every cached speech (lexicon threshold, Poisson mixture) + the first TF-IDF model re-scored; shares per chamber × half-year, crossings, agreement → `reports/t5_detector/baselines/` |
| `long_speeches.py` | `long`: share flagged among speeches of at least 300 words (sensitivity 100–700), each detector re-calibrated within the length class → `baselines/long_*`, `01_long_speeches.png`, `02_length_sensitivity.png` |
| `website.py` | `site`: gathers the EDA CSVs (`reports/eda/t5/`) and every run's `web_data.json` into `site/data.js` + `site/img/` for the public page (`site/index.html`, `app.js`, `style.css`) |
| `colab.py` | `bundle` / `pack` / `unpack`: the zips to Colab and back ([COLAB.md](COLAB.md)) |
| `__main__.py` | command line |
| `llm.py` | compatibility with the first version (used by the EDA power test) |
| `IDEAS/` | the team's first draft (not versioned) |

## Outputs and logs

```text
artifacts/t5_detector/paraphrases/<generator>.parquet   labelled pairs (id, source, lang, human, ai, generator, task)
artifacts/t5_detector/perplexity_<scorer>.parquet       zero-shot scores
reports/t5_detector/logs/generate_<gen>.log             logs of the GPU steps (appended on each rerun)
reports/t5_detector/runs/<run>/                         one folder per detector configuration:
    run.log  config.json  summary.json  metrics.json  oof.parquet  scored.parquet  prevalence.csv
    index.html  01_perplexity … 06_crossings (.png/.csv)  web_data.json  models/<lang>/
reports/t5_detector/runs_log.csv  +  index.html         comparison of all runs (rebuilt from runs/*/summary.json)
exports/                                                 Colab bundle and results zips (git-ignored)
```

A run is named `<detector>[-<encoder>]__<generators>[_<tasks>][_multi][_<tag>]`, and a rerun overwrites its
own folder and its line in `runs_log.csv`. Every print and traceback of a step also goes to its log file
(`src/common/runlog.py`). Fine-tuned weights (`models/*/hf/`) are git-ignored.

## Limits

- The detector learns the generators' style. Only the leave-one-generator-out AUC says how it does on
  other tools.
- Synthetic AI text has no transcription artefacts. Stage directions are removed on both sides and lengths
  are equalised, but real AI-assisted speeches are probably harder to detect. The corrected share is
  therefore a lower bound.
- Pretrained models (generators, encoders, scorers) are allowed for track 2 / track 5, but not for track 1.
- The speeches of the dataset stop at about 420 words (99th percentile 320-370), so `--long` means 250-450
  words: the top quarter of prepared speeches. With the default originals (120-350 words) only about 300 of
  1,000 pairs are that long, hence `generate --long` (the notebook's `LONG = True` runs every step on long speeches only). After 2023, a long-speech French cell holds about 200
  real speeches, so its share flagged has a wider interval (cells down to 100 speeches are kept).

## Web page (GitHub Pages)

`site/` is a static report with a left sidebar of pages: Overview, Data, Vocabulary, Trend test, Map of themes,
Sentence patterns, Robustness, **Detectors compared** (every detector on the same 1 % false-positive scale),
**Trained detectors** (all runs, unseen-generator AUC, model zoo), Where flags fall, Limits, Reproduce & logs, and All
figures. Charts have a "Copy PNG" button. The page has no dependencies and also opens straight from disk.

```bash
python -m src.eda --only t5                 # EDA CSVs and figures
python -m src.t5_llm_detector baselines     # CPU detectors (~5 min, needs pyarrow)
python -m src.t5_llm_detector site          # -> site/data.js, site/img/
```

Trained runs (`reports/t5_detector/runs/*/web_data.json`) appear on their own once unpacked from Colab. Logs are
exported with local paths shortened, latest run only. `.github/workflows/pages.yml` publishes `site/` on every push to
`main` (one-time setup: Settings → Pages → Source: GitHub Actions). `docs/` is not used for Pages because it holds the
organisers' documents.

### Generator examples on the web page

The "Generated training pairs" section of the Trained detectors page lists every generator with its pair counts
(language × task) and example pairs. It reads `artifacts/t5_detector/paraphrases/*.parquet` once a Colab zip is
unpacked. Until then, paste the output of the notebook cell "What was generated" into
`reports/t5_detector/generator_examples/<generator>.txt`, as printed (one or several generators per file), and rerun
`python -m src.t5_llm_detector site`. Presets without pairs yet are shown as "waiting".


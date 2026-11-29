# Running the track 5 detector on a Colab T4, step by step

The whole pipeline runs in one Colab notebook: generating the labelled pairs, perplexity / Binoculars, every
detector (tf-idf and encoders) and the comparison page. The laptop only makes the bundle, and can take a copy of
the results back. Files go back and forth **by hand, as two zip files**:

```text
laptop ── bundle ──► exports/t5_colab_bundle.zip ──(upload)──► Drive/hickathon_t5/
                                                                   │  notebooks/t5_detector_colab.ipynb
laptop ◄── unpack ◄── t5_colab_results_<time>.zip ◄─(download)── pack
```

Total time: about 10 min of setup, then roughly 4–6 h of Colab for two generators, perplexity and the six
default detectors (mostly unattended). Timings are estimates; the logs print an ETA.

## 0. Once: what you need

- The repo on your laptop with `data/` (the CSVs), and the python environment (`~/.venvs/global_env`).
- A Google account with about 2 GB free on Drive.
- Only for `mistral7b` / `llama8b`: a Hugging Face account, the model licence accepted on its page, and a
  *read* token. Qwen and Phi need nothing.

## 1. Laptop: make the bundle

From the repo root:

```bash
~/.venvs/global_env/bin/python -m src.t5_llm_detector bundle
```

The first time, this builds the speeches cache `artifacts/t5_recent_v2.parquet` from the 3.6 GB of CSVs
(a few minutes), so Colab gets one parquet instead of the raw data. It then writes
`exports/t5_colab_bundle.zip` with:

- the code (`src/`, `notebooks/`, `docs/*.xlsx`, `requirements.txt`);
- the speeches cache: the same file on both sides means the same originals for every generator;
- every track 5 cache already computed (`artifacts/t5_detector/…`, `reports/t5_detector/logs/`).

Make a new bundle whenever you change the code.

## 2. Drive: upload

1. In Google Drive, create the folder `My Drive/hickathon_t5`.
2. Upload `exports/t5_colab_bundle.zip` into it (replace the old one if there is one).

## 3. Colab: open the notebook and pick the GPU

1. Go to [colab.research.google.com](https://colab.research.google.com) → *Upload* →
   `notebooks/t5_detector_colab.ipynb` (or upload it to Drive and open it from there).
2. *Runtime → Change runtime type → T4 GPU → Save*.
3. In the **settings** cell, check:

   | Setting | Default | Meaning |
   |---|---|---|
   | `DRIVE_DIR` | `/content/drive/MyDrive/hickathon_t5` | the folder of step 2 |
   | `GENERATORS` | `["qwen3b", "phi3.5"]` | LLMs that write the AI side (`presets` lists them all) |
   | `N_PER_LANG` | `500` | originals per language, so 1,000 pairs per generator |
   | `GEN_BATCH` | `8` | lower to 4 if a batch runs out of memory |
   | `SCORER` | `qwen1.5b` | model pair for perplexity and Binoculars |
   | `SMOKE` | `False` | `True` = 10 speeches with the first generator, to check everything works (~5 min) |
   | `LONG` | `False` | `True` = the whole pipeline on long speeches only (250-450 words), see below |
   | `RUNS` | 6 detectors | one line per detector run: `(detector, encoder, extra train flags)`, see below |

   The default `RUNS`, in the order they run:

   | Detector | Encoder | Extra | What it adds |
   |---|---|---|---|
   | `tfidf_lr` | | | the main detector: char n-grams, trained from scratch |
   | `tfidf_word_char_lr` | | | + word n-grams (and the most telling words) |
   | `tfidf_lr` | | `--tasks polish --tag polish_only` | the hardest case alone (light edits) |
   | `embed_lr` | `xlmr` | | frozen multilingual encoder + logistic regression |
   | `embed_lr` | `e5` | | a sentence-embedding model, built to ignore wording: expected to do worse |
   | `finetune` | `mdeberta` | `--no-per-lang --epochs 3 --batch-size 16` | encoder fine-tuned end to end (longest) |

   **`LONG = True`.** In practice, AI drafting is used for prepared speeches, which are the long ones. With this
   switch nothing short is processed:
   - `generate --long`: the LLM only rewrites originals of 250-450 words (half the batch, the texts are longer);
   - `perplexity --long`: real speeches and pairs of 250-450 words, in its own cache `perplexity_<scorer>_long`;
   - every line of `RUNS` gets `--long`: trained on the 250-450-word pairs only, threshold and share flagged
     on real speeches of 250-450 words only. The run folders end in `_w250-450`, next to the normal runs.

   The speeches of the dataset stop at about 420 words, so 250-450 is the top quarter. Expect generation to
   take about 1.5 times longer than with short originals (estimate).

   Comment a line out to skip it. Any `train` flag works in the extra column, e.g. `--generators qwen3b` to
   train on one generator only (by default each run uses every cache in `artifacts/t5_detector/paraphrases/`).

## 4. Colab: run

Run the cells from the top (*Runtime → Run all*, or Shift+Enter one by one).

1. **Mount Drive.** Click through the Google permission window.
2. **Unpack.** The code goes to `/content/hackathon`. `artifacts/t5_detector/` and `reports/t5_detector/`
   become links to the Drive folder, so every output is saved to Drive as soon as it is written.
3. **Install** bitsandbytes (4-bit loading), and the optional HF token.
4. **Generate.** One generator after the other. The output saves after every batch.
5. **Look at the pairs.** Counts per language and task, plus one human / AI example to check by eye.
6. **Perplexity.** Zero-shot scores.
7. **Detectors.** Every line of `RUNS`, one after the other. A run that fails is reported at the end and
   the next one still starts. Each writes `reports/t5_detector/runs/<run>/` (report, metrics, scores,
   `web_data.json`).
8. **Compare.** The table of all runs (AUC, true positives at 1 % false positives, share flagged after 2023),
   and the report of the best run shown inline with its figures. The same pages are on Drive:
   `reports/t5_detector/index.html` and `runs/<run>/index.html`.
9. **Pack (optional).** Writes `t5_colab_results_<time>.zip` to the Drive folder and downloads it.

Tip: a first pass with `SMOKE = True` catches setup problems in five minutes. Its 10 pairs are kept, and the
full run then simply adds the rest.

### If the session stops (disconnect, 12 h limit, usage limit)

Nothing is lost: the outputs are on Drive. Open the notebook again, pick the T4, and run all the cells again.
Generation skips the speeches already done (`… done, … to generate` in the log). Perplexity and training
start over, but they are shorter.

## 5. Laptop: take a copy of the results (optional)

Download the results zip (the last cell does it, or take it from the Drive folder), then:

```bash
~/.venvs/global_env/bin/python -m src.t5_llm_detector unpack ~/Downloads/t5_colab_results_<time>.zip --dry-run
```

```bash
~/.venvs/global_env/bin/python -m src.t5_llm_detector unpack ~/Downloads/t5_colab_results_<time>.zip
```

The `--dry-run` only lists what would be added or updated. `unpack` then:

- writes each file back at its own path, only under `artifacts/t5_detector/` and `reports/t5_detector/`;
- never overwrites a labelled-pairs file that already exists locally: pairs already all in the local file (same file or an earlier save) are
  skipped, different pairs are kept as a separate file named with the zip's time stamp, e.g.
  `qwen2.5-0.5b-instruct-20261129-1318.parquet` (`--merge` merges them into the local file instead);
- renames a run of an older bundle (`<detector>__all…`) after its generators, as new runs are named;
- never replaces a run whose local copy is newer (time in `summary.json`), so unpacking an old zip is harmless;
- for a log: skips it if the local log already holds it, replaces it if it continues the local one, and
  appends it if another session wrote a log of the same name;
- rebuilds `reports/t5_detector/runs_log.csv` and the comparison page from every `runs/*/summary.json`, so
  runs trained on Colab show up next to the local ones.

Unzipping by hand at the repo root (`unzip -o <zip> -d .`) also works, followed by `compare`.

## 6. Laptop: extra detector runs (optional)

Once unpacked, the paraphrase caches are local too, so a quick tf-idf variant can run on the laptop without
going back to Colab:

```bash
~/.venvs/global_env/bin/python -m src.t5_llm_detector presets
```

```bash
~/.venvs/global_env/bin/python -m src.t5_llm_detector train --detector tfidf_lr
```

```bash
~/.venvs/global_env/bin/python -m src.t5_llm_detector train --detector tfidf_lr --tasks polish --tag polish_only
```

```bash
open reports/t5_detector/index.html
```

`presets` ends with the paraphrase caches it finds. `train` uses all of them by default, and with two
generators it also runs the unseen-generator test. Each run has its report at
`reports/t5_detector/runs/<run>/index.html` and its `web_data.json` for the website.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `upload t5_colab_bundle.zip to … first` | the zip is not in `DRIVE_DIR`, or the folder name differs |
| `CUDA out of memory` during generation | it retries one prompt at a time on its own; if it keeps happening, set `GEN_BATCH = 4` |
| `out of memory` in `finetune` | `--batch-size 8 --grad-accum 2` |
| `401` / `gated repo` | HF token missing, or the licence was not accepted for that model |
| `nvidia-smi` not found, `cuda False` | the runtime is not a GPU one (step 3.2) |
| Colab says GPU quota reached | wait (free tier), or run `qwen3b` / `phi3.5`, which are faster than the 7B 4-bit models |
| a log to read | `reports/t5_detector/logs/` (generate, perplexity) and `runs/<run>/run.log`, on Drive and in the results zip |

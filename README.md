# Hi!ckathon #7 · AI & Democracy: Emotion in Parliamentary Speech

> The present code is developed during a contest called "HI!CKATHON" organized at the request of HEC Paris and
> Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

Group 12's full submission. The dataset holds about 1.2 million speeches from five chambers: the Assemblée nationale,
the Sénat, the UK House of Commons, the US Congress, and the Italian Parliament as an extra control. The project has
three parts:

| Part | What it is | Where |
|---|---|---|
| **1. Leaderboard model** | Predicts the valence and arousal of 372,812 test speeches in an unsupervised learning setup. Scored with Lin's CCC | [`1_leaderboard/`](1_leaderboard/README.md) |
| **2. Solution exploration (EDA)** | One report per organisers' track (T1–T5), plus a general EDA and a theme atlas | [`src/eda/`](src/eda/README.md) → `reports/eda/` |
| **3. Track 5: LLM detector + website** | Has generative AI changed parliamentary speech, and how can an AI-written speech be detected? Labelled pairs made with LLMs, trained detectors, and a public web report | [`src/t5_llm_detector/`](src/t5_llm_detector/README.md) → `reports/t5_detector/`, [`site/`](site/index.html) |

**Deliverables**

- 📄 [Scientific_Paper.pdf](Scientific_Paper.pdf): the leaderboard model (architecture, validation, rationale).
- 📄 [One-pager.pdf](One-pager.pdf): the Track 5 LLM detector.
- 🌐 Web report, *Did ChatGPT walk into the chamber?*: <https://tomcuel.github.io/hickathon-legislatures-ai/>
  (source in `site/`, published by GitHub Actions).

---

## 1. Leaderboard model: valence and arousal in an unsupervised setup

There is no training target. We have to predict `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean`
from the speech text and the 214 metrics that come with it. Full details:
[`1_leaderboard/README.md`](1_leaderboard/README.md) (pipeline and commands) and
[`1_leaderboard/RESULTATS.md`](1_leaderboard/RESULTATS.md) (choices, validation, limits).

1. **Multi-view latent targets** (`latent.py`). Each group of provided metrics that describes one construct
   (lexical valence, negative tail, exclamation, questioning, negation, activation, technical register…) is
   summarised by its first principal component. Each metric's sign is set by its meaning. The views are then
   combined with fixed weights (`config.LATENT_WEIGHTS`).
2. **Three networks trained from scratch** on the original FR/EN text of the 869,896 train speeches
   (`nets.py`, `train.py`). They learn the latent target, with the 214 metrics as auxiliary tasks:
   **A** n-gram MLP, **B** multi-task word + character CNN, **C** a hierarchical GRU that scores 120-word chunks and
   averages them weighted by word count, the same structure as the target.
3. **Hand-written text rules** (`rules.py`) for things the lexicons miss: floor formulas, approval and denial
   interjections ("Très bien !", "Mais non !"), praise, amendment withdrawals…
4. **NRC-VAD lexicon component** (`lexicon.py`), with negation scope and neutralised procedural words.
5. **Fusion** (`fuse.py`) of the standardised scores, which writes `submissions/PURE_final.csv`.

**Validation with no labels and no leakage** (`validate.py`). Each parliament is predicted by a network trained on the other
three (r ≈ 0.91 valence / 0.98 arousal), each period by a network trained on the others, and whole metric families
are masked out. `audit.py` checks automatically that only the authorised inputs are used and that the submission is
intact.

```bash
cd 1_leaderboard && pip install -r requirements.txt
python prep.py --split train && python prep.py --split test && python prep.py --split sample
python latent.py --no-fit
python train.py --family A --cv none --predict-only models/A.pt   # same for A_s7, B, B_s7, C, C_s7
python lexicon.py && python fuse.py && python audit.py            # ~7 min in total with the shipped models
python demo_10k.py                                                # 10,000-row live demo
```

## 2. Solution exploration: one report per track

`python -m src.eda` loads the data once (15 % random sample by default) and writes one self-contained HTML report per
question to `reports/eda/<key>/index.html`. The landing page is [`reports/eda/index.html`](reports/eda/index.html).
Full index: [`src/eda/README.md`](src/eda/README.md).

| Key | Question | README |
|---|---|---|
| `general` | What is in the data, how reliable is the emotion signal, and what should the model do? | [eda_general](src/eda/eda_general/README.md) |
| `t1` | Track 1: on which topics is emotionality rising, beyond the topic itself? | [t1_rising_emotion](src/eda/t1_rising_emotion/README.md) |
| `t2` | Track 2: differences between parliaments, contextual vs lexical | [t2_comparing_parliaments](src/eda/t2_comparing_parliaments/README.md) |
| `t3` | Track 3: robust and explainable emotionality | [t3_robust_explainable](src/eda/t3_robust_explainable/README.md) |
| `t4` | Track 4: do charged speeches trigger interruptions and exclamations? (stage directions as an external check) | [t4_theatricality](src/eda/t4_theatricality/README.md) |
| `t5` | Track 5: population-level traces of generative AI (figures 01–21) | [t5_generative_ai](src/eda/t5_generative_ai/README.md) |
| `themes` | One fact sheet per parliamentary theme (10 themes) | [theme_atlas](src/eda/theme_atlas/README.md) |

```bash
python -m src.eda                  # every report (~4 min, + ~7 min for t5)
python -m src.eda --only t1 t4     # some reports only
```

The analyses always measure emotion with the **raw NRC lexicon** on speeches with at least 10 rated words, so their
conclusions do not depend on the leaderboard model. The shared building blocks (loader, themes, statistics,
plotting, HTML report) are in [`src/common/`](src/common/README.md).

## 3. Track 5: generative AI in the chamber

**Population level** (EDA `t5`, on all 551,850 speeches since 2010, with the UK Commons and Italy as controls):

- **France: no trace.** The LLM-marker index stays around 100. The words that rise are the legislative agenda
  (end-of-life bill, farm protests), not LLM markers. A power test puts the ceiling at about 5 % of speeches with
  chatbot-like drafting.
- **US Congress: a strong, replicated rise in 2024.** Markers are at 2.2× their trend (z = 10.4), with style words
  such as *unwavering*, *testament* and *crucial*, and phrases like *a testament to* at ×6.8. The rise holds within
  each genre and theme, and once copy-paste templates count only once.
- The placebo chambers and placebo dates find no effect, so the tests do not invent one.

**Speech level** ([`src/t5_llm_detector/`](src/t5_llm_detector/README.md)):

1. Instruct LLMs (Qwen 0.5B–3B, Phi-3.5…) write AI versions (`rewrite` / `polish` / `draft`) of real pre-2022 speeches.
   Each AI text is paired with its human original, so the topic is held fixed.
2. Detectors are trained on these pairs: TF-IDF + LR (CPU), a frozen encoder + LR (XLM-R, multilingual-E5), or
   fine-tuning. They are cross-validated by speech, with a leave-one-generator-out test.
3. The detector is applied to real speeches with a threshold set at 1 % false positives. The output is the share flagged per chamber
   and half-year, never a verdict on one speech or one member.
4. Cross-checks: an unsupervised Poisson mixture over marker counts, and flags crossed with genre, length and theme.

Current runs ([`reports/t5_detector/README.md`](reports/t5_detector/README.md)):

| Run | AUC en / fr | Caught at 1 % FP, en / fr |
|---|---|---|
| `tfidf_word_char_lr__qwen2.5-1.5b` | 0.98 / 0.97 | 89 % / 88 % |
| `embed_lr-multilingual-e5-base__qwen2.5-1.5b` | 0.96 / 0.91 | 71 % / 51 % |
| `embed_lr-xlm-roberta-base__qwen2.5-3b` | 0.94 / 0.92 | 57 % / 53 % |
| `tfidf_lr__qwen2.5-3b` | 0.89 / 0.93 | 50 % / 65 % |
| `embed_lr-xlm-roberta-base__qwen2.5-0.5b_w250-450` | 0.89 / 0.98 | 64 % / 89 % |
| `tfidf_lr__qwen2.5-0.5b_w250-450` | 0.85 / 0.99 | 57 % / 95 % |

Each run saw a single generator, so these rows do not compare cleanly. A multi-generator run is the next step: it
would give the unseen-generator AUC.

```bash
python -m src.t5_llm_detector train --detector tfidf_word_char_lr   # CPU, minutes
python -m src.t5_llm_detector baselines                             # label-free detectors
python -m src.t5_llm_detector compare                               # reports/t5_detector/index.html
```

The GPU steps (generation, perplexity / Binoculars, encoders) run on a Colab T4. Files go back and forth as two zips:
see [`src/t5_llm_detector/COLAB.md`](src/t5_llm_detector/COLAB.md) and
[`notebooks/t5_detector_colab.ipynb`](notebooks/t5_detector_colab.ipynb).

### The website

`site/` is a static page with no dependencies (`index.html`, `app.js`, `style.css`, `data.js`). It also opens
straight from disk. Its pages: Overview, Data & coverage, Vocabulary, Trend test, Map of themes, Sentence patterns,
Robustness, Detectors compared, Long speeches only, Trained detectors, Where flags fall, Themes over time, Across /
Within countries, Limits & ethics, Reproduce & logs, All figures.

```bash
python -m src.eda --only t5                 # EDA CSVs and figures
python -m src.t5_llm_detector baselines     # CPU detectors
python -m src.t5_llm_detector site          # -> site/data.js, site/img/
```

[`.github/workflows/pages.yml`](.github/workflows/pages.yml) deploys `site/` to GitHub Pages on every push to `main`
that touches it.

---

## Repository layout

```text
hickathon-public/
├── 1_leaderboard/          leaderboard model (self-contained: own README, RESULTATS.md, requirements.txt)
│
├──src/
│   ├── common/               shared loader, themes, stats, CCC metric, plotting, HTML report
│   ├── eda/                  one sub-package per track + general EDA + theme atlas  (python -m src.eda)
│   └── t5_llm_detector/      track 5 speech-level detector, Colab bridge, website builder
│
├── reports/
│   ├── eda/                  generated EDA reports (HTML + PNG + CSV)
│   └── t5_detector/          detector runs, baselines, logs, comparison page
│
├── site/                   public web page (GitHub Pages)
├── notebooks/              Colab notebook for the track 5 GPU steps
├── Scientific_Paper.pdf    leaderboard model paper
└── One-pager.pdf           track 5 one-pager
```

**Not versioned** (`.gitignore`): `data/` (the organisers' CSVs: `x_train_final.csv`, `x_test_final.csv`,
`sample_x_test.csv`, `y_test_zero.csv`, `x_Italia.csv`, NRC-VAD lexicon), `docs/` (the organisers' documents,
including the theme dictionary), `artifacts/` (caches, LLM pairs), `exports/` (Colab zips), and the leaderboard's
`cache/`, `outputs/`, `submissions/`, `logs/`, our own track 5 presentation video.

## Setup

Python 3.11. Put the organisers' files in `data/` and `docs/` at the repository root, then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt                    # EDA + track 5 (torch / transformers only for the LLM steps)
pip install -r 1_leaderboard/requirements.txt      # leaderboard model
```

## Data and ethics

- The leaderboard model uses only the organisers' files and the NRC-VAD lexicon (authorised, non-commercial
  research use). Every network is randomly initialised: no pretrained model is used for Track 1.
- Pretrained models (generators, encoders, scorers) are used only for Track 5, where they are allowed.
  They run locally, with no API.
- The Track 5 detector reports **shares of speeches** per chamber and period. It never makes a judgement about an
  individual speech or member. Synthetic AI text is easier to spot than real AI-assisted drafting, so the corrected
  share is a lower bound.

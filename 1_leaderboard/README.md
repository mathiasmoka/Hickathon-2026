# Valence and Arousal of Parliamentary Speeches

> The present code is developed during a contest called "HI!CKATHON" organized at the request of HEC Paris and
> Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

The pipeline reads only the files provided by the organizers (`data/x_train_final.csv`, `data/x_test_final.csv`,
`data/sample_x_test.csv`, `data/y_test_zero.csv`): the speech text and the 214 accompanying metrics
(`nrc_*`, `glove_*`, `ctx_*`, `en_*`, `native_*` families, etc.), and the **NRC-VAD** lexicon (Saif M. Mohammad; v2.1
2025 and French translation of v1, official files in `data/Lexicon/`), authorized by the organizers for
this task and used for non-commercial research and teaching purposes. All network parameters are
randomly initialized and learned on `x_train_final.csv`, and text rules are regular expressions
written for this project. The code writes only to its own subdirectories (`cache/`, `models/`,
`outputs/`, `submissions/`, `logs/`). `audit.py` checks all of this automatically.

## Problem and Idea

There are **no labels**: we must predict, for 372,812 speeches, a valence and an arousal defined as the
word-weighted average of a score per text chunk (`*_chunks_weighted_mean`). The evaluation metric is Lin's
CCC.

1. **Multi-view latent targets** (`latent.py`): each view is a group of provided metrics describing the same
construct (lexical valence, negative tail of the lexicon, positive/negative framings, exclamatory register,
questioning, negation, lexical activation, emotional extremity, technical register). Each metric receives
a **sign set by its meaning**; the weight of each metric in the view is that of the 1st principal component
**learned on the train set**. The latent target is a weighted sum of the view factors (`config.LATENT_WEIGHTS`),
supplemented by a subset of text rules (`config.LATENT_RULES`).
2. **Three network families text -> target** (`nets.py`, `train.py`), trained from scratch on the original text
(French or English) of the 869,896 speeches in the train set. They predict the latent target (mean + log-variance,
Gaussian loss) and, as auxiliary tasks, the 214 provided metrics. Their role: generalize the lexical
signal to **all** words and phrases ("distant supervision"), beyond just the words in the metrics.

* **A, n-grams**: bag of words, bigrams, hashed trigrams, and subwords (character n-grams), MLP.
* **B, multi-task CNN**: words + per-word character CNN, convolutions of widths 1/2/3/5, max +
mean pooling.
* **C, hierarchical**: each 120-word chunk is encoded (bidirectional GRU + attention) and scored; the
speech receives the average of its chunk scores **weighted by their word count**, matching the
`chunks_weighted_mean` structure of the target.

3. **Text rules** (`rules.py`), hand-written by reading the speeches: parliamentary speech phenomena that
lexical metrics handle poorly. Examples: praise and courtesy, approvals
("Très bien !", "Exactement !") and denials ("Mais non !"), floor formulas according to their tone
("la parole est à…" / "Will the Minister give way?"), concern, drama, amendment withdrawals, legal
drafting, advocacy rhetoric. Each rule receives a weight specific to each target (`config.FUSION["rules"]`).
4. **Fusion** (`fuse.py`): speech-by-speech weighted average of the standardized scores of the
direct latent target and the three networks (`config.FUSION`), addition of the text rules.

## NRC-VAD Lexical Component — `lexicon.py`

The lexicon is applied to the original text, chunk by chunk (same chunks of 120 words or fewer), in English (v2.1)
and in French (translation of v1, v2.1 scores of the English word): negation scope (3 words, without crossing
punctuation), titles, institutions, floor formulas, and speaker names neutralized (`config.LEX_NEUTRAL`).
Per chunk: mean, 10th percentile, and share of negative words for valence; mean and maximum for arousal;
word-weighted aggregation, like the target. Views `lexV`, `lexA` (1st principal component learned on the train set,
`models/lex.json`), added to the fusion with a weight × cov / (cov + 5). Estimate: zero gain without retraining
(they duplicate the `nrc_*` metrics), see `outputs/lexicon_report.md`. Fusion weights are
hand-set in `config.FUSION`.

## Internal Validation (No Labels, No Leakage) — `validate.py`

* **By parliament** (`--cv parliament`): each chamber is predicted by a network trained on the other three.
* **By time blocks** (`--cv time`): 5 consecutive year periods, each predicted by a network trained
on the others.
* **View masking** (`--mask nrc|ctx|en|native`): the metric family is removed from the target AND from the auxiliary
tasks; we measure whether the text predictions still recover the emotional signal of the masked view,
better than the masked latent target (simple copying of the other metrics).
The test set is never used for training.

## Data, Models, and Environment

Large files are not version-controlled (`.gitignore`):

* `data/` (at the repository root): files provided by the organizers, `x_train_final.csv`, `x_test_final.csv`,
`sample_x_test.csv`, `y_test_zero.csv`.
* `1_leaderboard/models/`: trained models shipped with the repository, `A.pt`, `A_s7.pt`, `B.pt`, `B_s7.pt`, `C.pt`,
`C_s7.pt` (two seeds per family), `vocab.json`, `char_table.npy`, `latent.json`.
* Environment: Python 3.11, `pip install -r 1_leaderboard/requirements.txt`.

## Execution

From `1_leaderboard/`, using the project's Python (`../.venv/bin/python`).

**Reproduce the submission with the shipped models** (~7 min on a Mac M5, GPU optional): reuses the vocabulary,
latent parameters, and networks from `models/`, without retraining anything.

| Step | Command |
| --- | --- |
| 0. Reading, encoding, text rules | `python prep.py --split train` then `--split test`, `--split sample` |
| 1. Latent targets (parameters from `models/latent.json`) | `python latent.py --no-fit` |
| 2. Predictions from shipped networks | `python train.py --family A --cv none --predict-only models/A.pt` then `--seed 7 --predict-only models/A_s7.pt` (same for B, C) |
| 2b. Lexical component | `python lexicon.py` (NRC-VAD lexicon, `cache/<split>_lex.parquet`, `models/lex.json`) |
| 3. Fusion -> submission | `python fuse.py` (writes `submissions/PURE_final.csv`) |
| 4. Audit | `python audit.py` |

**Retrain everything from the CSVs** (the networks require a GPU):

| Step | Command | Duration |
| --- | --- | --- |
| 0. Reading, vocabulary, chunks, rules | `python prep.py --split train --fit-vocab` then `--split test`, `--split sample` | ~3 min |
| 1. Latent targets | `python latent.py` | ~1 min |
| 2. Networks (full fit, 2 seeds) | `python train.py --family A --cv none` then `--seed 7` (same for B, C) | 7–25 min each on T4 |
| 2b. Cross-validation, masking | `python train.py --family B --cv parliament`, `--cv time`, `--mask nrc` … | GPU |
| 3. Fusion -> submission | `python fuse.py` | 20 s |
| 4. Validation report | `python validate.py` | 1 min |
| 5. 10,000-row demo | `python demo_10k.py` (6 models) | ~30 s |
| 6. Audit | `python audit.py` | ~2 min |

Networks retrained on a GPU are not bit-for-bit identical from one machine to another (non-deterministic GPU
operations): the resulting scores are very close, but only the shipped models reproduce the exact
submission.

Distributed computing: `kaggle_run.py` creates a **private** dataset (`cache/` files, vocabulary, latent
parameters) and **private** T4 x2 GPU notebooks that run `train.py` (two command queues, one per GPU);
`fetch` pulls the outputs into `outputs/kaggle/`.

See `RESULTATS.md` for detailed architecture, validation, and rationale behind the choices.


### Glossaire

1. README.md — le fil conducteur et les commandes de reproduction.
2. RESULTATS.md — les choix méthodologiques, résultats de validation et limites.
3. config.py — toutes les décisions chiffrées : familles de variables, poids latents et fusion.
4. prep.py, textproc.py — lecture des données, segmentation en chunks et préparation.
5. latent.py — construction des cibles latentes sans labels.
6. nets.py + train.py — les trois architectures et leur entraînement multi-tâches.
7. rules.py — règles linguistiques métier FR/EN.
8. lexicon.py — composante NRC-VAD et traitement de négation/couverture.
9. fuse.py — combinaison finale des signaux.
10. validate.py — validation par parlement, par période et masquage des vues.
11. audit.py — conformité, absence de fuite et intégrité de la soumission.
12. demo_10k.py — démonstration reproductible sur 10 000 lignes.
13. submissions/PURE_final.csv + PURE_final_report.json — livrable final et ses contrôles.
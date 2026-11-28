# General EDA: the data, and what it means for the leaderboard model

**Question.** What does the data contain, how reliable is the emotion signal, and what should the
model therefore do?

```bash
python -m src.eda --only general        # -> reports/eda/general/index.html
```

## Figures

| File | Shows |
|---|---|
| tables | rows, period, median length, lexicon evidence per split and parliament; data-quality table (NaN, constant columns, invalid dates, duplicated texts) |
| `01_volume` | speeches per year and chamber (estimated from the sample) |
| `02_length` | length distribution per chamber |
| `03_lexicon_funnel` | raw NRC score vs number of rated words: the 5–95 % band narrows as evidence accumulates |
| `04_coverage` | share of speeches per lexicon-evidence bin, per chamber |
| `05_va_plane` | valence × arousal density and chamber means with 95 % CI |
| `06_correlation` | Spearman correlations between 20 key companion measures |
| `07_duplicates` | share of speeches whose exact text is repeated (boilerplate) |
| `08_shift` | Kolmogorov–Smirnov distance train vs test (control) and train vs Italy, per feature |

## What we learn

- **No labels.** The NRC-VAD lexicon block is the only grounded emotion signal; every score is built on it.
- **Short speeches are noise.** With 1–2 rated words, the 5–95 % range of the raw score covers almost
  the whole scale; it stabilises after about 30 words. French chambers have far less evidence per
  speech (median 12–16 words). Short speeches need shrinkage or exclusion.
- **Valence and arousal are almost independent** (Spearman ρ ≈ 0.03 on reliable speeches). They must
  be scored separately.
- **Boilerplate.** 20–29 % of French and Italian speeches repeat an identical text at least 3 times,
  against about 4 % for the UK and US.
- **Train / test.** Train and test are identical for the UK and US (KS ≈ 0.01). For the French chambers
  they differ a little (Sénat up to 0.1): same dates, but fewer repeated formulas in test, as if
  identical texts had been kept in one split.
- **Data quality.** 24 invalid dates (for example `2015-00-26`) in the sample, ignored.
  `x_Italia` has no `id` or `source` column; the loader adds them.

## Consequences for the model

Shrink or exclude short speeches; standardise indicators within each chamber; extend the score with a
model that reads the text; always sample `x_train` at random. The model itself is in
[`1_leaderboard/`](../../../1_leaderboard/README.md).

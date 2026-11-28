# Track 3: Robust & explainable emotionality

**Question (organisers).** How can predicted emotionality be made robust and explainable, to understand
what really drives the evolution of public speech?

```bash
python -m src.eda --only t3             # -> reports/eda/t3/index.html
```

## Method

1. **Robustness starts with uncertainty.** How much lexicon evidence each speech has: the spread of the
   raw score as a function of the number of rated words.
2. **Interpretable drivers.** Standardised ridge of lexicon valence and arousal on 30 human-readable
   markers (pronouns, negation, hedging, framing, thanks, confrontation, punctuation, length), with
   bootstrap 95 % CIs. These markers are not part of the lexicon score, so they explain it from the
   outside.
3. **Consistency.** The same model is fitted separately in each chamber. Does the sign of each driver
   hold everywhere?
4. **Robustness to analyst choices.** The trend per decade is recomputed with reliability filters of 1,
   5, 10, 30 and 60 rated words.

## Figures

`01_funnel` · `03_drivers` (main result) · `04_consistency` · `05_threshold`

## Findings (15 % sample)

- **Uncertainty is large and uneven.** French speeches have far fewer rated words than UK and US ones,
  so their raw scores are much noisier. Any comparison should carry this uncertainty.
- **Drivers.**
  - Valence: negation (−), thanks (+), positive (+) vs negative (−) framing, polite address (+),
    cooperation (+), confrontation (−).
  - Arousal: "we" (+), negation (−), length (+), "they" (+).
  - R² is 0.20 for valence and 0.12 for arousal: the markers explain part of the lexicon score, not all of it.
- **The arousal trend is robust.** With any filter of 30 rated words or more, all five chambers show a
  rising arousal (+2 to +3 ×10⁻³ per decade).
- **The valence trend is not robust.** Its sign depends on the filter (the US flips, France vanishes).
  Do not claim a valence trend.

## Limits

Markers are counted on the English text (translation for FR/IT). The ridge describes associations,
not causes.

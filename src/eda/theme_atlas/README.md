# Theme atlas: emotion topic by topic

**Purpose.** One fact sheet per theme of the organisers' dictionary (`docs/dictionnaire_thematiques_parlement.xlsx`),
reusable for the paper, the web page and the pitch.

```bash
python -m src.eda --only themes                       # -> reports/eda/themes/index.html
python -m src.eda --only themes --sample-frac 0.3     # denser time series for rare themes (immigration, digital)
```

**Measures.**
- A speech belongs to its dominant theme (at least 2 dictionary terms in French, English or Italian).
- Emotion is the raw NRC mean of speeches with at least 10 rated words.
- *Excess* emotion is the speech's emotion minus its chamber's same-year mean, which removes both
  chamber style and the general trend.

## Content

**Overview**
- `00_theme_map`: each theme in the excess valence × excess arousal plane, one panel per chamber
  (top-left = tense and negative).
- `00_theme_heatmaps`: excess valence and arousal for every theme × chamber.

**One sheet per theme** (`01_…` to `10_…`)
- Share of speeches on the theme over time (3-year average), per chamber.
- Excess valence and arousal in 5-year bins, per chamber and **pooled over all chambers** (bold black
  line, the robust signal).
- **Vocabulary of tense vs calm debates**: words that distinguish the theme's most aroused third from
  its calmest third, separately for English (UK + US) and French (Assemblée + Sénat). Thirds are
  computed within each chamber. The statistic is the weighted log-odds with an informative Dirichlet
  prior (Monroe, Colaresi & Quinn 2008). Tables give the z-scores.

## Findings (15 % sample)

- **International & defence** is the most aroused topic in every chamber.
- **Immigration** and **public finances** are among the most negative, most strongly in the US Congress.
- **Health:** in every chamber, valence has fallen and arousal has risen since about 2010 (pooled line).
  Tense health debates are about crisis, the fight against something (*lutte*, *contre*), vaccines and
  violence; calm ones are procedural amendments (*alinéa*, *rédigé*, *code*).
- **Pensions / social** is the calmest topic in the French chambers.

## Limits

- Rare themes (immigration, digital) have few reliable speeches per chamber and period. Bins with fewer
  than 20 speeches are hidden, and a larger `--sample-frac` gives denser series.
- The vocabulary is descriptive: the aroused side partly contains high-arousal lexicon words by
  construction.

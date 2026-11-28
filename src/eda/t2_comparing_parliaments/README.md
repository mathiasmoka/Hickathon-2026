# Track 2: Comparing parliaments

**Question (organisers).** What are the notable differences in emotionality between parliaments?
Explore contextual and lexical factors using the companion measures.

```bash
python -m src.eda --only t2             # -> reports/eda/t2/index.html
```

## Method

1. **Raw differences.** Valence and arousal distributions per chamber; chamber means with 95 % CI.
2. **Real or contextual?** OLS of emotion on chamber dummies (reference: UK Commons), before and after
   controlling for speech length, lexicon coverage, theme and year (HC1 CIs). A gap that shrinks is
   explained by context; what remains is a chamber "style" effect, or a translation effect.
3. **Contextual factors.** Length, boilerplate, transcription conventions (stage directions,
   capitals), and **translation noise**: correlation between the same concept measured on the original
   text (`native_*`) and on its English version (`en_*`).
4. **Lexical factors.** Linguistic profile of each chamber (mean z-scores of 24 interpretable markers)
   and its semantic position (2-D PCA of GloVe vectors).
5. **Topic by topic.** Each chamber's mean on a theme minus all chambers' mean on that theme. Is a
   chamber more positive on every topic, or only on some?

## Figures

`01_nrc_by_parliament` · `02_va_plane` · `03_adjusted_gaps` (main result) · `04_length` ·
`05_duplicates` · `06_transcription` · `07_translation` · `08_profile` · `09_glove_map` · `10_themes` ·
`11_theme_gaps`

## Findings (15 % sample)

- **Ordering.** The US Congress is the most positive chamber; the French chambers and Italy are the
  most negative. The Sénat is also the calmest.
- **The gaps do not shrink after adjustment.** At equal length, coverage, theme and year, they stay the
  same or grow slightly. They are therefore not explained by what or how much is said, but by a chamber
  style, or by translation for the French and Italian chambers.
- **Translation.** Native and English markers agree at about 1 for the UK and US, 0.5–0.9 for French,
  and about 0 for Italy: the `native_*` word lists do not cover Italian.
- **Profiles.** The US uses far more polite address and "I"; the UK has longer speeches, more "future",
  and better lexicon coverage; Italy more "you".
- **Transcription.** Stage directions ("(Applaudissements)", "(Exclamations)") are recorded almost only
  in the Assemblée nationale.

## Limits

- French and Italian speeches are compared through their English translation: a chamber gap may
  partly be a translation gap.
- Periods differ (UK until 2019, Italy 2006–2022); year fixed effects handle the common years only.

## Debiased cross-parliament comparison and within-country institutions (web page)

```bash
python -m src.eda.t2_comparing_parliaments.language_baseline   # -> reports/eda/t2/12_* … 15_*, language_baseline.json
python -m src.eda.t2_comparing_parliaments.institutions        # -> reports/eda/t2/16_*, 17_*, institutions.json
```

**Language baseline (`language_baseline.py`).** The same European Parliament passages (Europarl v7, aligned
EN–FR and EN–IT, 10 sentences each) are scored with the NRC-VAD lexicon of each language. The mean paired difference
is the language offset, subtracted from the French and Italian chambers (English = reference). Every chamber is
rescored with the native-language lexicon so that offsets and chamber scores share one pipeline. The match with the
provided features is r ≈ 0.85–0.90 in English and ≈ 0.55 in French and Italian, whose provided features appear to come
from English translations. Metrics: valence, arousal, and an anger proxy (share of rated words with V < 0.4 and
A > 0.6). Inputs, not versioned: `data/europarl/` (Europarl v7 `fr-en`, `it-en` from statmt.org; NRC-VAD lexicon v1
from saifmohammad.com, research use).

**Institutions (`institutions.py`).** Assemblée vs Sénat and US House vs US Senate. The US source is split by form
of address ("Mr. Speaker", "the gentleman from" vs "Mr. President", "Senator"). The gap is estimated by OLS with
HC1 CIs: raw, then with theme, debate format (inferred from the text) and length, then with year fixed effects.
Applause and interruption rates are also given per 100 seats.

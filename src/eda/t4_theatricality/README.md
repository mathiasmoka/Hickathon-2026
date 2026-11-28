# Track 4: Emotion & theatricality in the chamber

**Question (organisers).** Do the most charged speeches trigger more interruptions and exclamations?

```bash
python -m src.eda --only t4             # -> reports/eda/t4/index.html
```

**Why this is a strong test.** The French transcripts record the chamber's reactions as stage
directions: "(Interruptions)", "(Applaudissements)", "(Rires)". These are written by the chamber's
reporters and are **not** used to build the emotion score, so they are a genuine external check.

## Method

1. **Where are reactions recorded?** Cue rates per chamber.
2. **Dose-response at equal length.** Cue rate by emotion decile, with deciles computed **within
   length quintiles**. Long speeches have both more rated words and more stage directions, so length
   must be held fixed.
3. **Which kind of charge?** Interruption and applause rates on the valence × arousal tercile grid
   (speeches of 30–400 words).
4. **Controlled test.** Logistic regression of each cue on arousal and valence, with controls for
   length, year, confrontation and direct address. Odds ratios per +1 SD with bootstrap 95 % CIs.
   Only cues present in at least 0.5 % of a chamber's speeches are tested.
5. **Over time.** Yearly cue rates in the Assemblée.
6. **Topic by topic.** Cue rates per theme, and the arousal odds ratio **within** each theme. This
   checks that the effect is not just "tense topics are both aroused and interrupted".

## Figures

`01_cue_rates` · `02_deciles` · `03_quadrants` · `04_odds` (main result) · `05_trend` · `06_by_theme`

## Findings (15 % sample)

- Reactions are recorded mainly in the **Assemblée nationale**. Exclamation marks are the only
  cue usable across chambers.
- **Dose-response.** At equal length, interruptions go from about 0.4 % (calmest decile) to about 3.7 %
  (most aroused decile), and applause rises in the same way.
- **Controlled test.** +1 SD of arousal multiplies the odds of an interruption by **1.8** and of
  applause by **2.0**; both 95 % CIs exclude 1. Positive valence also raises applause (×1.45).
- **Kind of charge.** The most aroused tercile triggers the most reactions whatever the valence; the
  aroused *and* neutral cell is the peak (5 % interruptions).
- Exclamation marks follow arousal in the Sénat (×1.4) and Italy (×1.15), but not in the Assemblée.
  There, exclamation marks are largely transcription conventions.

## Limits

- One chamber records reactions, so the external validation applies to the Assemblée.
- Transcription practice can change over time, so cue trends mix behaviour and editorial practice.

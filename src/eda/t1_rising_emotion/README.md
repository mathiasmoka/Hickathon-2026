# Track 1: Where is emotionality rising?

**Question (organisers).** On which topics is emotionality increasing, beyond what the topic alone
explains? (The Vox Populi dataset is not used for now.)

```bash
python -m src.eda --only t1             # -> reports/eda/t1/index.html
```

**Emotion measure.** Raw NRC mean of speeches with at least 10 rated words. A speech belongs to its
dominant theme (at least 2 dictionary terms) or to "none".

## Method

1. **Describe.** Theme prevalence per chamber, theme shares over time, yearly emotion per chamber.
2. **Trend per theme, two ways.** Pooled over chambers, with chamber fixed effects and robust (HC1)
   95 % intervals:
   - *raw*: `emotion ~ decade + chamber`. Is emotion rising when this theme is discussed?
   - *excess*: `(emotion − chamber-year mean) ~ decade + chamber`. Is it rising **faster than the
     chamber's overall speech**? Subtracting the chamber-year mean removes the general trend, which is
     exactly "beyond what the topic explains".
3. **Excess emotion by theme × 5-year period** (heatmap): where and when a topic ran above its chamber's norm.
4. **Shift-share decomposition** per chamber, comparing the first and last third of its years:
   `Δ mean = Σ (share_late − share_early) · mean_early` (topic mix)
   `+ Σ share_late · (mean_late − mean_early)` (within topics).
   Are we talking about different topics, or about the same topics differently?
5. **Context.** Monthly emotion around major events (9/11, Lehman, Brexit vote, COVID-19, Ukraine,
   ChatGPT), and an event study around national elections.

## Figures

`01_themes` · `02_theme_trends` · `03_emotion_trend` · `04_theme_slopes` (main result) ·
`05_theme_period` · `06_decomposition` · `07_events` · `08_elections`

## Findings (15 % sample)

- **Arousal rises overall** (+2.2 ×10⁻³ NRC units per decade, all speeches pooled), by about 1.5–3.3 per decade in each chamber. Track 3
  shows that this holds for any reliability filter of 30 rated words or more.
- **Beyond the general trend:**
  - arousal rises faster on *health* (+1.1 ×10⁻³ per decade) and *digital / AI* (+2.3);
  - valence falls faster on *health* (−3.5), *public finances* (−2.0), *immigration* (−1.8) and
    *institutions & democracy* (−1.6).
- **The change happens within topics.** The shift-share is dominated by the within-theme part: the same
  subjects are discussed in a more aroused way, and the topic mix barely moves the mean. There are two
  exceptions:
  - the Assemblée's valence barely changes (+0.5 ×10⁻³), so there is nothing to decompose;
  - Italy's arousal falls between the first and last third of its years when speeches with 10–29 rated
    words are included, but rises with a filter of 30 or more (track 3). The Italian arousal trend is
    therefore fragile.
- **Persistent hot spots:** *international & defence* is the most aroused topic in every period;
  *immigration* and *public finances* are the most negative.
- **No clear election effect.** The event study is flat, apart from noise in thin months.

## Limits

- Lexicon measure on the English translation for French and Italian speeches.
- Theme assignment by dictionary: some terms are procedural (for example "ordine del giorno" in
  Italian), which inflates *institutions* in Italy.
- Trends are linear by decade; chambers cover different periods (UK ends in 2019, Italy covers 2006–2022).

## Theme shares over time, with events (web page)

```bash
python -m src.eda.t1_rising_emotion.theme_share   # -> reports/eda/t1/09_theme_share.{csv,png}, 10_theme_events.csv
```

`theme_share.py`: dominant theme of each speech (15 % sample of all five chambers, `loader.cached_sample`), share of
each theme among themed speeches per chamber and year (sums to 100 %), and a fixed list of dated events (financial
crisis, Brexit, COVID-19, Ukraine, French pension reforms…) drawn on the chart. Words naming the chamber or its
procedure ("ordine del giorno", "amendments", "majorité"…) are dropped from the dictionary for this analysis:
otherwise "Institutions & democracy" becomes the dominant theme of half the Italian speeches.

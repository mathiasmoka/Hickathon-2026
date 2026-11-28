# Track 5: Legislatures & generative AI

**Question (organisers).** Has the spread of generative AI had an impact? How can a discourse made by AI
be detected?

```bash
# optional, once (needs torch + transformers and the cached Qwen2.5-0.5B-Instruct; local, no API):
python -m src.t5_llm_detector.llm generate     # AI paraphrases of 600 pre-2022 speeches (~45 min on an M1)
python -m src.t5_llm_detector.llm perplexity   # perplexity of ~6,000 sampled speeches (~10 min)
python -m src.eda --only t5                     # -> reports/eda/t5/index.html
# the speech-level detector has its own report: python -m src.t5_llm_detector.llm report -> reports/t5_detector/
```

One report, three parts, one numbering of the figures (01–21):

| Part | Code | Data | Figures |
|---|---|---|---|
| **A**: first analysis | `analysis.py` (part A functions, suffix `_sample`) | 15 % sample of the EDA | `01_excess_vocabulary` |
| **B**: extended study | `analysis.py` (part B functions) + `vocabulary.py` | all 551,850 speeches since 2010 (FR + US) | `02_coverage` … `13_us_genre` |
| **C**: robustness | `extended.py` | same, + UK Commons and Italy as unexposed controls | `14_event_study` … `21_themes` |

**Chart conventions of this report.** Shaded area = after ChatGPT (dotted lines: GPT-4, GPT-4o); lines
are labelled at their end instead of a legend; placebo tests are drawn as a box of the placebo dates with
the real break as a diamond; the style indicators are a heatmap.

## Part A: first analysis (15 % sample)

No speech is labelled as AI-written, so we look for **population-level traces**. Only the French
chambers and the US Congress cover the period after ChatGPT (November 2022): the UK series ends in 2019
and Italy in 2022.

### Method

1. **Writing indicators and placebo test.** No longer drawn on the sample: the same heatmap and placebo
   test are figures `03_writing_indicators` and `04_placebo_writing` of part B, on all speeches.
2. **Excess vocabulary** (Kobak et al. 2024; Liang et al. 2024). Frequency of words that LLMs over-use:
   - English: *delve*, *pivotal*, *underscore*, *unwavering*, *fostering*…
   - French: *crucial*, *par ailleurs*, *incontournable*…

   It is measured per half-year, with a per-word ratio of 2023+ against 2019–22.
3. **Detection proposal** (written in the report). Generate AI paraphrases of real pre-2022 speeches
   with a free-tier LLM (allowed by the rules). Train a from-scratch classifier (character n-gram TF-IDF
   + logistic regression) on human vs AI versions of the *same* speeches, so the topic is held fixed.
   Then estimate the share of AI-like speeches after 2022, with uncertainty, and never judge a named member.

### Figures

`01_excess_vocabulary` (+ per-word ratio table)

### Findings (15 % sample)

- **No style change shared by several chambers** (figures 03–04, all speeches). The Assemblée shows an
  unusual break in type-token ratio (placebo p < 0.05), but a **new legislature started in June 2022**
  (new members, new balance of groups), which is enough to explain it. The US shows shorter sentences and
  less hedging (p < 0.05).
- **Some LLM-marker words rise after 2023.**
  - US Congress: *unwavering* ×13, *fostering* ×9, *commendable* ×7.7, *pivotal* ×3.6.
  - French chambers: *incontournable* ×4.6, *cruciale* ×3.6.

  Several rises are driven by events: "unwavering support" in the 2023–24 debates on Israel and Ukraine.
- **Conclusion.** These are hints worth testing with the detector, not evidence of AI-written speeches.

### Limits

- Speeches are transcribed **oral** discourse, so any AI influence on drafting is diluted.
- The marker lists are hypotheses taken from the literature on written scientific text.
- A small sample after 2022 (15 % of about 3 years).

## Part B: extended study (all recent speeches)

**Data.** No speech is labelled as AI-written, so we look for **population-level traces**, and each test
has a control (placebo dates, a comparison group, or a held-out split) so that an ordinary change is not
read as AI.
- This report does **not** use the 15 % sample of the other reports. It uses **all 551,850 speeches
  since 2010** (train + test, the split kept) of the three chambers that continue after ChatGPT
  (November 2022), cached in `artifacts/t5_recent_v2.parquet`.
- Speeches after ChatGPT: Assemblée nationale 39,345, Sénat 39,074, US Congress 11,867.
- The UK series ends in 2019 and Italy in 2022, so they cannot answer.

### Code

| File | Content |
|---|---|
| `vocabulary.py` | LLM-marker lists (regular expressions with inflected forms, control words, topic phrases removed), copy-paste template detection, linear-trend counterfactual with prediction interval (+ Kobak's rule), word discovery on train with replication on test |
| `analysis.py` | both parts: data loading, every test and figure, and the report (`build`) |
| `figures.py` | style indicators over time (both parts) |

**References for the method.**
- Kobak et al. (2025), *Science Advances*: excess vocabulary after ChatGPT.
- Liang et al. (2024), *ICML*: AI-modified peer reviews.
- Yakura et al. (2024), arXiv 2409.01754: ChatGPT-typical words entering **spoken** language, our case.
- Juzek & Ward (2025), *COLING*: why LLMs over-use "delve".

The marker lists are fixed from these papers before looking at our data; the French list is our own
translation (a hypothesis).

### Method and figures

| # | File | Test | Control |
|---|---|---|---|
| 0 | `02_coverage` | speeches per quarter: who can answer? | — |
| 1 | `03_writing_indicators` | six style indicators per quarter (speeches of 50–300 words) | length held fixed |
| 2 | `04_placebo_writing`, `05_placebo_emotion` | change in style, and in valence / arousal, 18 months after vs before Nov 2022 | the same change at 37 quarterly placebo dates (2012–2021) |
| 3 | `06_discriminability` | can a style-only classifier (99 features, no topic, no lexicon) tell "after" from "before"? | the same classifier at 17 placebo breaks |
| 4a | `07_marker_index` | LLM-marker rate per half-year, 2016–21 = 100, with ChatGPT / GPT-4 / GPT-4o release dates | dashed: each copy-paste template counted once |
| 4b | `08_marker_words` | most frequent markers one by one (rule fixed in advance) | control words *critical*, *important* |
| 4c | `09_marker_excess` | whole marker set vs its **linear 2015–22 trend**: z-score (counting noise + trend uncertainty) and excess share of speeches | placebo break (2012–17 trend tested on 2018–19); templates once |
| 4d | `10_discovery` | every lower-case word whose share of speeches jumps above its trend in 2024, **found on train, re-measured on test** | replication on the test split; names cannot appear (capitalised tokens excluded) |
| 5 | `11_llm_prevalence` | share of speeches above the 2019–21 99th percentile of marker density | 1 % by construction before 2022 |
| 6 | `12_did` | diff-in-diff: prepared (≥ 300 words) vs spontaneous (30–120 words) speeches | spontaneous speeches |
| 7 | `13_us_genre` | US Congress: written tributes vs other speeches | composition; templates once |

### Findings

**France: no trace.**
- The marker index stays around 100.
- The marker set never departs from its trend: |z| < 2 in 2023, 2024, 2025 and 2026 for both chambers,
  as in the placebo years.
- The words that jump above their trend in the Assemblée nationale (22 words, all replicated on the test
  split) are **the legislative agenda**: *mourir*, *palliatifs*, *euthanasie*, *soins* (end-of-life
  bill); *agriculture*, *agriculteurs*, *élevage* (2024 farm protests and bill). None is an LLM marker.
- In the Sénat, no word jumps above its trend in 2024.

**US Congress: a strong, replicated rise in 2024.**
- The marker set is **2.2 times its trend in 2024** (z = 10.4). It is still 2.1 times (z = 9.6) when
  every copy-paste template counts once.
- 10.7 % of speeches contain a marker, against 5.9 % expected: **+4.8 points**, a lower bound on the
  share of speeches whose wording moved toward LLM style.
- 2023 is borderline (×1.27, z = 2.7). The placebo years stay near 0: z −1.2 and −2.0 for the marker
  rate; the share of speeches in 2019 even falls (z −2.6).
- The data-driven discovery (10 words, 9 replicated on test) finds **3 a priori markers** (*unwavering*
  ×4.9, *testament* ×3.6, *crucial* ×2.7) and **style words** (*journey*, *promising*, *bright*,
  *demonstrating*). This is the style-word signature that Kobak et al. associate with LLM use, unlike
  the noun-only, news-driven excess in France.
- **Not a composition or copy-paste effect.** The share of speeches with a marker rises for written
  tributes (16.9 % → 26.5 %, and 25.7 % with templates once) and for other speeches (2.6 % → 3.4 %,
  and 5.0 % with templates once). The share of tributes rises only from 17 % to 22 %.
- The diff-in-diff is negative (−6.3 per 10,000 words, CI [−9.4, −3.2]): in the US, short speeches are
  often written tributes, so "short = spontaneous" does not hold there.

**Emotion and style.**
- Emotion did not change after ChatGPT (placebo p ≥ 0.4 in all three chambers).
- A style-only classifier dates speeches no better at ChatGPT than at ordinary dates (AUC 0.56 / 0.58
  / 0.62, against a placebo maximum of 0.62 / 0.59 / 0.64).

**Bottom line for the paper.**
- French parliamentary speech shows **no** detectable effect of generative AI: emotion, style and
  vocabulary all follow their usual course, and every excess word is about the agenda.
- The US Congress shows a **large, replicated, deduplication-robust rise of LLM-typical vocabulary in
  2024**, including style words, concentrated in written statements (tributes, recognitions). It is
  consistent with AI-assisted drafting by staff.
- It remains population-level evidence, not proof about any speech, and a ceremonial-language fashion
  cannot be fully excluded without the speech-level detector (`src/t5_llm_detector/`, own report).

### How to detect an AI-written speech (proposal, in the report)

1. Generate AI paraphrases of real pre-2022 speeches with a free-tier LLM (allowed by the rules).
2. Train a from-scratch classifier (character n-gram TF-IDF + logistic regression) on human vs AI
   versions of the **same** speeches, so the topic is held fixed.
3. Apply it to post-2022 speeches. Report the estimated share of AI-like speeches with its
   uncertainty, per chamber and genre, and never a judgement about a named member (art. 7 bis iv).

### Limits

- Speeches are **transcribed oral discourse**, so AI influence on drafting is diluted.
  US written statements are the exception.
- The English marker list comes from studies of written scientific text and peer reviews. The French
  list is a translation, i.e. a hypothesis.
- The post-ChatGPT windows are short (2 to 3.5 years depending on the chamber), and the Assemblée
  series stops in mid-2024.

## Part C: robustness and speech level

Part B's two conclusions ("no trace in France", "a real 2024 rise in the US Congress") each have an
obvious objection: *would you even have seen an effect in France?* and *does the method invent effects?*
Part C answers both and looks beyond the word lists; the speech-level detector of the proposal is in `src/t5_llm_detector/`.

### Code

| File | Content |
|---|---|
| `extended.py` | figures 14–21: event study, tribute slope, power by injection, false-positive check on UK / Italy, excess scatter, sentence patterns, homogeneity, themes |
| [`../../t5_llm_detector/`](../../t5_llm_detector/README.md) | the speech-level detector, with its own report `reports/t5_detector/` (only its paraphrases are used here, for the power test, fig. 16) |

### Method and figures

| # | File | Question | Control |
|---|---|---|---|
| 14 | `14_event_study` | every year 2012–2026 vs the 2015–22 trend, with its 95 % interval | the fitted years show the ordinary noise |
| 15 | `15_tribute_slope` | US: share of speeches with a marker, before vs after, tributes vs others | templates once |
| 16 | `16_power` | inject Poisson(λ · words / 1,000) markers into a random share of one year's speeches, rerun the trend test 200 times | λ = 3 matches what our AI paraphrases add (+2.8 EN, +2.9 FR per 1,000 words); placebo year 2019 for all chambers |
| 17 | `17_false_positive` | marker trend test + replicated discovery on chambers that never saw ChatGPT | UK Commons (fake release Nov 2016), Italy (fake release Nov 2019, Italian marker list = hypothesis, 70/30 random split) |
| 18 | `18_excess_scatter` | every word: share before vs 2024 ratio to trend (Kobak-style) | lower-case words only (no names) |
| 19 | `19_patterns` | LLM constructions ("not only … but", "plays a crucial role", "a testament to", "Moreover, …") vs trend | placebo years 2018–19; "list of three" as generic control |
| 20 | `20_homogeneity` | mean pairwise TF-IDF cosine of speeches of the same half-year | 3 random samples; templates once |
| 21 | `21_themes` | marker-rate ratio 2023+ / 2019–22 within each theme, and with the 2019–22 theme mix | composition standardisation |

### Findings

**The tests do not invent effects (fig. 17).**
- UK Commons and Italy, with a fake release date: marker-rate |z| ≤ 2.4 in all six fake years, and
  **0 a priori markers** among the 2–62 replicated words their discovery finds (Italy: COVID and
  agenda words).
- Among the real chambers, only **US Congress 2024** combines a large z (10.4) with markers among the
  discovered words (3 of 9). US 2023 is borderline (z 2.7, 0 markers).

**"No trace in France" has a size (fig. 16).** With λ = 3 extra markers per 1,000 words (what our AI
paraphrases add), the trend test flags the year 80 % of the time from **≈ 6 % of Assemblée speeches**
and **≈ 4 % of Sénat speeches** (2023). With a lighter touch (λ = 1) it needs 20 % and 10 %. So French
AI-assisted drafting, if any, stays below roughly 5 % of speeches at a chatbot-like intensity. In the US
the same test needs ≈ 20 % in a quiet year, so the 2024 signal implies widespread use in written
statements.

**The US rise is in every year after 2023 and in both genres (fig. 14–15).** 2024 is ×2.22 its trend
[1.99, 2.45], far outside the fitted years' scatter; 2023 is ×1.27 [1.07, 1.46]. Tributes 17.1 % → 26.5 %
(templates once 25.7 %), other speeches 3.0 % → 3.4 % (templates once 4.2 % → 5.0 %).

**It is wording, not subject (fig. 18, 21).** US: ×1.74 overall and still ×1.72 with the 2019–22 theme
mix; the rise is in economy / employment (×2.2), speeches without a policy theme (mostly tributes) and
most other themes. France: ×1.09 (Assemblée) and ×1.13 (Sénat), no theme stands out consistently. In the
word scatter, the French risers are agenda nouns, the US ones include *testament* and *crucial*.

**LLM sentence patterns rise only in the US (fig. 19).** US 2024: *a testament to* ×6.8 (z 8.1),
sentences opening with *Moreover / Furthermore / Additionally …* ×1.7, *plays a crucial role* ×1.7,
*not only … but* ×1.4 — none of them in the word lists, so this is independent evidence. The generic
"list of three" moves only ×1.15. France: isolated cells (Sénat 2025 *joue un rôle clé* on few
occurrences), nothing shared by both chambers or years.

**No homogenisation (fig. 20).** Pairwise similarity after ChatGPT stays within its pre-2022 swings in
all three chambers (US tributes included).

**Speech level.** See the detector report and [its README](../../t5_llm_detector/README.md).

**Bottom line, updated.** The US Congress conclusion now holds against a false-positive check, a theme
standardisation, template deduplication, an independent set of sentence patterns and a speech-level
detector. The French "no trace" is a bound: AI-assisted drafting at chatbot intensity in more than about
5 % of speeches would have been seen.

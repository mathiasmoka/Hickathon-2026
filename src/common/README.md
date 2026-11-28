# Common building blocks

The modules shared by every analysis folder and the track 5 detector. The leaderboard model in `1_leaderboard/` is self-contained and does not use them.

| File | What it provides |
|---|---|
| `config.py` | Paths (`data/`, `artifacts/`, `reports/`…), column names, the two targets, and the chart palette |
| `loader.py` | `load_split` / `load_all`: format-agnostic loading, float32 downcast, **uniform random sampling read chunk by chunk** (`x_train` is sorted by parliament, so `nrows` alone would only return Assemblée speeches), and `id` / `source` added to `x_Italia`. Also `lexicon_hits`, `parse_dates`, `numeric_columns` |
| `themes.py` | The 10 themes of `docs/dictionnaire_thematiques_parlement.xlsx` (French, English and Italian terms). `ThemeCounter` counts them with a fixed-vocabulary n-gram matcher. **Acronyms are matched case-sensitively**: lower-cased, "UN" would match the French and Italian article "un" in a quarter of all speeches |
| `stats.py` | `emotion()`, the model-free emotion measure of the analyses (raw NRC mean of speeches with ≥ 10 rated words); OLS with robust HC1 errors; logistic odds ratios and standardised ridge with bootstrap CIs; shift-share decomposition |
| `context.py` | `Context`: the data, the theme counts and each speech's dominant theme, computed once and shared by all reports |
| `plotting.py` | One visual system for every figure: colour follows the parliament, thin marks, hairline grid, a fixed title block (`finish`), non-overlapping direct labels (`place_labels`) |
| `report.py` | `Report`: a self-contained HTML page (figures embedded, a data table behind every chart, PNG and CSV also saved to disk) |

## Conventions

- Every `fig_*` function returns `(figure, caption, data)`. The report always shows the numbers behind
  a chart.
- Colours: one fixed colour per parliament (`config.PALETTE`); sequential ramps for magnitudes;
  blue ↔ red around a neutral grey for signed values.
- Emotion in the analyses is always the **raw lexicon** measure on reliable speeches, so conclusions
  do not depend on modelling choices. The leaderboard model is documented separately in
  [`1_leaderboard/README.md`](../../1_leaderboard/README.md).

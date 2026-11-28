# Analysis reports (EDA)

One sub-package per question; each has an `analysis.py` with a `build(ctx, out_dir)` that writes one
self-contained HTML report (+ PNG / CSV per figure) to `reports/eda/<key>/`. The data is loaded once by
`__main__.py`, which also writes the landing page `reports/eda/index.html`.

```bash
python -m src.eda                          # all reports, 15 % random sample (~4 min, t5 ~7 min more)
python -m src.eda --only t1 t4             # some reports only
```

| Key | Folder | Question | Documentation |
|---|---|---|---|
| `general` | `eda_general/` | What is in the data, and what it means for the model | [README](eda_general/README.md) |
| `t1` | `t1_rising_emotion/` | Track 1: where is emotionality rising, beyond the topic? | [README](t1_rising_emotion/README.md) |
| `t2` | `t2_comparing_parliaments/` | Track 2: differences between parliaments, contextual vs lexical | [README](t2_comparing_parliaments/README.md) |
| `t3` | `t3_robust_explainable/` | Track 3: robust and explainable emotionality | [README](t3_robust_explainable/README.md) |
| `t4` | `t4_theatricality/` | Track 4: do charged speeches trigger interruptions and exclamations? | [README](t4_theatricality/README.md) |
| `t5` | `t5_generative_ai/` | Track 5: traces of generative AI (EDA, figures 01–21) | [README](t5_generative_ai/README.md) |
| `themes` | `theme_atlas/` | One fact sheet per parliamentary theme (10 themes) | [README](theme_atlas/README.md) |

Shared code is in [`../common/`](../common/README.md). The track 5 speech-level detector is not an EDA
report: it lives in [`../t5_llm_detector/`](../t5_llm_detector/README.md) with its own report
`reports/t5_detector/`.

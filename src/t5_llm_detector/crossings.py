"""Where are the AI-like speeches? Detector flags crossed with theme, genre and length (idea of the team's
first draft, notebook section 7), before vs after ChatGPT, per chamber. Population shares only."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import config as C

LENGTH_BINS = [0, 150, 200, 250, 300, 10_000]
LENGTH_LABELS = ["< 150", "150-200", "200-250", "250-300", "300+"]


def crossings(scored: pd.DataFrame, recent: pd.DataFrame, min_n: int = 60) -> pd.DataFrame:
    """Long table: source, dimension (theme / genre / length), category, period (before / after), n, flagged_pct."""
    from src.common.themes import ThemeCounter
    from src.eda.t5_generative_ai.analysis import TRIBUTE

    ev = scored[~scored["calib"]].copy()
    ev = ev[(ev["half"] < 2022.5) | (ev["half"] >= 2023)]          # the release half-year is left out
    ev["period"] = np.where(ev["half"] >= 2023, "after", "before")
    text = recent.set_index(C.ID).loc[ev[C.ID], C.TEXT].fillna("")
    text.index = ev.index
    try:
        ev["theme"] = ThemeCounter().dominant(text)
    except Exception as err:                     # theme dictionary missing (docs/) -> no theme crossing
        print(f"[t5 cross] themes skipped: {err}")
        ev["theme"] = "n/a"
    ev["genre"] = np.where(text.str.lower().str.contains(TRIBUTE, regex=True), "tribute / recognition", "other")
    ev["length"] = pd.cut(ev["n_words"], LENGTH_BINS, labels=LENGTH_LABELS).astype(str)
    rows = []
    for dim in ("theme", "genre", "length"):
        g = ev.groupby([C.SOURCE, dim, "period"])["flag"].agg(["size", "mean"]).reset_index()
        g = g[g["size"] >= min_n]
        rows.append(g.rename(columns={dim: "category", "size": "n", "mean": "flagged_pct"}).assign(dimension=dim))
    out = pd.concat(rows, ignore_index=True)
    out["flagged_pct"] *= 100
    return out[[C.SOURCE, "dimension", "category", "period", "n", "flagged_pct"]]

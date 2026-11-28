"""General report: the data, and what matters for the leaderboard model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ...common import config as C
from ...common.context import Context
from ...common.loader import lexicon_hits, numeric_columns
from ...common.report import Report
from . import figures as G


def overview_table(df: pd.DataFrame, frac: float) -> pd.DataFrame:
    date = pd.to_datetime(df[C.DATE], errors="coerce")
    g = df.assign(_d=date, _n=lexicon_hits(df), _w=np.expm1(df["log_n_words"])).groupby(["split", C.SOURCE])
    return pd.DataFrame({
        "speeches (est.)": (g.size() / frac).round(-2).astype(int),
        "first": g["_d"].min().dt.date, "last": g["_d"].max().dt.date,
        "median words": g["_w"].median().round(0),
        "median rated words": g["_n"].median(),
        "% no rated word": g["_n"].apply(lambda s: (s == 0).mean() * 100).round(2),
    })


def quality_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = numeric_columns(df)
    rows = []
    for split, sub in df.groupby("split"):
        na = sub[cols].isna().mean()
        rows.append({"split": split, "numeric columns": len(cols),
                     "columns with NaN": int((na > 0).sum()), "max % NaN": round(na.max() * 100, 2),
                     "constant columns": int((sub[cols].nunique() <= 1).sum()),
                     "empty texts": int((sub[C.TEXT].fillna("").str.len() == 0).sum()),
                     "invalid dates": int(pd.to_datetime(sub[C.DATE], errors="coerce", format="%Y-%m-%d").isna().sum()),
                     "duplicated texts %": round(sub[C.TEXT].duplicated(keep=False).mean() * 100, 1)})
    return pd.DataFrame(rows).set_index("split")


def build(ctx: Context, out_dir: Path) -> Path:
    df = ctx.df
    rep = Report("General EDA: data and modelling",
                 f"Random {ctx.frac:.0%} sample of every split ({len(df):,} speeches). No labels are provided, so "
                 "this report checks what the emotion scores can be built on.", out_dir)

    rep.heading("1. What is in the data")
    rep.table(overview_table(df, ctx.frac), "Per split and parliament (Italy has no id/source columns: added by the loader).")
    rep.table(quality_table(df), "Data quality.")
    rep.figure("01_volume", *G.fig_volume(df, ctx.frac))
    rep.figure("02_length", *G.fig_length(df))

    rep.heading("2. The lexicon signal and its reliability")
    rep.figure("03_lexicon_funnel", *G.fig_lexicon_funnel(df))
    rep.figure("04_coverage", *G.fig_coverage(df))
    rep.figure("05_va_plane", *G.fig_va_plane(df))
    rep.figure("06_correlation", *G.fig_correlation(df))

    rep.heading("3. Train / test and boilerplate")
    rep.figure("07_duplicates", *G.fig_duplicates(df))
    rep.figure("08_shift", *G.fig_shift(df))

    rep.heading("4. Consequences for the leaderboard model")
    for line in [
        "No labels: the score is built on the NRC-VAD lexicon (0-1 scale), the only grounded emotion signal.",
        "Short speeches have almost no lexicon evidence: shrink them toward their chamber's mean.",
        "Raw punctuation / stage-direction features are not comparable across chambers: standardise within "
        "parliament before combining them.",
        "x_train is sorted by parliament: always sample at random. Train and test are close but not identical "
        "for the French chambers (fewer repeated formulas in test).",
        "A model that does not see the lexicon (text, GloVe, markers) can extend the score to short speeches.",
    ]:
        rep.text("• " + line)
    return rep.save()

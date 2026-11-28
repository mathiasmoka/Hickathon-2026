"""Shared context for the EDA reports: the data is loaded and themed once.

Reports (one package per question, each with `analysis.build(ctx, out_dir)`):

    general            data + what matters for the leaderboard model
    t1_rising          Where is emotionality rising, beyond what the topic explains?
    t2_parliaments     What differs between parliaments, and why?
    t3_explainable     Robust & explainable emotionality
    t4_theatricality   Do charged speeches trigger interruptions and exclamations?
    t5_genai           Has generative AI changed parliamentary speech?


"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import config as C
from .themes import ThemeCounter


@dataclass
class Context:
    """Data shared by all reports, computed once."""

    df: pd.DataFrame                       # all splits stacked, column `split`
    frac: float                            # sampling fraction (for volume estimates)
    themes: pd.DataFrame = field(init=False)
    dominant: pd.Series = field(init=False)
    year: pd.Series = field(init=False)

    def __post_init__(self):
        counter = ThemeCounter()
        self.themes = counter.transform(self.df[C.TEXT])
        top = self.themes.idxmax(axis=1).str.removeprefix("theme_")
        self.dominant = top.where(self.themes.max(axis=1) >= 2, "none")
        self.year = pd.to_datetime(self.df[C.DATE], errors="coerce").dt.year

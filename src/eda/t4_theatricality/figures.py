"""Track 4 dose-response figure (length-controlled deciles)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from ...common import config as C
from ...common.plotting import INK, finish
from ...common.stats import reliable

THEATRE_CUES = {"interruption_cue_present": "interruption cue", "native_applause_cue": "applause",
                "native_laughter_cue": "laughter", "exclamation_present": "exclamation mark"}


def fig_theatricality(df: pd.DataFrame):
    sub = reliable(df[df[C.SOURCE] == "assemblee"])
    cues = {c: lab for c, lab in THEATRE_CUES.items() if c in sub}
    length_bin = pd.qcut(sub["log_n_words"].rank(method="first"), 5, labels=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    colors = [C.PALETTE[p] for p in ("assemblee", "senat", "uk_commons", "us_congress")]
    tables = {}
    for ax, (axis, (L, _)) in zip(axes, C.AXES.items()):
        # deciles computed WITHIN length quintiles: long speeches have both more rated words
        # and more stage directions, so length must be held fixed
        decile = sub.groupby(length_bin)[f"nrc_{L}_mean"].transform(
            lambda x: pd.qcut(x.rank(method="first"), 10, labels=False) + 1)
        rates = (sub[list(cues)] > 0).groupby(decile, observed=True).mean().mul(100)
        for (c, lab), col in zip(cues.items(), colors):
            ax.plot(rates.index.astype(int), rates[c], color=col, marker="o", markersize=5,
                    markeredgecolor=INK["surface"], markeredgewidth=1.5, label=lab)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel(f"decile of lexicon {axis} within length quintile (1 = lowest)")
        ax.set_title(axis.capitalize())
        tables[axis] = rates
    axes[0].set_ylabel("% of speeches with the cue")
    axes[0].set_yscale("log")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5)
    finish(fig, "Theatricality in the Assemblée nationale",
            "Share of speeches with each stage direction, by lexicon-emotion decile at equal speech length (log scale)")
    return (fig, "Stage directions are an independent, human-recorded reaction of the chamber, so they are a natural "
                 "external check of the emotion score (track 4). Holding length fixed, the most arousing speeches are "
                 "several times more likely to be interrupted or applauded than the calmest.", pd.concat(tables, axis=1).round(2))

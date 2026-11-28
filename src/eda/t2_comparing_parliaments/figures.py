"""Track 2 contextual figure: translation noise."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...common import config as C
from ...common.plotting import INK, finish, label, parliaments

TRANSLATION_PAIRS = {   # same concept measured on the native text vs the English text
    "we": ("native_first_plural_density", "en_pronoun_we_density"),
    "you": ("native_second_person_density", "en_pronoun_you_density"),
    "negation": ("native_negations_density", "en_negation_density"),
    "question share": ("native_question_sentence_fraction", "en_question_sentence_fraction"),
    "contrast": ("native_contrast_density", "en_contrast_density"),
    "obligation": ("native_obligation_density", "en_obligation_density"),
}


def fig_translation(df: pd.DataFrame):
    rows = {}
    for name, (native, english) in TRANSLATION_PAIRS.items():
        if native in df and english in df:
            rows[name] = df.groupby(C.SOURCE)[[native, english]].corr(method="spearman").xs(native, level=1)[english]
    corr = pd.DataFrame(rows).reindex(parliaments(df))
    fig, ax = plt.subplots(figsize=(11, 4))
    width = 0.8 / len(corr)
    x = np.arange(corr.shape[1])
    for i, p in enumerate(corr.index):
        ax.bar(x + (i - (len(corr) - 1) / 2) * width, corr.loc[p], width=width * 0.92,
               color=C.PALETTE[p], label=label(p), edgecolor=INK["surface"], linewidth=1)
    ax.set_xticks(x, corr.columns)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Spearman ρ (native vs English marker)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.13))
    finish(fig, "How much does translation blur the signal?",
            "Same concept counted on the original text and on its English version")
    return (fig, "English chambers are near 1 (same text); the French gap measures translation noise. For Italy the "
                 "native markers barely correlate with English ones: the native word lists seem to cover only FR/EN, "
                 "so native_* features are unreliable for Italian speeches.", corr.round(3))

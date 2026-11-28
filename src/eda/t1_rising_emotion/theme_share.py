"""Proportion of each policy theme over time, per chamber, with key political / economic events.

    python -m src.eda.t1_rising_emotion.theme_share        # -> reports/eda/t1/09_theme_share.{png,csv}, 10_*

Each speech gets its dominant theme (`themes.ThemeCounter.dominant`: the theme with most dictionary hits, at least
two). For every chamber and year we report the share of each theme among the speeches that have one, so the ten
shares sum to 100 % and a rise of one topic is visible as a shift of attention, independent of how many speeches the
chamber produced that year. Speeches without a policy theme (procedure, tributes, interjections) are counted
separately (`no_theme_pct`). Procedural words naming the chamber itself (`PROCEDURAL`) are left out of the
dictionary here, otherwise "Institutions & democracy" absorbs every Italian debate.

Events are dated annotations (a fixed list below, chosen before looking at the curves); they contextualise shifts
and are not used in any estimate.

Outputs in reports/eda/t1/:
    09_theme_share.csv   source, year, theme, n_themed, share_pct, no_theme_pct
    09_theme_share.png   one stacked-area panel per chamber, events marked
    10_theme_events.csv  the event list (date, label, chambers, kind)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import config as C
from src.common.loader import cached_sample, parse_dates
from src.common.plotting import finish, set_style
from src.common.themes import ThemeCounter

OUT = C.REPORTS_DIR / "eda" / "t1"
MIN_THEMED = 150                     # themed speeches per chamber-year (15 % sample)
ORDER = ["economie_emploi", "finances_publiques", "retraites_social", "sante_crise_sanitaire", "immigration_asile",
         "climat_energie", "europe_souverainete", "international_defense", "institutions_democratie", "numerique_ia_info"]
THEME_COLORS = ["#2a78d6", "#184f95", "#eb6834", "#e34948", "#a32a2a", "#1baf7a", "#8250df", "#59636e", "#eda100",
                "#e87ba4"]

# date, label, chambers it concerns ("all" = every chamber), kind
EVENTS = [
    ("2001-09-11", "9/11 attacks", "us_congress uk_commons", "security"),
    ("2003-03-20", "Iraq war", "uk_commons us_congress", "security"),
    ("2008-09-15", "Lehman collapse / financial crisis", "all", "economy"),
    ("2010-03-23", "Affordable Care Act", "us_congress", "policy"),
    ("2010-10-27", "French pension reform (62)", "assemblee senat", "policy"),
    ("2011-11-12", "Euro debt crisis: Monti govt.", "italia", "economy"),
    ("2012-05-06", "Hollande elected", "assemblee senat", "election"),
    ("2015-01-07", "Charlie Hebdo / Nov. attacks", "assemblee senat", "security"),
    ("2015-09-01", "EU migration crisis", "italia assemblee senat", "migration"),
    ("2015-12-12", "Paris climate agreement", "all", "climate"),
    ("2016-06-23", "Brexit referendum", "uk_commons", "europe"),
    ("2017-05-07", "Macron elected", "assemblee senat", "election"),
    ("2018-11-17", "Gilets jaunes", "assemblee senat", "economy"),
    ("2020-03-11", "COVID-19 pandemic", "all", "health"),
    ("2021-01-06", "Capitol attack", "us_congress", "institutions"),
    ("2022-02-24", "Russia invades Ukraine", "all", "security"),
    ("2022-11-30", "ChatGPT released", "all", "technology"),
    ("2023-03-16", "Pension reform via 49.3", "assemblee senat", "policy"),
    ("2024-01-26", "Farmers' protests", "assemblee senat", "economy"),
    ("2024-06-09", "Assemblée dissolved", "assemblee senat", "institutions"),
]

# Words that name a chamber or its procedure are said in every debate whatever the topic ("ordine del giorno" is
# also the name of an Italian motion; "majority", "amendments"...). Left in, they make "Institutions & democracy"
# the dominant theme of half the Italian speeches. They are removed for this analysis only.
PROCEDURAL = {"ordine del giorno", "ordre du jour", "agenda", "emendamenti", "emendamento", "amendements", "amendement",
              "amendments", "amendment", "maggioranza", "majorité", "majority", "opposizione", "opposition",
              "parlamento", "parlement", "parliament", "senato", "sénat", "senate", "camera dei deputati",
              "assemblée nationale", "house of commons", "chamber", "camera"}


def counter() -> ThemeCounter:
    from src.common.themes import load_theme_lexicon

    lex = {k: [t for t in v if t.lower() not in PROCEDURAL] for k, v in load_theme_lexicon().items()}
    return ThemeCounter(lexicon=lex)


def theme_shares(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["year"].notna()].copy()
    df["theme"] = counter().dominant(df[C.TEXT].fillna(""))
    rows = []
    for (src, year), g in df.groupby([C.SOURCE, "year"]):
        themed = g[g["theme"] != "none"]
        if len(themed) < MIN_THEMED:
            continue
        share = themed["theme"].value_counts(normalize=True) * 100
        for t in ORDER:
            rows.append({C.SOURCE: src, "year": int(year), "theme": t, "n_themed": len(themed),
                         "share_pct": float(share.get(t, 0.0)), "no_theme_pct": 100 * (1 - len(themed) / len(g))})
    return pd.DataFrame(rows)

def events_table() -> pd.DataFrame:
    ev = pd.DataFrame(EVENTS, columns=["date", "label", "chambers", "kind"])
    ev["x"] = pd.to_datetime(ev["date"]).map(lambda d: d.year + (d.dayofyear - 1) / 365.25)
    return ev

def figure(sh: pd.DataFrame, ev: pd.DataFrame) -> None:

    set_style()
    srcs = [s for s in ["assemblee", "senat", "uk_commons", "us_congress", "italia"] if s in set(sh[C.SOURCE])]
    fig, axes = plt.subplots(len(srcs), 1, figsize=(13, 3.1 * len(srcs)), sharex=True)
    for ax, src in zip(np.atleast_1d(axes), srcs):
        w = sh[sh[C.SOURCE] == src].pivot(index="year", columns="theme", values="share_pct").reindex(columns=ORDER).fillna(0)
        ax.stackplot(w.index + 0.5, w.T.values, colors=THEME_COLORS, alpha=0.9, linewidth=0)
        ax.set_ylim(0, 100)
        ax.set_xlim(sh["year"].min(), sh["year"].max() + 1)
        ax.set_ylabel(f"{C.PARLIAMENT_LABELS[src]}\n% of themed speeches", fontsize=8.5)
        mine = ev[(ev["chambers"] == "all") | ev["chambers"].str.contains(src)]
        for i, (_, e) in enumerate(mine.iterrows()):
            if w.index.min() <= e["x"] <= w.index.max() + 1:
                ax.axvline(e["x"], color="black", linewidth=0.7, alpha=0.6)
                ax.text(e["x"] + 0.08, 97 - (i % 4) * 7, e["label"], fontsize=6.8, va="top",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in THEME_COLORS]
    fig.legend(handles, ORDER, loc="lower center", ncol=5, fontsize=8, frameon=False)
    finish(fig, "What parliaments talk about: share of each theme per year",
           "dominant theme of each speech (organisers' dictionary, FR / EN / IT terms); 15 % random sample", bottom=0.6)
    fig.savefig(OUT / "09_theme_share.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = cached_sample()
    df["year"] = parse_dates(df).dt.year
    sh = theme_shares(df)
    ev = events_table()
    sh.to_csv(OUT / "09_theme_share.csv", index=False)
    ev.to_csv(OUT / "10_theme_events.csv", index=False)
    figure(sh, ev)
    top = sh.loc[sh.groupby([C.SOURCE, "year"])["share_pct"].idxmax()]
    print("[t1 themes] most discussed theme per chamber, last years:")
    print(top.groupby(C.SOURCE).tail(3)[[C.SOURCE, "year", "theme", "share_pct"]].round(1).to_string(index=False))
    print(f"[t1 themes] -> {OUT}")

if __name__ == "__main__":
    run()

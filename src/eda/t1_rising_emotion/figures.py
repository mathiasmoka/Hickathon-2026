"""Track 1 descriptive figures: theme trends, events, elections."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ...common import config as C
from ...common.loader import parse_dates
from ...common.plotting import INK, finish, label, parliaments
from ...common.stats import reliable

EVENTS = {
    "2001-09-11": "9/11", "2003-03-20": "Iraq war", "2008-09-15": "Lehman", "2015-11-13": "Paris attacks",
    "2016-06-23": "Brexit vote", "2020-03-11": "COVID-19", "2022-02-24": "Ukraine", "2022-11-30": "ChatGPT",
}


ELECTIONS = {   # national elections (FR: presidential + legislative; UK: general; US: federal; IT: general)
    "assemblee": ["2007-05-06", "2007-06-17", "2012-05-06", "2012-06-17", "2017-05-07", "2017-06-18",
                  "2022-04-24", "2022-06-19", "2024-07-07"],
    "senat": ["1997-06-01", "2002-05-05", "2007-05-06", "2012-05-06", "2017-05-07", "2022-04-24"],
    "uk_commons": ["1992-04-09", "1997-05-01", "2001-06-07", "2005-05-05", "2010-05-06", "2015-05-07",
                   "2017-06-08", "2019-12-12"],
    "us_congress": [f"{y}-11-{d:02d}" for y, d in [(1994, 8), (1996, 5), (1998, 3), (2000, 7), (2002, 5),
                    (2004, 2), (2006, 7), (2008, 4), (2010, 2), (2012, 6), (2014, 4), (2016, 8),
                    (2018, 6), (2020, 3), (2022, 8), (2024, 5)]],
    "italia": ["2006-04-09", "2008-04-13", "2013-02-24", "2018-03-04", "2022-09-25"],
}


def fig_theme_trends(df: pd.DataFrame, theme_counts: pd.DataFrame, min_year_count: int = 150):
    year = parse_dates(df).dt.year
    has = (theme_counts >= 2)
    n = df.groupby([df[C.SOURCE], year]).size()
    share = has.groupby([df[C.SOURCE], year]).mean().mul(100)[n >= min_year_count]
    themes = list(theme_counts.columns)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), sharex=True)
    for ax, t in zip(axes.ravel(), themes):
        for p in parliaments(df):
            if p in share.index.get_level_values(0):
                s = share.loc[p, t]
                ax.plot(s.index, s.values, color=C.PALETTE[p], linewidth=1.6, label=label(p))
        ax.set_title(t.removeprefix("theme_").replace("_", " "), fontsize=9.5)
    axes[0, 0].set_ylabel("% of speeches")
    axes[1, 0].set_ylabel("% of speeches")
    axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8.5)
    finish(fig, "Themes over time", "% of speeches with ≥ 2 terms of the theme, per year (each panel has its own scale)")
    for ax in axes.ravel():
        ax.tick_params(labelsize=8)
    return fig, "Agenda shifts (e.g. health in 2020) change what emotion is measured on: compare emotion within theme.", share.unstack(0).round(2)


def fig_events(df: pd.DataFrame, min_month_count: int = 30):
    sub = reliable(df)
    month = parse_dates(sub).dt.to_period("M").dt.to_timestamp()
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True)
    tables = {}
    for ax, (axis, (L, _)) in zip(axes, C.AXES.items()):
        col = f"nrc_{L}_mean"
        dev = sub[col] - sub.groupby(C.SOURCE)[col].transform("mean")
        g = dev.groupby([sub[C.SOURCE], month])
        m = g.mean()[g.size() >= min_month_count]
        for p in parliaments(sub):
            if p in m.index.get_level_values(0):
                s = m.loc[p].rolling(3, min_periods=2).mean()
                ax.plot(s.index, s.values * 1000, color=C.PALETTE[p], linewidth=1.5, label=label(p))
        ax.axhline(0, color=INK["axis"], linewidth=1)
        ax.set_ylabel(f"{axis} vs chamber mean\n(×10⁻³, 3-month avg)")
        tables[axis] = m.unstack(0)
    for date, name in EVENTS.items():
        for ax in axes:
            ax.axvline(pd.Timestamp(date), color=INK["muted"], linewidth=0.8)
        axes[0].text(pd.Timestamp(date), axes[0].get_ylim()[1], f" {name}", rotation=90, va="top",
                     fontsize=8, color=INK["secondary"])
    axes[0].legend(ncol=5, loc="lower left", fontsize=8.5)
    finish(fig, "Lexicon emotion around major events", "Monthly mean of raw NRC scores (speeches with ≥ 10 rated words)")
    return fig, "Look for synchronised dips in valence / peaks in arousal at shared shocks (COVID-19, Ukraine).", pd.concat(tables, axis=1).round(5)


def fig_elections(df: pd.DataFrame, window: int = 24):
    sub = reliable(df).copy()
    date = parse_dates(sub)
    months_to = pd.Series(np.nan, index=sub.index)
    for p, days in ELECTIONS.items():
        mask = (sub[C.SOURCE] == p).to_numpy()
        if not mask.any():
            continue
        e = np.array(pd.to_datetime(days).values)
        d = date[mask].to_numpy()
        nxt = np.searchsorted(e, d)          # index of the next election
        ok = nxt < len(e)
        gap = np.full(mask.sum(), np.nan)
        gap[ok] = (e[nxt[ok]] - d[ok]) / np.timedelta64(30, "D")
        months_to[mask] = gap
    sub["months_to"] = np.floor(months_to)
    sub = sub[sub["months_to"].between(0, window - 1)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    tables = {}
    for ax, (axis, (L, _)) in zip(axes, C.AXES.items()):
        col = f"nrc_{L}_mean"
        # deviation from the chamber-year mean removes long-run trends
        dev = sub[col] - sub.groupby([C.SOURCE, date.loc[sub.index].dt.year])[col].transform("mean")
        g = dev.groupby([sub[C.SOURCE], sub["months_to"]])
        m = g.mean()[g.size() >= 25] * 1000
        for p in parliaments(sub):
            if p in m.index.get_level_values(0):
                s = m.loc[p].rolling(3, center=True, min_periods=2).mean()
                ax.plot(s.index, s.values, color=C.PALETTE[p], linewidth=1.6, label=label(p))
        ax.axhline(0, color=INK["axis"], linewidth=1)
        ax.invert_xaxis()
        ax.set_xlabel("months before the next national election")
        ax.set_title(f"{axis.capitalize()} (×10⁻³ vs chamber-year mean)")
        tables[axis] = m.unstack(0)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5)
    finish(fig, "Does emotion rise as elections approach?", "Event study, raw NRC scores, 3-month moving average")
    return (fig, "Read right to left: the campaign is at 0. A rise in arousal close to 0 would support the "
                 "'campaign mode' hypothesis. Parliaments rarely sit during campaigns, so the last months are thin.",
            pd.concat(tables, axis=1).round(2))

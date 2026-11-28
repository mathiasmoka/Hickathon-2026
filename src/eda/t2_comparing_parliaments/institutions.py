"""Within-country comparison of institutions (language held constant), controlling for structural confounders.

    python -m src.eda.t2_comparing_parliaments.institutions      # -> reports/eda/t2/16_* , 17_*

Pairs (same language, same lexicon, same transcription pipeline):
    France   Assemblée nationale (577 seats)  vs  Sénat (348 seats)
    US       House of Representatives (435)   vs  Senate (100)    split from the US Congress source by the speech's
             form of address ("Mr. Speaker", "the gentleman from ..." -> House; "Mr. President", "Senator" -> Senate;
             ambiguous speeches are dropped)

A raw gap between two chambers mixes three structural confounders with genuine style:
    1. topics: each chamber debates a different mix of themes          -> dominant-theme fixed effects
    2. formats: questions to the government, amendment debates, short
       procedural interjections, tributes ... have their own tone      -> debate-format fixed effects + length bins
    3. hemicycle size and attendance: applause and interruptions are
       audience reactions, so a larger chamber produces more of them    -> reaction rates also expressed per 100 seats
       mechanically                                                       (attendance is not recorded: see limits)
Year fixed effects absorb common shocks. Estimated by OLS with HC1 standard errors (src/common/stats.ols), adding
controls step by step so the reader sees how much of the raw gap each confounder explains.

Outputs in reports/eda/t2/:
    16_institutions.csv        pair, metric, spec (raw / +themes / +format / +all), gap (second - first), 95 % CI
    17_reactions_per_seat.csv  reaction rates per speech and per 100 seats
    16_institutions.png        gap by specification, per pair and metric
    institutions.json          the same for the web page
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import config as C
from src.common.loader import cached_sample, lexicon_hits, parse_dates
from src.common.plotting import INK, finish, set_style
from src.common.stats import dummies, ols

OUT = C.REPORTS_DIR / "eda" / "t2"
SEATS = {"assemblee": 577, "senat": 348, "us_house": 435, "us_senate": 100}
LABELS = {"assemblee": "Assemblée nationale", "senat": "Sénat", "us_house": "US House", "us_senate": "US Senate"}
PAIRS = {"France": ("assemblee", "senat"), "United States": ("us_house", "us_senate")}
METRICS = {"valence": "valence (NRC, 0-1)", "arousal": "arousal (NRC, 0-1)",
           "exclamation": "% of speeches with an exclamation mark",
           "interruption": "% of speeches with an interruption cue", "applause": "% of speeches with an applause cue"}
REACTIONS = ["interruption", "applause"]
SPECS = {"raw": [], "+ themes": ["theme"], "+ format & length": ["format", "len_bin"],
         "+ all (themes, format, length, year)": ["theme", "format", "len_bin", "year"]}
MIN_HITS = 10

HOUSE = r"\b(?:Mr|Madam|Mrs|Ms)\.? Speaker\b|\bgentle(?:man|woman|lady) from\b|\bSpeaker pro tempore\b|\bthe House\b"
SENATE = r"\b(?:Mr|Madam|Mrs|Ms)\.? President\b|\bSenator\b|\bthe Senate\b|\bthe Chair recognizes\b"
FR_QUESTION = r"(?:monsieur|madame) (?:le |la )?(?:premier |première )?(?:ministre|secrétaire d'[ée]tat)"
TRIBUTE = r"\b(?:honor|honoring|tribute|recognize|congratulat\w*|remembering|life of|celebrat\w*)"


def split_us(df: pd.DataFrame) -> pd.Series:
    head = df[C.TEXT].fillna("").str[:600]
    h, s = head.str.contains(HOUSE, regex=True), head.str.contains(SENATE, regex=True)
    return pd.Series(np.select([h & ~s, s & ~h], ["us_house", "us_senate"], ""), index=df.index)


def debate_format(df: pd.DataFrame) -> pd.Series:
    """Coarse debate format from the text (a proxy: the records carry no sitting type)."""
    t = df[C.TEXT].fillna("").str.lower()
    n = df["n_words"]
    fr = df["chamber"].isin(["assemblee", "senat"])
    return pd.Series(np.select(
        [n < 25,
         fr & t.str.contains(FR_QUESTION, regex=True) & t.str.contains(r"\?"),
         t.str.contains(r"\bamendements?\b|\bamendments?\b", regex=True),
         ~fr & t.str.contains(TRIBUTE, regex=True)],
        ["short interjection / procedure", "question to the government", "amendment debate", "tribute / recognition"],
        "general debate"), index=df.index)


def prepare() -> pd.DataFrame:
    from src.eda.t1_rising_emotion.theme_share import counter

    df = cached_sample()
    df = df[df[C.SOURCE].isin(["assemblee", "senat", "us_congress"])].copy()
    df["chamber"] = df[C.SOURCE]
    us = df[C.SOURCE] == "us_congress"
    df.loc[us, "chamber"] = split_us(df[us])
    df = df[df["chamber"] != ""]
    df["year"] = parse_dates(df).dt.year
    df["n_words"] = np.expm1(df["log_n_words"].astype(float))
    df["len_bin"] = pd.cut(df["n_words"], [0, 25, 60, 150, 400, 1e9], labels=["<25", "25-60", "60-150", "150-400", "400+"]).astype(str)
    df["format"] = debate_format(df)
    df["theme"] = counter().dominant(df[C.TEXT].fillna(""))
    df["valence"] = df["nrc_V_mean"].where(lexicon_hits(df) >= MIN_HITS)
    df["arousal"] = df["nrc_A_mean"].where(lexicon_hits(df) >= MIN_HITS)
    df["exclamation"] = 100 * (df["exclamation_present"] > 0)
    df["interruption"] = 100 * ((df["interruption_cue_present"] > 0) | (df["native_interruption_cue"] > 0))
    df["applause"] = 100 * (df["native_applause_cue"] > 0)
    return df


def gaps(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for country, (a, b) in PAIRS.items():
        d = df[df["chamber"].isin([a, b])]
        years = sorted(set(d.loc[d["chamber"] == a, "year"]) & set(d.loc[d["chamber"] == b, "year"]))
        d = d[d["year"].isin(years)]
        for m in METRICS:
            dd = d.dropna(subset=[m])
            if dd["chamber"].nunique() < 2:
                continue
            for spec, ctrl in SPECS.items():
                X = pd.DataFrame({"second": (dd["chamber"] == b).astype(float)}, index=dd.index)
                for c in ctrl:
                    X = X.join(dummies(dd[c], prefix=c))
                r = ols(dd[m].astype(float), X).loc["second"]
                rows.append({"country": country, "first": a, "second": b, "metric": m, "spec": spec,
                             "gap": r["coef"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "n": int(r["n"]),
                             "mean_first": dd.loc[dd["chamber"] == a, m].mean(),
                             "mean_second": dd.loc[dd["chamber"] == b, m].mean(),
                             "years": f"{min(years)}-{max(years)}"})
    return pd.DataFrame(rows)


def reactions_per_seat(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ch, g in df.groupby("chamber"):
        for m in REACTIONS:
            rate = g[m].mean()
            rows.append({"chamber": ch, "metric": m, "seats": SEATS[ch], "pct_speeches": rate,
                         "per_100_seats": rate / SEATS[ch] * 100, "n": len(g)})
    return pd.DataFrame(rows)


def formats_mix(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for col in ("format", "theme"):
        t = (df.groupby("chamber")[col].value_counts(normalize=True) * 100).rename("pct").reset_index()
        out.append(t.rename(columns={col: "category"}).assign(dimension=col))
    return pd.concat(out)


def figure(g: pd.DataFrame) -> None:
    set_style()
    mets = list(METRICS)
    fig, axes = plt.subplots(len(PAIRS), len(mets), figsize=(17, 6.2))
    specs = list(SPECS)
    for i, country in enumerate(PAIRS):
        for j, m in enumerate(mets):
            ax = axes[i, j]
            d = g[(g["country"] == country) & (g["metric"] == m)].set_index("spec").reindex(specs)
            y = np.arange(len(specs))
            ax.errorbar(d["gap"], y, xerr=[d["gap"] - d["ci_low"], d["ci_high"] - d["gap"]], fmt="o", color=INK["primary"])
            ax.axvline(0, color=INK["axis"], linewidth=1)
            ax.set_yticks(y, specs if j == 0 else [""] * len(specs), fontsize=8)
            ax.invert_yaxis()
            if i == 0:
                ax.set_title(m, fontsize=10)
        a, b = PAIRS[country]
        axes[i, 0].set_ylabel(f"{LABELS[b]} − {LABELS[a]}", fontsize=9)
    finish(fig, "Same language, different institutions: how much of the gap is structure?",
           "gap of the second chamber vs the first, raw then with theme, format / length and year fixed effects (OLS, HC1 95 % CI)")
    fig.savefig(OUT / "16_institutions.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = prepare()
    print("[t2 inst] speeches per chamber: " + ", ".join(f"{k} {v:,}" for k, v in df["chamber"].value_counts().items()))
    g = gaps(df)
    seats = reactions_per_seat(df)
    mix = formats_mix(df)
    g.to_csv(OUT / "16_institutions.csv", index=False)
    seats.to_csv(OUT / "17_reactions_per_seat.csv", index=False)
    mix.to_csv(OUT / "17_institutions_mix.csv", index=False)
    figure(g)
    (OUT / "institutions.json").write_text(json.dumps({
        "pairs": PAIRS, "labels": LABELS, "seats": SEATS, "metrics": METRICS, "specs": list(SPECS),
        "gaps": g.to_dict(orient="records"), "per_seat": seats.to_dict(orient="records"),
        "mix": mix.to_dict(orient="records"),
        "counts": df["chamber"].value_counts().to_dict()}, default=float))
    print(g[g["spec"].isin(["raw", "+ all (themes, format, length, year)"])][["country", "metric", "spec", "gap", "ci_low", "ci_high"]].round(4).to_string(index=False))
    print(seats.round(4).to_string(index=False))
    print(f"[t2 inst] -> {OUT}")


if __name__ == "__main__":
    run()

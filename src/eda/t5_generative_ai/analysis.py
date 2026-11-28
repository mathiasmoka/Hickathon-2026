"""Track 5: Has the spread of generative AI had an impact? How to detect AI-written discourse?

No speech is labelled as AI-written, so every test looks for population-level traces, and every test
has a control (placebo dates, a comparison group or a held-out split) so that an ordinary change is not
read as AI. One report, three parts:

Part A, first analysis, on the 15 % EDA sample (figure 01; the style and placebo tests are in part B, on all speeches)
    01 Excess words    frequency of a fixed list of LLM-typical words (includes the UK Commons)

Part B, extended study, on ALL speeches since 2010 of the chambers that cover the post-ChatGPT period
(Assemblée nationale, Sénat, US Congress; train + test, cached in artifacts/t5_recent_v2.parquet;
the UK series ends in 2019 and Italy in 2022) (figures 02-13)
    02 Coverage          speeches per quarter: who can answer?
    03 Writing indicators length-controlled style indicators before / after Nov 2022
    04-05 Placebo        writing indicators AND emotion change at Nov 2022 vs placebo dates
    06 Discriminability  can a style-only classifier tell post-ChatGPT speeches from earlier ones,
                         better than at placebo breaks? (AUC)
    07-10 LLM vocabulary (vocabulary.py) marker index (templates once), marker words one by one,
                         marker set vs its linear trend (z-scores, placebo), word discovery on TRAIN
                         replicated on TEST (lower-case vocabulary: no names)
    11 LLM-style index   share of speeches above the 2019-2021 99th percentile of marker density
    12 Diff-in-diff      prepared (long) vs spontaneous (short) speeches
    13 US genre          written tributes vs other speeches, templates counted once

Part C, robustness (figures 14-21; extended.py)
    14-15 Event study, US genre slope     17 False positives on UK Commons / Italy (fake release dates)
    16 Power: injected AI vocabulary      18-21 Excess scatter, sentence patterns, homogeneity, themes

The speech-level detector (perplexity + classifier trained on LLM paraphrases) has its own report,
reports/t5_detector/, built by src/t5_llm_detector/llm.py.

References: Kobak et al. (2025, Science Advances) excess vocabulary; Liang et al. (2024, ICML); Yakura et al.
(2024, arXiv 2409.01754) ChatGPT words in spoken language; Juzek & Ward (2025, COLING).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ...common import config as C
from ...common.context import Context
from ...common.loader import find_file, numeric_columns, parse_dates
from ...common.plotting import INK, end_labels, finish, label, parliaments
from ...common.report import Report
from . import figures as F
from . import vocabulary as V

CHATGPT = pd.Timestamp("2022-11-30")
WINDOW_MONTHS = 18
RECENT_SOURCES = ["assemblee", "senat", "us_congress"]
LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en"}
LANG_LABEL = {"en": "English (US Congress)", "fr": "French (Assemblée + Sénat)"}
RELEASES = {"ChatGPT": "2022-11-30", "GPT-4": "2023-03-14", "GPT-4o": "2024-05-13"}
BASELINE = (2015, 2022)            # years of the pre-ChatGPT trend
PLACEBO = ((2012, 2017), (2018, 2019))   # fake break: baseline, then target years
MIN_SPEECHES_YEAR = 1000
# Part A: fixed word list of the first analysis (plain words; part B uses vocabulary.MARKERS)
SAMPLE_MARKERS = {
    "en": ["delve", "delves", "delving", "crucial", "pivotal", "underscore", "underscores", "underscoring",
           "multifaceted", "tapestry", "testament", "realm", "landscape", "foster", "fostering", "navigate",
           "navigating", "intricate", "meticulous", "commendable", "showcase", "showcasing", "notably",
           "furthermore", "moreover", "comprehensive", "robust", "leverage", "seamless", "embark",
           "unwavering", "invaluable", "holistic", "nuanced"],
    "fr": ["crucial", "cruciale", "cruciaux", "primordial", "primordiale", "par ailleurs", "en outre",
           "favoriser", "souligner", "incontournable", "pérenne", "levier", "leviers", "multiforme",
           "approfondir", "inestimable", "indéfectible", "naviguer", "holistique", "robuste", "synergie"],
}
# style-only features for the discriminability test: no topic (GloVe, themes) and no lexicon emotion
STYLE_PREFIXES = ("mean_word", "std_word", "median_word", "max_word", "mean_words", "std_words", "type_token",
                  "hapax", "uppercase", "numeric_token", "question", "exclamation", "ellipsis", "period",
                  "comma", "semicolon", "colon", "dash", "quotation", "parenthesis", "repeated_punctuation",
                  "negation_word", "native_", "en_")


# ============================ Part A: first analysis (15 % EDA sample) ===
def _post_chatgpt_sources(df: pd.DataFrame) -> list[str]:
    date = pd.to_datetime(df[C.DATE], errors="coerce")
    return [p for p in parliaments(df) if (date[df[C.SOURCE] == p] >= CHATGPT + pd.DateOffset(months=6)).sum() > 200]


def placebo_plot(res: pd.DataFrame, title: str, subtitle: str):
    """One row per chamber x feature: box of the placebo changes, diamond = change at ChatGPT, p on the right."""
    keys = list(res[["source", "feature"]].drop_duplicates().itertuples(index=False, name=None))
    fig, ax = plt.subplots(figsize=(11, 0.36 * len(keys) + 2))
    rng = np.random.default_rng(0)
    summary = []
    prev = None
    for i, (p, f) in enumerate(keys):
        if prev is not None and p != prev:
            ax.axhline(i - 0.5, color=INK["grid"], linewidth=0.8)
        prev = p
        s = res[(res.source == p) & (res.feature == f)]
        plac, act = s[~s.actual]["delta"].to_numpy(), s[s.actual]["delta"]
        if len(plac):
            ax.boxplot(plac, positions=[i], orientation="horizontal", widths=0.55, whis=(5, 95), showfliers=False,
                       patch_artist=True, boxprops={"facecolor": INK["grid"], "edgecolor": INK["axis"], "linewidth": 0.8},
                       medianprops={"color": INK["muted"], "linewidth": 1}, whiskerprops={"color": INK["axis"]},
                       capprops={"color": INK["axis"]})
            ax.scatter(plac, i + rng.uniform(-0.18, 0.18, len(plac)), s=5, color=INK["muted"], alpha=0.35,
                       linewidths=0, zorder=2)
        if len(act):
            pval = (np.abs(plac) >= abs(act.iloc[0])).mean()
            ax.scatter(act, [i], s=70, marker="D", color=C.PALETTE[p], edgecolor=INK["primary"] if pval < 0.05 else
                       INK["surface"], linewidth=1.2, zorder=4)
            ax.annotate(f"p = {pval:.2f}", (1, i), xycoords=("axes fraction", "data"), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8,
                        color=INK["primary"] if pval < 0.05 else INK["muted"],
                        fontweight="bold" if pval < 0.05 else "normal", annotation_clip=False)
            summary.append({"source": p, "feature": f, "delta at ChatGPT": act.iloc[0], "placebo p": pval,
                            "n placebo dates": len(plac)})
    ax.axvline(0, color=INK["axis"], linewidth=1)
    ax.set_yticks(range(len(keys)), [f"{label(p)} · {f}" for p, f in keys], fontsize=8.5)
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"change in mean z-score, {WINDOW_MONTHS} months after vs before the break")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=INK["grid"], edgecolor=INK["axis"],
                             label="placebo dates (box: IQR, whiskers: 5–95 %)"),
               plt.Line2D([], [], marker="D", linestyle="", color=INK["secondary"], label="break at ChatGPT"),
               plt.Line2D([], [], marker="D", linestyle="", color=INK["secondary"], markeredgecolor=INK["primary"],
                          label="… outside the placebo range (p < 0.05, bold)")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.75 / (fig.get_figheight() - 1.5)),
              ncol=3, fontsize=8)
    finish(fig, title, subtitle)
    return fig, pd.DataFrame(summary).round(3)


def marker_counts_sample(df: pd.DataFrame) -> pd.DataFrame:
    """Per speech: number of LLM-marker words of its language, and word count."""
    out = []
    for lang, words in SAMPLE_MARKERS.items():
        srcs = [p for p, lg in LANG.items() if lg == lang]
        sub = df[df[C.SOURCE].isin(srcs)]
        vec = CountVectorizer(vocabulary=sorted(set(words)), ngram_range=(1, 2), lowercase=True,
                              token_pattern=r"(?u)\b\w+\b")
        M = vec.transform(sub[C.TEXT].fillna(""))
        counts = pd.DataFrame.sparse.from_spmatrix(M, index=sub.index, columns=vec.get_feature_names_out())
        out.append(counts.sparse.to_dense().assign(_words=np.expm1(sub["log_n_words"]).to_numpy()))
    return pd.concat(out).fillna(0)


def fig_excess_vocabulary(df: pd.DataFrame):
    """Part A: frequency of a fixed list of LLM-typical words, per half-year, on the 15 % EDA sample."""
    counts = marker_counts_sample(df)
    d = df.loc[counts.index]
    date = pd.to_datetime(d[C.DATE], errors="coerce")
    half = date.dt.year + (date.dt.month > 6) * 0.5
    total = counts.drop(columns="_words").sum(axis=1)
    g = pd.DataFrame({"m": total, "w": counts["_words"], "src": d[C.SOURCE], "t": half}).query("t >= 2010")
    agg = g.groupby(["src", "t"]).sum()
    rate = (agg["m"] / agg["w"] * 10_000)[agg["w"] > 20_000]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ends = []
    for p in parliaments(d):
        if p in rate.index.get_level_values(0):
            s = rate.loc[p]
            ax.plot(s.index, s.values, color=C.PALETTE[p], linewidth=2)
            ends.append((s.index[-1], s.values[-1], f"{label(p)} ({LANG[p].upper()} list)", C.PALETTE[p]))
    release_marks(ax)
    end_labels(ax, ends)
    ax.set_ylabel("LLM-marker words per 10,000 words")
    ax.set_xlabel("half-year")
    finish(fig, "Excess vocabulary: are 'LLM words' rising?",
            "Frequency of words over-used by large language models (lists in the data table), per half-year")
    # per-word before / after table
    pre = (date >= "2019-01-01") & (date < CHATGPT)
    post = date >= "2023-01-01"
    rows = []
    for lang in SAMPLE_MARKERS:
        mask = d[C.SOURCE].map(LANG).eq(lang)
        for w in SAMPLE_MARKERS[lang]:
            if w in counts:
                a = counts.loc[mask & pre, w].sum() / max(counts.loc[mask & pre, "_words"].sum(), 1) * 1e5
                b = counts.loc[mask & post, w].sum() / max(counts.loc[mask & post, "_words"].sum(), 1) * 1e5
                rows.append({"lang": lang, "word": w, "per 100k words 2019–22": round(a, 2),
                             "per 100k words 2023+": round(b, 2), "ratio": round(b / a, 2) if a > 0 else np.nan})
    table = pd.DataFrame(rows).sort_values(["lang", "ratio"], ascending=[True, False])
    return (fig, "Method of Kobak et al. (2024): a sudden, broad rise of these words after late 2022, not seen before, "
                 "would be a population-level trace of AI-assisted drafting. The table ranks words by post/pre ratio. "
                 "Check each top word in context: some rises are driven by events (e.g. 'unwavering support' in the "
                 "2023–24 US debates on Israel and Ukraine), not by LLMs.",
            table)


# ================================ Part B: extended study (all recent speeches) ===
# ---------------------------------------------------------------- data ---
def load_recent(data_dir: Path = C.DATA_DIR, since: str = "2010-01-01") -> pd.DataFrame:
    """All train + test speeches of the chambers covering the post-ChatGPT period, since `since` (cached)."""
    cache = C.ARTIFACTS_DIR / "t5_recent_v2.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    parts = []
    for prefix in ("x_train", "x_test"):
        path = find_file(prefix, data_dir)
        for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
            keep = chunk[C.SOURCE].isin(RECENT_SOURCES) & (chunk[C.DATE].astype(str) >= since)
            if keep.any():
                c = chunk[keep].assign(split=prefix.removeprefix("x_"))
                floats = c.select_dtypes("float64").columns
                parts.append(c.astype({col: np.float32 for col in floats}))
    df = pd.concat(parts, ignore_index=True)
    df["_date"] = parse_dates(df)
    df = df[df["_date"].notna()].reset_index(drop=True)
    C.ARTIFACTS_DIR.mkdir(exist_ok=True)
    df.to_parquet(cache, index=False)
    print(f"[t5] {len(df):,} speeches since {since} cached in {cache}")
    return df


def _words(df: pd.DataFrame) -> np.ndarray:
    return np.expm1(df["log_n_words"].to_numpy(np.float64))


# ------------------------------------------------------------ 0. coverage ---
def fig_coverage(df: pd.DataFrame):
    q = df["_date"].dt.to_period("Q").dt.to_timestamp()
    counts = df.groupby([C.SOURCE, q]).size().unstack(0)
    counts = counts[counts.index >= "2015-01-01"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ends = []
    for p in [p for p in RECENT_SOURCES if p in counts]:
        s = counts[p].dropna()
        ax.plot(s.index, s.values, color=C.PALETTE[p], linewidth=1.8)
        ends.append((s.index[-1], s.values[-1], label(p), C.PALETTE[p]))
    ax.set_ylim(bottom=0)
    release_marks(ax, dates=True)
    end_labels(ax, ends)
    ax.set_ylabel("speeches per quarter (train + test)")
    post = (df["_date"] >= CHATGPT).groupby(df[C.SOURCE]).sum()
    finish(fig, "Who can answer the question?",
           "All speeches of the chambers that continue after ChatGPT (UK ends in 2019, Italy in 2022)")
    return (fig, "Post-ChatGPT speeches: " + ", ".join(f"{label(p)} {int(post.get(p, 0)):,}" for p in RECENT_SOURCES)
            + ". Dips are recesses and elections.", counts)


# ------------------------------------------------------- 2. placebo test ---
def placebo_test(df: pd.DataFrame, features: list[str], words=(50, 300)) -> pd.DataFrame:
    w = _words(df)
    sub = df[(w >= words[0]) & (w <= words[1])]
    breaks = list(pd.date_range("2012-01-01", "2021-01-01", freq="QS")) + [CHATGPT]
    win = pd.DateOffset(months=WINDOW_MONTHS)
    rows = []
    for p in RECENT_SOURCES:
        m = (sub[C.SOURCE] == p).to_numpy()
        d = sub.loc[m, "_date"]
        for f in features:
            z = (sub.loc[m, f] - sub.loc[m, f].mean()) / sub.loc[m, f].std()
            for b in breaks:
                before, after = z[(d >= b - win) & (d < b)], z[(d >= b) & (d < b + win)]
                if len(before) > 100 and len(after) > 100:
                    rows.append({"source": p, "feature": f, "break": b, "actual": b == CHATGPT,
                                 "delta": after.mean() - before.mean()})
    return pd.DataFrame(rows)


def fig_placebo(res: pd.DataFrame, title: str, subtitle: str):
    fig, table = placebo_plot(res, title, subtitle)
    return (fig, "A diamond inside the grey box is an ordinary fluctuation; beyond the whiskers (placebo p < 0.05) it is "
                 "an unusual change. Confounder: a new Assemblée legislature started in June 2022 (new members), "
                 "so a break only there is not evidence of AI. Look for changes shared by several chambers.", table)


# ------------------------------------------------- 3. discriminability ---
def discriminability(df: pd.DataFrame, words=(50, 300), max_rows: int = 12_000, seed: int = 0) -> pd.DataFrame:
    """Cross-validated AUC of a style-only classifier: speeches after vs before each break."""
    w = _words(df)
    sub = df[(w >= words[0]) & (w <= words[1])]
    feats = [c for c in numeric_columns(sub) if c.startswith(STYLE_PREFIXES) and sub[c].std() > 0]
    breaks = list(pd.date_range("2013-01-01", "2021-01-01", freq="6MS")) + [CHATGPT]
    win = pd.DateOffset(months=WINDOW_MONTHS)
    rng = np.random.default_rng(seed)
    rows = []
    for p in RECENT_SOURCES:
        s = sub[sub[C.SOURCE] == p]
        for b in breaks:
            before = s[(s["_date"] >= b - win) & (s["_date"] < b)]
            after = s[(s["_date"] >= b) & (s["_date"] < b + win)]
            if len(before) < 300 or len(after) < 300:
                continue
            n = min(len(before), len(after), max_rows // 2)
            pick = pd.concat([before.iloc[rng.permutation(len(before))[:n]], after.iloc[rng.permutation(len(after))[:n]]])
            X = pick[feats].fillna(0).to_numpy(np.float64)
            y = np.r_[np.zeros(n), np.ones(n)]
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))
            auc = cross_val_score(model, X, y, cv=3, scoring="roc_auc").mean()
            rows.append({"source": p, "break": b, "actual": b == CHATGPT, "auc": auc, "n": 2 * n})
    out = pd.DataFrame(rows)
    out.attrs["n_features"] = len(feats)
    return out


def fig_discriminability(res: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4))
    summary = []
    for p in RECENT_SOURCES:
        s = res[res.source == p].sort_values("break")
        if s.empty:
            continue
        plac = s[~s.actual]
        ax.plot(plac["break"], plac["auc"], color=C.PALETTE[p], linewidth=1.4, marker="o", markersize=3,
                label=f"{label(p)} (placebo breaks)")
        act = s[s.actual]
        if len(act):
            ax.scatter(act["break"], act["auc"], s=120, marker="*", color=C.PALETTE[p], edgecolor=INK["primary"],
                       linewidth=0.8, zorder=4)
            summary.append({"source": p, "AUC at ChatGPT": act["auc"].iloc[0],
                            "placebo AUC median": plac["auc"].median(), "placebo AUC max": plac["auc"].max(),
                            "placebo p": (plac["auc"] >= act["auc"].iloc[0]).mean()})
    ax.axhline(0.5, color=INK["axis"], linewidth=1)
    release_marks(ax, dates=True)
    ax.set_ylabel("cross-validated AUC (0.5 = indistinguishable)")
    ax.set_xlabel("break date (window: 18 months before vs after)")
    ax.legend(loc="upper left", fontsize=8.5)
    finish(fig, "Can style alone tell 'after' from 'before'?",
           f"Logistic regression on {res.attrs.get('n_features', '?')} style features (no topic, no lexicon); stars = break at ChatGPT")
    return (fig, "Style always drifts a little (AUC > 0.5 at every date). Only a star clearly above its chamber's line "
                 "would mean an unusual style change after ChatGPT.", pd.DataFrame(summary).round(3))


# ------------------------------------------------ 4. LLM vocabulary ---
def _half(dates: pd.Series) -> pd.Series:
    return dates.dt.year + (dates.dt.month > 6) * 0.5


POST_BAND = "#efeee9"   # warm, recessive shade for "after ChatGPT"


def _x(date: pd.Timestamp, dates: bool):
    return date if dates else date.year + (date.dayofyear - 1) / 365.25


def release_marks(ax, dates: bool = False, labels: bool = True) -> None:
    """Shade the post-ChatGPT period and tick the later releases (call after plotting: uses the x-limits).

    `dates=True` for datetime x-axes, else the axis is in decimal years. Labels sit vertically along each
    release line, at the top, so they never collide with each other or with the curves' legend.
    """
    lo, hi = ax.get_xlim()
    num = (lambda d: float(ax.convert_xunits(d))) if dates else (lambda d: _x(d, False))
    ax.axvspan(num(CHATGPT), hi, color=POST_BAND, zorder=0, linewidth=0)
    for name, d in RELEASES.items():
        x = num(pd.Timestamp(d))
        first = name == "ChatGPT"
        ax.axvline(x, color=INK["secondary"] if first else INK["axis"], linewidth=0.9 if first else 0.7,
                   linestyle="-" if first else (0, (2, 2)), zorder=1)
        if labels:
            ax.text(x, 0.98, f"{name} ", transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="top",
                    fontsize=7.5, color=INK["secondary"])
    ax.set_xlim(lo, hi)


def _release_lines(ax, label_top: bool = True) -> None:   # kept name for older callers
    release_marks(ax, labels=label_top)


def fig_marker_index(df: pd.DataFrame, mt: pd.DataFrame):
    """Marker rate per half-year, indexed to its 2016-2021 mean (= 100), all speeches and templates once."""
    fig, ax = plt.subplots(figsize=(11, 4.4))
    t = _half(df["_date"])
    tables, ends = {}, []
    for p in RECENT_SOURCES:
        m = (df[C.SOURCE] == p).to_numpy()
        for variant, mask, style in (("all speeches", m, "-"), ("templates once", m & mt["first_of_template"].to_numpy(), "--")):
            g = pd.DataFrame({"m": mt.loc[mask, "n_markers"], "w": mt.loc[mask, "n_words"], "t": t[mask]}).groupby("t").agg(
                m=("m", "sum"), w=("w", "sum"), n=("m", "size"))
            g = g[(g["n"] >= 400) & (g.index >= 2015)]
            rate = g["m"] / g["w"] * 1e6
            index = rate / rate[(rate.index >= 2016) & (rate.index < 2022)].mean() * 100
            ax.plot(index.index + 0.25, index.values, linestyle=style, color=C.PALETTE[p],
                    linewidth=2 if style == "-" else 1.1, alpha=1 if style == "-" else 0.8)
            if style == "-":
                ends.append((index.index[-1] + 0.25, index.values[-1], label(p), C.PALETTE[p]))
            tables[(p, variant)] = index.round(1)
    ax.axhline(100, color=INK["axis"], linewidth=1)
    release_marks(ax)
    end_labels(ax, ends)
    ax.legend(handles=[plt.Line2D([], [], color=INK["secondary"], linewidth=2, label="all speeches"),
                       plt.Line2D([], [], color=INK["secondary"], linewidth=1.1, linestyle="--",
                                  label="each copy-paste template once")], loc="upper left", fontsize=8)
    ax.set_ylabel("LLM-marker rate (2016–21 mean = 100)")
    ax.set_xlabel("half-year")
    finish(fig, "LLM-marker index",
           "A priori markers from the literature (inflected forms, controls excluded, topic phrases removed); "
           "dashed = each copy-paste template counted once")
    return (fig, "100 = the chamber's own 2016–2021 level. A rise that survives the dashed version is not one office "
                 "pasting the same text again and again.", pd.DataFrame(tables))


def fig_marker_words(df: pd.DataFrame, mt: pd.DataFrame, k: int = 6):
    """Yearly rate of the most frequent markers (fixed rule, no cherry-picking) and of control words."""
    year = df["_date"].dt.year
    fig, axes = plt.subplots(2, k, figsize=(16, 6.2), sharex=True)
    tables = {}
    for r, lang in enumerate(("en", "fr")):
        cols = [f"{lang}:{w}" for w in V.MARKERS[lang]]
        top = mt.loc[mt["lang"] == lang, cols].sum().sort_values(ascending=False).index[: k - len(V.CONTROLS[lang])]
        words = [f"{lang}:{w}" for w in V.CONTROLS[lang]] + list(top)
        for ax, col in zip(axes[r], words):
            for p in [p for p in RECENT_SOURCES if V.LANG[p] == lang]:
                m = (df[C.SOURCE] == p).to_numpy()
                g = pd.DataFrame({"c": mt.loc[m, col], "w": mt.loc[m, "n_words"], "y": year[m]}).groupby("y").agg(
                    c=("c", "sum"), w=("w", "sum"), n=("c", "size"))
                g = g[(g["n"] >= MIN_SPEECHES_YEAR) & (g.index >= 2012)]
                rate = g["c"] / g["w"] * 1e6
                ax.plot(rate.index, rate.values, color=C.PALETTE[p], linewidth=1.6)
                tables[(p, col)] = rate.round(1)
            release_marks(ax, labels=False)
            is_control = col.split(":")[1] in V.CONTROLS[lang]
            ax.set_title(f"“{col.split(':')[1]}”" + (" (control)" if is_control else ""), fontsize=9.5,
                         color=INK["muted"] if is_control else INK["primary"])
            ax.tick_params(labelsize=7.5)
        axes[r, 0].set_ylabel(f"{'US Congress' if lang == 'en' else 'Assemblée / Sénat'}\nper million words")
    handles = [plt.Line2D([], [], color=C.PALETTE[p], marker="o", label=label(p)) for p in RECENT_SOURCES]
    axes[0, -1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    finish(fig, "Marker words one by one",
           f"Control words first, then the {k - 1}–{k - 2} most frequent markers of each language (rule fixed in advance); shaded = after ChatGPT")
    return (fig, "Words are chosen by overall frequency, not after looking at the curves. A marker rising at the black "
                 "line while the control stays flat is a better AI candidate.", pd.DataFrame(tables))


def _se(row: pd.Series) -> float:
    """Standard error behind an `excess` row (z = gap / se)."""
    return abs(row["gap"] / row["z"]) if row["z"] else np.nan


def marker_set_excess(df: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    """Whole marker set vs its linear trend: real break (2015-22 -> 2023+), template-once variant, placebo."""
    year = df["_date"].dt.year.rename("year")
    rows = []
    for variant, keep in (("all speeches", np.ones(len(df), bool)), ("templates once", mt["first_of_template"].to_numpy())):
        for p in RECENT_SOURCES:
            m = keep & (df[C.SOURCE] == p).to_numpy()
            g = pd.DataFrame({"m": mt.loc[m, "n_markers"], "any": mt.loc[m, "any_marker"], "w": mt.loc[m, "n_words"],
                              "y": year[m]}).groupby("y").agg(m=("m", "sum"), any=("any", "sum"), w=("w", "sum"),
                                                              n=("m", "size"))
            g = g[g["n"] >= MIN_SPEECHES_YEAR]
            tests = [("real", BASELINE, [y for y in g.index if y > BASELINE[1]])]
            if variant == "all speeches":
                tests.append(("placebo", PLACEBO[0], list(PLACEBO[1])))
            for test, base, targets in tests:
                if sum(base[0] <= y <= base[1] for y in g.index) < 3:
                    continue
                for y in [t for t in targets if t in g.index]:
                    rate = V.excess(g[["m"]], g["w"], base, y, "rate").iloc[0]
                    share = V.excess(g[["any"]], g["n"], base, y, "share").iloc[0]
                    rows.append({"test": test if test == "placebo" else variant, "source": p, "year": y,
                                 "rate ratio": rate["ratio"], "rate ratio (Kobak)": rate["ratio_kobak"], "rate z": rate["z"],
                                 "rate ratio se": _se(rate) / max(rate["expected"], 1e-12),
                                 "share observed %": share["observed"] * 100, "share expected %": share["expected"] * 100,
                                 "share gap pts": share["gap"] * 100, "share z": share["z"],
                                 "share gap se": _se(share) * 100})
    return pd.DataFrame(rows)


def fig_marker_excess(res: pd.DataFrame):
    """Forest plot: observed / trend ratio and excess share, each with its 95 % interval."""
    keys = list(res[["source", "year"]].drop_duplicates().sort_values(["source", "year"]).itertuples(index=False, name=None))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.46 * len(keys) + 2.4), sharey=True)
    offsets = {"all speeches": -0.17, "templates once": 0.0, "placebo": 0.17}
    styles = {"all speeches": ("o", True), "templates once": ("o", False), "placebo": ("s", False)}
    panels = ((axes[0], "rate ratio", "rate ratio se", 1.0, "marker rate ÷ its 2015–22 trend (95 % CI, log scale)"),
              (axes[1], "share gap pts", "share gap se", 0.0, "excess share of speeches with ≥ 1 marker (pts, 95 % CI)"))
    for ax, metric, se_col, ref, xlabel in panels:
        prev = None
        for i, (p, y) in enumerate(keys):
            if prev is not None and p != prev:
                ax.axhline(i - 0.5, color=INK["grid"], linewidth=0.8)
            prev = p
            for test, (marker, filled) in styles.items():
                r = res[(res.source == p) & (res.year == y) & (res.test == test)]
                if r.empty:
                    continue
                v, e = r[metric].iloc[0], 1.96 * r[se_col].iloc[0]
                col = INK["muted"] if test == "placebo" else C.PALETTE[p]
                yy = i + offsets[test]
                lo = max(v - e, 0.05) if metric == "rate ratio" else v - e
                ax.plot([lo, v + e], [yy, yy], color=col, linewidth=1.4, solid_capstyle="round", zorder=2)
                ax.scatter([v], [yy], s=42, marker=marker, color=col if filled else INK["surface"], edgecolor=col,
                           linewidth=1.5, zorder=3)
        ax.axvline(ref, color=INK["secondary"], linewidth=0.9)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
    axes[0].set_xscale("log")
    axes[0].xaxis.set_major_locator(plt.FixedLocator([0.5, 0.67, 1, 1.5, 2, 3]))
    axes[0].xaxis.set_minor_locator(plt.NullLocator())
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
    axes[0].set_yticks(range(len(keys)), [f"{label(p)} {y}" for p, y in keys], fontsize=8.5)
    axes[0].set_ylim(len(keys) - 0.5, -0.5)
    handles = [plt.Line2D([], [], marker="o", color=INK["secondary"], label="real break, all speeches"),
               plt.Line2D([], [], marker="o", markerfacecolor=INK["surface"], color=INK["secondary"],
                          label="real break, templates once"),
               plt.Line2D([], [], marker="s", markerfacecolor=INK["surface"], color=INK["muted"],
                          label="placebo break (2012–17 trend, tested on 2018–19)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0))
    finish(fig, "Is the marker set above its pre-ChatGPT trend?",
           "Linear trend 2015–2022 extended to each later year; intervals combine counting noise and trend uncertainty",
           bottom=0.35)
    return (fig, "An interval that does not cross the reference line is a significant departure from the trend (|z| > 2). "
                 "Placebo rows apply the same test to years without ChatGPT: they should cross it. The share gap is a lower "
                 "bound on the share of speeches whose wording moved toward LLM style (Kobak et al.).", res.round(3))


def discovery(df: pd.DataFrame, target: int = 2024) -> dict[str, pd.DataFrame]:
    out = {}
    year = df["_date"].dt.year
    for p in RECENT_SOURCES:
        sub = df[(df[C.SOURCE] == p) & year.between(BASELINE[0], target)]
        per_year = sub.groupby([sub["_date"].dt.year, "split"]).size().unstack()
        if target not in per_year.index or per_year.loc[target].min() < 300:
            continue
        out[p] = V.discover(sub, BASELINE, target)
    return out


def fig_discovery(found: dict[str, pd.DataFrame], target: int = 2024, top: int = 12):
    fig, axes = plt.subplots(1, len(found), figsize=(5.2 * len(found), 5.4))
    axes = np.atleast_1d(axes)
    tables = {}
    for ax, (p, t) in zip(axes, found.items()):
        rep = t[t["replicated"]].sort_values("gap", ascending=False).head(top)[::-1]
        if rep.empty:
            ax.text(0.5, 0.5, f"{label(p)}:\nno word above its trend\nin {target}", ha="center", va="center",
                    fontsize=10, color=INK["secondary"], transform=ax.transAxes)
            ax.set_axis_off()
            continue
        colors = [C.AXIS_COLORS["arousal"] if lit else C.AXIS_COLORS["valence"] for lit in rep["literature"]]
        ax.hlines(range(len(rep)), 0, rep["gap"] * 100, color=colors, linewidth=1.6)
        ax.scatter(rep["gap"] * 100, range(len(rep)), s=[30 + 25 * min(r, 8) for r in rep["ratio"]], color=colors,
                   edgecolor=INK["surface"], linewidth=1, zorder=3)
        ax.set_yticks(range(len(rep)), rep.index)
        for y, (g, r) in enumerate(zip(rep["gap"] * 100, rep["ratio"])):
            ax.annotate(f"×{r:.1f}", (g, y), xytext=(9, 0), textcoords="offset points", va="center", fontsize=7.5,
                        color=INK["secondary"])
        ax.set_xlim(0, (rep["gap"] * 100).max() * 1.25)
        share = t["replicated"].mean() * 100 if len(t) else 0
        ax.set_title(f"{label(p)}: {len(t)} words above trend,\n{share:.0f} % replicated on test, "
                     f"{int(t['literature'].sum())} literature markers", fontsize=9.5)
        ax.set_xlabel(f"excess share of speeches in {target} (pts)")
        ax.tick_params(axis="y", labelsize=8.5)
        ax.grid(axis="y", visible=False)
        tables[p] = t.reset_index().head(40)
    handles = [plt.Line2D([], [], marker="o", color=C.AXIS_COLORS["valence"], label="other word"),
               plt.Line2D([], [], marker="o", color=C.AXIS_COLORS["arousal"], label="word of the a priori marker list"),
               plt.Line2D([], [], marker="o", linestyle="", color=INK["muted"], markersize=9,
                          label="dot size = ratio to trend")]
    axes[-1].legend(handles=handles, loc="lower right", fontsize=8)
    finish(fig, "Which words jump above their trend? (discovered on train, replicated on test)",
           f"Lower-case vocabulary only (no names); share of speeches containing the word, {BASELINE[0]}–{BASELINE[1]} trend vs {target}")
    return (fig, "Only words that ALSO exceed their trend on the test split (never used for the discovery) are shown. "
                 "Nouns of the agenda point to news; style words (adjectives, verbs) would point to AI.",
            pd.concat(tables, names=["source"]).round(5))


# ------------------------------------------------- 5. LLM-style index ---
def llm_index(df: pd.DataFrame, mt: pd.DataFrame, words=(100, 1500)) -> pd.DataFrame:
    """Per speech: LLM-marker words per 1,000 words (speeches long enough for a stable rate)."""
    keep = mt["n_words"].between(*words).to_numpy()
    return pd.DataFrame({"index": (mt.loc[keep, "n_markers"] / mt.loc[keep, "n_words"] * 1000).to_numpy(),
                         C.SOURCE: df.loc[keep, C.SOURCE].to_numpy(), "_date": df.loc[keep, "_date"].to_numpy()})


def fig_llm_prevalence(df: pd.DataFrame, mt: pd.DataFrame, q: float = 0.99):
    idx = llm_index(df, mt)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    tables, ends = {}, []
    for p in RECENT_SOURCES:
        s = idx[idx[C.SOURCE] == p]
        ref = s[(s["_date"] >= "2019-01-01") & (s["_date"] < "2022-01-01")]
        if len(ref) < 500:
            continue
        thr = ref["index"].quantile(q)
        g = (s["index"] > thr).groupby(_half(s["_date"]))
        share, n = g.mean() * 100, g.size()
        share = share[(n >= 300) & (share.index >= 2015)]
        se = np.sqrt(share / 100 * (1 - share / 100) / n.reindex(share.index)) * 100
        ax.plot(share.index + 0.25, share.values, color=C.PALETTE[p], linewidth=2)
        ax.fill_between(share.index + 0.25, share - 1.96 * se, share + 1.96 * se, color=C.PALETTE[p], alpha=0.15, linewidth=0)
        ends.append((share.index[-1] + 0.25, share.values[-1], f"{label(p)} (> {thr:.1f} per 1k words)", C.PALETTE[p]))
        tables[p] = share.round(2)
    ax.axhline((1 - q) * 100, color=INK["axis"], linewidth=1)
    release_marks(ax)
    end_labels(ax, ends)
    ax.set_ylabel("% of speeches above the 2019–21 99th percentile")
    ax.set_xlabel("half-year")
    finish(fig, "Share of speeches with an unusually 'LLM-like' vocabulary",
           "Speeches of 100–1,500 words; threshold = 99th percentile of LLM-marker density in 2019–2021, per chamber")
    return (fig, "Before 2022 the share hovers around 1 % (the threshold's definition). A lasting rise after ChatGPT "
                 "estimates the share of speeches with AI-like wording; bands are 95 % CIs.", pd.DataFrame(tables))


# --------------------------------------------------- 6. diff-in-diff ---
def did_prepared(df: pd.DataFrame, mt: pd.DataFrame, n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Marker rate change (2023+ vs 2019-22) for prepared (>= 300 words) minus spontaneous (30-120 words)."""
    rng = np.random.default_rng(seed)
    rows, series, ses = [], {}, {}
    for lang in ("en", "fr"):
        sel = (mt["lang"] == lang).to_numpy()
        sub, w, m = df[sel], mt.loc[sel, "n_words"].to_numpy(), mt.loc[sel, "n_markers"].to_numpy()
        kind = np.where(w >= 300, "prepared", np.where((w >= 30) & (w <= 120), "spontaneous", ""))
        per = np.where((sub["_date"] >= "2019-01-01") & (sub["_date"] < CHATGPT), "pre",
                       np.where(sub["_date"] >= "2023-01-01", "post", ""))
        frame = pd.DataFrame({"m": m, "w": w, "kind": kind, "per": per})
        frame = frame[(frame["kind"] != "") & (frame["per"] != "")]

        def did(f: pd.DataFrame) -> float:
            g = f.groupby(["kind", "per"])[["m", "w"]].sum()
            r = g["m"] / g["w"] * 10_000
            return (r["prepared", "post"] - r["prepared", "pre"]) - (r["spontaneous", "post"] - r["spontaneous", "pre"])

        est = did(frame)
        boots = [did(frame.iloc[rng.integers(0, len(frame), len(frame))]) for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        g = frame.groupby(["kind", "per"])[["m", "w"]].sum()
        rates = (g["m"] / g["w"] * 10_000).unstack()
        rows.append({"language": LANG_LABEL[lang], "prepared pre": rates.loc["prepared", "pre"],
                     "prepared post": rates.loc["prepared", "post"], "spontaneous pre": rates.loc["spontaneous", "pre"],
                     "spontaneous post": rates.loc["spontaneous", "post"], "diff-in-diff": est,
                     "ci_low": lo, "ci_high": hi})
        allf = pd.DataFrame({"m": m, "w": w, "kind": kind, "t": _half(sub["_date"]).to_numpy()})
        allf = allf[(allf["kind"] != "") & (allf["t"] >= 2015)]
        agg = allf.groupby(["kind", "t"])[["m", "w"]].sum()
        ok = agg["w"] > 30_000
        series[lang] = (agg["m"] / agg["w"] * 10_000)[ok].unstack(0)
        var = (agg["m"] / agg["w"] ** 2 * 1e8)[ok].unstack(0)          # Poisson variance of each rate
        ses[lang] = np.sqrt(var.sum(axis=1, min_count=2))
    res = pd.DataFrame(rows).set_index("language")
    res.attrs["series"] = series
    res.attrs["se"] = ses
    return res


def fig_did(res: pd.DataFrame):
    """Gap prepared - spontaneous per half-year (re-centred on 2019-22), Poisson 95 % band, one line per language."""
    series = res.attrs["series"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    cols = {"en": C.PALETTE["us_congress"], "fr": C.PALETTE["assemblee"]}
    ends, tables = [], {}
    for lang in ("en", "fr"):
        s = series[lang].dropna()
        gap = s["prepared"] - s["spontaneous"]
        base = gap[(gap.index >= 2019) & (gap.index < 2022.9)].mean()
        se = res.attrs["se"][lang].reindex(gap.index)
        x = gap.index + 0.25
        ax.fill_between(x, gap - base - 1.96 * se, gap - base + 1.96 * se, color=cols[lang], alpha=0.12, linewidth=0)
        ax.plot(x, gap - base, color=cols[lang], linewidth=2)
        r = res.loc[LANG_LABEL[lang]]
        ends.append((x[-1], (gap - base).iloc[-1],
                     f"{LANG_LABEL[lang]}\nDiD {r['diff-in-diff']:+.1f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]",
                     cols[lang]))
        tables[lang] = (gap - base).round(2)
    ax.axhline(0, color=INK["secondary"], linewidth=0.9)
    release_marks(ax)
    end_labels(ax, ends, gap_px=26)
    ax.set_ylabel("prepared − spontaneous marker rate\n(per 10,000 words, 2019–22 = 0)")
    ax.set_xlabel("half-year")
    finish(fig, "Prepared vs spontaneous speeches",
           "AI-assisted drafting should widen the gap between prepared (≥ 300 words) and spontaneous (30–120 words) speeches")
    return (fig, "Each line is the gap in LLM-marker rate between prepared and spontaneous speeches, re-centred on its "
                 "2019–22 level (band: 95 % counting interval). Shared news topics affect both kinds, so they cancel out. "
                 "The label gives the diff-in-diff 2023+ vs 2019–22 with its bootstrap 95 % CI.",
            pd.concat([res.round(3), pd.DataFrame(tables).T.set_axis([LANG_LABEL[k] for k in tables]).add_prefix("gap ")],
                      axis=1))


# ------------------------------------------- 7. US: genre of the speech ---
TRIBUTE = r"\b(?:honor|honoring|tribute|recognize|congratulat\w*|remembering|life of|celebrat\w*)"


def fig_us_genre(df: pd.DataFrame, mt: pd.DataFrame):
    """US Congress: is the rise confined to ceremonial tributes (written statements), or broad?"""
    sel = (df[C.SOURCE] == "us_congress").to_numpy()
    us, m = df[sel], mt[sel]
    has_marker = m["any_marker"].astype(bool)
    tribute = us[C.TEXT].fillna("").str.contains(TRIBUTE, case=False, regex=True)
    once = m["first_of_template"]
    half = _half(us["_date"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for genre, mask, col in (("tributes / recognitions", tribute, C.AXIS_COLORS["arousal"]),
                             ("other speeches", ~tribute, C.AXIS_COLORS["valence"])):
        for variant, extra, style in (("all", np.ones(len(us), bool), "-"), ("templates once", once.to_numpy(), "--")):
            k = mask.to_numpy() & extra
            g = has_marker[k].groupby(half[k])
            share, n = g.mean() * 100, g.size()
            share = share[(n >= 300) & (share.index >= 2015)]
            axes[0].plot(share.index + 0.25, share.values, color=col, linestyle=style, linewidth=1.8 if style == "-" else 1.2,
                         marker="o" if style == "-" else None, markersize=4, markeredgecolor=INK["surface"],
                         label=genre + (" (templates once)" if style == "--" else ""))
    tshare = tribute.groupby(half).mean()[lambda x: x.index >= 2015] * 100
    axes[1].plot(tshare.index + 0.25, tshare.values, color=INK["secondary"], marker="o", markersize=4,
                 markeredgecolor=INK["surface"])
    for ax in axes:
        release_marks(ax, labels=ax is axes[1])
        ax.set_xlabel("half-year")
    axes[0].set_ylabel("% of speeches with ≥ 1 LLM-marker word")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v in (2, 3, 5, 20, 30) else ""))
    axes[0].legend(loc="upper left", fontsize=8)
    axes[0].set_title("LLM-marker words, by genre")
    axes[1].set_ylabel("% of speeches")
    axes[1].set_title("Share of tributes / recognitions")
    pre, post = us["_date"] < CHATGPT, us["_date"] >= "2023-01-01"
    rows = {}
    for genre, g in (("tributes", tribute), ("other", ~tribute)):
        for variant, extra in (("all", np.ones(len(us), bool)), ("templates once", once.to_numpy())):
            a, b = has_marker[g & pre & extra].mean() * 100, has_marker[g & post & extra].mean() * 100
            rows[f"{genre}, {variant}"] = {"pre (%)": a, "post (%)": b, "ratio": b / a}
    rows["share of tributes"] = {"pre (%)": tribute[pre].mean() * 100, "post (%)": tribute[post].mean() * 100, "ratio": np.nan}
    rows["share of speeches that repeat a template"] = {"pre (%)": (~once[pre]).mean() * 100,
                                                        "post (%)": (~once[post]).mean() * 100, "ratio": np.nan}
    finish(fig, "US Congress: where do the LLM-typical words appear?",
           "Tributes (\"I rise today to recognize…\") are short WRITTEN statements; dashed = each template counted once")
    return (fig, "If the rise came only from more tributes, or from one office pasting a template, the lines (and the "
                 "dashed versions) would stay flat. A rise in both genres that survives deduplication is a broad "
                 "vocabulary shift in written US statements: consistent with, but not proof of, AI-assisted drafting.",
            pd.DataFrame(rows).T.round(2))


# ------------------------------------------------------------ report ---
PROPOSAL = [
    "Population level (parts A-C): style-break, placebo, excess-vocabulary and marker-trend tests, replicated word "
    "discovery, sentence patterns, homogeneity and theme splits, each against placebo dates, unexposed chambers (UK, "
    "Italy) or a held-out split; a power analysis says how large an effect could hide below detection.",
    "Speech level (separate report reports/t5_detector/, a demonstration): a small local LLM (Qwen2.5-0.5B, no API) paraphrases real pre-2022 "
    "speeches; a from-scratch char n-gram classifier learns human vs AI versions of the same speeches (topic held fixed) "
    "and estimates the share of AI-like speeches per half-year, calibrated at 1 % false positives.",
    "Next step for a real detector: paraphrases from several larger models and prompts, so the classifier learns AI "
    "drafting in general rather than one small model's quirks. Results stay shares with uncertainty, never a judgement "
    "about a named member (rules, art. 7 bis iv).",
]


def build(ctx: Context, out_dir: Path) -> Path:
    rep = Report("Track 5: Legislatures & generative AI",
                 "Has the spread of generative AI had an impact? How to detect a discourse made by AI? No speech is "
                 "labelled as AI-written: we look for population-level traces. Part A is the first analysis on the "
                 "15 % sample (figure 01); part B extends it to all recent speeches, every test with a control "
                 "(figures 02–13); part C checks the conclusions (power, false positives, patterns, themes) "
                 "(figures 14–21). The speech-level detector has its own report: reports/t5_detector/.", out_dir)

    # Part A: first analysis on the 15 % EDA sample
    df = ctx.df
    rep.heading("Part A · first analysis (15 % sample)")
    rep.text(f"Chambers with enough speeches after mid-2023: {', '.join(label(p) for p in _post_chatgpt_sources(df))}. "
             "UK Commons (ends 2019) and Italy (ends 2022) cannot answer this question.")
    rep.figure("01_excess_vocabulary", *fig_excess_vocabulary(df))

    # Part B: extended study on all recent speeches
    recent = load_recent()
    mt = V.marker_table(recent)
    rep.heading("Part B · extended study (all recent speeches)")
    rep.text(f"{len(recent):,} speeches since 2010 of the Assemblée nationale, the Sénat and the US Congress (train + "
             "test, no sampling).")
    rep.figure("02_coverage", *fig_coverage(recent))
    rep.figure("03_writing_indicators", *F.fig_style_genai(recent))
    rep.heading("Placebo tests: style and emotion")
    rep.figure("04_placebo_writing", *fig_placebo(placebo_test(recent, F.STYLE_FEATURES),
                                                "Is the post-ChatGPT style change unusual?",
                                                "Diamond: break at Nov 2022. Box: same computation at quarterly "
                                                "placebo dates 2012–2021"))
    rep.figure("05_placebo_emotion", *fig_placebo(placebo_test(recent, ["nrc_V_mean", "nrc_A_mean"]),
                                                  "Did emotionality change after ChatGPT?",
                                                  "Raw lexicon valence and arousal, same placebo design"))
    rep.heading("Can style alone date a speech?")
    rep.figure("06_discriminability", *fig_discriminability(discriminability(recent)))
    rep.heading("LLM vocabulary")
    rep.figure("07_marker_index", *fig_marker_index(recent, mt))
    rep.figure("08_marker_words", *fig_marker_words(recent, mt))
    rep.figure("09_marker_excess", *fig_marker_excess(marker_set_excess(recent, mt)))
    rep.figure("10_discovery", *fig_discovery(discovery(recent)))
    rep.heading("How many speeches look LLM-like?")
    rep.figure("11_llm_prevalence", *fig_llm_prevalence(recent, mt))
    rep.heading("Prepared vs spontaneous speeches (diff-in-diff)")
    rep.figure("12_did", *fig_did(did_prepared(recent, mt)))
    rep.heading("US Congress: written tributes")
    rep.figure("13_us_genre", *fig_us_genre(recent, mt))

    # Part C: tests that make the conclusions hold up (extended.py); the power test reads the LLM paraphrases
    from . import extended as X
    from ...t5_llm_detector import llm as L

    rep.heading("Part C · robustness: event study and US genres")
    rep.text("Every year against the trend, and the US rise split by genre.")
    excess_res = marker_set_excess(recent, mt)
    rep.figure("14_event_study", *X.fig_event_study(X.event_study(recent, mt)))
    rep.figure("15_tribute_slope", *X.fig_tribute_slope(X.tribute_slope(recent, mt)))
    rep.heading("Part C · how much could we have missed? (power)")
    pp = L.load_paraphrases()          # every generator / task of the detector's labelled pairs
    lift = L.ai_marker_lift(pp) if pp is not None and len(pp) else None
    rep.figure("16_power", *X.fig_power(X.power_analysis(recent, mt), lift))
    rep.heading("Part C · false positives: chambers that never saw ChatGPT")
    rep.figure("17_false_positive", *X.fig_false_positive(X.false_positive_check(X.load_controls(), recent, excess_res)))
    rep.heading("Part C · beyond the word lists")
    rep.figure("18_excess_scatter", *X.fig_excess_scatter(X.excess_words(recent)))
    rep.figure("19_patterns", *X.fig_patterns(X.pattern_excess(recent, mt, X.pattern_table(recent))))
    rep.figure("20_homogeneity", *X.fig_homogeneity(X.homogeneity(recent, mt)))
    rep.figure("21_themes", *X.fig_themes(X.theme_excess(recent, mt)))

    rep.heading("How to detect an AI-written speech")
    for line in PROPOSAL:
        rep.text("• " + line)
    return rep.save()

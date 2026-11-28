"""Track 5, part C: tests that make the part B conclusions hold up to a reviewer (figures 14-21).

    16 Event study          marker rate / trend for EVERY year 2012-2026 with its interval (not only target years)
    17 Tribute slope        US Congress: pre -> post share of speeches with a marker, by genre, templates once
    18 Power (injection)    "how much AI could we have missed?": inject LLM markers into a share of speeches and
                            rerun the trend test -> detection probability vs injected share (minimum detectable share)
    19 False positives      the whole pipeline on chambers that never saw ChatGPT (UK Commons, Italy), with a fake
                            release date: marker trend test + replicated word discovery
    20 Excess scatter       every word: frequency before vs ratio to trend after (Kobak-style), markers highlighted
    21 Sentence patterns    LLM syntax beyond single words ("not only ... but", "plays a crucial role", ...)
    22 Homogeneity          do speeches become more alike? mean pairwise TF-IDF cosine per half-year
    23 Themes               marker-rate change within each theme + composition-standardised ratio

Every test keeps the rule of part B: a control (placebo dates, unexposed chambers, held-out split) so that an
ordinary change is not read as AI. Nothing is reported per speech or per member.
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from ...common import config as C
from ...common.loader import find_file, parse_dates
from ...common.plotting import DIV_CMAP, INK, end_labels, finish, label
from . import vocabulary as V
from .analysis import BASELINE, CHATGPT, PLACEBO, RECENT_SOURCES, TRIBUTE, _half, release_marks

MIN_SPEECHES_YEAR = 1000


def _yearly(df: pd.DataFrame, mt: pd.DataFrame, source: str, keep: np.ndarray | None = None) -> pd.DataFrame:
    m = (df[C.SOURCE] == source).to_numpy()
    if keep is not None:
        m &= keep
    g = pd.DataFrame({"m": mt.loc[m, "n_markers"], "any": mt.loc[m, "any_marker"], "w": mt.loc[m, "n_words"],
                      "y": df.loc[m, "_date"].dt.year}).groupby("y").agg(m=("m", "sum"), any=("any", "sum"),
                                                                       w=("w", "sum"), n=("m", "size"))
    return g[g["n"] >= MIN_SPEECHES_YEAR]


# ---------------------------------------------------------- 16. event study ---
def event_study(df: pd.DataFrame, mt: pd.DataFrame, first: int = 2012) -> pd.DataFrame:
    rows = []
    for p in RECENT_SOURCES:
        g = _yearly(df, mt, p)
        for y in [y for y in g.index if y >= first]:
            r = V.excess(g[["m"]], g["w"], BASELINE, y, "rate").iloc[0]
            se = abs(r["gap"] / r["z"]) if r["z"] else np.nan
            rows.append({"source": p, "year": y, "ratio": r["ratio"], "z": r["z"],
                         "lo": max(r["observed"] - 1.96 * se, 1e-12) / r["expected"],
                         "hi": (r["observed"] + 1.96 * se) / r["expected"],
                         "in baseline": BASELINE[0] <= y <= BASELINE[1]})
    return pd.DataFrame(rows)


def fig_event_study(res: pd.DataFrame):
    fig, axes = plt.subplots(1, len(RECENT_SOURCES), figsize=(13, 4.2), sharey=True)
    for ax, p in zip(axes, RECENT_SOURCES):
        s = res[res.source == p]
        col = C.PALETTE[p]
        for base, alpha, face in ((True, 0.45, INK["surface"]), (False, 1.0, col)):
            t = s[s["in baseline"] == base]
            ax.vlines(t["year"], t["lo"], t["hi"], color=col, alpha=alpha, linewidth=1.6)
            ax.scatter(t["year"], t["ratio"], s=34, color=face, edgecolor=col, linewidth=1.5, alpha=max(alpha, 0.8),
                       zorder=3)
        ax.axhline(1, color=INK["secondary"], linewidth=0.9)
        ax.annotate("", (BASELINE[0] - 0.3, 0.04), (BASELINE[1] + 0.3, 0.04), xycoords=ax.get_xaxis_transform(),
                    arrowprops={"arrowstyle": "|-|", "color": INK["muted"], "linewidth": 0.8, "mutation_scale": 3})
        ax.text(np.mean(BASELINE), 0.06, "trend fitted on these years", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=7.5, color=INK["muted"])
        release_marks(ax, labels=False)
        ax.set_title(label(p), fontsize=10.5)
        ax.set_xlabel("year")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_locator(plt.FixedLocator([0.5, 0.75, 1, 1.5, 2, 3]))
    axes[0].yaxis.set_minor_locator(plt.NullLocator())
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
    axes[0].set_ylabel("LLM-marker rate ÷ 2015–22 linear trend")
    finish(fig, "Event study: every year against the pre-ChatGPT trend",
           "Hollow = years used to fit the trend (their scatter is the ordinary noise); filled = years outside the fit; "
           "shaded = after ChatGPT; 95 % intervals")
    return (fig, "The hollow points show how far a year normally strays from its trend. Only a filled point whose interval "
                 "clears the ×1 line by more than the hollow points ever do is an unusual year.", res.round(3))


# ------------------------------------------------------- 17. tribute slope ---
def tribute_slope(df: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    sel = (df[C.SOURCE] == "us_congress").to_numpy()
    us, m = df[sel], mt[sel]
    has = m["any_marker"].astype(bool)
    tribute = us[C.TEXT].fillna("").str.contains(TRIBUTE, case=False, regex=True)
    pre = (us["_date"] >= "2015-01-01") & (us["_date"] < CHATGPT)
    post = us["_date"] >= "2023-01-01"
    rows = []
    for genre, g in (("tributes / recognitions", tribute), ("other speeches", ~tribute)):
        for variant, extra in (("all", np.ones(len(us), bool)), ("templates once", m["first_of_template"].to_numpy())):
            a, b = g & pre & extra, g & post & extra
            rows.append({"genre": genre, "variant": variant, "pre %": has[a].mean() * 100, "post %": has[b].mean() * 100,
                         "n pre": int(a.sum()), "n post": int(b.sum())})
    out = pd.DataFrame(rows)
    out["ratio"] = out["post %"] / out["pre %"]
    return out


def fig_tribute_slope(res: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    cols = {"tributes / recognitions": C.AXIS_COLORS["arousal"], "other speeches": C.AXIS_COLORS["valence"]}
    left, right = [], []
    for _, r in res.iterrows():
        col, dashed = cols[r["genre"]], r["variant"] == "templates once"
        ax.plot([0, 1], [r["pre %"], r["post %"]], color=col, linewidth=1.3 if dashed else 2.4,
                linestyle="--" if dashed else "-", marker="o", markersize=6, markerfacecolor=INK["surface"] if dashed else col,
                markeredgecolor=col)
        txt = f"{r['genre']}{' (templates once)' if dashed else ''}"
        left.append((r["pre %"], f"{r['pre %']:.1f} %"))
        right.append((r["post %"], f"{r['post %']:.1f} %  ×{r['ratio']:.2f}  {txt}"))
    for xs, items, ha, dx in ((0, left, "right", -10), (1, right, "left", 10)):
        items = sorted(items)
        ys = [np.log10(v) for v, _ in items]
        for k in range(1, len(ys)):            # keep labels at least 0.035 decades apart
            ys[k] = max(ys[k], ys[k - 1] + 0.035)
        for (v, t), y in zip(items, ys):
            ax.annotate(t, (xs, 10 ** y), xytext=(dx, 0), textcoords="offset points", ha=ha, va="center", fontsize=8.5,
                        color=INK["primary"])
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(plt.FixedLocator([2, 3, 5, 10, 20, 30]))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} %"))
    ax.set_xticks([0, 1], ["2015 – Nov 2022", "2023 +"])
    ax.set_xlim(-0.35, 2.3)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("% of speeches with ≥ 1 LLM-marker word")
    finish(fig, "US Congress: the rise is in both genres",
           "Share of speeches with an LLM-marker word, before vs after ChatGPT; dashed = each template once")
    return (fig, "Parallel slopes for tributes and other speeches, with and without copy-paste templates, rule out a pure "
                 "composition or copy-paste effect: the wording itself changed.", res.round(2))


# ------------------------------------------------------- 18. power analysis ---
POWER_SETUPS = {   # (chamber, baseline years, target year, label)
    "real": [("assemblee", BASELINE, 2023), ("senat", BASELINE, 2023)],   # years with z near 0 (fig. 09)
    "placebo": [("assemblee", PLACEBO[0], 2019), ("senat", PLACEBO[0], 2019), ("us_congress", PLACEBO[0], 2019)],
}


SHARES = (0, .0025, .005, .01, .015, .02, .03, .04, .05, .06, .075, .1, .125, .15, .2, .25, .3)


def power_analysis(df: pd.DataFrame, mt: pd.DataFrame, shares=SHARES,
                   lambdas=(1.0, 3.0), reps: int = 200, min_words: int = 100, seed: int = 0) -> pd.DataFrame:
    """Inject Poisson(lambda * words / 1000) extra markers into a random share of the target year's speeches
    (>= `min_words` words), then rerun the rate trend test; detection = z > 2."""
    rng = np.random.default_rng(seed)
    rows = []
    for setup, items in POWER_SETUPS.items():
        for p, base, target in items:
            g = _yearly(df, mt, p).astype(float)
            m = ((df[C.SOURCE] == p) & (df["_date"].dt.year == target)).to_numpy()
            w = mt.loc[m, "n_words"].to_numpy(float)
            eligible = w >= min_words
            for lam in lambdas:
                for s in shares:
                    det = []
                    for _ in range(reps if s > 0 else 1):
                        pick = eligible & (rng.random(len(w)) < s)
                        add = rng.poisson(lam * w * pick / 1000).sum()
                        gg = g.copy()
                        gg.loc[target, "m"] += add
                        z = V.excess(gg[["m"]], gg["w"], base, target, "rate")["z"].iloc[0]
                        det.append(z)
                    det = np.asarray(det)
                    rows.append({"setup": setup, "source": p, "target": target, "lambda": lam, "share": s,
                                 "power": (det > 2).mean(), "median z": np.median(det)})
    return pd.DataFrame(rows)


def minimum_detectable(res: pd.DataFrame, power: float = 0.8) -> pd.DataFrame:
    out = []
    for (setup, p, lam), g in res.groupby(["setup", "source", "lambda"]):
        g = g.sort_values("share")
        ok = g[g["power"] >= power]
        out.append({"setup": setup, "source": p, "target year": g["target"].iloc[0], "lambda": lam,
                    "power at 0 (false alarm)": g["power"].iloc[0],
                    "minimum detectable share %": ok["share"].iloc[0] * 100 if len(ok) else np.nan})
    return pd.DataFrame(out)


def fig_power(res: pd.DataFrame, lam_ai: dict | None = None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    styles = dict(zip(sorted(res["lambda"].unique()), ["--", "-", ":"]))
    titles = {"real": "France, 2023 (2015–22 trend)",
              "placebo": "All chambers, 2019 (2012–17 trend): no AI possible"}
    for ax, setup in zip(axes, ("real", "placebo")):
        s = res[res.setup == setup]
        for (p, lam), g in s.groupby(["source", "lambda"]):
            ax.plot(g["share"] * 100, g["power"] * 100, color=C.PALETTE[p], linestyle=styles[lam],
                    linewidth=2 if styles[lam] == "-" else 1.3)
        ax.axhline(80, color=INK["axis"], linewidth=1)
        ax.text(0.99, 80, "80 % power ", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5,
                color=INK["muted"])
        ax.set_title(titles[setup], fontsize=10)
        ax.set_xlabel("share of speeches (≥ 100 words) given AI-style vocabulary (%)")
    axes[0].set_ylabel("probability the trend test flags the year (%)")
    handles = [plt.Line2D([], [], color=C.PALETTE[p], linewidth=2, label=label(p)) for p in RECENT_SOURCES]
    handles += [plt.Line2D([], [], color=INK["secondary"], linestyle=st, label=f"+{lam:g} marker / 1,000 words")
                for lam, st in styles.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, bbox_to_anchor=(0.5, 0))
    sub = "Simulated: extra LLM markers injected into a random share of one year's speeches, then the trend test of figure 11"
    if lam_ai:
        sub += " (AI paraphrases carry " + ", ".join(f"{k.upper()} +{v:.1f}" for k, v in lam_ai.items()) + " per 1,000 words)"
    finish(fig, "How much AI-assisted drafting could we have missed?", sub, bottom=0.3)
    mds = minimum_detectable(res)
    fr = mds[(mds.setup == "real")]
    txt = "; ".join(f"{label(r.source)} {r['target year']} ≥ {r['minimum detectable share %']:.1f} % at +{r['lambda']:g}"
                    for _, r in fr.iterrows())
    return (fig, "Read where each curve crosses 80 %: that is the smallest share of AI-styled speeches the test catches "
                 f"most of the time. Minimum detectable shares in France: {txt}. Below that, 'no trace in France' "
                 "means 'fewer than this', not 'none'.", mds.round(1))


# --------------------------------------------------- 19. false-positive check ---
CONTROL_SETUPS = {"uk_commons": ((2009, 2016), [2017, 2018, 2019], "2016-11-30"),
                  "italia": ((2012, 2019), [2020, 2021, 2022], "2019-11-30")}


def load_controls(data_dir: Path = C.DATA_DIR) -> pd.DataFrame:
    """UK Commons (train + test) and Italy speeches of the fake-break windows (cached)."""
    cache = C.ARTIFACTS_DIR / "t5_controls.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    cols = [C.TEXT, C.DATE, "log_n_words"]
    parts = []
    for prefix in ("x_train", "x_test"):
        for chunk in pd.read_csv(find_file(prefix, data_dir), usecols=cols + [C.SOURCE], chunksize=100_000,
                                 dtype={C.DATE: str}):
            c = chunk[(chunk[C.SOURCE] == "uk_commons") & (chunk[C.DATE] >= "2009")]
            parts.append(c.assign(split=prefix.removeprefix("x_")))
    rng = np.random.default_rng(0)
    for chunk in pd.read_csv(find_file("x_italia", data_dir), usecols=cols, chunksize=100_000, dtype={C.DATE: str}):
        c = chunk[chunk[C.DATE] >= "2012"].assign(**{C.SOURCE: "italia"})
        parts.append(c.assign(split=np.where(rng.random(len(c)) < 0.7, "train", "test")))   # no test file: 70/30
    df = pd.concat(parts, ignore_index=True)
    df["_date"] = parse_dates(df)
    df = df[df["_date"].notna()].reset_index(drop=True)
    df.to_parquet(cache, index=False)
    return df


def false_positive_check(controls: pd.DataFrame, recent: pd.DataFrame, recent_excess: pd.DataFrame) -> pd.DataFrame:
    mt = V.marker_table(controls)
    rows = []
    for p, (base, targets, _) in CONTROL_SETUPS.items():
        g = _yearly(controls, mt, p)
        sub = controls[(controls[C.SOURCE] == p) & controls["_date"].dt.year.between(base[0], targets[-1])]
        counts = V.yearly_doc_counts(sub)
        for y in [t for t in targets if t in g.index]:
            r = V.excess(g[["m"]], g["w"], base, y, "rate").iloc[0]
            d = V.discover(sub, base, y, counts=counts)
            rows.append({"source": p, "year": y, "kind": "never exposed (fake release date)", "rate z": r["z"],
                         "rate ratio": r["ratio"], "words above trend": len(d),
                         "replicated": int(d["replicated"].sum()),
                         "literature markers replicated": int((d["replicated"] & d["literature"]).sum())})
    real = recent_excess[recent_excess.test == "all speeches"]
    year = recent["_date"].dt.year
    for p, rr in real.groupby("source"):
        sub = recent[(recent[C.SOURCE] == p) & (year >= BASELINE[0])]
        counts = V.yearly_doc_counts(sub)
        for _, r in rr.iterrows():
            ok = all((counts[sp][1].get(r["year"], 0) >= 300) for sp in ("train", "test"))
            d = V.discover(sub, BASELINE, int(r["year"]), counts=counts) if ok else None
            rows.append({"source": p, "year": r["year"], "kind": "exposed (real ChatGPT)", "rate z": r["rate z"],
                         "rate ratio": r["rate ratio"],
                         "words above trend": len(d) if d is not None else np.nan,
                         "replicated": int(d["replicated"].sum()) if d is not None else np.nan,
                         "literature markers replicated":
                             int((d["replicated"] & d["literature"]).sum()) if d is not None else np.nan})
    return pd.DataFrame(rows)


def fig_false_positive(res: pd.DataFrame):
    res = res.sort_values(["kind", "source", "year"], ascending=[False, True, True]).reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.4 * len(res) + 2.2), sharey=True,
                             gridspec_kw={"width_ratios": [1.4, 1]})
    ys = np.arange(len(res))
    cols = [C.PALETTE[p] for p in res["source"]]
    exposed = res["kind"].str.startswith("exposed").to_numpy()
    ax = axes[0]
    ax.axvspan(-2, 2, color=INK["grid"], alpha=0.5, linewidth=0)
    ax.hlines(ys, 0, res["rate z"], color=cols, linewidth=1.4)
    ax.scatter(res["rate z"], ys, s=46, color=[c if e else INK["surface"] for c, e in zip(cols, exposed)], edgecolor=cols,
               linewidth=1.6, zorder=3)
    ax.axvline(0, color=INK["secondary"], linewidth=0.9)
    ax.set_xlabel("z-score of the LLM-marker rate vs its trend (grey band: |z| < 2)")
    ax.set_yticks(ys, [f"{label(p)} {y}" for p, y in zip(res["source"], res["year"])], fontsize=8.5)
    ax.set_ylim(len(res) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    k = int((~exposed).sum())
    for a in axes:
        a.axhline(k - 0.5, color=INK["axis"], linewidth=1)
    ax = axes[1]
    d = res.fillna({"replicated": 0, "literature markers replicated": 0})
    ax.barh(ys, d["replicated"], color=INK["grid"], height=0.6, label="words above trend, replicated")
    ax.barh(ys, d["literature markers replicated"], color=C.AXIS_COLORS["arousal"], height=0.6,
            label="… of which a priori LLM markers")
    for y, (n, has) in enumerate(zip(res["replicated"], res["words above trend"].notna())):
        ax.annotate(f"{int(n)}" if has else "not run", (0 if not has else n, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK["secondary"])
    ax.set_xlabel("words found above trend on train, replicated on test")
    ax.text(0.98, k - 0.62, "never exposed (fake release date)", transform=ax.get_yaxis_transform(), ha="right",
            va="bottom", fontsize=8, color=INK["muted"])
    ax.text(0.98, k - 0.38, "exposed (real ChatGPT)", transform=ax.get_yaxis_transform(), ha="right", va="top",
            fontsize=8, color=INK["muted"])
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    finish(fig, "Does the pipeline invent effects where ChatGPT could not be?",
           "Top: UK Commons (fake release Nov 2016) and Italy (fake release Nov 2019), same tests as figures 09–10; "
           "bottom: the real chambers")
    return (fig, "Hollow = chambers that never saw ChatGPT. If their z-scores stay in the grey band and their discovered "
                 "words contain no LLM marker, the tests do not produce false alarms; the US 2024 signal is then hard to "
                 "attribute to the method. 'not run': fewer than 300 speeches in the year on train or test.",
            res.round(3))


# ----------------------------------------------------- 20. excess scatter ---
def excess_words(df: pd.DataFrame, target: int = 2024, min_docs: int = 100) -> dict[str, pd.DataFrame]:
    out = {}
    year = df["_date"].dt.year
    for p in RECENT_SOURCES:
        sub = df[(df[C.SOURCE] == p) & year.between(BASELINE[0], target)]
        if (sub["_date"].dt.year == target).sum() < 1000:
            continue
        counts = V.yearly_doc_counts(sub)
        (tc, tn), (sc, sn) = counts["train"], counts["test"]
        c, n = tc.add(sc, fill_value=0), tn.add(sn, fill_value=0)
        before = c.loc[2019:2022].sum()
        keep = before.index[before >= min_docs]
        e = V.excess(c[keep], n, BASELINE, target, "share")
        e["share before %"] = (before[keep] / n.loc[2019:2022].sum() * 100).to_numpy()
        lang = V.LANG[p]
        e["marker"] = [any(re.search(pt, w) for pt in V.MARKERS[lang].values()) for w in e.index]
        out[p] = e
    return out


def fig_excess_scatter(found: dict[str, pd.DataFrame], target: int = 2024, top: int = 9):
    fig, axes = plt.subplots(1, len(found), figsize=(5.2 * len(found), 5), sharey=True)
    axes = np.atleast_1d(axes)
    tables = {}
    for ax, (p, e) in zip(axes, found.items()):
        r = np.clip(e["ratio"], 0.2, 20)
        ax.scatter(e["share before %"], r, s=5, color=INK["muted"], alpha=0.25, linewidths=0, rasterized=True)
        mk = e[e["marker"]]
        ax.scatter(mk["share before %"], np.clip(mk["ratio"], 0.2, 20), s=36, color=C.AXIS_COLORS["arousal"],
                   edgecolor=INK["surface"], linewidth=0.8, zorder=3)
        lab = pd.concat([e[e["z"] > 4].sort_values("z", ascending=False).head(top), mk[mk["z"] > 2].head(2)])
        lab = lab[~lab.index.duplicated()]
        for w, row in lab.iterrows():
            ax.annotate(w, (row["share before %"], min(max(row["ratio"], 0.2), 20)), xytext=(4, 3),
                        textcoords="offset points", fontsize=7.5,
                        color=C.AXIS_COLORS["arousal"] if row["marker"] else INK["primary"])
        ax.axhline(1, color=INK["secondary"], linewidth=0.9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(plt.FixedLocator([0.25, 0.5, 1, 2, 4, 8, 16]))
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g} %"))
        ax.set_title(f"{label(p)}: {int((e['z'] > 4).sum())} words with z > 4, {int((mk['z'] > 2).sum())} markers z > 2",
                     fontsize=10)
        ax.set_xlabel("share of speeches with the word, 2019–22")
        tables[p] = e.sort_values("z", ascending=False).head(40)
    axes[0].set_ylabel(f"{target} share ÷ 2015–22 trend")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=INK["muted"], alpha=0.5, label="every word"),
               plt.Line2D([], [], marker="o", linestyle="", color=C.AXIS_COLORS["arousal"], label="a priori LLM marker")]
    axes[-1].legend(handles=handles, loc="upper right", fontsize=8)
    finish(fig, "Excess vocabulary, word by word",
           f"Each point is a lower-case word (no names): how common it was before ChatGPT vs how far {target} is above its trend")
    return (fig, "Kobak et al.'s view of the same data: news shows up as a few topic nouns far above the cloud, while an "
                 "LLM effect lifts many style words (verbs, adjectives) at once. Labelled: the strongest risers (z > 4) "
                 "and markers with z > 2.", pd.concat(tables, names=["source"]).round(4))


# --------------------------------------------------- 21. sentence patterns ---
PATTERNS = {
    "en": {
        "not only … but": r"\bnot only\b[^.?!]{1,80}\bbut\b",
        "not just … but": r"\bnot just\b[^.?!]{1,60}\bbut\b",
        "it's not X, it's Y": r"\b(?:it|this) (?:is|'s) not (?:just |only |simply )?(?:about )?[^.?!,;]{1,40}[,;-]\s*(?:it|this) (?:is|'s)\b",
        "plays a crucial role": r"\bplay(?:s|ed|ing)? (?:a|an) (?:crucial|vital|key|pivotal|critical|essential) role\b",
        "a testament to": r"\ba testament to\b",
        "it is important to note": r"\bit is (?:important|worth|crucial) (?:to note|noting|to remember|to recognize)\b",
        "sentence starts Moreover, …": r"(?:^|[.!?]\s+)(?:furthermore|moreover|additionally|in conclusion|ultimately|notably|importantly),",
        "in today's …": r"\bin today's\b",
        "list of three (a, b, and c)": r"\b\w+, \w+(?: \w+)?, and \w+\b",
    },
    "fr": {
        "non seulement … mais": r"\bnon seulement\b[^.?!]{1,80}\bmais\b",
        "il ne s'agit pas seulement": r"\bil ne s'agit pas (?:seulement|uniquement|simplement|juste)\b",
        "joue un rôle clé": r"\bjou(?:e|ent|er|ait) un rôle (?:clé|crucial|essentiel|majeur|déterminant|central|primordial|fondamental)\b",
        "témoigne de": r"\btémoign(?:e|ent) de\b",
        "il est important de noter": r"\bil est (?:important|essentiel|crucial|primordial) de (?:noter|souligner|rappeler)\b",
        "phrase « En outre, … »": r"(?:^|[.!?]\s+)(?:en outre|par ailleurs|de plus|en conclusion|en définitive),",
        "liste de trois (a, b et c)": r"\b\w+, \w+(?: \w+)? et \w+\b",
    },
}
PATTERN_TARGETS = {"assemblee": [2023, 2024], "senat": [2023, 2024, 2025], "us_congress": [2023, 2024]}


def pattern_table(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for lang, pats in PATTERNS.items():
        m = df[C.SOURCE].map(V.LANG).eq(lang)
        text = df.loc[m, C.TEXT].fillna("").str.lower().str.replace("’", "'", regex=False)
        for name, pat in pats.items():
            out.loc[m, f"{lang}:{name}"] = text.str.count(pat)
    return out.fillna(0)


def pattern_excess(df: pd.DataFrame, mt: pd.DataFrame, pt: pd.DataFrame) -> pd.DataFrame:
    year = df["_date"].dt.year
    rows = []
    for p in RECENT_SOURCES:
        lang = V.LANG[p]
        m = (df[C.SOURCE] == p).to_numpy()
        cols = [c for c in pt if c.startswith(lang + ":")]
        g = pt.loc[m, cols].groupby(year[m]).sum()
        w = mt.loc[m, "n_words"].groupby(year[m]).sum()
        n = year[m].value_counts()
        ok = n[n >= MIN_SPEECHES_YEAR].index
        g, w = g.loc[g.index.isin(ok)], w.loc[w.index.isin(ok)]
        tests = [("real", BASELINE, PATTERN_TARGETS[p]), ("placebo", PLACEBO[0], list(PLACEBO[1]))]
        for test, base, targets in tests:
            for y in [t for t in targets if t in g.index]:
                e = V.excess(g, w, base, y, "rate")
                for col, r in e.iterrows():
                    rows.append({"source": p, "test": test, "year": y, "pattern": col.split(":", 1)[1], "lang": lang,
                                 "count": r["count"], "ratio": r["ratio"], "z": r["z"]})
    return pd.DataFrame(rows)


def fig_patterns(res: pd.DataFrame):
    langs = [lg for lg in ("en", "fr") if lg in set(res["lang"])]
    fig, axes = plt.subplots(len(langs), 1, figsize=(12, 0.42 * res["pattern"].nunique() + 2.6),
                             gridspec_kw={"height_ratios": [res[res.lang == lg]["pattern"].nunique() for lg in langs]})
    axes = np.atleast_1d(axes)
    for ax, lang in zip(axes, langs):
        s = res[res.lang == lang]
        s = s.assign(col=[f"{label(p)}\n{'placebo ' if t == 'placebo' else ''}{y}" for p, t, y in
                          zip(s["source"], s["test"], s["year"])])
        order = list(dict.fromkeys(s.sort_values(["source", "test", "year"], ascending=[True, True, True])["col"]))
        order = [c for c in order if "placebo" in c] + [c for c in order if "placebo" not in c]
        zt = s.pivot_table(index="pattern", columns="col", values="z").reindex(columns=order)
        rt = s.pivot_table(index="pattern", columns="col", values="ratio").reindex(columns=order)
        zt = zt.reindex(list(PATTERNS[lang]))
        rt = rt.reindex(zt.index)
        ax.imshow(zt.clip(-6, 6).to_numpy(), cmap=DIV_CMAP, vmin=-6, vmax=6, aspect="auto")
        ax.grid(False)
        for i in range(zt.shape[0]):
            for j in range(zt.shape[1]):
                z, r = zt.iat[i, j], rt.iat[i, j]
                if np.isfinite(z):
                    ax.text(j, i, f"×{r:.1f}", ha="center", va="center", fontsize=7.5,
                            color=INK["surface"] if abs(z) > 4 else INK["primary"],
                            fontweight="bold" if abs(z) > 2 else "normal")
        ax.set_xticks(range(len(order)), order, fontsize=7.5)
        ax.set_yticks(range(len(zt)), zt.index, fontsize=8.5)
        n_pl = sum("placebo" in c for c in order)
        ax.axvline(n_pl - 0.5, color=INK["surface"], linewidth=4)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
    finish(fig, "LLM sentence patterns, beyond single words",
           "Rate of each construction vs its linear trend; cell = ratio, colour = z (red above, blue below, saturated at "
           "±6), bold = |z| > 2; left of the white line: placebo years 2018–19 with a 2012–17 trend")
    return (fig, "These constructions are typical of chatbot prose but are not in the word lists, so they give evidence "
                 "independent of figures 07–11. A pattern that turns red in the real years while its placebo cells stay "
                 "pale is a candidate; the English 'list of three' and French 'liste de trois' are generic controls.",
            res.round(3))


# ------------------------------------------------------- 22. homogeneity ---
def homogeneity(df: pd.DataFrame, mt: pd.DataFrame, per_cell: int = 800, reps: int = 3, words=(100, 1500),
                seed: int = 0) -> pd.DataFrame:
    """Mean pairwise cosine similarity of TF-IDF vectors among speeches of one half-year (templates once)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    rng = np.random.default_rng(seed)
    keep = mt["first_of_template"].to_numpy() & mt["n_words"].between(*words).to_numpy() & \
        (df["_date"] >= "2015-01-01").to_numpy()
    rows = []
    groups = {p: (df[C.SOURCE] == p).to_numpy() for p in RECENT_SOURCES}
    us = groups["us_congress"]
    tribute = df.loc[us, C.TEXT].fillna("").str.contains(TRIBUTE, case=False, regex=True)
    tr = np.zeros(len(df), bool)
    tr[np.flatnonzero(us)[tribute.to_numpy()]] = True
    groups["us_congress · tributes"] = tr
    for name, m in groups.items():
        sel = np.flatnonzero(keep & m)
        fit = rng.choice(sel, size=min(len(sel), 30_000), replace=False)
        vec = TfidfVectorizer(token_pattern=V.LOWERCASE_WORD, lowercase=False, min_df=5, max_df=0.5,
                              sublinear_tf=True, max_features=50_000).fit(df[C.TEXT].iloc[fit].fillna(""))
        half = _half(df["_date"].iloc[sel]).to_numpy()
        for h in np.unique(half):
            cell = sel[half == h]
            if len(cell) < 200:
                continue
            for r in range(reps):
                pick = rng.choice(cell, size=min(len(cell), per_cell), replace=False)
                X = vec.transform(df[C.TEXT].iloc[pick].fillna(""))
                n = X.shape[0]
                tot = np.asarray(X.sum(axis=0)).ravel()
                sim = (tot @ tot - n) / (n * (n - 1))       # rows are L2-normalised: mean off-diagonal cosine
                rows.append({"group": name, "half": h, "rep": r, "mean cosine": sim, "n": n})
    return pd.DataFrame(rows)


def fig_homogeneity(res: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ends, tables = [], {}
    for name, g in res.groupby("group"):
        p = name.split(" ·")[0]
        agg = g.groupby("half")["mean cosine"].agg(["mean", "min", "max"])
        base = agg.loc[(agg.index >= 2019) & (agg.index < 2022.9), "mean"].mean()
        idx = agg / base * 100
        dashed = "tributes" in name
        x = idx.index + 0.25
        ax.fill_between(x, idx["min"], idx["max"], color=C.PALETTE[p], alpha=0.12, linewidth=0)
        ax.plot(x, idx["mean"], color=C.PALETTE[p], linewidth=1.3 if dashed else 2, linestyle="--" if dashed else "-")
        ends.append((x[-1], idx["mean"].iloc[-1], label(p) + (" (tributes only)" if dashed else ""), C.PALETTE[p]))
        tables[name] = idx["mean"].round(1)
    ax.axhline(100, color=INK["secondary"], linewidth=0.9)
    release_marks(ax)
    end_labels(ax, ends)
    ax.set_ylabel("mean pairwise similarity (2019–22 = 100)")
    ax.set_xlabel("half-year")
    finish(fig, "Do speeches become more alike?",
           "Mean cosine similarity between TF-IDF vectors of speeches of the same half-year (100–1,500 words, templates "
           "once); band = 3 random samples")
    return (fig, "If many offices drafted with the same assistant, their texts should converge (Kobak et al. call it "
                 "homogenisation). A crowded agenda also raises similarity (one big bill dominates), so only a rise that "
                 "lasts and is larger than the pre-2022 swings counts.", pd.DataFrame(tables))


# ---------------------------------------------------------- 23. themes ---
def theme_excess(df: pd.DataFrame, mt: pd.DataFrame, min_speeches: int = 120) -> pd.DataFrame:
    from ...common.themes import ThemeCounter

    sel = (df["_date"] >= "2019-01-01").to_numpy()
    theme = pd.Series("none", index=df.index)
    theme[sel] = ThemeCounter().dominant(df.loc[sel, C.TEXT])
    per = np.where((df["_date"] >= "2019-01-01") & (df["_date"] < CHATGPT), "pre",
                   np.where(df["_date"] >= "2023-01-01", "post", ""))
    rows = []
    for p in RECENT_SOURCES:
        m = (df[C.SOURCE] == p).to_numpy() & (per != "")
        f = pd.DataFrame({"t": theme[m].to_numpy(), "per": per[m], "m": mt.loc[m, "n_markers"].to_numpy(),
                          "w": mt.loc[m, "n_words"].to_numpy()})
        g = f.groupby(["t", "per"]).agg(m=("m", "sum"), w=("w", "sum"), n=("m", "size")).unstack("per")
        rate = g["m"] / g["w"]
        tot = f.groupby("per")[["m", "w"]].sum()
        raw = (tot.loc["post", "m"] / tot.loc["post", "w"]) / (tot.loc["pre", "m"] / tot.loc["pre", "w"])
        wpre = g["w"]["pre"] / g["w"]["pre"].sum()
        std = (rate["post"].fillna(rate["pre"]) * wpre).sum() / (rate["pre"] * wpre).sum()
        for t in g.index:
            if g["n"].loc[t].min() < min_speeches:
                continue
            mp, mq = g["m"].loc[t, "pre"], g["m"].loc[t, "post"]
            ratio = rate.loc[t, "post"] / rate.loc[t, "pre"]
            se = np.sqrt(1 / max(mp, 1) + 1 / max(mq, 1))
            rows.append({"source": p, "theme": "no policy theme" if t == "none" else t, "ratio": ratio, "lo": ratio * np.exp(-1.96 * se),
                         "hi": ratio * np.exp(1.96 * se), "speeches pre": int(g["n"].loc[t, "pre"]),
                         "speeches post": int(g["n"].loc[t, "post"]), "chamber raw ratio": raw,
                         "chamber standardised ratio": std})
    return pd.DataFrame(rows)


def fig_themes(res: pd.DataFrame):
    srcs = [p for p in RECENT_SOURCES if p in set(res["source"])]
    themes = (res[res.source == "us_congress"].sort_values("ratio")["theme"].tolist()
              if "us_congress" in srcs else sorted(res["theme"].unique()))
    themes += [t for t in sorted(res["theme"].unique()) if t not in themes]
    fig, axes = plt.subplots(1, len(srcs), figsize=(13, 0.34 * len(themes) + 2.4), sharey=True, sharex=True)
    pos = {t: i for i, t in enumerate(themes)}
    for ax, p in zip(np.atleast_1d(axes), srcs):
        s = res[res.source == p]
        y = s["theme"].map(pos)
        ax.hlines(y, s["lo"], s["hi"], color=C.PALETTE[p], linewidth=1.4)
        ax.scatter(s["ratio"], y, s=36, color=C.PALETTE[p], edgecolor=INK["surface"], linewidth=0.8, zorder=3)
        ax.axvline(1, color=INK["secondary"], linewidth=0.9)
        raw, std = s["chamber raw ratio"].iloc[0], s["chamber standardised ratio"].iloc[0]
        ax.axvline(raw, color=C.PALETTE[p], linewidth=1, linestyle="--")
        ax.set_title(f"{label(p)}\nall ×{raw:.2f} · same theme mix ×{std:.2f}", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(plt.FixedLocator([0.5, 0.75, 1, 1.5, 2, 3]))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"×{v:g}"))
        ax.set_xlabel("marker rate 2023+ ÷ 2019–22")
    first = np.atleast_1d(axes)[0]
    first.set_yticks(range(len(themes)), [t.replace("_", " ") for t in themes], fontsize=8.5)
    first.set_ylim(-0.6, len(themes) - 0.4)
    finish(fig, "Is the rise everywhere, or in a few topics?",
           "LLM-marker rate after vs before ChatGPT within each theme (dominant theme of the speech, 95 % CI); "
           "dashed = whole chamber")
    return (fig, "If the US rise came from a change of agenda, it would sit in a few themes and vanish once the theme mix "
                 "is held at its 2019–22 shares ('same theme mix' in the title). A rise in most themes, with the "
                 "standardised ratio close to the raw one, is a change of wording, not of subject. 'No policy theme' "
                 "collects speeches with fewer than two theme terms: in the US, mostly tributes and recognitions.",
            res.round(3))


# ------------------------------------------------- helper for quick renders ---
def render_jobs(recent: pd.DataFrame, mt: pd.DataFrame) -> dict:
    from .analysis import marker_set_excess

    return {
        "16": lambda: fig_event_study(event_study(recent, mt)),
        "17": lambda: fig_tribute_slope(tribute_slope(recent, mt)),
        "18": lambda: fig_power(power_analysis(recent, mt, reps=60)),
        "19": lambda: fig_false_positive(false_positive_check(load_controls(), recent, marker_set_excess(recent, mt))),
        "20": lambda: fig_excess_scatter(excess_words(recent)),
        "21": lambda: fig_patterns(pattern_excess(recent, mt, pattern_table(recent))),
        "22": lambda: fig_homogeneity(homogeneity(recent, mt, reps=2)),
        "23": lambda: fig_themes(theme_excess(recent, mt)),
    }

/* Track 5 report. Reads window.SITE (data.js, built by `python -m src.t5_llm_detector site`).
   One page shown at a time (hash router); charts are hand-written SVG, no library, works offline and from file://. */
(function () {
  "use strict";
  const S = window.SITE || {};
  const E = S.eda || {};
  const D = S.detector || {};
  const B = D.baselines || null;
  const RUNS = D.runs || [];
  const CMP = S.compare || {};
  // zero-shot scores (perplexity / Binoculars) need a GPU run: hidden everywhere until a run brings them back
  const HAS_ZS = RUNS.some((r) => (r.zero_shot || []).length);
  const SRC = ["assemblee", "senat", "us_congress"];
  const LBL = Object.assign({ assemblee: "Assemblée nationale", senat: "Sénat", us_congress: "US Congress", uk_commons: "UK Commons", italia: "Italia" }, S.labels || {});
  const SHORT = { assemblee: "Assemblée", senat: "Sénat", us_congress: "US Congress", uk_commons: "UK Commons", italia: "Italy" };
  const THEME = S.theme_labels || {};
  const REL = S.releases || { "ChatGPT": 2022.91, "GPT-4": 2023.2, "GPT-4o": 2024.36 };
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const el = (tag, attrs = {}, html) => { const e = document.createElement(tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (html != null) e.innerHTML = html; return e; };
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const color = (src) => css(`--s-${src}`) || "#888";
  const fmt = (v, d = 2) => (v == null || !isFinite(v)) ? "–" : (+v).toFixed(d);
  const pct = (v, d = 1) => (v == null || !isFinite(v)) ? "–" : `${(+v).toFixed(d)} %`;
  const int = (v) => (v == null || !isFinite(v)) ? "–" : Math.round(v).toLocaleString("en");
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const mean = (a) => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
  const NS = "http://www.w3.org/2000/svg";

  /* ------------------------------------------------------------ detectors */
  // Every speech-level detector with a per-chamber, per-half-year flagged share, in one list.
  const DETS = [];
  (function collect() {
    const fromBase = (key) => {
      if (!B) return null;
      const rows = B.prevalence.filter((r) => r.detector === key);
      if (!rows.length) return null;
      const out = {}; rows.forEach((r) => (out[r.source] = out[r.source] || []).push(r)); return out;
    };
    const lex = fromBase("lexicon");
    DETS.push({ key: "lexicon", name: "Lexicon threshold", cvar: "--d-1", kind: "label-free",
      how: "LLM-marker words per 1,000 words; flagged above the 99th percentile of the chamber's 2019–21 speeches",
      trained: "nothing: fixed word lists from the literature", scope: "all three chambers",
      prev: lex || (E.llm_prevalence ? Object.fromEntries(Object.entries(E.llm_prevalence).map(([s, pts]) => [s, pts.map((p) => ({ half: p[0], flagged_pct: p[1] }))])) : null),
      cross: B ? B.crossings.filter((r) => r.detector === "lexicon") : [], status: lex ? "computed" : (E.llm_prevalence ? "EDA (fig. 11)" : "pending") });
    const mix = fromBase("mixture");
    DETS.push({ key: "mixture", name: "Poisson mixture", cvar: "--d-2", kind: "label-free, unsupervised",
      how: "19 US style markers; human vs AI-assisted Poisson rates, share α fitted by maximum likelihood; flagged if P(AI) > 0.5",
      trained: "US train split, 2019–22 vs 2024 (posterior on the test split)", scope: "US Congress",
      prev: mix, cross: B ? B.crossings.filter((r) => r.detector === "mixture") : [], status: mix ? "computed" : "pending" });
    const v0b = fromBase("tfidf_v0");
    const v0csv = D.v0_prevalence ? Object.fromEntries(Object.entries(D.v0_prevalence).map(([s, pts]) => [s, pts.map((p) => ({ half: p[0], flagged_pct: p[1] }))])) : null;
    DETS.push({ key: "tfidf_v0", name: "TF-IDF v0 (Qwen 0.5B pairs)", cvar: "--d-3", kind: "supervised, synthetic labels",
      how: "character 2–5-gram TF-IDF + logistic regression, one model per language; flagged above the 99th percentile of 2016–21 scores",
      trained: "human vs Qwen2.5-0.5B rewrites of 600 pre-2022 speeches", scope: "all three chambers",
      prev: v0b || v0csv, cross: B ? B.crossings.filter((r) => r.detector === "tfidf_v0") : [], status: v0b ? "computed" : v0csv ? "first report" : "pending" });
    const pal = ["--d-4", "--d-5", "--d-6", "--d-1", "--d-2", "--d-3"];
    RUNS.forEach((r, i) => {
      const prev = {}; (r.prevalence || []).forEach((p) => (prev[p.source] = prev[p.source] || []).push(p));
      const unseen = (r.unseen_generator || []).map((u) => u.auc).filter((v) => v != null);
      DETS.push({ key: `run:${r.run}`, run: r, name: r.label || r.run, cvar: pal[i % pal.length], kind: "supervised, synthetic labels",
        how: r.detector_label + (r.encoder && !String(r.detector).startsWith("tfidf") ? ` (${r.encoder})` : ""),
        // the config only says "all": name the generator(s) actually used, with their pair counts
        trained: Object.keys(r.generators_used || {}).length
          ? Object.entries(r.generators_used).map(([g, n]) => `${g} (${n} pairs)`).join(" + ") + " · rewrite, polish, draft"
          : `${(r.generators || []).join(" + ")} · ${(r.tasks || []).join(", ")}`,
        scope: r.long_only && r.scored_words ? `all three chambers, speeches of ${r.scored_words[0]}–${r.scored_words[1]} words` : "all three chambers",
        auc: mean(Object.values(r.auc || {}).filter((v) => v != null)), unseen: mean(unseen),
        prev, cross: r.crossings || [], status: "trained run", dash: true });
    });
  })();
  const detColor = (d) => css(d.cvar) || "#888";
  const activeDets = DETS.filter((d) => d.prev);

  /* ---------------------------------------------------------------- tooltip */
  const tip = $("#tip");
  function showTip(html, x, y) {
    tip.innerHTML = html; tip.classList.add("on");
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let left = x + 14, top = y - h - 10;
    if (left + w > window.scrollX + document.documentElement.clientWidth - 8) left = x - w - 14;
    if (top < window.scrollY + 8) top = y + 16;
    tip.style.left = `${Math.max(8, left)}px`; tip.style.top = `${top}px`;
  }
  const hideTip = () => tip.classList.remove("on");
  const toast = (msg) => { const t = $("#toast"); t.textContent = msg; t.classList.add("on"); clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("on"), 1800); };

  /* ------------------------------------------------------------ svg helpers */
  function svg(w, h) { const s = document.createElementNS(NS, "svg"); s.setAttribute("viewBox", `0 0 ${w} ${h}`); s.setAttribute("width", w); s.setAttribute("height", h); s.setAttribute("role", "img"); return s; }
  function add(parent, tag, attrs = {}, text) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; parent.appendChild(e); return e; }
  const lin = (d0, d1, r0, r1) => { const f = (v) => r0 + (v - d0) / (d1 - d0 || 1) * (r1 - r0); f.inv = (p) => d0 + (p - r0) / (r1 - r0) * (d1 - d0); return f; };
  function ticks(lo, hi, n = 5) {
    const span = hi - lo || 1, step0 = Math.pow(10, Math.floor(Math.log10(span / n))), err = span / n / step0;
    const step = step0 * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out;
  }
  const halfFmt = (x) => { const y = Math.floor(x); return `${y} ${x - y >= 0.5 ? "H2" : "H1"}`; };

  /* -------------------------------------------------------------- xy chart */
  function xy(container, o) {
    const W = Math.max(300, container.clientWidth || 700), narrow = W < 560;
    const H = o.height || (narrow ? 260 : 340);
    const m = { t: o.events ? 44 : 16, r: o.endLabels && !narrow ? 150 : 16, b: 30, l: 50 };
    const s = svg(W, H);
    const all = [];
    o.series.forEach((se) => { (se.pts || []).forEach((p) => p[1] != null && all.push(p[1])); (se.band || se.whisk || []).forEach((p) => { if (p[1] != null) all.push(p[1]); if (p[2] != null) all.push(p[2]); }); });
    if (!all.length) { container.innerHTML = `<p class="small">No data.</p>`; return; }
    let [y0, y1] = o.y || [Math.min(...all), Math.max(...all)];
    if (o.ref != null) { y0 = Math.min(y0, o.ref); y1 = Math.max(y1, o.ref); }
    if (!o.y) { const pad = (y1 - y0) * 0.08 || 1; y0 = o.zeroBase ? 0 : y0 - pad; y1 += pad; }
    const [x0, x1] = o.x;
    const X = lin(x0, x1, m.l, W - m.r), Y = lin(y0, y1, H - m.b, m.t);
    ticks(y0, y1, narrow ? 4 : 5).forEach((v) => { add(s, "line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "gl" }); add(s, "text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, (o.yFmt || ((v) => v))(v)); });
    if (o.releases !== false) {
      const xr = REL["ChatGPT"];
      if (xr < x1) add(s, "rect", { x: X(Math.max(xr, x0)), y: m.t, width: X(x1) - X(Math.max(xr, x0)), height: H - m.b - m.t, class: "post" });
      Object.entries(REL).forEach(([name, xv], i) => {
        if (xv <= x0 || xv >= x1) return;
        add(s, "line", { x1: X(xv), x2: X(xv), y1: m.t, y2: H - m.b, class: "rel" });
        if (!narrow || i === 0) add(s, "text", { x: X(xv) + 3, y: m.t + 9 + i * 12, class: "rel-t" }, name);
      });
    }
    (o.xTicks || ticks(x0, x1, narrow ? 4 : 8).filter((v) => Number.isInteger(v))).forEach((v) => add(s, "text", { x: X(v), y: H - m.b + 18, "text-anchor": "middle" }, v));
    add(s, "line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "ax" });
    if (o.ref != null) add(s, "line", { x1: m.l, x2: W - m.r, y1: Y(o.ref), y2: Y(o.ref), class: "ref" });
    if (o.yLabel) add(s, "text", { x: 12, y: (H - m.b + m.t) / 2, transform: `rotate(-90 12 ${(H - m.b + m.t) / 2})`, "text-anchor": "middle" }, o.yLabel);
    const ends = [];
    o.series.forEach((se) => {
      if (se.band && se.band.length) {
        const b = se.band.filter((p) => p[1] != null && p[2] != null), segs = [[]];
        b.forEach((p, i) => { if (i && se.gap && p[0] - b[i - 1][0] > se.gap) segs.push([]); segs[segs.length - 1].push(p); });
        segs.filter((g) => g.length > 1).forEach((g) => {        // one band per contiguous run: never bridge a gap
          const up = g.map((p) => `${X(p[0])},${Y(p[2])}`), dn = g.slice().reverse().map((p) => `${X(p[0])},${Y(p[1])}`);
          add(s, "polygon", { points: up.concat(dn).join(" "), fill: se.color, opacity: 0.12 });
        });
      }
      if (se.whisk) se.whisk.forEach((p) => add(s, "line", { x1: X(p[0]), x2: X(p[0]), y1: Y(p[1]), y2: Y(p[2]), stroke: se.color, "stroke-width": 1.6, opacity: 0.8 }));
      const pts = (se.pts || []).filter((p) => p[1] != null);
      if (!se.noLine && pts.length > 1) {
        let d = "", prev = null;
        pts.forEach((p) => { d += (prev == null || (se.gap && p[0] - prev > se.gap) ? "M" : "L") + `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`; prev = p[0]; });
        add(s, "path", { d, fill: "none", stroke: se.color, "stroke-width": se.width || 2.2, "stroke-dasharray": se.dash ? "6 4" : "none", "stroke-linejoin": "round", "stroke-linecap": "round" });
      }
      if (se.dots) pts.forEach((p, i) => add(s, "circle", { cx: X(p[0]), cy: Y(p[1]), r: se.r || 3.4, fill: se.open && se.open[i] ? css("--surface") : se.color, stroke: se.color, "stroke-width": 1.6 }));
      if (o.endLabels && pts.length && !se.noEnd) ends.push({ x: X(pts[pts.length - 1][0]), y: Y(pts[pts.length - 1][1]), t: se.name, c: se.color });
    });
    if (o.endLabels && !narrow) {
      ends.sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
      ends.forEach((e) => add(s, "text", { x: e.x + 8, y: e.y + 4, class: "end", style: `fill:${e.c}` }, e.t.length > 22 ? e.t.slice(0, 21) + "…" : e.t));
    }
    if (o.events) drawEvents(s, o.events, X, m, H, x0, x1);
    const hl = add(s, "line", { y1: m.t, y2: H - m.b, class: "hover-line", opacity: 0 });
    const ov = add(s, "rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.b - m.t, fill: "transparent" });
    const xs = [...new Set(o.series.flatMap((se) => (se.pts || []).map((p) => p[0])))].sort((a, b) => a - b);
    const move = (ev) => {
      const r = s.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
      const xv = X.inv(px); let best = xs[0]; xs.forEach((v) => { if (Math.abs(v - xv) < Math.abs(best - xv)) best = v; });
      if (best == null) return;
      hl.setAttribute("x1", X(best)); hl.setAttribute("x2", X(best)); hl.setAttribute("opacity", 1);
      const rows = o.series.map((se) => { const i = (se.pts || []).findIndex((p) => Math.abs(p[0] - best) < 1e-6); if (i < 0 || se.pts[i][1] == null) return ""; const extra = se.tip ? se.tip(i) : ""; return `<div><span class="dot" style="background:${se.color}"></span> ${esc(se.name)}: <b>${(o.tipFmt || o.yFmt || fmt)(se.pts[i][1])}</b>${extra}</div>`; }).join("");
      if (!rows) return hideTip();
      showTip(`<div style="opacity:.75">${o.xLabelFmt ? o.xLabelFmt(best) : best}</div>${rows}`, ev.pageX, ev.pageY);
    };
    ov.addEventListener("mousemove", move); ov.addEventListener("touchstart", (e) => move(e.touches[0]), { passive: true });
    ov.addEventListener("mouseleave", () => { hl.setAttribute("opacity", 0); hideTip(); });
    container.innerHTML = ""; container.appendChild(s);
    if (o.legend || (o.endLabels && narrow)) {
      const lg = el("div", { class: "legend" });
      o.series.filter((se) => !se.noEnd).forEach((se) => lg.appendChild(el("span", {}, `<span class="ln${se.dash ? " dash" : ""}" style="border-color:${se.color}"></span>${esc(se.name)}`)));
      container.appendChild(lg);
    }
  }

  /* ---------------------------------------------------------- dot rows (svg) */
  function dotRows(container, o) {
    const W = Math.max(300, container.clientWidth || 700), narrow = W < 560;
    const lw = narrow ? Math.min(160, W * 0.4) : 200, rh = 26, m = { t: 8, r: 16, b: 36, l: lw };
    const H = m.t + m.b + o.rows.length * rh;
    const s = svg(W, H);
    const f = o.log ? Math.log : (v) => v;
    const X = lin(f(o.domain[0]), f(o.domain[1]), m.l, W - m.r), XV = (v) => X(f(Math.min(Math.max(v, o.domain[0]), o.domain[1])));
    o.rows.forEach((r, i) => { if (i % 2 === 0) add(s, "rect", { x: 0, y: m.t + i * rh, width: W, height: rh, fill: css("--surface-2") }); });
    (o.ticks || ticks(o.domain[0], o.domain[1], narrow ? 4 : 6)).forEach((v) => {
      add(s, "line", { x1: XV(v), x2: XV(v), y1: m.t, y2: H - m.b, class: "gl" });
      add(s, "text", { x: XV(v), y: H - m.b + 16, "text-anchor": "middle" }, o.tickFmt ? o.tickFmt(v) : v);
    });
    (o.refs || []).forEach((v) => add(s, "line", { x1: XV(v), x2: XV(v), y1: m.t, y2: H - m.b, class: "ref" }));
    if (o.xLabel) add(s, "text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, o.xLabel);
    o.rows.forEach((r, i) => {
      const y = m.t + i * rh + rh / 2;
      add(s, "text", { x: m.l - 10, y: y + 4, "text-anchor": "end", style: `fill:${css("--ink")};font-size:${narrow ? 11 : 12}px` }, r.label.length > Math.floor(lw / 6.4) ? r.label.slice(0, Math.floor(lw / 6.4) - 1) + "…" : r.label);
      r.pts.forEach((p) => {
        if (p.v == null) return;
        if (p.lo != null && p.hi != null) add(s, "line", { x1: XV(p.lo), x2: XV(p.hi), y1: y + (p.dy || 0), y2: y + (p.dy || 0), stroke: p.color, "stroke-width": 1.8, opacity: 0.75 });
        const c = add(s, "circle", { cx: XV(p.v), cy: y + (p.dy || 0), r: 5, fill: p.open ? css("--surface") : p.color, "fill-opacity": p.alpha ?? 1, stroke: p.color, "stroke-width": 1.8 });
        if (p.tip) { c.addEventListener("mousemove", (ev) => showTip(p.tip, ev.pageX, ev.pageY)); c.addEventListener("mouseleave", hideTip); c.addEventListener("touchstart", (ev) => showTip(p.tip, ev.touches[0].pageX, ev.touches[0].pageY), { passive: true }); }
      });
    });
    container.innerHTML = ""; container.appendChild(s);
  }

  /* -------------------------------------------------------------- html bars */
  function bars(container, rows, o = {}) {
    const max = o.max || Math.max(...rows.map((r) => Math.max(r.v || 0, r.v2 || 0)), 1e-9);
    container.innerHTML = rows.map((r) => {
      const w = Math.max(0, Math.min(100, (r.v || 0) / max * 100));
      const w2 = r.v2 != null ? `<span class="fl2" style="width:${Math.max(0, Math.min(100, r.v2 / max * 100))}%"></span>` : "";
      const one = o.ref != null ? `<span class="one" style="left:${Math.min(100, o.ref / max * 100)}%"></span>` : "";
      return `<div class="bar-row" title="${esc(r.title || "")}"><span class="nm">${r.label}</span><span class="tr"><span class="fl" style="width:${w}%;background:${r.color}"></span>${w2}${one}</span><span class="vl">${r.text ?? fmt(r.v)}</span></div>`;
    }).join("");
  }
  function seg(container, onChange) {
    container.addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b || b.disabled) return;
      container.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === b));
      onChange(b.dataset.v);
    });
    const on = container.querySelector('[aria-pressed="true"]'); return on ? on.dataset.v : null;
  }
  const table = (cols, rows) => `<table class="t"><thead><tr>${cols.map((c) => `<th class="${c.r ? "r" : ""}">${c.h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td class="${c.r ? "r" : ""}">${c.f(r)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  const chamber = (s) => `<span class="dot" style="background:${color(s)}"></span> ${SHORT[s] || s}`;

  /* ================================================================ router */
  const pages = $$("article.page");
  const renderers = {};          // page id -> [fn]
  const on = (page, fn) => (renderers[page] = renderers[page] || []).push(fn);
  let current = null;
  function buildNav() {
    const nav = $("#nav"); let grp = null, html = "";
    pages.forEach((p) => {
      if (p.dataset.group !== grp) { grp = p.dataset.group; html += `<div class="grp">${esc(grp)}</div>`; }
      html += `<a href="#${p.id}" data-p="${p.id}">${esc(p.dataset.title)}</a>`;
    });
    nav.innerHTML = html;
  }
  function show(id) {
    const page = pages.find((p) => p.id === id) || pages[0];
    current = page.id;
    pages.forEach((p) => (p.hidden = p !== page));
    $$("#nav a").forEach((a) => a.classList.toggle("on", a.dataset.p === page.id));
    $("#topbar-title").textContent = page.dataset.title;
    document.title = `${page.dataset.title} · Legislatures & Generative AI`;
    const i = pages.indexOf(page), pv = pages[i - 1], nx = pages[i + 1];
    $("#pager").innerHTML = (pv ? `<a href="#${pv.id}"><small>← Previous</small>${esc(pv.dataset.title)}</a>` : "") + (nx ? `<a class="nx" href="#${nx.id}"><small>Next →</small>${esc(nx.dataset.title)}</a>` : "");
    document.body.classList.remove("nav-open");
    renderPage(page.id);
    window.scrollTo(0, 0);
    requestAnimationFrame(() => window.scrollTo(0, 0));   // after the browser's own jump to the element with that id
  }
  function renderPage(id) { (renderers[id] || []).forEach((f) => { try { f(); } catch (e) { console.error(e); } }); }
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));
  let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => current && renderPage(current), 120); });

  /* ============================================================= OVERVIEW */
  const DESC = {
    data: "Which chambers can answer, and which serve as controls.", vocabulary: "Chatbot-typical words, one by one and as an index.",
    trend: "Each year against its own 2015–22 trend, with intervals.", themes: "The marker rise within each policy theme.",
    sentences: "\"A testament to\", \"Moreover,\": LLM sentence patterns.", robustness: "False alarms, statistical power, genres, emotion.",
    detectors: "Lexicon, Poisson mixture and TF-IDF detectors side by side.", long: "The AI-like share among speeches of 300+ words.",
    trained: "Detectors trained on AI rewrites; the model zoo.", where: "Flags by genre, length and theme.",
    "themes-time": "What each parliament talks about, with key events.", countries: "Emotion across languages, corrected with a Strasbourg baseline.",
    institutions: "Lower vs upper house, with topics, formats and size controlled.", limits: "What the evidence can and cannot say.",
    reproduce: "Commands to rebuild every number, and the logs.", figures: "Every static figure of the analysis reports." };
  const FLOW = [
    { t: "Data", k: "551,850 speeches", body: `<ul class="clean"><li>Assemblée nationale, Sénat and US Congress since 2010 (train and test splits together).</li>
      <li>ChatGPT: 30 Nov 2022. After it: Assemblée 39,345 · Sénat 39,074 · US Congress 11,867 speeches.</li>
      <li>UK Commons (to 2019) and Italy (to 2022) never saw ChatGPT, so they serve as <b>controls</b>.</li></ul>`, links: [["data", "Data & coverage"]] },
    { t: "Population traces", k: "words, trends, patterns", body: `<ul class="clean"><li>Chatbot-typical marker words fixed from the literature <i>before</i> looking at the data.</li>
      <li>Each year against its 2015–22 trend, word discovery replicated on the test split, LLM sentence patterns.</li>
      <li>Placebo dates, templates counted once, theme mix held fixed.</li></ul>`, links: [["vocabulary", "Vocabulary"], ["trend", "Trend test"], ["sentences", "Sentence patterns"]] },
    { t: "Speech-level detectors", k: "", body: "", links: [["detectors", "Detectors compared"], ["long", "Long speeches"], ["trained", "Trained detectors"]] },
    { t: "Checks & comparisons", k: "controls, languages, institutions", body: `<ul class="clean"><li>Fake release dates in the UK and Italy; power by injecting markers into real speeches.</li>
      <li>Cross-country emotion corrected for language using the same European Parliament debates in English, French and Italian.</li>
      <li>Lower vs upper houses at equal topic, format, length and year.</li></ul>`, links: [["robustness", "Robustness"], ["countries", "Across countries"], ["institutions", "Within countries"]] },
  ];

  function verdictFor(src) {
    const rows = [], ES = (E.event_study || {})[src] || [], last = ES.filter((r) => !r["in baseline"]).slice(-1)[0];
    const control = src === "uk_commons" || src === "italia";
    if (control) {
      const F = (E.false_positive || []).filter((r) => r.source === src);
      const zmax = Math.max(...F.map((r) => Math.abs(r.z))), mk = F.reduce((a, r) => a + r.markers, 0);
      rows.push({ ok: zmax < 2.5, t: `Marker rate vs trend at a <b>fake</b> release date (${F.map((r) => r.year).join(", ")})`, v: `max |z| ${fmt(zmax, 1)}`, link: "robustness" });
      rows.push({ ok: mk === 0, t: "Chatbot marker words among the words that rose", v: `${mk}`, link: "robustness" });
      rows.push({ ok: true, neutral: true, t: `Series ends in ${src === "uk_commons" ? "2019" : "2022"}, before generative AI was widespread`, v: "control", link: "data" });
      return { status: "control", badge: "Control · no false alarm", head: `${LBL[src]} never saw ChatGPT, so a sound test must find nothing here. It finds nothing.`, rows };
    }
    if (last) rows.push({ hit: last.z > 3, t: `LLM-marker rate in ${last.year} vs its 2015–22 trend`, v: `×${fmt(last.ratio)} · z ${fmt(last.z, 1)}`, link: "trend" });
    const dets = activeDets.map((d) => ({ d, r: beforeAfter(d, src) })).filter((x) => x.r);
    const up = dets.filter((x) => x.r.after > x.r.before * 1.3);
    if (dets.length) rows.push({ hit: up.length === dets.length && dets.length > 1, warn: up.length > 0 && up.length < dets.length, t: `Detectors flagging ≥ 30 % more speeches after ChatGPT <span class="small">(${dets.map((x) => `${esc(x.d.name)} ×${fmt(x.r.after / Math.max(x.r.before, 0.05), 1)}`).join(" · ")})</span>`, v: `${up.length} / ${dets.length}`, link: "detectors" });
    // long speeches: trained detectors only, each with its own threshold
    const LR = ((CMP.long || {}).summary || []).filter((r) => r.detector.startsWith("run:") && r.source === src && r.min_words === (CMP.long || {}).meta?.main_threshold);
    const LS = LR.filter((r) => r.diff_lo > 0);
    if (LR.length) rows.push({ hit: LS.length >= 2, warn: LS.length === 1, t: `Long speeches (≥ ${CMP.long.meta.main_threshold} words): trained detectors with a significant rise <span class="small">(${LR.map((r) => `${esc((RUNS.find((x) => `run:${x.run}` === r.detector) || {}).short_label || r.detector)} ${fmt(r.before, 1)}→${fmt(r.after, 1)} %`).join(" · ")})</span>`, v: `${LS.length} / ${LR.length}`, link: "long" });
    const pbest = {};
    (E.patterns || []).filter((r) => r.source === src && r.test === "real" && r.z > 3).forEach((r) => { if (!pbest[r.pattern] || r.z > pbest[r.pattern].z) pbest[r.pattern] = r; });
    const pat = Object.values(pbest).sort((a, b) => b.z - a.z);
    rows.push({ hit: pat.length > 0, t: "LLM sentence patterns above trend (z > 3)", v: pat.length ? pat.slice(0, 2).map((r) => `"${esc(r.pattern)}" ×${fmt(r.ratio, 1)} <span class="small">(${r.year})</span>`).join(", ") : "none", link: "sentences" });
    const pw = (E.power || []).find((r) => r.setup === "real" && r.source === src && r.lambda === 3);
    if (pw && pw.mds != null) rows.push({ neutral: true, ok: true, t: "Smallest AI-drafted share the trend test would have caught (chatbot intensity)", v: `${pw.mds} %`, link: "robustness" });
    const em = (E.placebo_emotion || []).filter((r) => r.source === src);
    if (em.length) rows.push({ ok: em.every((r) => r.p > 0.1), neutral: true, t: "Emotion break at ChatGPT vs 37 placebo dates", v: `p ${em.map((r) => fmt(r.p, 2)).join(" / ")}`, link: "robustness" });
    if (last && last.z > 3 && up.length >= 2) return { status: "trace", badge: "Clear trace", head: src === "us_congress" ? "Chatbot-typical wording rose sharply in 2024, mostly in written tributes and recognitions. Every detector agrees." : "Chatbot-typical wording rose well above its trend, and the detectors agree.", rows };
    if (up.length || LS.length) return { status: "weak", badge: "No population trace · unconfirmed signals", head: "The vocabulary follows its usual course. Some detectors move, but not all, and not significantly in every test: a lead to follow, not a finding.", rows };
    return { status: "none", badge: "No detectable trace", head: "Vocabulary, style and emotion all follow their usual course.", rows };
  }

  function overview() {
    $("#meta").innerHTML = `Data generated ${esc(S.generated || "")} · ${activeDets.length} speech-level detectors · ${RUNS.length} trained detector run${RUNS.length === 1 ? "" : "s"} · open models only, no paid API`;
    $("#gen-side").textContent = S.generated ? `data ${S.generated}` : "";
    // hero chart
    const MI = E.marker_index || {};
    $("#hero-src").innerHTML = SRC.map((s) => `<button type="button" data-v="${s}" aria-pressed="${s === "us_congress"}">${SHORT[s].replace("US Congress", "US")}</button>`).join("");
    let hs = seg($("#hero-src"), (v) => { hs = v; drawHero(); });
    const drawHero = () => {
      xy($("#ch-hero"), { x: [2015, 2026.6], ref: 100, height: 280, yLabel: "index, 2016–21 = 100", tipFmt: (v) => fmt(v, 0), xLabelFmt: (x) => halfFmt(x - 0.25), endLabels: true,
        series: SRC.filter((s) => MI[s]).sort((a, b) => (a === hs) - (b === hs)).map((s) => ({ name: SHORT[s], color: s === hs ? color(s) : css("--axis"), width: s === hs ? 3 : 1.5, dots: s === hs, r: 2.8, noEnd: s !== hs, pts: MI[s].all.map((p) => [p[0] + 0.25, p[1]]) })) });
      const pk = (MI[hs] || { all: [] }).all.reduce((m, p) => (p[1] > m[1] ? p : m), [0, 0]);
      $("#hero-cap").innerHTML = `${LBL[hs]}: peak at <b>${fmt(pk[1], 0)}</b> in ${halfFmt(pk[0])} (2016–21 = 100). Shaded: after ChatGPT.`;
    };
    on("overview", drawHero);
    // verdicts
    const VS = ["us_congress", "assemblee", "senat", "uk_commons", "italia"];
    $("#verdict-tabs").innerHTML = VS.map((s) => `<button type="button" role="tab" data-v="${s}" aria-selected="${s === "us_congress"}"><span class="dot" style="background:${color(s)}"></span>${LBL[s]}${s === "uk_commons" || s === "italia" ? ` <span class="pill">control</span>` : ""}</button>`).join("");
    let vs = "us_congress";
    const drawV = () => {
      const v = verdictFor(vs);
      const icon = (r) => r.neutral ? (r.ok ? "✓" : "!") : r.hit ? "●" : r.warn ? "◐" : r.ok ? "✓" : "○";
      const cls = (r) => r.neutral ? "n" : r.hit ? "hit" : r.warn ? "warn" : "ok";
      $("#verdict").innerHTML = `<div class="v-head" style="--c:${color(vs)}"><span class="badge ${v.status}">${v.badge}</span><p>${v.head}</p></div>
        <div class="v-rows">${v.rows.map((r) => `<a class="v-row ${cls(r)}" href="#${r.link}"><span class="ic" aria-hidden="true">${icon(r)}</span><span class="tx">${r.t}</span><span class="vv">${r.v}</span><span class="go" aria-hidden="true">→</span></a>`).join("")}</div>
        <div class="v-legend small"><span>● signal found</span><span>◐ some detectors only</span><span>○ no signal</span><span>✓ check passed</span></div>`;
    };
    $("#verdict-tabs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; vs = b.dataset.v;
      $$("#verdict-tabs button").forEach((x) => x.setAttribute("aria-selected", x === b)); drawV(); });
    on("overview", drawV);
    // key numbers
    const cards = [];
    const u24 = ((E.event_study || {}).us_congress || []).find((r) => r.year === 2024);
    if (u24) cards.push({ who: "us_congress", v: `×${fmt(u24.ratio, 2)}`, k: `US LLM-marker rate in 2024 vs its 2015–22 trend (z = ${fmt(u24.z, 1)})`, href: "trend" });
    const LU = ((CMP.long || {}).summary || []).filter((r) => r.detector.startsWith("run:") && r.source === "us_congress" && r.min_words === (CMP.long || {}).meta?.main_threshold);
    if (LU.length) { const best = LU.slice().sort((a, b) => b.diff - a.diff)[0];
      cards.push({ who: "us_congress", v: `${fmt(best.before, 1)} → ${fmt(best.after, 1)} %`, k: `long US speeches (${CMP.long.meta.main_threshold}+ words) flagged, before vs after ChatGPT, by the trained run with the largest rise (${esc(DETNAME[best.detector] || best.detector)})`, href: "long" }); }
    const pw = (E.power || []).filter((r) => r.setup === "real" && r.lambda === 3 && r.mds != null);
    if (pw.length) { const a = pw.find((r) => r.source === "assemblee"), s = pw.find((r) => r.source === "senat");
      cards.push({ who: "assemblee", who2: "senat", v: `≤ ${Math.max(a ? a.mds : 0, s ? s.mds : 0)} %`, k: "of French speeches could be chatbot-drafted without the trend test noticing", href: "robustness" }); }
    const fp = (E.false_positive || []).filter((r) => String(r.kind).startsWith("never"));
    if (fp.length) cards.push({ who: "uk_commons", who2: "italia", v: `${fp.filter((r) => r.markers > 0).length} / ${fp.length}`, k: "false alarms in fake-release years of the control chambers", href: "robustness" });
    $("#stats").innerHTML = cards.map((c) => `<a class="stat link" href="#${c.href}"><div class="who"><span class="dot" style="background:${color(c.who)}"></span>${SHORT[c.who]}${c.who2 ? ` · <span class="dot" style="background:${color(c.who2)}"></span>${SHORT[c.who2]}` : ""}</div><div class="v">${c.v}</div><div class="k">${c.k}</div><span class="go">Open →</span></a>`).join("");
    // design flow
    FLOW[2].k = `${activeDets.length} detectors computed`;
    FLOW[2].body = `<ul class="clean"><li>${activeDets.map((d) => `<b>${esc(d.name)}</b> (${esc(d.kind)})`).join(", ")}.</li>
      <li>Synthetic labels: open LLMs (Qwen, Phi-3.5, Mistral, Llama) rewrite, polish or draft real pre-2022 speeches, so each AI text has a human twin on the same topic.</li>
      <li>Thresholds set at 1 % false positives before ChatGPT; folds split by speech; leave-one-generator-out.</li></ul>`;
    $("#flow").innerHTML = FLOW.map((f, i) => `<button type="button" role="tab" data-i="${i}" aria-selected="${i === 0}"><span class="n">${i + 1}</span><span class="t">${f.t}</span><span class="k">${f.k}</span></button>`).join("");
    const drawF = (i) => { const f = FLOW[i]; $("#flow-detail").innerHTML = `${f.body}<div class="flow-links">${f.links.map(([h, t]) => `<a class="btn-ghost sm" href="#${h}">${t} →</a>`).join("")}</div>`; };
    $("#flow").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; $$("#flow button").forEach((x) => x.setAttribute("aria-selected", x === b)); drawF(+b.dataset.i); });
    drawF(0);
    // explore
    const groups = [...new Set(pages.filter((p) => p.id !== "overview").map((p) => p.dataset.group))];
    $("#explore").innerHTML = pages.filter((p) => p.id !== "overview").map((p) => `<a class="ex-card g${groups.indexOf(p.dataset.group)}" href="#${p.id}"><span class="grp-t">${esc(p.dataset.group)}</span><b>${esc(p.dataset.title)}</b><span>${DESC[p.id] || ""}</span></a>`).join("");
  }

  /* ================================================================= DATA */
  function dataPage() {
    const c = E.coverage;
    if (c) on("data", () => xy($("#ch-coverage"), { x: [2015, 2027], endLabels: true, zeroBase: true, height: 280,
      series: SRC.filter((s) => c[s]).map((s) => ({ name: LBL[s], color: color(s), pts: c[s].map((p) => [p[0] + 0.5, p[1]]) })),
      yFmt: (v) => v >= 1000 ? `${v / 1000}k` : v, tipFmt: int, xLabelFmt: (x) => Math.floor(x) }));
    const rows = [["assemblee", "French", "→ mid-2024", 39345, "exposed"], ["senat", "French", "→ 2026", 39074, "exposed"], ["us_congress", "English", "→ 2024", 11867, "exposed"],
      ["uk_commons", "English", "→ 2019", 0, "control (fake release 2016)"], ["italia", "Italian", "→ 2022", 0, "control (fake release 2019)"]];
    $("#chambers-tbl").innerHTML = table([{ h: "Chamber", f: (r) => chamber(r[0]) }, { h: "Language", f: (r) => r[1] }, { h: "Series", f: (r) => r[2] }, { h: "Speeches after ChatGPT", r: 1, f: (r) => r[3] ? int(r[3]) : "–" }, { h: "Role", f: (r) => r[4].startsWith("control") ? `<span class="pill">${r[4]}</span>` : `<span class="pill acc">${r[4]}</span>` }], rows);
  }

  /* =========================================================== VOCABULARY */
  function vocab() {
    const W = E.marker_words || {}; const sel = $("#word-sel");
    const controls = new Set(["critical (EN)", "important (EN)", "important (FR)"]);
    const names = Object.keys(W).sort((a, b) => (controls.has(a) - controls.has(b)) || a.localeCompare(b));
    sel.innerHTML = names.map((n) => `<option value="${esc(n)}">${esc(n)}${controls.has(n) ? " · control" : ""}</option>`).join("");
    if (names.includes("testament (EN)")) sel.value = "testament (EN)";
    const drawW = () => { const w = W[sel.value] || {}; $("#word-note").textContent = controls.has(sel.value) ? "Control word: should stay flat. " : "";
      xy($("#ch-word"), { x: [2012, 2027], endLabels: true, zeroBase: true, yLabel: "per million words", tipFmt: (v) => fmt(v, 1), xLabelFmt: (x) => Math.floor(x),
        series: Object.keys(w).map((s) => ({ name: LBL[s], color: color(s), pts: w[s].map((p) => [p[0] + 0.5, p[1]]), dots: true })) }); };
    sel.addEventListener("change", drawW); on("vocabulary", drawW);
    const V = E.excess_vocabulary || [];
    let lang = seg($("#vocab-lang"), (v) => { lang = v; drawV(); });
    const drawV = () => { const rows = V.filter((r) => r.lang === lang).sort((a, b) => b.ratio - a.ratio).slice(0, 18);
      const col = lang === "en" ? color("us_congress") : color("assemblee");
      bars($("#vocab-bars"), rows.map((r) => ({ label: `<i>${esc(r.word)}</i>`, v: Math.min(r.ratio, 14), text: `×${fmt(r.ratio, 1)}`, color: col, title: `${r.word}: ${fmt(r.before)} → ${fmt(r.after)} per 100k words` })), { max: Math.max(...rows.map((r) => Math.min(r.ratio, 14)), 2), ref: 1 }); };
    on("vocabulary", drawV);
    const MI = E.marker_index || {};
    let mode = seg($("#mi-mode"), (v) => { mode = v; drawI(); });
    const drawI = () => xy($("#ch-index"), { x: [2015, 2026.6], ref: 100, endLabels: true, yLabel: "index, 2016–21 = 100", tipFmt: (v) => fmt(v, 0), xLabelFmt: (x) => halfFmt(x - 0.25),
      series: SRC.filter((s) => MI[s]).map((s) => ({ name: LBL[s], color: color(s), pts: MI[s][mode].map((p) => [p[0] + 0.25, p[1]]), dots: true, r: 2.6 })) });
    on("vocabulary", drawI);
  }

  /* ================================================================ TREND */
  function trend() {
    const ES = E.event_study || {}; const vis = new Set(SRC);
    SRC.filter((s) => ES[s]).forEach((s) => {
      const b = el("button", { class: "chip", type: "button", "aria-pressed": "true" }, `<span class="dot" style="background:${color(s)}"></span>${SHORT[s]}`);
      b.addEventListener("click", () => { vis.has(s) ? vis.delete(s) : vis.add(s); b.setAttribute("aria-pressed", vis.has(s)); draw(); });
      $("#es-chips").appendChild(b);
    });
    const off = { assemblee: -0.17, senat: 0, us_congress: 0.17 };
    const draw = () => xy($("#ch-event"), { x: [2011.5, 2027], ref: 1, yLabel: "ratio to trend", tipFmt: (v) => `×${fmt(v)}`, yFmt: (v) => `×${v}`, xLabelFmt: (x) => Math.floor(x), legend: true,
      series: SRC.filter((s) => ES[s] && vis.has(s)).map((s) => { const r = ES[s]; return { name: LBL[s], color: color(s), noLine: true, dots: true, r: 4.2,
        pts: r.map((d) => [d.year + 0.5 + off[s], d.ratio]), whisk: r.map((d) => [d.year + 0.5 + off[s], d.lo, d.hi]), open: r.map((d) => d["in baseline"]),
        tip: (i) => ` <span style="opacity:.75">[${fmt(r[i].lo)}, ${fmt(r[i].hi)}], z ${fmt(r[i].z, 1)}${r[i]["in baseline"] ? ", fitted" : ""}</span>` }; }) });
    on("trend", draw);
    const X = E.marker_excess || [];
    if (X.length) $("#excess-tbl").innerHTML = table([
      { h: "Test", f: (r) => r.test === "placebo" ? `<span class="pill">placebo</span>` : esc(r.test) }, { h: "Chamber", f: (r) => chamber(r.source) }, { h: "Year", r: 1, f: (r) => r.year },
      { h: "Rate ratio", r: 1, f: (r) => `×${fmt(r["rate ratio"])}` }, { h: "z", r: 1, f: (r) => { const z = r["rate z"]; return z > 2 ? `<b style="color:var(--bad)">${fmt(z, 1)}</b>` : fmt(z, 1); } },
      { h: "Share with marker", r: 1, f: (r) => `${fmt(r["share observed %"], 1)} % <span class="small">vs ${fmt(r["share expected %"], 1)} %</span>` }, { h: "Gap", r: 1, f: (r) => `${r["share gap pts"] > 0 ? "+" : ""}${fmt(r["share gap pts"], 1)} pts` },
    ], X);
  }

  /* =============================================================== THEMES */
  function hexToRgb(h) { h = h.replace("#", ""); if (h.length === 3) h = h.split("").map((c) => c + c).join(""); const n = parseInt(h, 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
  function diverging(t) {
    const stops = ["--div-neg-2", "--div-neg-1", "--div-0", "--div-pos-1", "--div-pos-2", "--div-pos-3"].map((v) => hexToRgb(css(v) || "#888888"));
    const pos = [-1, -0.5, 0, 0.33, 0.66, 1]; t = Math.max(-1, Math.min(1, t));
    let i = 0; while (i < pos.length - 2 && t > pos[i + 1]) i++;
    const f = (t - pos[i]) / (pos[i + 1] - pos[i]), a = stops[i], b = stops[i + 1], c = a.map((v, k) => Math.round(v + (b[k] - v) * f));
    return { bg: `rgb(${c.join(",")})`, dark: (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255 < 0.5 };
  }
  const tLabel = (k) => THEME[k] || k;
  const lastTheme = (k) => k === "no policy theme" || k === "none" || k === "n/a";
  function themes() {
    const T = E.themes || [];
    const opts = [{ v: "markers", t: "LLM-marker rate, 2023+ vs 2019–22 (EDA)" }].concat(DETS.filter((d) => d.cross.some((c) => c.dimension === "theme")).map((d) => ({ v: d.key, t: `Detector · ${d.name}: % flagged after vs before` })));
    const sel = $("#theme-measure"); sel.innerHTML = opts.map((o) => `<option value="${esc(o.v)}">${esc(o.t)}</option>`).join("");
    let pick = null;
    const draw = () => {
      const mode = sel.value, box = $("#heat"), narrow = box.clientWidth < 560;
      box.style.gridTemplateColumns = `minmax(${narrow ? 110 : 210}px, 1.4fr) repeat(3, minmax(0, 1fr))`;
      const cells = {}, list = [];
      if (mode === "markers") {
        T.forEach((r) => { cells[`${r.theme}|${r.source}`] = { ratio: r.ratio, lo: r.lo, hi: r.hi, r }; if (!list.includes(r.theme)) list.push(r.theme); });
        $("#theme-cap").innerHTML = "Ratio of the marker rate, 2023 and after vs 2019–22, within each theme (95 % interval under the value). With the 2019–22 theme mix held fixed, the whole chamber moves by " +
          SRC.map((s) => { const r = T.find((x) => x.source === s); return r ? `${SHORT[s]} ×${fmt(r.chamber_std)}` : ""; }).filter(Boolean).join(", ") + ". The US rise is not explained by topics.";
      } else {
        const d = DETS.find((x) => x.key === mode), by = {};
        d.cross.filter((c) => c.dimension === "theme").forEach((c) => { const k = `${c.category}|${c.source}`; (by[k] = by[k] || {})[c.period] = c; if (!list.includes(c.category)) list.push(c.category); });
        Object.entries(by).forEach(([k, v]) => { if (v.before && v.after) cells[k] = { ratio: v.after.flagged_pct / Math.max(v.before.flagged_pct, 0.25), before: v.before, after: v.after }; });
        $("#theme-cap").innerHTML = `<b>${esc(d.name)}</b>: share of speeches flagged after ChatGPT (2023+) divided by before (2019 – mid-2022), per theme. The denominator is floored at 0.25 % so that near-zero shares do not blow up the ratio.`;
      }
      list.sort((a, b) => lastTheme(a) - lastTheme(b) || tLabel(a).localeCompare(tLabel(b)));
      let html = `<div class="h"></div>` + SRC.map((s) => `<div class="h"><span class="dot" style="background:${color(s)}"></span>${narrow ? SHORT[s].replace("US Congress", "US") : LBL[s]}</div>`).join("");
      list.forEach((t) => { html += `<div class="rl">${esc(tLabel(t))}</div>`;
        SRC.forEach((s) => { const c = cells[`${t}|${s}`];
          if (!c || c.ratio == null || !isFinite(c.ratio)) { html += `<div class="c na">n/a</div>`; return; }
          const col = diverging(Math.log(c.ratio) / Math.log(2.5));
          const sub = mode === "markers" ? `${fmt(c.lo)}–${fmt(c.hi)}` : `${fmt(c.before.flagged_pct, 1)}→${fmt(c.after.flagged_pct, 1)} %`;
          html += `<button type="button" class="c${col.dark ? " dark" : ""}${pick === `${t}|${s}` ? " sel" : ""}" data-k="${esc(`${t}|${s}`)}" style="background:${col.bg}">×${fmt(c.ratio)}${narrow ? "" : `<small>${sub}</small>`}</button>`; }); });
      box.innerHTML = html;
      const detail = (k) => { const c = cells[k]; if (!c) return; const [t, s] = k.split("|");
        $("#heat-detail").innerHTML = mode === "markers"
          ? `<b>${esc(tLabel(t))} · ${LBL[s]}</b> ${c.lo > 1 ? `<span class="pill bad">above 1</span>` : c.hi < 1 ? `<span class="pill good">below 1</span>` : `<span class="pill">interval includes 1</span>`}<br>Marker rate ×${fmt(c.ratio)} its 2019–22 level (95 % interval ${fmt(c.lo)}–${fmt(c.hi)}), based on ${int(c.r.n_pre)} speeches before and ${int(c.r.n_post)} after. Whole chamber: ×${fmt(c.r.chamber_raw)} raw, ×${fmt(c.r.chamber_std)} with the 2019–22 theme mix.`
          : `<b>${esc(tLabel(t))} · ${LBL[s]}</b><br>Flagged: <b>${fmt(c.before.flagged_pct, 2)} %</b> before (n = ${int(c.before.n)}) → <b>${fmt(c.after.flagged_pct, 2)} %</b> after (n = ${int(c.after.n)}).`; };
      $$("button.c", box).forEach((b) => b.addEventListener("click", () => { pick = b.dataset.k; $$(".c.sel", box).forEach((x) => x.classList.remove("sel")); b.classList.add("sel"); detail(pick); }));
      if (pick && cells[pick]) detail(pick); else $("#heat-detail").textContent = "Click a cell for details.";
    };
    sel.addEventListener("change", () => { pick = null; draw(); }); on("themes", draw);
  }

  /* ============================================================= PATTERNS */
  function patterns() {
    const P = E.patterns || []; if (!P.length) return;
    const srcs = SRC.filter((s) => P.some((r) => r.source === s));
    $("#pat-src").innerHTML = srcs.map((s) => `<button type="button" data-v="${s}" aria-pressed="${s === "us_congress"}">${SHORT[s]}</button>`).join("");
    let src = seg($("#pat-src"), (v) => { src = v; draw(); }) || srcs[0];
    const draw = () => {
      const rows = P.filter((r) => r.source === src), pats = [...new Set(rows.map((r) => r.pattern))];
      const years = [...new Set(rows.map((r) => `${r.test}|${r.year}`))].sort();
      const last = Math.max(...rows.filter((r) => r.test === "real").map((r) => r.year));
      const dy = {}; years.forEach((k, i) => dy[k] = (i - (years.length - 1) / 2) * 4);
      dotRows($("#ch-pat"), { log: true, domain: [0.25, 8], ticks: [0.25, 0.5, 1, 2, 4, 8], tickFmt: (v) => `×${v}`, refs: [1], xLabel: "ratio to trend (log scale)",
        rows: pats.map((p) => ({ label: p, pts: rows.filter((r) => r.pattern === p).map((r) => ({ v: r.ratio, color: r.test === "placebo" ? css("--ink-3") : color(src), open: r.test === "placebo",
          alpha: r.test === "real" && r.year === last ? 1 : 0.4, dy: dy[`${r.test}|${r.year}`], tip: `<b>${esc(p)}</b><br>${r.year} (${r.test}): ×${fmt(r.ratio)}, z ${fmt(r.z, 1)}<br>${int(r.count)} occurrences` })) })) });
      $("#pat-legend").innerHTML = years.map((k) => { const [t, y] = k.split("|"); return `<span><span class="dot" style="${t === "placebo" ? `border:1.6px solid ${css("--ink-3")};background:transparent` : `background:${color(src)};opacity:${+y === last ? 1 : 0.4}`}"></span>${y}${t === "placebo" ? " (placebo)" : ""}</span>`; }).join("");
    };
    on("sentences", draw);
  }

  /* =========================================================== ROBUSTNESS */
  function robustness() {
    const F = E.false_positive || [];
    if (F.length) on("robustness", () => {
      const order = ["uk_commons", "italia", "assemblee", "senat", "us_congress"], sh = { uk_commons: "UK", italia: "Italy", assemblee: "Assemblée", senat: "Sénat", us_congress: "US" };
      const rows = F.slice().sort((a, b) => order.indexOf(a.source) - order.indexOf(b.source) || a.year - b.year);
      dotRows($("#ch-fp"), { domain: [-4, 11], refs: [-2, 2], xLabel: "z-score of the marker rate vs trend", ticks: [-4, -2, 0, 2, 4, 6, 8, 10],
        rows: rows.map((r) => { const fake = String(r.kind).startsWith("never"); return { label: `${sh[r.source]} ${r.year}${fake ? " (fake)" : ""}`,
          pts: [{ v: r.z, color: color(r.source), open: fake, tip: `<b>${LBL[r.source]} ${r.year}</b><br>${esc(r.kind)}<br>z ${fmt(r.z, 2)}, ratio ×${fmt(r.ratio)}<br>${r.replicated} words rose (replicated), ${r.markers} LLM markers among them` }] }; }) });
    });
    const PW = E.power || [];
    if (PW.length) { const keys = [...new Set(PW.map((r) => `${r.setup}|${r.source}|${r.year}`))].sort((a, b) => (a.startsWith("real") - b.startsWith("real")));
      const g = (k, l) => PW.find((r) => `${r.setup}|${r.source}|${r.year}` === k && r.lambda === l), v = (r) => r && r.mds != null ? `${r.mds} %` : "> 30 %";
      $("#power").innerHTML = `<div class="scroll-x">${table([{ h: "Chamber", f: (k) => chamber(k.split("|")[1]) }, { h: "Year", f: (k) => `${k.split("|")[2]}${k.startsWith("placebo") ? ` <span class="pill">placebo</span>` : ""}` }, { h: "λ = 1", r: 1, f: (k) => v(g(k, 1)) }, { h: "λ = 3", r: 1, f: (k) => `<b>${v(g(k, 3))}</b>` }], keys)}</div>`; }
    const TR = E.tributes || [];
    if (TR.length) on("robustness", () => {
      $("#tributes").innerHTML = TR.map((r) => `<div style="margin:8px 0 3px;font-size:.88rem"><b>${esc(r.genre)}</b> · ${esc(r.variant)} <span class="small">(n ${int(r["n pre"])} → ${int(r["n post"])})</span></div><div class="bars"></div>`).join("");
      const max = Math.max(...TR.map((r) => r.post)) * 1.05;
      $$("#tributes .bars").forEach((b, i) => { const r = TR[i]; bars(b, [{ label: "before", v: r.pre, text: pct(r.pre), color: css("--axis") }, { label: "after", v: r.post, text: pct(r.post), color: color("us_congress") }], { max }); });
    });
    const PE = E.placebo_emotion || [], DI = E.discriminability || [];
    $("#nochange").innerHTML = `<div class="scroll-x">${table([{ h: "Chamber", f: (s) => chamber(s) },
      { h: "Valence p", r: 1, f: (s) => fmt((PE.find((r) => r.source === s && r.feature === "nrc_V_mean") || {}).p) }, { h: "Arousal p", r: 1, f: (s) => fmt((PE.find((r) => r.source === s && r.feature === "nrc_A_mean") || {}).p) },
      { h: "Style AUC at ChatGPT", r: 1, f: (s) => fmt((DI.find((r) => r.source === s) || {})["AUC at ChatGPT"], 3) }, { h: "Placebo max", r: 1, f: (s) => fmt((DI.find((r) => r.source === s) || {})["placebo AUC max"], 3) }], SRC)}</div>`;
    const HG = E.homogeneity || {};
    if (Object.keys(HG).length) on("robustness", () => xy($("#ch-homog"), { x: [2015, 2026.6], ref: 100, endLabels: true, height: 280, yLabel: "similarity, 2016–21 = 100", tipFmt: (v) => fmt(v, 1), xLabelFmt: (x) => halfFmt(x - 0.25),
      series: Object.keys(HG).map((k) => { const src = k.split(" ")[0]; return { name: k.includes("tributes") ? "US tributes" : LBL[src] || k, color: color(src), dash: k.includes("tributes"), pts: HG[k].map((p) => [p[0] + 0.25, p[1]]), dots: true, r: 2.4 }; }) }));
  }

  /* ============================================================ DETECTORS */
  function series(d, src) { return ((d.prev || {})[src] || []).slice().sort((a, b) => a.half - b.half); }
  function beforeAfter(d, src) {
    const s = series(d, src); if (!s.length) return null;
    const b = s.filter((r) => r.half >= 2019 && r.half < 2022.5).map((r) => r.flagged_pct), a = s.filter((r) => r.half >= 2023).map((r) => r.flagged_pct);
    return b.length && a.length ? { before: mean(b), after: mean(a) } : null;
  }
  function detectors() {
    const statusPill = (d) => d.status === "nocap" ? `<span class="pill" title="Scoring every speech with two language models needs more GPU time than we had">not run: no GPU capacity</span>` : d.status === "pending" ? `<span class="pill">pending</span>` : d.status === "trained run" ? `<span class="pill acc">trained run</span>` : `<span class="pill good">${esc(d.status)}</span>`;
    const extra = [
      { name: "Style-only era classifier", kind: "label-free (dates as labels)", how: "99 style features (no topic, no lexicon): can it tell speeches after ChatGPT from before?", trained: "each chamber, against 17 placebo breaks", scope: "all three chambers", status: (E.discriminability || []).length ? "EDA (fig. 06)" : "pending" },
      { name: "Zero-shot perplexity / Binoculars", kind: "no training", how: "how predictable a speech is to a language model, relative to a second model (Hans et al. 2024)", trained: "nothing (Qwen base + instruct pair)", scope: "all three chambers", status: HAS_ZS ? "trained run" : "nocap" }];
    const rows = DETS.concat(extra.map((x) => Object.assign({ cvar: "--ink-3" }, x)));
    $("#catalog").innerHTML = table([{ h: "Detector", f: (d) => `<span class="dot" style="background:${css(d.cvar)}"></span> <b>${esc(d.name)}</b>` }, { h: "Type", f: (d) => esc(d.kind) }, { h: "How it scores a speech", f: (d) => esc(d.how) },
      { h: "Trained on", f: (d) => esc(d.trained) + (d.auc != null ? `<br><span class="small">AUC ${fmt(d.auc, 3)}${d.unseen != null ? ` · unseen LLM ${fmt(d.unseen, 3)}` : ""}</span>` : "") }, { h: "Scope", f: (d) => esc(d.scope) }, { h: "Status", f: statusPill }], rows);
    $("#det-meta").innerHTML = `${activeDets.length} detectors with results · ${B ? `label-free baselines computed on ${int(B.summary.n_speeches)} speeches of 100–1,500 words (${esc(B.summary.generated || "")})` : "baselines not computed yet: python -m src.t5_llm_detector baselines"} · ${RUNS.length} trained detector run${RUNS.length === 1 ? "" : "s"}`;
    $("#cmp-src").innerHTML = SRC.map((s) => `<button type="button" data-v="${s}" aria-pressed="${s === "us_congress"}">${SHORT[s]}</button>`).join("");
    let src = seg($("#cmp-src"), (v) => { src = v; draw(); drawTbl(); });
    const LM = (CMP.long || {}).meta || {}, LP = (CMP.long || {}).prevalence || [];
    // the chart shows only detectors trained with our procedure (labelled pairs, held-out 1 % threshold)
    const plotDets = activeDets.filter((d) => d.run);
    const LT = plotDets.length ? (LM.run_thresholds || []) : (LM.thresholds || []);
    $("#cmp-len").innerHTML = `<option value="0">all speeches</option>` + LT.filter((t) => t > 100).map((t) => `<option value="${t}">long only: ≥ ${t} words</option>`).join("");
    if (!LT.length) $("#cmp-len").disabled = true;
    const lkey = (d) => (d.run ? `run:${d.run.run}` : d.key);       // key of the detector in the long-speech outputs
    // same flags, restricted to long speeches
    const seriesLen = (d, s) => { const t = +$("#cmp-len").value; if (!t) return series(d, s);
      return LP.filter((r) => r.detector === lkey(d) && r.min_words === t && r.source === s).sort((a, b) => a.half - b.half); };
    $("#cmp-len").addEventListener("change", () => { draw(); drawTbl(); });
    const vis = new Set(plotDets.map((d) => d.key));
    if (!plotDets.length) $("#ch-cmp").innerHTML = `<p class="small">No trained detector run yet.</p>`;
    plotDets.forEach((d) => { const b = el("button", { class: "chip", type: "button", "aria-pressed": "true" }, `<span class="dot" style="background:${detColor(d)}"></span>${esc(d.name)}`);
      b.addEventListener("click", () => { vis.has(d.key) ? vis.delete(d.key) : vis.add(d.key); b.setAttribute("aria-pressed", vis.has(d.key)); draw(); }); $("#cmp-chips").appendChild(b); });
    const draw = () => xy($("#ch-cmp"), { x: [2015, 2026.6], ref: 1, zeroBase: true, endLabels: true, yLabel: "% flagged", tipFmt: (v) => pct(v, 2), yFmt: (v) => `${v} %`, xLabelFmt: (x) => halfFmt(x - 0.25),
      series: plotDets.filter((d) => vis.has(d.key)).map((d) => { const s = seriesLen(d, src); return { name: d.name, color: detColor(d), dash: false, gap: 0.6, dots: true, r: 2.6,
        pts: s.map((r) => [r.half + 0.25, r.flagged_pct]), band: s[0] && s[0].ci_low != null ? s.map((r) => [r.half + 0.25, r.ci_low, r.ci_high]) : null, tip: (i) => s[i].n ? ` <span style="opacity:.75">n ${int(s[i].n)}</span>` : "" }; }).filter((x) => x.pts.length) });
    if (plotDets.length) on("detectors", draw);
    const drawTbl = () => {
    const t = +$("#cmp-len").value, LS = (CMP.long || {}).summary || [];
    const cells = []; activeDets.forEach((d) => SRC.forEach((s) => {
      const L = t ? LS.find((x) => x.detector === lkey(d) && x.source === s && x.min_words === t) : null;
      const r = t ? (L ? { before: L.before, after: L.after, sig: L.diff_lo > 0, ci: [L.diff_lo, L.diff_hi] } : null) : beforeAfter(d, s); if (r) cells.push({ d, s, ...r }); }));
    $("#cmp-tbl").innerHTML = table([{ h: "Detector", f: (c) => `<span class="dot" style="background:${detColor(c.d)}"></span> ${esc(c.d.name)}` }, { h: "Chamber", f: (c) => chamber(c.s) },
      { h: "Before", r: 1, f: (c) => pct(c.before, 2) }, { h: "After", r: 1, f: (c) => pct(c.after, 2) },
      { h: "Difference", r: 1, f: (c) => c.ci ? `${c.after - c.before > 0 ? "+" : ""}${fmt(c.after - c.before, 2)} pts <span class="small">[${fmt(c.ci[0], 2)}, ${fmt(c.ci[1], 2)}]</span>` : `${c.after - c.before > 0 ? "+" : ""}${fmt(c.after - c.before, 2)} pts` },
      { h: "Ratio", r: 1, f: (c) => { const r = c.after / Math.max(c.before, 0.05), red = c.sig ?? r >= 1.3; return red ? `<b style="color:var(--bad)">×${fmt(r)}</b>` : `×${fmt(r)}`; } }], cells);
    };
    on("detectors", drawTbl);
    const A = B && B.summary ? B.summary.agreement || {} : {};
    $("#agree").innerHTML = A.n_us_test ? `<div class="scroll-x"><table class="t"><thead><tr><th></th><th class="r">Mixture flags</th><th class="r">Mixture does not</th></tr></thead><tbody>
      <tr><td>Lexicon flags</td><td class="r"><b>${int(A.both_flagged)}</b></td><td class="r">${int(A.only_lexicon)}</td></tr><tr><td>Lexicon does not</td><td class="r">${int(A.only_mixture)}</td><td class="r">${int(A.neither)}</td></tr></tbody></table></div>
      <p class="cap" style="padding:12px 16px 4px">${int(A.n_us_test)} US test speeches. Spearman correlation of the two scores: <b>${fmt(A.spearman_all)}</b> overall, <b>${fmt(A.spearman_post)}</b> after ChatGPT.
      ${A.v0_vs_lexicon_spearman ? `TF-IDF v0 vs lexicon: ${Object.entries(A.v0_vs_lexicon_spearman).map(([s, v]) => `${SHORT[s]} ${fmt(v)}`).join(", ")}.` : ""}
      The detectors use different word lists and decision rules, so agreement means they pick up the same style rather than one list's quirks.</p>` : `<p class="cap" style="padding:14px 16px">Run <code>python -m src.t5_llm_detector baselines</code>.</p>`;
    const MF = B && B.summary ? B.summary.mixture_fits || [] : [];
    $("#mixfits").innerHTML = MF.length ? `<div class="scroll-x">${table([{ h: "Fit (US train split)", f: (r) => esc(r.fit) }, { h: "α (MLE)", r: 1, f: (r) => fmt(r["alpha (MLE)"], 3) }, { h: "LR stat vs all-human", r: 1, f: (r) => fmt(r["likelihood-ratio stat vs all-human"], 1) }], MF)}</div>` : `<p class="cap" style="padding:14px 16px">Not computed yet.</p>`;
  }

  /* ============================================================== TRAINED */
  function trained() {
    const body = $("#trained-body");
    const P = D.presets || {};
    $("#zoo-gen").innerHTML = table([{ h: "Preset", f: (g) => `<code>${esc(g.name)}</code>` }, { h: "Model", f: (g) => esc(g.id) + (g.four_bit ? ` <span class="pill">4-bit</span>` : "") }, { h: "Note", f: (g) => esc(g.note) }, { h: "Used", f: (g) => RUNS.some((r) => (r.generators || []).includes(g.name)) || g.name === "qwen0.5b" || (D.generated || []).some((x) => x.preset === g.name) ? `<span class="pill good">yes</span>` : "" }], P.generators || []);
    $("#zoo-det").innerHTML = table([{ h: "Detector", f: (k) => `<code>${esc(k)}</code>` }, { h: "Description", f: (k) => esc(P.detectors[k]) }, { h: "Runs", r: 1, f: (k) => RUNS.filter((r) => r.detector === k).length || (k === "tfidf_lr" ? "v0" : "–") }], Object.keys(P.detectors || {}));
    $("#zoo-enc").innerHTML = table([{ h: "Encoder", f: (e) => `<code>${esc(e.name)}</code>` }, { h: "Model", f: (e) => esc(e.id) }, { h: "Lang", f: (e) => e.langs.join(", ").toUpperCase() }, { h: "Note", f: (e) => esc(e.note) }], P.encoders || []);
    $("#zoo-sc").innerHTML = table([{ h: "Scorer", f: (e) => `<code>${esc(e.name)}</code>` }, { h: "Base (observer)", f: (e) => esc(e.base) }, { h: "Instruct (performer)", f: (e) => esc(e.instruct) }], P.scorers || []);
    if (!RUNS.length) {
      body.innerHTML = `<div class="notice"><b>No transformer run is on this page yet.</b> Generation and the transformer detectors run on a GPU (Colab notebook
        <code>notebooks/t5_detector_colab.ipynb</code>), and their results come back as <code>reports/t5_detector/runs/&lt;run&gt;/web_data.json</code>. After
        <code>unpack</code> and <code>site</code>, this page shows held-out and unseen-generator AUC, flagged shares and example pairs for every run. The first
        TF-IDF detector already appears on <a href="#detectors">Detectors compared</a>.</div>` + examplesHtml();
      wireExamples(); return;
    }
    const L = (r) => r.label || r.run;
    const anyUnseen = RUNS.some((r) => (r.unseen_generator || []).some((u) => u.auc != null));
    const gens = [...new Set(RUNS.flatMap((r) => Object.keys(r.generators_used || {})))];
    body.innerHTML = `
      ${!anyUnseen ? `<div class="notice"><b>Read the comparison with care.</b> Each run was trained on a single generator
        (${gens.map(esc).join(", ")}), so there is no unseen-generator test yet, and runs on different generators do not compare cleanly:
        a smaller model's text is easier to spot. The next run, on both generators, will add the honest unseen-generator score.</div>` : ""}
      <div class="fig flush"><div class="hd"><h3>All runs side by side</h3></div><div class="bd"><div class="scroll-x" id="runs-cmp"></div></div>
        <p class="cap" style="padding-top:12px">AUC: held-out pairs, folds split by speech (1 = perfect, 0.5 = chance). Caught: share of AI versions flagged when 1&nbsp;% of human speeches are.
          Flagged: share of real speeches, 2019 – mid-2022 → 2023 and after. Bold red: more than ×1.3.</p></div>
      <div class="grid2">
        <div class="fig"><div class="hd"><h3>How well each run separates human from AI</h3><button class="btn png" type="button">Copy PNG</button></div><div class="bd"><div class="chart" id="ch-runs"></div></div>
          <p class="cap">Dots: held-out AUC in English (orange) and French (blue)${anyUnseen ? "; open dots: AUC on a generator left out of training" : ""}.</p></div>
        <div class="fig"><div class="hd"><h3>What each run finds in real speeches</h3><button class="btn png" type="button">Copy PNG</button></div><div class="bd"><div class="chart" id="ch-runs-after"></div></div>
          <p class="cap">Share of real speeches flagged, per chamber. Open dot: 2019 – mid-2022. Filled dot: 2023 and after. A run that is right should flag about 1&nbsp;% before ChatGPT.</p></div>
      </div>
      <div class="fig"><div class="hd"><h3>Run details</h3><div class="ctl"><select id="run-sel" aria-label="Detector run">${RUNS.map((r, i) => `<option value="${i}">${esc(L(r))}</option>`).join("")}</select></div></div>
        <div class="bd"><p class="small" id="det-label" style="margin:0 0 8px"></p><div class="stats" id="det-stats" style="margin:0"></div>
          <div id="run-feats"></div><div id="run-figs"></div></div></div>
      <div class="fig"><div class="hd"><h3>Share of real speeches flagged</h3><div class="seg" id="prev-mode" role="group" aria-label="Measure"><button type="button" data-v="flagged_pct" aria-pressed="true">% flagged</button><button type="button" data-v="corrected_pct" aria-pressed="false">corrected</button></div><button class="btn png" type="button">Copy PNG</button></div>
        <div class="bd"><div class="chart" id="ch-prev"></div></div><p class="cap" id="prev-cap"></p></div>
      <div class="grid2">
        <div class="fig"><div class="hd"><h3>AUC per task</h3></div><div class="bd" id="auc-task"></div><p class="cap">A light polish keeps most of the original words, so it is usually the hardest case.</p></div>
        <div class="fig"><div class="hd"><h3>Unseen generator</h3></div><div class="bd" id="auc-unseen"></div><p class="cap" id="unseen-cap"></p></div>
      </div>` + examplesHtml();
    const sel = $("#run-sel");
    let mode = seg($("#prev-mode"), (v) => { mode = v; drawPrev(); });
    const cur = () => RUNS[+sel.value];
    const ba = (r, s) => { const fb = (r.flagged_before_pct || {})[s], fa = (r.flagged_after_pct || {})[s]; return fb == null || fa == null ? "–" : (fa / Math.max(fb, 0.05) > 1.3 ? `<b style="color:var(--bad)">${fmt(fb, 1)} → ${fmt(fa, 1)}</b>` : `${fmt(fb, 1)} → ${fmt(fa, 1)}`); };
    $("#runs-cmp").innerHTML = table([
      { h: "Run", f: (r) => `<b>${esc(L(r))}</b><br><span class="small"><code>${esc(r.run)}</code></span>` },
      { h: "Pairs", r: 1, f: (r) => int(r.n_pairs) },
      { h: "Speeches scored", r: 1, f: (r) => (r.scored_words ? `${r.scored_words[0]}–${r.scored_words[1]} words` : "–") + (r.long_only ? ` <span class="pill acc">long</span>` : "") },
      { h: "AUC EN / FR", r: 1, f: (r) => `${fmt((r.auc || {}).en, 3)} / ${fmt((r.auc || {}).fr, 3)}` },
      { h: "Caught at 1 % EN / FR", r: 1, f: (r) => `${pct(((r.tpr_at_fpr || {}).en || 0) * 100, 0)} / ${pct(((r.tpr_at_fpr || {}).fr || 0) * 100, 0)}` },
      ...SRC.map((s) => ({ h: `${SHORT[s]} % flagged`, r: 1, f: (r) => ba(r, s) })),
    ], RUNS);
    const drawRuns = () => dotRows($("#ch-runs"), { domain: [0.5, 1], ticks: [0.5, 0.6, 0.7, 0.8, 0.9, 1], refs: [0.5], xLabel: "AUC (0.5 = chance, 1 = perfect)",
      rows: RUNS.map((r) => ({ label: r.short_label || L(r), pts: [
        ...Object.entries(r.auc || {}).map(([l, v]) => ({ v, color: l === "en" ? color("us_congress") : color("assemblee"), tip: `<b>${esc(L(r))}</b><br>held-out AUC ${l.toUpperCase()} ${fmt(v, 3)}` })),
        ...(r.unseen_generator || []).filter((u) => u.auc != null).map((u) => ({ v: u.auc, color: css("--ink-2"), open: true, tip: `<b>${esc(L(r))}</b><br>unseen ${esc(u.held_out_generator)} (${esc(u.model)}): ${fmt(u.auc, 3)}` }))] })) });
    const drawRunsAfter = () => {
      const vals = RUNS.flatMap((r) => SRC.flatMap((s) => [(r.flagged_before_pct || {})[s], (r.flagged_after_pct || {})[s]])).filter((v) => v != null);
      const off = { assemblee: -6, senat: 0, us_congress: 6 };
      dotRows($("#ch-runs-after"), { domain: [0, Math.max(...vals, 2) * 1.12], refs: [1], xLabel: "% of real speeches flagged", tickFmt: (v) => `${v} %`,
        rows: RUNS.map((r) => ({ label: r.short_label || L(r), pts: SRC.flatMap((s) => { const fb = (r.flagged_before_pct || {})[s], fa = (r.flagged_after_pct || {})[s];
          return [{ v: fb, color: color(s), open: true, dy: off[s], tip: `<b>${esc(L(r))}</b><br>${LBL[s]}, 2019 – mid-2022: ${pct(fb, 2)}` },
            { v: fa, lo: fb, hi: fa, color: color(s), dy: off[s], tip: `<b>${esc(L(r))}</b><br>${LBL[s]}, 2023+: ${pct(fa, 2)} (before ${pct(fb, 2)})` }]; }) })) });
    };
    const drawStats = () => {
      const r = cur(), langs = Object.keys(r.auc || {}), unseen = (r.unseen_generator || []).filter((u) => u.auc != null);
      const fa = r.flagged_after_pct || {}, fb = r.flagged_before_pct || {};
      $("#det-label").innerHTML = `${esc(r.detector_label || r.detector || "")}${r.encoder && !String(r.detector).startsWith("tfidf") ? ` · encoder <code>${esc(r.encoder)}</code>` : ""} · trained on ${Object.entries(r.generators_used || {}).map(([g, n]) => `${esc(g)} (${int(n)} pairs)`).join(", ")} · run <code>${esc(r.run)}</code>`;
      $("#det-stats").innerHTML = [
        { w: "Held-out pairs", v: langs.map((l) => fmt(r.auc[l], 3)).join(" / "), k: `AUC (${langs.map((l) => l.toUpperCase()).join(" / ")}), folds split by speech` },
        { w: "Sensitivity", v: langs.map((l) => pct((r.tpr_at_fpr[l] || 0) * 100, 0)).join(" / "), k: `of AI versions caught at ${pct((r.fpr || 0.01) * 100, 0)} false positives` },
        { w: "Unseen LLM", v: unseen.length ? fmt(mean(unseen.map((u) => u.auc)), 3) : "–", k: unseen.length ? `mean AUC on a left-out generator (${unseen.length} tests)` : "needs a run on 2 or more generators" },
        { w: "US Congress", src: "us_congress", v: fa.us_congress != null ? pct(fa.us_congress, 1) : "–", k: `flagged since 2023 (before ${pct(fb.us_congress, 1)}). ${["assemblee", "senat"].filter((s) => fa[s] != null).map((s) => `${SHORT[s]} ${fmt(fb[s], 1)} → ${fmt(fa[s], 1)} %`).join(", ")}` },
      ].map((c) => `<div class="stat"><div class="who">${c.src ? `<span class="dot" style="background:${color(c.src)}"></span>` : ""}${c.w}</div><div class="v">${c.v}</div><div class="k">${c.k}</div></div>`).join("");
      const TF = r.top_features;
      const clean = (g) => String(g).replace(/^[a-z]+-\d+__/, "");          // FeatureUnion prefix of the word+char model
      const chips = (arr) => (arr || []).slice(0, 14).map((g) => `<code class="ng">${esc(JSON.stringify(clean(g)).slice(1, -1).replace(/ /g, "·"))}</code>`).join(" ");
      // typographic features: no letter, or curly quotes / TeX quotes / dashes
      const typo = (g) => { const t = clean(g); return !/\p{L}{2}/u.test(t) || /[’`]|''|--/.test(t); };
      const all = TF ? Object.values(TF).flatMap((v) => [...(v.ai || []).slice(0, 14), ...(v.human || []).slice(0, 14)]) : [];
      const nTypo = all.filter(typo).length;
      const cap = nTypo >= all.length * 0.25
        ? `<b>${nTypo} of the ${all.length} strongest features are typography</b>, not style: curly apostrophes (’) on the AI side; transcription marks (<code>\`\`</code>, <code>''</code>, <code>--</code>) on the human side. Part of what this detector learns is how the text was typed, so punctuation should be normalised on both sides before trusting its rise.`
        : `Mostly words, not typography (${nTypo} of ${all.length} typographic). On the AI side, look for chatbot vocabulary such as <i>unwavering</i>, <i>ensuring</i>, <i>dedication</i>, <i>crucial</i>. The human side is full of debate routines ("I rise today", "Mr. Speaker", "vous").`;
      $("#run-feats").innerHTML = TF ? `<h3 style="margin:18px 0 6px;font-size:.95rem">What the TF-IDF model looks at</h3><div class="feat-grid">${Object.entries(TF).map(([l, v]) => `<div><div class="small"><b>${l.toUpperCase()}</b> · most AI-like</div><div>${chips(v.ai)}</div><div class="small" style="margin-top:6px"><b>${l.toUpperCase()}</b> · most human-like</div><div>${chips(v.human)}</div></div>`).join("")}</div>
        <p class="cap" style="padding:6px 0 0">N-grams with the largest logistic-regression weights (· = space). ${cap}</p>` : "";
      $("#run-figs").innerHTML = (r.figures || []).length ? `<h3 style="margin:18px 0 6px;font-size:.95rem">Figures of this run</h3><div class="gallery run-gal">${r.figures.map((f) => `<button type="button" data-src="${esc(f)}" data-n="${esc(f.split("/").pop().replace(".png", ""))}"><img loading="lazy" src="${esc(f)}" alt="">${esc(f.split("/").pop().replace(".png", "").replace(/_/g, " "))}</button>`).join("")}</div>` : "";
    };
    $("#run-figs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; const lb = $("#lb"); lb.querySelector("img").src = b.dataset.src; lb.querySelector("p").textContent = `${L(cur())} · ${b.dataset.n} · click or Esc to close`; lb.showModal(); });
    const drawPrev = () => {
      const r = cur(), P2 = r.prevalence || [];
      xy($("#ch-prev"), { x: [2016, 2026.6], ref: mode === "flagged_pct" ? (r.fpr || 0.01) * 100 : 0, endLabels: true, zeroBase: true, yLabel: mode === "flagged_pct" ? "% flagged" : "% corrected", tipFmt: (v) => pct(v, 2), yFmt: (v) => `${v} %`, xLabelFmt: (x) => halfFmt(x - 0.25),
        series: SRC.map((s) => { const g = P2.filter((p) => p.source === s).sort((a, b) => a.half - b.half); return { name: LBL[s], color: color(s), gap: 0.6, dots: true, r: 2.6, pts: g.map((p) => [p.half + 0.25, p[mode]]), band: mode === "flagged_pct" ? g.map((p) => [p.half + 0.25, p.ci_low, p.ci_high]) : null }; }).filter((s) => s.pts.length) });
      $("#prev-cap").innerHTML = (mode === "flagged_pct" ? `${esc(L(r))}. The threshold flags ${pct((r.fpr || 0.01) * 100, 0)} of held-out 2016–21 human speeches (dashed line). Band: 95&nbsp;% interval.`
        : `${esc(L(r))}. (flagged − FPR) / (TPR − FPR), with TPR measured on synthetic pairs. Real AI-assisted speeches are harder to detect, so this is a <b>lower bound</b>.`);
    };
    const drawAuc = () => {
      const r = cur();
      bars($("#auc-task"), (r.auc_by_task || []).map((t) => ({ label: `${t.task} · ${t.lang.toUpperCase()}`, v: t.auc, text: fmt(t.auc, 3), color: t.lang === "en" ? color("us_congress") : color("assemblee") })), { max: 1, ref: 0.5 });
      const un = (r.unseen_generator || []).filter((u) => u.auc != null);
      bars($("#auc-unseen"), (un.length ? un.map((u) => ({ label: `${esc(u.held_out_generator)} · ${esc(u.model)}`, v: u.auc })) : (r.auc_by_generator || []).map((g) => ({ label: `${esc(g.generator)} · ${g.lang.toUpperCase()}`, v: g.auc })))
        .map((x) => Object.assign(x, { text: fmt(x.v, 3), color: css("--ink-2") })), { max: 1, ref: 0.5 });
      $("#unseen-cap").textContent = un.length ? "AUC on the AI text of a generator left out of training: the honest number for a tool we did not simulate." : "This run saw a single generator, so this shows its held-out AUC instead. A run on both generators gives the unseen-generator test.";
    };
    sel.addEventListener("change", () => { drawStats(); drawPrev(); drawAuc(); });
    on("trained", () => { drawRuns(); drawRunsAfter(); drawStats(); drawPrev(); drawAuc(); }); wireExamples();
  }
  function examplesHtml() {
    return "";                                   // examples are shown in "Generated training pairs" (generated())
    const X = D.examples || []; if (!X.length) return "";
    return `<div class="fig"><div class="hd"><h3>What a detector sees: a real speech and its AI version</h3><div class="ctl"><select id="ex-sel" aria-label="Example pair">${X.map((e, i) => `<option value="${i}">${e.lang.toUpperCase()} · ${esc(e.task)} · ${esc(e.generator)}</option>`).join("")}</select></div></div>
      <div class="bd"><div class="pair"><div><div class="tag">Human original (before 2022)</div><blockquote id="ex-h"></blockquote></div><div><div class="tag" id="ex-tag">AI version</div><blockquote id="ex-a"></blockquote></div></div></div>
      <p class="cap">First 80 words of a synthetic training pair. Both sides are cut to the same length before training.</p></div>`;
  }
  function wireExamples() { const s = $("#ex-sel"); if (!s) return; const X = D.examples;
    const show1 = () => { const e = X[+s.value]; $("#ex-h").textContent = e.human + " …"; $("#ex-a").textContent = e.ai + " …"; $("#ex-tag").textContent = `AI version · ${e.task} · ${e.generator}`; };
    s.addEventListener("change", show1); show1(); }


  /* ===================================================== GENERATED PAIRS */
  function generated() {
    const G = (D.generated || []).map((g) => ({ ...g, examples: g.examples.slice() }));
    // examples shipped with trained runs, attached to their generator
    (D.examples || []).forEach((e) => { let g = G.find((x) => x.name === e.generator || x.preset === e.generator);
      if (!g) { g = { name: e.generator, preset: "", model_id: e.generator, n_pairs: null, counts: {}, examples: [], source: "run examples" }; G.push(g); }
      g.examples.push(e); });
    const presets = ((D.presets || {}).generators || []);
    const done = new Set(G.flatMap((g) => [g.name, g.preset]));
    const waiting = presets.filter((p) => !done.has(p.name) && !G.some((g) => g.model_id === p.id));
    const total = G.reduce((a, g) => a + (g.n_pairs || 0), 0);
    const byLang = (l) => G.reduce((a, g) => a + Object.entries(g.counts || {}).filter(([k]) => k.startsWith(l + "|")).reduce((b, [, v]) => b + v, 0), 0);
    $("#gen-stats").innerHTML = [
      { w: "Generators", v: `${G.length} / ${G.length + waiting.length}`, k: "presets with pairs back from Colab" },
      { w: "Pairs", v: int(total), k: "human / AI pairs, all generators" },
      { w: "English", v: int(byLang("en")), k: "pairs from US Congress speeches" },
      { w: "French", v: int(byLang("fr")), k: "pairs from Assemblée and Sénat speeches" },
    ].map((c) => `<div class="stat"><div class="who">${c.w}</div><div class="v">${c.v}</div><div class="k">${c.k}</div></div>`).join("");
    const TASKS = ["rewrite", "polish", "draft"];
    const card = (g) => {
      const max = Math.max(...Object.values(g.counts || {}), 1);
      const cells = ["en", "fr"].map((l) => `<tr><th>${l.toUpperCase()}</th>${TASKS.map((t) => { const v = (g.counts || {})[`${l}|${t}`];
        return `<td>${v != null ? `<span class="mb" style="width:${Math.round(v / max * 100)}%"></span><span class="mv">${v}</span>` : "–"}</td>`; }).join("")}</tr>`).join("");
      return `<div class="gen-card"><div class="gc-top"><b>${esc(g.preset || g.name)}</b><span class="pill good">ready</span></div>
        <div class="small">${esc(g.model_id || g.name)}</div>
        <div class="gc-n"><span>${g.n_pairs != null ? int(g.n_pairs) : "–"}</span> pairs${g.n_long ? ` · ${int(g.n_long)} long` : ""}</div>
        <table class="gc-t"><thead><tr><th></th>${TASKS.map((t) => `<th>${t}</th>`).join("")}</tr></thead><tbody>${cells}</tbody></table>
        <div class="small">${esc(g.source || "")} · ${g.examples.length} example${g.examples.length === 1 ? "" : "s"}</div></div>`;
    };
    $("#gen-cards").innerHTML = G.map(card).join("") + waiting.map((p) => { const v0 = p.name === "qwen0.5b";
      return `<div class="gen-card wait"><div class="gc-top"><b>${esc(p.name)}</b><span class="pill${v0 ? " acc" : ""}">${v0 ? "used by v0" : "waiting"}</span></div>
      <div class="small">${esc(p.id)}</div><div class="gc-n"><span>${v0 ? "600" : "–"}</span> ${v0 ? "originals (first version)" : "pairs"}</div><p class="small" style="margin:6px 0 0">${v0 ? "Pairs behind the TF-IDF v0 detector; the cache is not on this machine, so no example is shown." : esc(p.note || "Not generated yet.")}</p></div>`; }).join("");
    const withEx = G.filter((g) => g.examples.length);
    if (!withEx.length) { $("#gen-viewer").style.display = "none"; return; }
    const MW = D.marker_words || { en: [], fr: [] };
    const stems = (l) => (MW[l] || []).map((w) => w.normalize("NFC").toLowerCase());
    const mark = (text, l) => { const st = stems(l); let n = 0;
      const html = esc(text).replace(/[\p{L}'-]+/gu, (w) => { const lw = w.toLowerCase();
        if (st.some((s) => lw === s || (s.length > 4 && lw.startsWith(s.slice(0, Math.max(5, s.length - 2)))))) { n++; return `<mark>${w}</mark>`; } return w; });
      return { html, n }; };
    const gs = $("#gx-gen"), ps = $("#gx-pair");
    gs.innerHTML = withEx.map((g, i) => `<option value="${i}">${esc(g.preset || g.name)}</option>`).join("");
    const fillPairs = () => { const g = withEx[+gs.value]; ps.innerHTML = g.examples.map((e, i) => `<option value="${i}">${e.lang.toUpperCase()} · ${esc(e.task)}</option>`).join(""); showPair(); };
    const showPair = () => {
      const g = withEx[+gs.value], e = g.examples[+ps.value] || g.examples[0];
      const H = mark(e.human, e.lang), A = mark(e.ai, e.lang);
      const wh = e.human.split(/\s+/).length, wa = e.ai.split(/\s+/).length;
      $("#gx-h").innerHTML = H.html + " …"; $("#gx-a").innerHTML = A.html + (e.ai.length >= 690 ? " …" : "");
      $("#gx-htag").textContent = `Human original · ${wh} words shown`; $("#gx-atag").textContent = `AI version · ${e.task} · ${g.preset || g.name} · ${wa} words`;
      const rh = H.n / wh * 100, ra = A.n / wa * 100, mx = Math.max(rh, ra, 1);
      $("#gx-meter").innerHTML = `<div class="small" style="margin-bottom:6px"><b style="color:var(--ink)">Marker words per 100 words</b></div><div class="bars"></div>`;
      bars($("#gx-meter .bars"), [{ label: "human", v: rh, text: `${fmt(rh, 1)} (${H.n})`, color: css("--ink-3") }, { label: "AI", v: ra, text: `${fmt(ra, 1)} (${A.n})`, color: css("--accent") }], { max: mx * 1.1 });
    };
    gs.addEventListener("change", fillPairs); ps.addEventListener("change", showPair); fillPairs();
    on("trained", showPair);
  }

  /* ================================================================ WHERE */
  function where() {
    const cand = DETS.filter((d) => d.cross.length);
    const sel = $("#where-det");
    if (!cand.length) { $("#where-body").innerHTML = `<p class="small">No crossing yet: run <code>python -m src.t5_llm_detector baselines</code> or train a detector.</p>`; return; }
    sel.innerHTML = cand.map((d) => `<option value="${esc(d.key)}">${esc(d.name)}</option>`).join("");
    let dim = seg($("#where-dim"), (v) => { dim = v; draw(); });
    const lenOrder = ["< 150", "100-150", "150-200", "150-250", "200-250", "250-300", "250-400", "300+", "400-700", "700+"];
    const draw = () => {
      const d = cand.find((x) => x.key === sel.value) || cand[0], C = d.cross.filter((c) => c.dimension === dim);
      const cats = [...new Set(C.map((c) => c.category))].sort((a, b) => dim === "length" ? lenOrder.indexOf(a) - lenOrder.indexOf(b) : dim === "theme" ? lastTheme(a) - lastTheme(b) || tLabel(a).localeCompare(tLabel(b)) : a.localeCompare(b));
      const max = Math.max(...C.map((c) => c.flagged_pct), 2) * 1.05;
      const srcs = SRC.filter((s) => C.some((c) => c.source === s));
      $("#where-body").innerHTML = srcs.map((s, i) => `<h3 style="margin:${i ? 18 : 0}px 0 8px;font-size:.95rem">${chamber(s)}</h3><div class="bars" data-s="${s}"></div>`).join("") || `<p class="small">No group large enough for this detector.</p>`;
      $$("#where-body .bars").forEach((b) => { const s = b.dataset.s, rows = [];
        cats.forEach((cat) => { const bf = C.find((c) => c.source === s && c.category === cat && c.period === "before"), af = C.find((c) => c.source === s && c.category === cat && c.period === "after");
          if (af) rows.push({ label: esc(dim === "theme" ? tLabel(cat) : cat), v: af.flagged_pct, v2: bf ? bf.flagged_pct : null, text: `${bf ? fmt(bf.flagged_pct, 1) : "–"} → ${fmt(af.flagged_pct, 1)}`, color: color(s), title: `n ${bf ? int(bf.n) : "–"} → ${int(af.n)}` }); });
        bars(b, rows, { max, ref: 1 }); });
    };
    sel.addEventListener("change", draw); on("where", draw);
  }

  /* ======================================================= LOGS & GALLERY */
  function logs() {
    const L = S.logs || [];
    $("#logs").innerHTML = L.length ? L.map((l, i) => `<details class="log"${i === 0 ? " open" : ""}><summary>${esc(l.name)} <span class="small">· ${int(l.lines)} lines, last ${Math.min(80, l.lines)}</span></summary><pre>${esc(l.tail)}</pre></details>`).join("")
      : `<p class="small">No log yet. Logs are written to <code>reports/t5_detector/logs/</code> and to each run folder.</p>`;
  }
  function gallery() {
    const F = S.figures || [], box = $("#gallery"), lb = $("#lb");
    const groups = [...new Set(F.map((f) => f.group))];
    box.innerHTML = groups.map((g, i) => `<h2${i ? "" : ' style="border-top:0;margin-top:0;padding-top:0"'}>${esc(g)}</h2><div class="gallery">${F.filter((f) => f.group === g).map((f) => `<button type="button" data-src="${esc(f.src)}" data-n="${esc(f.name)}"><img loading="lazy" src="${esc(f.src)}" alt="${esc(f.name)}">${esc(f.name.replace(/_/g, " "))}</button>`).join("")}</div>`).join("") || `<p class="small">No figures exported.</p>`;
    box.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; lb.querySelector("img").src = b.dataset.src; lb.querySelector("p").textContent = b.dataset.n.replace(/_/g, " ") + " · click or Esc to close"; lb.showModal(); });
    lb.addEventListener("click", () => lb.close());
  }

  /* ============================================================ Copy PNG */
  function copyPng(fig) {
    const src = fig.querySelector(".chart svg"); if (!src) return toast("Nothing to copy");
    const clone = src.cloneNode(true), a = src.querySelectorAll("*"), b = clone.querySelectorAll("*");
    const props = ["fill", "stroke", "stroke-width", "stroke-dasharray", "opacity", "fill-opacity", "font-family", "font-size", "font-weight"];
    a.forEach((n, i) => { const cs = getComputedStyle(n); b[i].setAttribute("style", props.map((p) => `${p}:${cs.getPropertyValue(p)}`).join(";")); });
    $$("[fill='transparent']", clone).forEach((n) => n.remove());
    const W = +src.getAttribute("width"), H = +src.getAttribute("height"), title = (fig.querySelector(".hd h3") || {}).textContent || "";
    const scale = 2, pad = 16, th = title ? 30 : 0;
    clone.setAttribute("xmlns", NS);
    const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(clone)], { type: "image/svg+xml" }));
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas"); c.width = (W + pad * 2) * scale; c.height = (H + pad * 2 + th) * scale;
      const g = c.getContext("2d"); g.scale(scale, scale); g.fillStyle = css("--bg") || "#fff"; g.fillRect(0, 0, W + pad * 2, H + pad * 2 + th);
      if (title) { g.fillStyle = css("--ink"); g.font = `600 15px ${css("--sans")}`; g.fillText(title, pad, pad + 14); }
      g.drawImage(img, pad, pad + th, W, H); URL.revokeObjectURL(url);
      c.toBlob(async (blob) => {
        try { await navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]); toast("Chart copied as PNG"); }
        catch (e) { const l = document.createElement("a"); l.href = URL.createObjectURL(blob); l.download = `${(title || "chart").replace(/\W+/g, "_").toLowerCase()}.png`; l.click(); toast("Clipboard unavailable: PNG downloaded"); }
      }, "image/png");
    };
    img.src = url;
  }
  document.addEventListener("click", (e) => { const b = e.target.closest(".btn.png"); if (b) copyPng(b.closest(".fig")); });

  /* ============================================================== chrome */
  function chrome() {
    if (HAS_ZS) $$(".zs-nocap").forEach((e) => { e.hidden = true; });   // the "not run" notes go once scores exist
    const root = document.documentElement;
    try { const t = localStorage.getItem("t5-theme"); if (t) root.dataset.theme = t; } catch (e) { /* storage blocked */ }
    $("#theme").addEventListener("click", () => {
      const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
      root.dataset.theme = dark ? "light" : "dark";
      try { localStorage.setItem("t5-theme", root.dataset.theme); } catch (e) { /* ignore */ }
      renderPage(current);
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => renderPage(current));
    $("#nav-open").addEventListener("click", () => document.body.classList.toggle("nav-open"));
    document.addEventListener("click", (e) => { if (document.body.classList.contains("nav-open") && !e.target.closest(".side") && !e.target.closest("#nav-open")) document.body.classList.remove("nav-open"); });
  }


  /* =========================================================== events + stack */
  function drawEvents(s, events, X, m, H, x0, x1) {
    const last = [-1e9, -1e9];             // two rows of markers above the plot, so close events do not overlap
    events.forEach((e) => {
      if (e.x <= x0 || e.x >= x1) return;
      const px = X(e.x), row = px - last[0] >= 18 ? 0 : px - last[1] >= 18 ? 1 : 0;
      last[row] = px;
      const cy = m.t - 26 + row * 17;
      add(s, "line", { x1: px, x2: px, y1: cy + 8, y2: H - m.b, stroke: css("--ink-2"), "stroke-width": 0.9, "stroke-dasharray": "1 3" });
      const g = add(s, "g", { style: "cursor:default" });
      add(g, "circle", { cx: px, cy, r: 8, fill: css("--ink"), stroke: css("--bg"), "stroke-width": 1.5 });
      add(g, "text", { x: px, y: cy + 3.5, "text-anchor": "middle", style: `fill:${css("--bg")};font-size:9.5px;font-weight:700` }, e.n);
      const t = `<b>${e.n}. ${esc(e.label)}</b><br>${esc(e.date)}`;
      g.addEventListener("mousemove", (ev) => showTip(t, ev.pageX, ev.pageY)); g.addEventListener("mouseleave", hideTip);
      g.addEventListener("touchstart", (ev) => showTip(t, ev.touches[0].pageX, ev.touches[0].pageY), { passive: true });
    });
  }
  function stacked(container, o) {     // o: years [], layers [{name, color, vals []}], events
    const W = Math.max(300, container.clientWidth || 700), H = W < 560 ? 320 : 410, m = { t: 44, r: 12, b: 30, l: 44 };
    const s = svg(W, H), x0 = o.years[0], x1 = o.years[o.years.length - 1] + 1;
    const X = lin(x0, x1, m.l, W - m.r), Y = lin(0, 100, H - m.b, m.t);
    [0, 25, 50, 75, 100].forEach((v) => { add(s, "line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "gl" }); add(s, "text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, `${v} %`); });
    ticks(x0, x1, W < 560 ? 4 : 8).filter(Number.isInteger).forEach((v) => add(s, "text", { x: X(v), y: H - m.b + 18, "text-anchor": "middle" }, v));
    const cum = o.years.map(() => 0);
    o.layers.forEach((l) => {
      const lo = cum.slice(), hi = cum.map((c, i) => c + (l.vals[i] || 0));
      const pts = o.years.map((y, i) => `${X(y + 0.5)},${Y(hi[i])}`).concat(o.years.slice().reverse().map((y, k) => `${X(y + 0.5)},${Y(lo[o.years.length - 1 - k])}`));
      add(s, "polygon", { points: pts.join(" "), fill: l.color, opacity: 0.88, stroke: css("--bg"), "stroke-width": 0.6 });
      hi.forEach((v, i) => (cum[i] = v));
    });
    if (o.events) drawEvents(s, o.events, X, m, H, x0, x1);
    const hl = add(s, "line", { y1: m.t, y2: H - m.b, class: "hover-line", opacity: 0 });
    const ov = add(s, "rect", { x: m.l, y: m.t + 12, width: W - m.l - m.r, height: H - m.b - m.t - 12, fill: "transparent" });
    const move = (ev) => {
      const r = s.getBoundingClientRect(), xv = X.inv((ev.clientX - r.left) * W / r.width);
      const i = Math.max(0, Math.min(o.years.length - 1, Math.floor(xv - x0)));
      hl.setAttribute("x1", X(o.years[i] + 0.5)); hl.setAttribute("x2", X(o.years[i] + 0.5)); hl.setAttribute("opacity", 1);
      const rows = o.layers.map((l) => ({ l, v: l.vals[i] || 0 })).sort((a, b) => b.v - a.v).map(({ l, v }) => `<div><span class="dot" style="background:${l.color}"></span> ${esc(l.name)}: <b>${fmt(v, 1)} %</b></div>`).join("");
      showTip(`<div style="opacity:.75">${o.years[i]}${o.note ? ` · ${o.note(i)}` : ""}</div>${rows}`, ev.pageX, ev.pageY);
    };
    ov.addEventListener("mousemove", move); ov.addEventListener("touchstart", (e) => move(e.touches[0]), { passive: true });
    ov.addEventListener("mouseleave", () => { hl.setAttribute("opacity", 0); hideTip(); });
    container.innerHTML = ""; container.appendChild(s);
  }

  /* ========================================================= LONG SPEECHES */
  const DETNAME = { lexicon: "Lexicon threshold", tfidf_v0: "TF-IDF v0", mixture: "Poisson mixture" };
  RUNS.forEach((r) => { DETNAME[`run:${r.run}`] = r.label || r.run; });
  function longPage() {
    const L = CMP.long; if (!L) { $("#ch-long").innerHTML = `<p class="small">Run <code>python -m src.t5_llm_detector long</code>.</p>`; return; }
    const main = L.meta.main_threshold; $("#long-thr").textContent = main;
    // trained detectors only (labelled pairs, held-out 1 % threshold): the label-free baselines are left out
    const dets = [...new Set(L.summary.map((r) => r.detector))].filter((d) => d.startsWith("run:"));
    const TH = L.meta.run_thresholds || [100, 200, 300];
    $("#long-meta").innerHTML = `Main threshold: <b>${main} words</b> (sensitivity: ${TH.join(", ")}) · ${dets.length} trained detectors, each with its own threshold; only the speeches counted change`;
    if (!dets.length) { $("#ch-long").innerHTML = `<p class="small">No trained detector run yet.</p>`; return; }
    $("#long-det").innerHTML = dets.map((d) => `<option value="${d}">${DETNAME[d] || d}</option>`).join("");
    $("#long-min").innerHTML = TH.filter((t) => t > 100).map((t) => `<option value="${t}"${t === main ? " selected" : ""}>≥ ${t} words</option>`).join("");
    $("#long-src").innerHTML = SRC.map((s) => `<button type="button" data-v="${s}" aria-pressed="${s === "us_congress"}">${SHORT[s]}</button>`).join("");
    let src = seg($("#long-src"), (v) => { src = v; draw(); });
    const pick = (det, t, s) => L.prevalence.filter((r) => r.detector === det && r.min_words === t && r.source === s).sort((a, b) => a.half - b.half);
    const draw = () => {
      const det = $("#long-det").value, t = +$("#long-min").value, a = pick(det, t, src), b = pick(det, 100, src);
      xy($("#ch-long"), { x: [2015, 2026.6], ref: 1, zeroBase: true, endLabels: true, yLabel: "% flagged", tipFmt: (v) => pct(v, 2), yFmt: (v) => `${v} %`, xLabelFmt: (x) => halfFmt(x - 0.25),
        series: [{ name: `≥ ${t} words`, color: color(src), dots: true, r: 2.8, gap: 0.6, pts: a.map((r) => [r.half + 0.25, r.flagged_pct]), band: a.map((r) => [r.half + 0.25, r.ci_low, r.ci_high]), tip: (i) => ` <span style="opacity:.75">n ${int(a[i].n)}</span>` },
          ...(t !== 100 ? [{ name: "all scored", color: css("--ink-3"), dash: true, width: 1.6, gap: 0.6, pts: b.map((r) => [r.half + 0.25, r.flagged_pct]) }] : [])].filter((x) => x.pts.length) });
      const sm = L.summary.filter((r) => r.detector === det);
      xy($("#ch-long-sens"), { x: [Math.min(...TH) - 30, Math.max(...TH) + 30], releases: false, ref: 1, zeroBase: true, endLabels: true, height: 280,
        xTicks: TH, yLabel: "after / before", tipFmt: (v) => `×${fmt(v)}`, yFmt: (v) => `×${v}`, xLabelFmt: (x) => `≥ ${x} words`,
        series: SRC.map((s) => { const r = sm.filter((x) => x.source === s).sort((p, q) => p.min_words - q.min_words); return { name: SHORT[s], color: color(s), dots: true, pts: r.map((x) => [x.min_words, x.ratio]), tip: (i) => ` <span style="opacity:.75">${fmt(r[i].before)} → ${fmt(r[i].after)} %</span>` }; }).filter((x) => x.pts.length) });
    };
    $("#long-det").addEventListener("change", draw); $("#long-min").addEventListener("change", draw); on("long", draw);
    const rows = L.summary.filter((r) => r.min_words === main && dets.includes(r.detector)).sort((a, b) => dets.indexOf(a.detector) - dets.indexOf(b.detector) || SRC.indexOf(a.source) - SRC.indexOf(b.source));
    $("#long-tbl").innerHTML = table([{ h: "Detector", f: (r) => DETNAME[r.detector] || r.detector }, { h: "Chamber", f: (r) => chamber(r.source) },
      { h: "Before", r: 1, f: (r) => pct(r.before, 2) }, { h: "After", r: 1, f: (r) => pct(r.after, 2) },
      { h: "Difference [95 % CI]", r: 1, f: (r) => { const t = `${r.diff > 0 ? "+" : ""}${fmt(r.diff, 2)} pts <span class="small">[${fmt(r.diff_lo, 2)}, ${fmt(r.diff_hi, 2)}]</span>`; return r.diff_lo > 0 ? `<b style="color:var(--bad)">${t}</b>` : t; } },
      { h: "n after", r: 1, f: (r) => int(r.n_after) }], rows);
  }

  /* ======================================================= THEMES OVER TIME */
  const TCOL = { economie_emploi: "#2a78d6", finances_publiques: "#184f95", retraites_social: "#eb6834", sante_crise_sanitaire: "#e34948", immigration_asile: "#a32a2a",
    climat_energie: "#1baf7a", europe_souverainete: "#8250df", international_defense: "#7c8590", institutions_democratie: "#eda100", numerique_ia_info: "#e87ba4" };
  function themesTime() {
    const T = CMP.theme_share; if (!T) { $("#ch-ts").innerHTML = `<p class="small">Run <code>python -m src.eda.t1_rising_emotion.theme_share</code>.</p>`; return; }
    const srcs = ["assemblee", "senat", "uk_commons", "us_congress", "italia"].filter((s) => T.some((r) => r.source === s));
    $("#ts-src").innerHTML = srcs.map((s) => `<button type="button" data-v="${s}" aria-pressed="${s === "assemblee"}">${SHORT[s]}</button>`).join("");
    let src = seg($("#ts-src"), (v) => { src = v; draw(); });
    let mode = seg($("#ts-mode"), (v) => { mode = v; draw(); });
    const keys = Object.keys(TCOL), vis = new Set(keys);
    keys.forEach((k) => { const b = el("button", { class: "chip", type: "button", "aria-pressed": "true" }, `<span class="dot" style="background:${TCOL[k]}"></span>${esc(tLabel(k))}`);
      b.addEventListener("click", () => { vis.has(k) ? vis.delete(k) : vis.add(k); b.setAttribute("aria-pressed", vis.has(k)); draw(); }); $("#ts-chips").appendChild(b); });
    const evAll = (CMP.theme_events || []).map((e, i) => ({ ...e, n: i + 1 }));
    const draw = () => {
      const rows = T.filter((r) => r.source === src), years = [...new Set(rows.map((r) => r.year))].sort((a, b) => a - b);
      const ev = evAll.filter((e) => e.chambers === "all" || e.chambers.split(" ").includes(src));
      const val = (k) => years.map((y) => (rows.find((r) => r.year === y && r.theme === k) || {}).share_pct || 0);
      const noTheme = (i) => { const r = rows.find((x) => x.year === years[i]); return r ? `${fmt(r.no_theme_pct, 0)} % of speeches without a theme · n themed ${int(r.n_themed)}` : ""; };
      $("#ts-chips").style.display = mode === "lines" ? "" : "none";
      if (mode === "stack") stacked($("#ch-ts"), { years, layers: keys.map((k) => ({ name: tLabel(k), color: TCOL[k], vals: val(k) })), events: ev, note: noTheme });
      else xy($("#ch-ts"), { x: [years[0], years[years.length - 1] + 1], releases: false, zeroBase: true, endLabels: true, yLabel: "% of themed speeches", tipFmt: (v) => pct(v, 1), yFmt: (v) => `${v} %`, xLabelFmt: (x) => Math.floor(x), events: ev,
        series: keys.filter((k) => vis.has(k)).map((k) => ({ name: tLabel(k), color: TCOL[k], dots: true, r: 2.4, pts: years.map((y, i) => [y + 0.5, val(k)[i]]) })) });
      $("#ts-events").innerHTML = table([{ h: "#", f: (e) => `<b>${e.n}</b>` }, { h: "Date", f: (e) => e.date }, { h: "Event", f: (e) => esc(e.label) }, { h: "Kind", f: (e) => `<span class="pill">${esc(e.kind)}</span>` }], ev);
    };
    on("themes-time", draw);
  }

  /* ======================================================= ACROSS COUNTRIES */
  function countries() {
    const Lg = CMP.language; if (!Lg) { $("#ch-lang").innerHTML = `<p class="small">Run <code>python -m src.eda.t2_comparing_parliaments.language_baseline</code>.</p>`; return; }
    const MN = { valence: "Valence", arousal: "Arousal", anger: "Anger proxy" };
    $("#lang-meta").innerHTML = `Offsets from ${int((Lg.offsets.find((o) => o.lang === "fr") || {}).n_passages)} FR–EN and ${int((Lg.offsets.find((o) => o.lang === "it") || {}).n_passages)} IT–EN aligned European Parliament passages (${Lg.block} sentences each) · chambers compared over ${Lg.years[0]}–${Lg.years[1]}, speeches with ≥ ${Lg.min_hits} rated words`;
    const offs = Lg.offsets.filter((o) => o.lang !== "en");
    $("#lang-off").innerHTML = table([{ h: "Language", f: (o) => ({ fr: "French", it: "Italian" })[o.lang] }, { h: "Metric", f: (o) => MN[o.metric] },
      { h: "Offset vs English [95 % CI]", r: 1, f: (o) => `<b>${o.offset > 0 ? "+" : ""}${fmt(o.offset, 4)}</b> <span class="small">[${fmt(o.ci_low, 4)}, ${fmt(o.ci_high, 4)}]</span>` },
      { h: "EP mean EN → L", r: 1, f: (o) => `${fmt(o.ep_mean_en, 3)} → ${fmt(o.ep_mean_lang, 3)}` }, { h: "Same-passage r", r: 1, f: (o) => fmt(o.corr_same_passage, 2) }, { h: "Words rated, L / EN", r: 1, f: (o) => `${fmt(o.coverage_ratio * 100, 0)} %` }], offs);
    $("#lang-off-cap").innerHTML = `Offset = mean of (score of the passage in the language − score of the same passage in English). Negative valence offsets mean the French and Italian lexicons rate the same content as <b>less pleasant</b> than English does. "Anger proxy" = share of rated words that are both negative and aroused (valence &lt; 0.4, arousal &gt; 0.6). NRC-VAD has no anger dimension, so this is a proxy.`;
    let met = seg($("#lang-metric"), (v) => { met = v; draw(); });
    const order = ["uk_commons", "us_congress", "assemblee", "senat", "italia"];
    const draw = () => {
      const rows = Lg.chambers.filter((r) => r.metric === met).sort((a, b) => order.indexOf(a.source) - order.indexOf(b.source));
      const vals = rows.flatMap((r) => [r.raw_lo, r.raw_hi, r.adj_lo, r.adj_hi]), lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.15;
      dotRows($("#ch-lang"), { domain: [lo - pad, hi + pad], xLabel: Lg.metrics[met], tickFmt: (v) => met === "anger" ? `${fmt(v * 100, 1)} %` : fmt(v, 3),
        rows: rows.map((r) => ({ label: LBL[r.source], pts: [
          { v: r.raw, lo: r.raw_lo, hi: r.raw_hi, color: css("--ink-3"), open: true, dy: -5, tip: `<b>${LBL[r.source]}</b><br>raw ${fmt(r.raw, 4)} [${fmt(r.raw_lo, 4)}, ${fmt(r.raw_hi, 4)}]<br>n ${int(r.n)}` },
          { v: r.adjusted, lo: r.adj_lo, hi: r.adj_hi, color: color(r.source), dy: 5, tip: `<b>${LBL[r.source]}</b><br>adjusted ${fmt(r.adjusted, 4)} [${fmt(r.adj_lo, 4)}, ${fmt(r.adj_hi, 4)}]<br>language offset ${r.offset > 0 ? "+" : ""}${fmt(r.offset, 4)}` }] })) });
      const g = (s) => rows.find((r) => r.source === s) || {};
      const uk = g("uk_commons"), us = g("us_congress"), an = g("assemblee");
      $("#lang-cap").innerHTML = `${MN[met]}: open grey = raw, filled = minus the language offset (English chambers unchanged). Whiskers: 95&nbsp;% CI, including the offset's uncertainty. Raw gap UK − Assemblée ${fmt(uk.raw - an.raw, 4)} → adjusted ${fmt(uk.adjusted - an.adjusted, 4)}.`;
    };
    on("countries", draw);
    const A = (s, m) => Lg.chambers.find((r) => r.source === s && r.metric === m) || {};
    const ukA = A("uk_commons", "anger"), usA = A("us_congress", "anger"), anA = A("assemblee", "anger");
    const diffSig = ukA.raw_lo > usA.raw_hi ? "the intervals do not overlap" : "the intervals overlap";
    $("#lang-callouts").innerHTML = `<div class="callout us"><b>Is the UK angrier than the US Congress?</b> Both are English, so no language correction is needed. Anger proxy: UK Commons <b>${fmt(ukA.raw * 100, 2)} %</b> of rated words vs US Congress <b>${fmt(usA.raw * 100, 2)} %</b> (${diffSig}). On arousal, however, the US scores higher (${fmt(A("us_congress", "arousal").raw, 3)} vs ${fmt(A("uk_commons", "arousal").raw, 3)}). The US is more excited, the UK more hostile.</div>
      <div class="callout fr"><b>What the correction changes.</b> Raw, the French chambers look much less positive than the English ones (valence ${fmt(A("assemblee", "valence").raw, 3)} vs ${fmt(A("uk_commons", "valence").raw, 3)}). About ${fmt(-((Lg.offsets.find((o) => o.lang === "fr" && o.metric === "valence") || {}).offset) / (A("uk_commons", "valence").raw - A("assemblee", "valence").raw) * 100, 0)}&nbsp;% of that gap is the language. After correction, the Assemblée's anger proxy (${fmt(anA.adjusted * 100, 2)} %) is close to the UK's.</div>`;
    $("#lang-val").innerHTML = table([{ h: "Chamber", f: (r) => chamber(r.source) }, { h: "Lexicon", f: (r) => r.lang.toUpperCase() }, { h: "r valence", r: 1, f: (r) => fmt(r.r_valence, 2) }, { h: "r arousal", r: 1, f: (r) => fmt(r.r_arousal, 2) }, { h: "n", r: 1, f: (r) => int(r.n) }], Lg.validation);
  }

  /* ======================================================= WITHIN COUNTRIES */
  function institutionsPage() {
    const I = CMP.institutions; if (!I) { $("#ch-inst").innerHTML = `<p class="small">Run <code>python -m src.eda.t2_comparing_parliaments.institutions</code>.</p>`; return; }
    const IC = { assemblee: color("assemblee"), senat: color("senat"), us_house: color("us_congress"), us_senate: css("--d-1") };
    let pair = seg($("#inst-pair"), (v) => { pair = v; draw(); drawMix(); });
    let dim = seg($("#inst-mix"), (v) => { dim = v; drawMix(); });
    const draw = () => {
      const [a, b] = I.pairs[pair], box = $("#ch-inst");
      box.innerHTML = Object.keys(I.metrics).map((m) => `<div style="margin-bottom:6px"><div class="small" style="margin:8px 0 0"><b style="color:var(--ink)">${esc(I.metrics[m])}</b></div><div data-m="${m}"></div></div>`).join("");
      Object.keys(I.metrics).forEach((m) => {
        const rows = I.specs.map((sp) => I.gaps.find((g) => g.country === pair && g.metric === m && g.spec === sp)).filter(Boolean);
        if (!rows.length) return;
        const ext = Math.max(...rows.flatMap((r) => [Math.abs(r.ci_low), Math.abs(r.ci_high)]), 1e-6) * 1.15;
        const pctM = !["valence", "arousal"].includes(m);
        dotRows($(`[data-m="${m}"]`, box), { domain: [-ext, ext], refs: [0], tickFmt: (v) => pctM ? `${fmt(v, 1)}` : fmt(v, 3),
          rows: rows.map((r) => ({ label: r.spec, pts: [{ v: r.gap, lo: r.ci_low, hi: r.ci_high, color: r.ci_low > 0 || r.ci_high < 0 ? IC[b] : css("--ink-3"),
            tip: `<b>${esc(r.spec)}</b><br>${I.labels[b]} − ${I.labels[a]}: ${fmt(r.gap, pctM ? 2 : 4)}${pctM ? " pts" : ""}<br>[${fmt(r.ci_low, pctM ? 2 : 4)}, ${fmt(r.ci_high, pctM ? 2 : 4)}] · n ${int(r.n)}<br>means: ${fmt(r.mean_first, pctM ? 2 : 4)} vs ${fmt(r.mean_second, pctM ? 2 : 4)}` }] })) });
      });
      const ar = I.gaps.filter((g) => g.country === pair && g.metric === "arousal"), r0 = ar.find((g) => g.spec === "raw"), r3 = ar[ar.length - 1];
      $("#inst-cap").innerHTML = `Gap = <b>${I.labels[b]} − ${I.labels[a]}</b> (${esc((r0 || {}).years || "")}), OLS with HC1 95&nbsp;% CI. Coloured dot: the interval excludes 0. Percent metrics are in percentage points. ` +
        (r0 && r3 ? `Arousal: ${fmt(r0.gap, 4)} raw → ${fmt(r3.gap, 4)} with every control, so ${fmt((1 - r3.gap / r0.gap) * 100, 0)}&nbsp;% of the gap is structure and the rest is the institution's own register.` : "");
      const P = I.per_seat.filter((r) => [a, b].includes(r.chamber));
      $("#inst-seats").innerHTML = table([{ h: "Chamber", f: (r) => `<span class="dot" style="background:${IC[r.chamber]}"></span> ${I.labels[r.chamber]}` }, { h: "Reaction", f: (r) => r.metric }, { h: "Seats", r: 1, f: (r) => r.seats },
        { h: "% of speeches", r: 1, f: (r) => pct(r.pct_speeches, 2) }, { h: "per 100 seats", r: 1, f: (r) => fmt(r.per_100_seats, 3) }], P);
      const ra = P.filter((r) => r.metric === "interruption"), x = ra.find((r) => r.chamber === a), y = ra.find((r) => r.chamber === b);
      $("#inst-seats-cap").innerHTML = x && y ? `Interruptions: ${I.labels[a]} ${fmt(x.pct_speeches / Math.max(y.pct_speeches, 1e-6), 1)}× the rate of the ${I.labels[b]} per speech, ${fmt(x.per_100_seats / Math.max(y.per_100_seats, 1e-6), 1)}× per seat. ` +
        (pair === "France" ? "Dividing by seats makes the gap smaller, but it remains large: the Sénat's transcripts rarely record reactions at all. That is an editorial convention, and size cannot correct it." : "US records almost never transcribe reactions (rates near 0), so per-seat rates mostly amplify noise. Read the emotion rows, not the reaction rows, for the US.") : "";
    };
    const drawMix = () => {
      const [a, b] = I.pairs[pair], M = I.mix.filter((r) => r.dimension === dim && [a, b].includes(r.chamber));
      const cats = [...new Set(M.map((r) => r.category))].sort((p, q) => (M.find((r) => r.category === q && r.chamber === a) || {}).pct - (M.find((r) => r.category === p && r.chamber === a) || {}).pct);
      const max = Math.max(...M.map((r) => r.pct)) * 1.05;
      $("#inst-mix-body").innerHTML = `<div class="bars"></div>`;
      bars($("#inst-mix-body .bars"), cats.map((c) => { const va = (M.find((r) => r.category === c && r.chamber === a) || {}).pct || 0, vb = (M.find((r) => r.category === c && r.chamber === b) || {}).pct || 0;
        return { label: esc(dim === "theme" ? tLabel(c) : c), v: va, v2: vb, text: `${fmt(va, 1)} / ${fmt(vb, 1)}`, color: IC[a], title: `${I.labels[a]} ${fmt(va, 1)} % · ${I.labels[b]} ${fmt(vb, 1)} %` }; }), { max });
      $("#inst-mix-body").insertAdjacentHTML("beforeend", `<div class="legend"><span><span class="dot" style="background:${IC[a]}"></span>${I.labels[a]} (thick bar)</span><span><span class="dot" style="background:var(--ink-3)"></span>${I.labels[b]} (thin bar)</span></div>`);
    };
    on("institutions", () => { draw(); drawMix(); });
  }

  buildNav(); chrome(); overview(); dataPage(); vocab(); trend(); themes(); patterns(); robustness(); detectors(); trained(); where(); logs(); gallery(); longPage(); themesTime(); countries(); institutionsPage(); generated();
  show(location.hash.slice(1) || "overview");
})();

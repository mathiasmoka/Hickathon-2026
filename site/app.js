/* Track 5 public page. Reads window.SITE (data.js, built by `python -m src.t5_llm_detector site`).
   Charts are hand-written SVG: no library, works offline and from file://. */
(function () {
  "use strict";
  const S = window.SITE || {};
  const E = S.eda || {};
  const D = S.detector || {};
  const SRC = ["assemblee", "senat", "us_congress"];
  const LBL = Object.assign({ assemblee: "Assemblée nationale", senat: "Sénat", us_congress: "US Congress",
    uk_commons: "UK Commons", italia: "Italia" }, S.labels || {});
  const SHORT = { assemblee: "Assemblée", senat: "Sénat", us_congress: "US Congress", uk_commons: "UK Commons", italia: "Italy" };
  const THEME = S.theme_labels || {};
  const REL = S.releases || { "ChatGPT": 2022.91, "GPT-4": 2023.2, "GPT-4o": 2024.36 };
  const $ = (s, r = document) => r.querySelector(s);
  const el = (tag, attrs = {}, html) => { const e = document.createElement(tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (html != null) e.innerHTML = html; return e; };
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const color = (src) => css(`--s-${src}`) || "#888";
  const fmt = (v, d = 2) => (v == null || !isFinite(v)) ? "–" : (+v).toFixed(d);
  const pct = (v, d = 1) => (v == null || !isFinite(v)) ? "–" : `${(+v).toFixed(d)} %`;
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const NS = "http://www.w3.org/2000/svg";
  const renderers = [];          // re-run on resize / theme change
  const register = (fn) => { renderers.push(fn); fn(); };

  /* ---------------------------------------------------------------- tooltip */
  const tip = $("#tip");
  function showTip(html, x, y) {
    tip.innerHTML = html; tip.classList.add("on");
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let left = x + 14, top = y - h - 10;
    if (left + w > window.scrollX + document.documentElement.clientWidth - 8) left = x - w - 14;
    if (top < window.scrollY + 56) top = y + 16;
    tip.style.left = `${Math.max(8, left)}px`; tip.style.top = `${top}px`;
  }
  const hideTip = () => tip.classList.remove("on");

  /* ------------------------------------------------------------ svg helpers */
  function svg(w, h) { const s = document.createElementNS(NS, "svg"); s.setAttribute("viewBox", `0 0 ${w} ${h}`); s.setAttribute("role", "img"); return s; }
  function add(parent, tag, attrs = {}, text) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; parent.appendChild(e); return e; }
  const lin = (d0, d1, r0, r1) => { const f = (v) => r0 + (v - d0) / (d1 - d0 || 1) * (r1 - r0); f.inv = (p) => d0 + (p - r0) / (r1 - r0) * (d1 - d0); return f; };
  function ticks(lo, hi, n = 5) {
    const span = hi - lo, step0 = Math.pow(10, Math.floor(Math.log10(span / n))), err = span / n / step0;
    const step = step0 * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10)); return out;
  }

  /* -------------------------------------------------------------- xy chart
     opts: series [{key, name, color, pts [[x,y]], band [[x,lo,hi]], dash, dots, whisk [[x,lo,hi]], open [bool], tip(i)}],
           x [lo,hi], y [lo,hi] (optional), yLabel, yFmt, xTicks, ref (y), releases, height, endLabels, logY */
  function xy(container, opts) {
    const W = Math.max(300, container.clientWidth || 600), narrow = W < 560;
    const H = opts.height || (narrow ? 260 : 330);
    const m = { t: 14, r: opts.endLabels && !narrow ? 110 : 16, b: 30, l: 48 };
    const s = svg(W, H);
    const all = [];
    opts.series.forEach((se) => { (se.pts || []).forEach((p) => p[1] != null && all.push(p[1])); (se.band || se.whisk || []).forEach((p) => { if (p[1] != null) all.push(p[1]); if (p[2] != null) all.push(p[2]); }); });
    let [y0, y1] = opts.y || [Math.min(...all), Math.max(...all)];
    if (opts.ref != null) { y0 = Math.min(y0, opts.ref); y1 = Math.max(y1, opts.ref); }
    if (!opts.y) { const pad = (y1 - y0) * 0.08 || 1; y0 = opts.zeroBase ? 0 : y0 - pad; y1 += pad; }
    const [x0, x1] = opts.x;
    const X = lin(x0, x1, m.l, W - m.r), Y = lin(y0, y1, H - m.b, m.t);
    const yt = ticks(y0, y1, narrow ? 4 : 5);
    yt.forEach((v) => { add(s, "line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "gl" }); add(s, "text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, (opts.yFmt || ((v) => v))(v)); });
    if (opts.releases !== false) {
      const xr = REL["ChatGPT"];
      if (xr < x1) add(s, "rect", { x: X(Math.max(xr, x0)), y: m.t, width: X(x1) - X(Math.max(xr, x0)), height: H - m.b - m.t, class: "post" });
      Object.entries(REL).forEach(([name, xv], i) => {
        if (xv <= x0 || xv >= x1) return;
        add(s, "line", { x1: X(xv), x2: X(xv), y1: m.t, y2: H - m.b, class: "rel" });
        if (!narrow || i === 0) add(s, "text", { x: X(xv) + 3, y: m.t + 10 + i * 12, class: "rel-t" }, name);
      });
    }
    const xt = opts.xTicks || ticks(x0, x1, narrow ? 4 : 8).filter((v) => Number.isInteger(v));
    xt.forEach((v) => add(s, "text", { x: X(v), y: H - m.b + 18, "text-anchor": "middle" }, opts.xFmt ? opts.xFmt(v) : v));
    add(s, "line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "ax" });
    if (opts.ref != null) add(s, "line", { x1: m.l, x2: W - m.r, y1: Y(opts.ref), y2: Y(opts.ref), class: "ref" });
    if (opts.yLabel) { const t = add(s, "text", { x: 12, y: (H - m.b + m.t) / 2, transform: `rotate(-90 12 ${(H - m.b + m.t) / 2})`, "text-anchor": "middle" }); t.textContent = opts.yLabel; }

    const ends = [];
    opts.series.forEach((se) => {
      if (se.band && se.band.length) {
        const up = se.band.map((p) => `${X(p[0])},${Y(p[2])}`), dn = se.band.slice().reverse().map((p) => `${X(p[0])},${Y(p[1])}`);
        add(s, "polygon", { points: up.concat(dn).join(" "), fill: se.color, opacity: 0.13 });
      }
      if (se.whisk) se.whisk.forEach((p) => add(s, "line", { x1: X(p[0]), x2: X(p[0]), y1: Y(p[1]), y2: Y(p[2]), stroke: se.color, "stroke-width": 1.6, opacity: 0.8 }));
      const pts = (se.pts || []).filter((p) => p[1] != null);
      if (!se.noLine && pts.length > 1) {
        // break the line on gaps larger than `gap`
        let d = "", prev = null;
        pts.forEach((p) => { d += (prev == null || (se.gap && p[0] - prev > se.gap) ? "M" : "L") + `${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`; prev = p[0]; });
        add(s, "path", { d, fill: "none", stroke: se.color, "stroke-width": se.width || 2.2, "stroke-dasharray": se.dash ? "6 4" : "", "stroke-linejoin": "round", "stroke-linecap": "round" });
      }
      if (se.dots) pts.forEach((p, i) => add(s, "circle", { cx: X(p[0]), cy: Y(p[1]), r: se.r || 3.6, fill: se.open && se.open[i] ? css("--surface") : se.color, stroke: se.color, "stroke-width": 1.6 }));
      if (opts.endLabels && pts.length && !se.noEnd) ends.push({ x: X(pts[pts.length - 1][0]), y: Y(pts[pts.length - 1][1]), t: se.name, c: se.color });
    });
    if (opts.endLabels) {
      if (narrow) { /* legend below instead */ }
      else {
        ends.sort((a, b) => a.y - b.y);
        for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
        ends.forEach((e) => add(s, "text", { x: e.x + 8, y: e.y + 4, class: "end", fill: e.c, style: `fill:${e.c}` }, e.t));
      }
    }
    // hover: nearest x across series
    const hl = add(s, "line", { y1: m.t, y2: H - m.b, class: "hover-line", opacity: 0 });
    const ov = add(s, "rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.b - m.t, fill: "transparent" });
    const xs = [...new Set(opts.series.flatMap((se) => (se.pts || []).map((p) => p[0])))].sort((a, b) => a - b);
    const move = (ev) => {
      const r = s.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
      const xv = X.inv(px); let best = xs[0]; xs.forEach((v) => { if (Math.abs(v - xv) < Math.abs(best - xv)) best = v; });
      if (best == null) return;
      hl.setAttribute("x1", X(best)); hl.setAttribute("x2", X(best)); hl.setAttribute("opacity", 1);
      const rows = opts.series.map((se) => { const i = (se.pts || []).findIndex((p) => p[0] === best); if (i < 0 || se.pts[i][1] == null) return ""; const extra = se.tip ? se.tip(i) : ""; return `<div><span class="dot" style="background:${se.color}"></span> ${esc(se.name)}: <b>${(opts.tipFmt || opts.yFmt || fmt)(se.pts[i][1])}</b>${extra}</div>`; }).join("");
      if (!rows) return hideTip();
      showTip(`<div style="opacity:.75">${opts.xLabelFmt ? opts.xLabelFmt(best) : best}</div>${rows}`, ev.pageX, ev.pageY);
    };
    ov.addEventListener("mousemove", move); ov.addEventListener("touchstart", (e) => move(e.touches[0]), { passive: true });
    ov.addEventListener("mouseleave", () => { hl.setAttribute("opacity", 0); hideTip(); });
    container.innerHTML = ""; container.appendChild(s);
    if (opts.endLabels && narrow) {
      const lg = el("div", { class: "legend" });
      opts.series.filter((se) => !se.noEnd).forEach((se) => lg.appendChild(el("span", {}, `<span class="ln${se.dash ? " dash" : ""}" style="border-color:${se.color}"></span>${esc(se.name)}`)));
      container.appendChild(lg);
    }
  }
  const halfFmt = (x) => { const y = Math.floor(x); return `${y} ${x - y >= 0.5 ? "H2" : "H1"}`; };
  const halfPts = (pts) => (pts || []).map((p) => [p[0] + 0.25, p[1]]);

  /* ---------------------------------------------------------- dot rows (svg)
     rows [{label, pts [{v, color, open, tip}]}], domain [lo,hi], log, refs [v], xLabel */
  function dotRows(container, o) {
    const W = Math.max(300, container.clientWidth || 600), narrow = W < 560;
    const lw = narrow ? 118 : 200, rh = 26, m = { t: 8, r: 16, b: 34, l: lw };
    const H = m.t + m.b + o.rows.length * rh;
    const s = svg(W, H);
    const f = o.log ? Math.log : (v) => v;
    const X = lin(f(o.domain[0]), f(o.domain[1]), m.l, W - m.r), XV = (v) => X(f(Math.min(Math.max(v, o.domain[0]), o.domain[1])));
    (o.ticks || ticks(o.domain[0], o.domain[1], narrow ? 4 : 6)).forEach((v) => {
      add(s, "line", { x1: XV(v), x2: XV(v), y1: m.t, y2: H - m.b, class: "gl" });
      add(s, "text", { x: XV(v), y: H - m.b + 16, "text-anchor": "middle" }, o.tickFmt ? o.tickFmt(v) : v);
    });
    (o.refs || []).forEach((v) => add(s, "line", { x1: XV(v), x2: XV(v), y1: m.t, y2: H - m.b, class: "ref" }));
    if (o.xLabel) add(s, "text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, o.xLabel);
    o.rows.forEach((r, i) => {
      const y = m.t + i * rh + rh / 2;
      if (i % 2 === 0) add(s, "rect", { x: 0, y: y - rh / 2, width: W, height: rh, fill: css("--surface-2"), opacity: 0.5 });
      const t = add(s, "text", { x: m.l - 10, y: y + 4, "text-anchor": "end", style: `fill:${css("--ink")};font-size:${narrow ? 11 : 12}px` });
      t.textContent = narrow && r.label.length > 20 ? r.label.slice(0, 19) + "…" : r.label;
      r.pts.forEach((p) => {
        if (p.v == null) return;
        if (p.lo != null) add(s, "line", { x1: XV(p.lo), x2: XV(p.hi), y1: y + (p.dy || 0), y2: y + (p.dy || 0), stroke: p.color, "stroke-width": 1.6, opacity: 0.7 });
        const c = add(s, "circle", { cx: XV(p.v), cy: y + (p.dy || 0), r: 5, fill: p.open ? css("--surface") : p.color, "fill-opacity": p.alpha ?? 1, stroke: p.color, "stroke-width": 1.8, style: "cursor:default" });
        if (p.tip) { c.addEventListener("mousemove", (ev) => showTip(p.tip, ev.pageX, ev.pageY)); c.addEventListener("mouseleave", hideTip); c.addEventListener("touchstart", (ev) => showTip(p.tip, ev.touches[0].pageX, ev.touches[0].pageY), { passive: true }); }
      });
    });
    container.innerHTML = ""; container.appendChild(s);
  }

  /* -------------------------------------------------------------- html bars */
  function bars(container, rows, o = {}) {
    const max = o.max || Math.max(...rows.map((r) => r.v || 0), 1e-9);
    container.innerHTML = rows.map((r) => {
      const w = Math.max(0, Math.min(100, (r.v || 0) / max * 100));
      const one = o.ref != null ? `<span class="one" style="left:${o.ref / max * 100}%"></span>` : "";
      return `<div class="bar-row" title="${esc(r.title || "")}"><span class="nm">${r.label}</span><span class="tr"><span class="fl" style="width:${w}%;background:${r.color}"></span>${one}</span><span class="vl">${r.text ?? fmt(r.v)}</span></div>`;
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

  /* ================================================================== hero */
  function hero() {
    const box = $("#stats"); const cards = [];
    const us = (E.event_study || {}).us_congress || [];
    const u24 = us.find((r) => r.year === 2024);
    if (u24) cards.push({ who: "us_congress", v: `×${fmt(u24.ratio, 2)}`, k: `LLM-marker rate in 2024 compared with its 2015–22 trend (z = ${fmt(u24.z, 1)})` });
    const pw = (E.power || []).filter((r) => r.setup === "real" && r.lambda === 3 && r.mds != null);
    if (pw.length) {
      const a = pw.find((r) => r.source === "assemblee"), s = pw.find((r) => r.source === "senat");
      cards.push({ who: "assemblee", who2: "senat", v: `≤ ${Math.max(a ? a.mds : 0, s ? s.mds : 0)} %`, k: `French speeches that could be AI-drafted without the test noticing (Assemblée ${a ? a.mds : "–"} %, Sénat ${s ? s.mds : "–"} %, 2023)` });
    }
    const fp = (E.false_positive || []).filter((r) => String(r.kind).startsWith("never"));
    if (fp.length) cards.push({ who: "uk_commons", who2: "italia", v: `${fp.filter((r) => r.markers > 0).length} / ${fp.length}`, k: "false alarms: fake-release years in the UK and Italy where LLM markers rose" });
    const run = (D.runs || [])[0];
    if (run) {
      const unseen = (run.unseen_generator || []).map((u) => u.auc).filter((v) => v != null);
      const aucs = Object.values(run.auc || {}).filter((v) => v != null);
      cards.push({ who: null, v: fmt(unseen.length ? unseen.reduce((a, b) => a + b) / unseen.length : aucs.reduce((a, b) => a + b, 0) / (aucs.length || 1), 3),
        k: unseen.length ? "detector AUC on an LLM it never saw in training (leave-one-generator-out)" : "detector AUC on held-out human / AI pairs" });
    } else {
      const p = (E.patterns || []).find((r) => r.source === "us_congress" && r.test === "real" && r.year === 2024 && r.pattern === "a testament to");
      if (p) cards.push({ who: "us_congress", v: `×${fmt(p.ratio, 1)}`, k: `"a testament to" in 2024 compared with its trend: a sentence pattern that is in none of the word lists` });
    }
    box.innerHTML = cards.map((c) => `<div class="stat"><div class="who">${c.who ? `<span class="dot" style="background:${color(c.who)}"></span>${SHORT[c.who]}` : "Detector"}${c.who2 ? ` · <span class="dot" style="background:${color(c.who2)}"></span>${SHORT[c.who2]}` : ""}</div><div class="v">${c.v}</div><div class="k">${c.k}</div></div>`).join("");
  }

  /* ============================================================== coverage */
  function coverage() {
    const c = E.coverage; if (!c) return;
    register(() => xy($("#ch-coverage"), {
      x: [2015, 2027], series: SRC.filter((s) => c[s]).map((s) => ({ key: s, name: LBL[s], color: color(s), pts: c[s].map((p) => [p[0] + 0.5, p[1]]) })),
      endLabels: true, zeroBase: true, yFmt: (v) => v >= 1000 ? `${v / 1000}k` : v, tipFmt: (v) => Math.round(v).toLocaleString("en"), xLabelFmt: (x) => Math.floor(x), height: 260,
    }));
  }

  /* ================================================================= words */
  function words() {
    const W = E.marker_words || {}; const sel = $("#word-sel");
    const names = Object.keys(W);
    const controls = new Set(["critical (EN)", "important (EN)", "important (FR)"]);
    names.sort((a, b) => (controls.has(a) - controls.has(b)) || a.localeCompare(b));
    sel.innerHTML = names.map((n) => `<option value="${esc(n)}">${esc(n)}${controls.has(n) ? " · control" : ""}</option>`).join("");
    if (names.includes("testament (EN)")) sel.value = "testament (EN)";
    const draw = () => {
      const w = W[sel.value] || {};
      $("#word-note").textContent = controls.has(sel.value) ? "Control word: should stay flat." : "";
      xy($("#ch-word"), { x: [2012, 2027], series: Object.keys(w).map((s) => ({ key: s, name: LBL[s], color: color(s), pts: w[s].map((p) => [p[0] + 0.5, p[1]]), dots: true })),
        endLabels: true, zeroBase: true, yLabel: "per million words", xLabelFmt: (x) => Math.floor(x), tipFmt: (v) => fmt(v, 1) });
    };
    sel.addEventListener("change", draw); register(draw);

    // excess vocabulary bars
    const V = E.excess_vocabulary || [];
    let lang = seg($("#vocab-lang"), (v) => { lang = v; drawV(); });
    const drawV = () => {
      const rows = V.filter((r) => r.lang === lang).sort((a, b) => b.ratio - a.ratio).slice(0, 16);
      const col = lang === "en" ? color("us_congress") : color("assemblee");
      bars($("#vocab-bars"), rows.map((r) => ({ label: `<i>${esc(r.word)}</i>`, v: Math.min(r.ratio, 14), text: `×${fmt(r.ratio, 1)}`, color: col,
        title: `${r.word}: ${fmt(r.before)} → ${fmt(r.after)} per 100k words` })), { max: Math.max(...rows.map((r) => Math.min(r.ratio, 14)), 2), ref: 1 });
    };
    register(drawV);

    // marker index
    const MI = E.marker_index || {};
    let mode = seg($("#mi-mode"), (v) => { mode = v; drawI(); });
    const drawI = () => xy($("#ch-index"), {
      x: [2015, 2026.6], ref: 100, endLabels: true, yLabel: "index, 2016–21 = 100",
      series: SRC.filter((s) => MI[s]).map((s) => ({ key: s, name: LBL[s], color: color(s), pts: halfPts(MI[s][mode]), dots: true, r: 2.6 })),
      xLabelFmt: (x) => halfFmt(x - 0.25), tipFmt: (v) => fmt(v, 0),
    });
    register(drawI);
  }

  /* ============================================================ event study */
  function eventStudy() {
    const ES = E.event_study || {}; const on = new Set(SRC);
    const box = $("#es-chips");
    SRC.filter((s) => ES[s]).forEach((s) => {
      const b = el("button", { class: "chip", type: "button", "aria-pressed": "true" }, `<span class="dot" style="background:${color(s)}"></span>${LBL[s]}`);
      b.addEventListener("click", () => { on.has(s) ? on.delete(s) : on.add(s); b.setAttribute("aria-pressed", on.has(s)); draw(); });
      box.appendChild(b);
    });
    const off = { assemblee: -0.17, senat: 0, us_congress: 0.17 };
    const draw = () => xy($("#ch-event"), {
      x: [2011.5, 2027], ref: 1, yLabel: "ratio to trend", endLabels: false,
      series: SRC.filter((s) => ES[s] && on.has(s)).map((s) => {
        const r = ES[s];
        return { key: s, name: LBL[s], color: color(s), noLine: true, dots: true, r: 4.2,
          pts: r.map((d) => [d.year + 0.5 + off[s], d.ratio]), whisk: r.map((d) => [d.year + 0.5 + off[s], d.lo, d.hi]), open: r.map((d) => d["in baseline"]),
          tip: (i) => ` <span style="opacity:.75">[${fmt(r[i].lo)}, ${fmt(r[i].hi)}], z ${fmt(r[i].z, 1)}${r[i]["in baseline"] ? ", fitted year" : ""}</span>` };
      }),
      xLabelFmt: (x) => Math.floor(x), tipFmt: (v) => `×${fmt(v)}`, yFmt: (v) => `×${v}`,
    });
    register(draw);
  }

  /* ================================================================ themes */
  function hexToRgb(h) { h = h.replace("#", ""); if (h.length === 3) h = h.split("").map((c) => c + c).join(""); const n = parseInt(h, 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
  function diverging(t) {           // t in [-1, 1]
    const stops = ["--div-neg-2", "--div-neg-1", "--div-0", "--div-pos-1", "--div-pos-2", "--div-pos-3"].map((v) => hexToRgb(css(v) || "#888888"));
    const pos = [-1, -0.5, 0, 0.33, 0.66, 1];
    t = Math.max(-1, Math.min(1, t));
    let i = 0; while (i < pos.length - 2 && t > pos[i + 1]) i++;
    const f = (t - pos[i]) / (pos[i + 1] - pos[i]), a = stops[i], b = stops[i + 1];
    const c = a.map((v, k) => Math.round(v + (b[k] - v) * f));
    const lum = (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255;
    return { bg: `rgb(${c.join(",")})`, dark: lum < 0.5 };
  }
  function themes() {
    const T = E.themes || [];
    const run = (D.runs || [])[0];
    const cross = run ? (run.crossings || []).filter((r) => r.dimension === "theme") : [];
    const detBtn = $("#theme-det-btn");
    if (!cross.length) { detBtn.disabled = true; detBtn.title = "Available once a detector run is in reports/t5_detector/runs/"; detBtn.style.opacity = 0.45; }
    let mode = seg($("#theme-mode"), (v) => { mode = v; sel = null; draw(); });
    let sel = null;
    const tLabel = (k) => THEME[k] || k;
    const draw = () => {
      const box = $("#heat"); const narrow = box.clientWidth < 560;
      box.style.gridTemplateColumns = `minmax(${narrow ? 110 : 200}px, 1.4fr) repeat(3, minmax(0, 1fr))`;
      let cells = {}, themesList = [];
      if (mode === "markers") {
        T.forEach((r) => { cells[`${r.theme}|${r.source}`] = r; if (!themesList.includes(r.theme)) themesList.push(r.theme); });
        $("#scale-lo").textContent = "×0.5"; $("#scale-hi").textContent = "×2.5";
        $("#theme-cap").innerHTML = "Ratio of the LLM-marker rate (2023 and after vs 2019–22) within each theme; empty = fewer than ~100 speeches. Overall, with the 2019–22 theme mix held fixed: " +
          SRC.map((s) => { const r = T.find((x) => x.source === s); return r ? `${SHORT[s]} ×${fmt(r.chamber_std)}` : ""; }).filter(Boolean).join(", ") + ". The US rise survives holding the topics fixed, so it is about wording.";
      } else {
        const by = {};
        cross.forEach((r) => { const k = `${r.category}|${r.source}`; (by[k] = by[k] || {})[r.period] = r; if (!themesList.includes(r.category)) themesList.push(r.category); });
        Object.entries(by).forEach(([k, v]) => { if (v.before && v.after) cells[k] = { ratio: (v.after.flagged_pct || 0) / Math.max(v.before.flagged_pct, 0.05), before: v.before, after: v.after }; });
        $("#scale-lo").textContent = "×0.5"; $("#scale-hi").textContent = "×2.5";
        $("#theme-cap").innerHTML = `Detector run <code>${esc(run.run)}</code>: share of speeches flagged at 1&nbsp;% false positives, after (2023+) vs before (≤ mid-2022), per theme. Cells need at least 60 speeches in each period.`;
      }
      const last = (k) => k === "no policy theme" || k === "none";
      themesList.sort((a, b) => last(a) - last(b) || tLabel(a).localeCompare(tLabel(b)));
      let html = `<div class="h"></div>` + SRC.map((s) => `<div class="h"><span class="dot" style="background:${color(s)}"></span>${narrow ? SHORT[s].replace("US Congress", "US") : LBL[s]}</div>`).join("");
      themesList.forEach((t) => {
        html += `<div class="rl">${esc(tLabel(t))}</div>`;
        SRC.forEach((s) => {
          const c = cells[`${t}|${s}`];
          if (!c || c.ratio == null) { html += `<div class="c na">n/a</div>`; return; }
          const col = diverging(Math.log(c.ratio) / Math.log(2.5));
          const sub = mode === "markers" ? `${fmt(c.lo, 2)}–${fmt(c.hi, 2)}` : `${fmt(c.before.flagged_pct, 1)}→${fmt(c.after.flagged_pct, 1)} %`;
          html += `<button type="button" class="c${col.dark ? " dark" : ""}${sel === `${t}|${s}` ? " sel" : ""}" data-k="${esc(`${t}|${s}`)}" style="background:${col.bg}" aria-label="${esc(tLabel(t))}, ${LBL[s]}: ×${fmt(c.ratio)}">×${fmt(c.ratio, 2)}${narrow ? "" : `<small>${sub}</small>`}</button>`;
        });
      });
      box.innerHTML = html;
      box.querySelectorAll("button.c").forEach((b) => b.addEventListener("click", () => { sel = b.dataset.k; detail(cells[sel], sel); box.querySelectorAll(".c.sel").forEach((x) => x.classList.remove("sel")); b.classList.add("sel"); }));
      if (sel && cells[sel]) detail(cells[sel], sel); else $("#heat-detail").textContent = "Click a cell.";
    };
    const detail = (c, k) => {
      const [t, s] = k.split("|");
      const sig = mode === "markers" ? (c.lo > 1 ? `<span class="pill bad">above 1</span>` : c.hi < 1 ? `<span class="pill good">below 1</span>` : `<span class="pill">interval includes 1</span>`) : "";
      $("#heat-detail").innerHTML = mode === "markers"
        ? `<b>${esc(tLabel(t))} · ${LBL[s]}</b> ${sig}<br>The marker rate is <b>×${fmt(c.ratio)}</b> its 2019–22 level (95 % interval ${fmt(c.lo)}–${fmt(c.hi)}), based on ${(+c.n_pre).toLocaleString("en")} speeches before and ${(+c.n_post).toLocaleString("en")} after. The whole chamber: ×${fmt(c.chamber_raw)} raw, ×${fmt(c.chamber_std)} with the 2019–22 theme mix.`
        : `<b>${esc(tLabel(t))} · ${LBL[s]}</b><br>Flagged by the detector: <b>${fmt(c.before.flagged_pct, 2)} %</b> before (n = ${c.before.n}) → <b>${fmt(c.after.flagged_pct, 2)} %</b> after (n = ${c.after.n}). By construction, 1 % of human speeches are flagged.`;
    };
    register(draw);
  }

  /* ============================================================== patterns */
  function patterns() {
    const P = E.patterns || []; if (!P.length) return;
    const srcs = SRC.filter((s) => P.some((r) => r.source === s));
    const segEl = $("#pat-src");
    segEl.innerHTML = srcs.map((s) => `<button type="button" data-v="${s}" aria-pressed="${s === "us_congress"}">${LBL[s]}</button>`).join("");
    let src = seg(segEl, (v) => { src = v; draw(); }) || srcs[0];
    const draw = () => {
      const rows = P.filter((r) => r.source === src);
      const pats = [...new Set(rows.map((r) => r.pattern))];
      const years = [...new Set(rows.map((r) => `${r.test}|${r.year}`))].sort();
      const shade = (test, y) => { const c = color(src); return test === "placebo" ? css("--ink-3") : c; };
      const lastYear = Math.max(...rows.filter((r) => r.test === "real").map((r) => r.year));
      const dy = {}; years.forEach((k, i) => dy[k] = (i - (years.length - 1) / 2) * 4);
      dotRows($("#ch-pat"), {
        log: true, domain: [0.25, 8], ticks: [0.25, 0.5, 1, 2, 4, 8], tickFmt: (v) => `×${v}`, refs: [1], xLabel: "ratio to trend (log scale)",
        rows: pats.map((p) => ({ label: p, pts: rows.filter((r) => r.pattern === p).map((r) => ({ v: r.ratio, color: shade(r.test, r.year), open: r.test === "placebo", alpha: r.test === "real" && r.year === lastYear ? 1 : 0.4, dy: dy[`${r.test}|${r.year}`],
          tip: `<b>${esc(p)}</b><br>${r.year} (${r.test}): ×${fmt(r.ratio)}, z ${fmt(r.z, 1)}<br>${Math.round(r.count)} occurrences` })) })),
      });
      $("#pat-legend").innerHTML = years.map((k) => { const [t, y] = k.split("|"); return `<span><span class="dot" style="${t === "placebo" ? `border:1.6px solid ${css("--ink-3")};background:transparent` : `background:${color(src)};opacity:${+y === lastYear ? 1 : 0.4}`}"></span>${y} ${t === "placebo" ? "(placebo)" : ""}</span>`; }).join("");
    };
    register(draw);
  }

  /* ============================================================== controls */
  function controls() {
    const F = E.false_positive || [];
    if (F.length) register(() => {
      const order = ["uk_commons", "italia", "assemblee", "senat", "us_congress"];
      const rows = F.slice().sort((a, b) => order.indexOf(a.source) - order.indexOf(b.source) || a.year - b.year);
      dotRows($("#ch-fp"), {
        domain: [-4, 11], refs: [-2, 2], xLabel: "z-score of the marker rate vs trend", ticks: [-4, -2, 0, 2, 4, 6, 8, 10],
        rows: rows.map((r) => ({ label: `${{ uk_commons: "UK", italia: "Italy", assemblee: "Assemblée", senat: "Sénat", us_congress: "US" }[r.source]} ${r.year}${String(r.kind).startsWith("never") ? " (fake)" : ""}`,
          pts: [{ v: r.z, color: color(r.source), open: String(r.kind).startsWith("never"), tip: `<b>${LBL[r.source]} ${r.year}</b><br>${esc(r.kind)}<br>z ${fmt(r.z, 2)}, ratio ×${fmt(r.ratio)}<br>${r.replicated} words rose (replicated), ${r.markers} of them LLM markers` }] })),
      });
    });
    const PW = (E.power || []);
    if (PW.length) {
      const rows = PW.slice().sort((a, b) => (a.setup === "real") - (b.setup === "real") || SRC.indexOf(a.source) - SRC.indexOf(b.source) || a.lambda - b.lambda);
      $("#power").innerHTML = `<div class="scroll-x"><table class="t"><thead><tr><th>Chamber</th><th>Year</th><th>λ = 1</th><th>λ = 3</th></tr></thead><tbody>` +
        [...new Set(rows.map((r) => `${r.setup}|${r.source}|${r.year}`))].map((k) => {
          const [setup, s, y] = k.split("|"); const g = (l) => rows.find((r) => `${r.setup}|${r.source}|${r.year}` === k && r.lambda === l);
          const v = (r) => r && r.mds != null ? `${r.mds} %` : "> 30 %";
          return `<tr><td><span class="dot" style="background:${color(s)}"></span> ${SHORT[s]}</td><td>${y}${setup === "placebo" ? " <span class='pill'>placebo</span>" : ""}</td><td>${v(g(1))}</td><td><b>${v(g(3))}</b></td></tr>`;
        }).join("") + `</tbody></table></div>`;
    }
    const TR = E.tributes || [];
    if (TR.length) register(() => {
      const c = color("us_congress");
      $("#tributes").innerHTML = TR.map((r) => `<div style="margin:8px 0 2px;font-size:.86rem"><b>${esc(r.genre)}</b> · ${esc(r.variant)} <span class="small">(n ${(+r["n pre"]).toLocaleString("en")} → ${(+r["n post"]).toLocaleString("en")})</span></div><div class="bars"></div>`).join("");
      const max = Math.max(...TR.map((r) => r.post)) * 1.05;
      $("#tributes").querySelectorAll(".bars").forEach((b, i) => { const r = TR[i]; bars(b, [{ label: "before", v: r.pre, text: pct(r.pre), color: css("--axis") }, { label: "after", v: r.post, text: pct(r.post), color: c }], { max }); });
    });
    const PE = E.placebo_emotion || [], DI = E.discriminability || [];
    if (PE.length || DI.length) {
      const feat = { nrc_V_mean: "valence", nrc_A_mean: "arousal" };
      $("#nochange").innerHTML = `<div class="scroll-x"><table class="t"><thead><tr><th>Chamber</th><th>Valence p</th><th>Arousal p</th><th>Style AUC at ChatGPT</th><th>placebo max</th></tr></thead><tbody>` +
        SRC.map((s) => {
          const v = PE.find((r) => r.source === s && r.feature === "nrc_V_mean"), a = PE.find((r) => r.source === s && r.feature === "nrc_A_mean"), d = DI.find((r) => r.source === s);
          return `<tr><td><span class="dot" style="background:${color(s)}"></span> ${SHORT[s]}</td><td>${v ? fmt(v.p) : "–"}</td><td>${a ? fmt(a.p) : "–"}</td><td>${d ? fmt(d["AUC at ChatGPT"], 3) : "–"}</td><td>${d ? fmt(d["placebo AUC max"], 3) : "–"}</td></tr>`;
        }).join("") + `</tbody></table></div><p class="small" style="margin-top:8px">p = share of placebo dates with a change at least as large as at ChatGPT. Large p means nothing special happened.</p>`;
    }
  }

  /* ============================================================== detector */
  function detector() {
    const body = $("#det-body"); const runs = D.runs || [];
    if (!runs.length) {
      body.innerHTML = `<div class="notice"><b>The trained detectors' results are not on this page yet.</b> Detectors are trained on a GPU
        (Colab), and their results come back as <code>reports/t5_detector/runs/&lt;run&gt;/web_data.json</code>. Run
        <code>python -m src.t5_llm_detector unpack &lt;zip&gt;</code>, then <code>python -m src.t5_llm_detector site</code>, and this
        section fills in by itself: held-out and unseen-generator AUC, flagged shares per chamber, the unsupervised
        cross-check and example pairs.</div>` +
        (D.v0_prevalence ? `<div class="card"><h3>First version: TF-IDF detector, Qwen2.5-0.5B rewrites</h3><div class="chart" id="ch-v0"></div>
        <p class="cap">Share of speeches flagged as AI-like per half-year, with the threshold at 1&nbsp;% false positives on 2016–21
        speeches (dashed line). The first prototype was trained on rewrites from a single small model. The US Congress
        climbs to about 3&nbsp;% in 2024, as in the vocabulary study. The Assemblée also has one high half-year (2024 H1), and the
        Sénat stays within its pre-2022 range. This prototype has no unseen-generator test, so read it as a first signal only.</p></div>` : "") + examplesHtml();
      if (D.v0_prevalence) register(() => xy($("#ch-v0"), { x: [2016, 2026.6], ref: 1, endLabels: true, zeroBase: true, yLabel: "% flagged",
        series: SRC.filter((s) => D.v0_prevalence[s]).map((s) => ({ key: s, name: LBL[s], color: color(s), pts: halfPts(D.v0_prevalence[s]), dots: true, r: 2.6, gap: 0.6 })),
        xLabelFmt: (x) => halfFmt(x - 0.25), tipFmt: (v) => pct(v, 2), yFmt: (v) => `${v} %` }));
      wireExamples(); return;
    }
    body.innerHTML = `
      <div class="controls"><span class="lab">Detector run</span><select id="run-sel" aria-label="Detector run">${runs.map((r, i) => `<option value="${i}">${esc(r.run)}${i === 0 ? " (best on unseen LLMs)" : ""}</option>`).join("")}</select></div>
      <p class="small" id="det-label" style="margin:0"></p>
      <div class="stats" id="det-stats" style="margin-top:12px"></div>
      <div class="card"><h3>Share of real speeches flagged as AI-like</h3>
        <div class="controls"><div class="seg" id="prev-mode" role="group" aria-label="Measure"><button type="button" data-v="flagged_pct" aria-pressed="true">% flagged (95 % CI)</button><button type="button" data-v="corrected_pct" aria-pressed="false">corrected for sensitivity</button></div></div>
        <div class="chart" id="ch-prev"></div><p class="cap" id="prev-cap"></p></div>
      <div class="grid2">
        <div class="card"><h3>How hard is each task?</h3><div id="auc-task"></div><p class="cap">Held-out AUC per task (1 = perfect, 0.5 = chance). A light polish keeps most of the original words, so it is the hardest case.</p></div>
        <div class="card"><h3>Generalising to an unseen LLM</h3><div id="auc-unseen"></div><p class="cap" id="unseen-cap">AUC on the AI text of a generator left out of training. This is the honest number for a tool we did not simulate.</p></div>
      </div>
      <div class="card" id="mix-card"><h3>Two independent detectors on US Congress speeches</h3><div class="chart" id="ch-mix"></div><p class="cap" id="mix-cap"></p></div>
      <div class="card" id="cross-card"><h3>Where are the flagged speeches?</h3>
        <div class="controls"><div class="seg" id="cross-dim" role="group" aria-label="Dimension"><button type="button" data-v="genre" aria-pressed="true">Genre</button><button type="button" data-v="length" aria-pressed="false">Length</button></div></div>
        <div id="cross"></div><p class="cap">Share of speeches flagged, before → after ChatGPT, by genre or length (words). Theme is on the map of themes above.</p></div>
      ${examplesHtml()}
      ${D.runs_log && D.runs_log.length > 1 ? `<div class="card"><h3>All runs</h3><div class="scroll-x" id="runs-tbl"></div></div>` : ""}`;
    const sel = $("#run-sel");
    let mode = seg($("#prev-mode"), (v) => { mode = v; drawPrev(); });
    let dim = seg($("#cross-dim"), (v) => { dim = v; drawCross(); });
    const cur = () => runs[+sel.value];
    const drawStats = () => {
      const r = cur(); const langs = Object.keys(r.auc || {});
      const unseen = (r.unseen_generator || []).filter((u) => u.auc != null);
      const fa = r.flagged_after_pct || {}, fb = r.flagged_before_pct || {};
      const others = ["assemblee", "senat"].filter((s) => fa[s] != null).map((s) => `${SHORT[s]} ${fmt(fb[s], 1)} → ${fmt(fa[s], 1)} %`).join(", ");
      $("#det-label").innerHTML = `${esc(r.detector_label || r.detector || "")}${r.encoder && !String(r.detector).startsWith("tfidf") ? ` · encoder <code>${esc(r.encoder)}</code>` : ""} · generators ${esc((r.generators || []).join(", "))} · tasks ${esc((r.tasks || []).join(", "))}`;
      $("#det-stats").innerHTML = [
        { w: "Held-out pairs", v: langs.map((l) => fmt(r.auc[l], 3)).join(" / "), k: `AUC (${langs.map((l) => l.toUpperCase()).join(" / ")}), folds split by speech` },
        { w: "Sensitivity", v: langs.map((l) => pct((r.tpr_at_fpr[l] || 0) * 100, 0)).join(" / "), k: `of AI versions caught at ${pct((r.fpr || 0.01) * 100, 0)} false positives` },
        { w: "Unseen LLM", v: unseen.length ? fmt(unseen.reduce((a, b) => a + b.auc, 0) / unseen.length, 3) : "–", k: unseen.length ? `mean AUC on a generator left out of training (${unseen.length} tests)` : "the unseen-generator test needs 2 or more generators" },
        { w: "US Congress", wsrc: "us_congress", v: fa.us_congress != null ? `${fmt(fa.us_congress, 1)} %` : "–", k: `flagged since 2023 (before: ${fmt(fb.us_congress, 1)} %)${others ? `. ${others}` : ""}` },
      ].map((c) => `<div class="stat"><div class="who">${c.wsrc ? `<span class="dot" style="background:${color(c.wsrc)}"></span>` : ""}${c.w}</div><div class="v">${c.v}</div><div class="k">${c.k}</div></div>`).join("");
    };
    const drawPrev = () => {
      const r = cur(); const P = r.prevalence || [];
      xy($("#ch-prev"), { x: [2016, 2026.6], ref: mode === "flagged_pct" ? (r.fpr || 0.01) * 100 : 0, endLabels: true, zeroBase: true, yLabel: mode === "flagged_pct" ? "% flagged" : "% corrected",
        series: SRC.map((s) => { const g = P.filter((p) => p.source === s).sort((a, b) => a.half - b.half); return { key: s, name: LBL[s], color: color(s), pts: g.map((p) => [p.half + 0.25, p[mode]]), band: mode === "flagged_pct" ? g.map((p) => [p.half + 0.25, p.ci_low, p.ci_high]) : null, dots: true, r: 2.6, gap: 0.6,
          tip: (i) => ` <span style="opacity:.75">n ${g[i].n}</span>` }; }).filter((s) => s.pts.length),
        xLabelFmt: (x) => halfFmt(x - 0.25), tipFmt: (v) => pct(v, 2), yFmt: (v) => `${v} %` });
      $("#prev-cap").innerHTML = mode === "flagged_pct"
        ? `The threshold flags ${pct((r.fpr || 0.01) * 100, 0)} of held-out human speeches from 2016–21 (dashed line). A chamber rising above it after ChatGPT has more speeches that look like the generators' output. Band: 95&nbsp;% interval.`
        : `(flagged − FPR) / (TPR − FPR), with TPR measured on held-out synthetic pairs. Real AI-assisted speeches are edited by people and are harder to detect, so treat this as a <b>lower bound</b> on the share drafted in a generator-like style.`;
    };
    const drawAuc = () => {
      const r = cur();
      const tasks = r.auc_by_task || [];
      bars($("#auc-task"), tasks.map((t) => ({ label: `${t.task} · ${t.lang.toUpperCase()}`, v: t.auc, text: fmt(t.auc, 3), color: t.lang === "en" ? color("us_congress") : color("assemblee") })), { max: 1, ref: 0.5 });
      const un = (r.unseen_generator || []).filter((u) => u.auc != null);
      if (un.length) bars($("#auc-unseen"), un.map((u) => ({ label: `${esc(u.held_out_generator)} · ${esc(u.model)}`, v: u.auc, text: fmt(u.auc, 3), color: css("--ink-2") })), { max: 1, ref: 0.5 });
      else bars($("#auc-unseen"), (r.auc_by_generator || []).map((g) => ({ label: `${esc(g.generator)} · ${g.lang.toUpperCase()}`, v: g.auc, text: fmt(g.auc, 3), color: css("--ink-2") })), { max: 1, ref: 0.5 });
      $("#unseen-cap").textContent = un.length ? "AUC on the AI text of a generator left out of training. This is the honest number for a tool we did not simulate." : "This run was trained on a single generator, so the table shows the held-out AUC per generator. Train on two or more generators to get the unseen-generator test.";
    };
    const drawMix = () => {
      const r = cur(); const mx = r.mixture;
      if (!mx || !mx.by_half || !mx.by_half.length) { $("#mix-card").style.display = "none"; return; }
      $("#mix-card").style.display = "";
      const hk = Object.keys(mx.by_half[0]).find((k) => /half|index/.test(k)) || "half";
      const rows = mx.by_half.slice().sort((a, b) => a[hk] - b[hk]);
      xy($("#ch-mix"), { x: [2016, 2025], endLabels: true, zeroBase: true, yLabel: "%", height: 280,
        series: [{ key: "det", name: "detector: % flagged", color: color("us_congress"), pts: rows.map((d) => [d[hk] + 0.25, d["detector % flagged"]]), dots: true, r: 2.6 },
          { key: "mix", name: "mixture: mean P(AI)", color: css("--ink-2"), dash: true, pts: rows.map((d) => [d[hk] + 0.25, d["mixture mean P(AI) %"]]), dots: true, r: 2.6 }],
        ref: mx.floor != null ? mx.floor * 100 : null, xLabelFmt: (x) => halfFmt(x - 0.25), tipFmt: (v) => pct(v, 2) });
      $("#mix-cap").innerHTML = `The supervised detector (trained on synthetic pairs) and an <b>unsupervised Poisson mixture</b> over LLM-marker counts (which never sees a generated text) are two independent methods. Spearman correlation of their speech scores: <b>${fmt(mx.spearman_all)}</b> overall, <b>${fmt(mx.spearman_post)}</b> after ChatGPT. Dashed grey line: the mixture's pre-release floor.`;
    };
    const drawCross = () => {
      const r = cur(); const C = (r.crossings || []).filter((c) => c.dimension === dim);
      if (!(r.crossings || []).length) { $("#cross-card").style.display = "none"; return; }
      $("#cross-card").style.display = "";
      const cats = [...new Set(C.map((c) => c.category))];
      const max = Math.max(...C.map((c) => c.flagged_pct), 2) * 1.05;
      $("#cross").innerHTML = SRC.map((s) => `<h3 style="margin:14px 0 6px;font-size:.95rem"><span class="dot" style="background:${color(s)}"></span> ${LBL[s]}</h3><div class="bars" data-s="${s}"></div>`).join("");
      $("#cross").querySelectorAll(".bars").forEach((b) => {
        const s = b.dataset.s; const rows = [];
        cats.forEach((cat) => { const bf = C.find((c) => c.source === s && c.category === cat && c.period === "before"), af = C.find((c) => c.source === s && c.category === cat && c.period === "after");
          if (af) rows.push({ label: esc(cat), v: af.flagged_pct, text: `${bf ? fmt(bf.flagged_pct, 1) : "–"}→${fmt(af.flagged_pct, 1)}`, color: color(s), title: `n ${bf ? bf.n : "–"} → ${af.n}` }); });
        bars(b, rows.length ? rows : [{ label: "<span class='small'>too few speeches</span>", v: 0, text: "", color: "transparent" }], { max, ref: (r.fpr || 0.01) * 100 });
      });
    };
    const drawLog = () => {
      if (!$("#runs-tbl")) return;
      const cols = ["run", "detector", "encoder", "generators", "tasks", "n_pairs", "auc_en", "auc_fr", "tpr1_en", "tpr1_fr", "auc_unseen_mean", "after_assemblee", "after_senat", "after_us_congress"];
      $("#runs-tbl").innerHTML = `<table class="t"><thead><tr>${cols.map((c) => `<th>${c.replace(/_/g, " ")}</th>`).join("")}</tr></thead><tbody>` +
        D.runs_log.map((r) => `<tr>${cols.map((c) => `<td>${typeof r[c] === "number" ? (Number.isInteger(r[c]) ? r[c] : fmt(r[c], 3)) : esc(r[c] ?? "")}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
    };
    const all = () => { drawStats(); drawPrev(); drawAuc(); drawMix(); drawCross(); };
    sel.addEventListener("change", all); register(all); drawLog(); wireExamples();
  }

  function examplesHtml() {
    const X = D.examples || []; if (!X.length) return "";
    return `<div class="card" id="ex-card"><h3>What the detector sees: a real speech and its AI version</h3>
      <div class="controls"><span class="lab">Example</span><select id="ex-sel" aria-label="Example pair">${X.map((e, i) => `<option value="${i}">${e.lang.toUpperCase()} · ${esc(e.task)} · ${esc(e.generator)}</option>`).join("")}</select></div>
      <div class="pair"><div><div class="tag">Human original (before 2022)</div><blockquote id="ex-h"></blockquote></div><div><div class="tag" id="ex-tag">AI version</div><blockquote id="ex-a"></blockquote></div></div>
      <p class="cap">The first 80 words of a synthetic training pair: the original was given before 2022, and the AI version was written by an open model for this project. Both sides are cut to the same length before training.</p></div>`;
  }
  function wireExamples() {
    const s = $("#ex-sel"); if (!s) return; const X = D.examples;
    const show = () => { const e = X[+s.value]; $("#ex-h").textContent = e.human + " …"; $("#ex-a").textContent = e.ai + " …"; $("#ex-tag").textContent = `AI version · ${e.task} · ${e.generator}`; };
    s.addEventListener("change", show); show();
  }

  /* =============================================================== gallery */
  function gallery() {
    const F = S.figures || []; const box = $("#gallery"); const lb = $("#lb");
    const groups = [...new Set(F.map((f) => f.group))];
    box.innerHTML = groups.map((g) => `<h3>${esc(g)}</h3><div class="gallery">${F.filter((f) => f.group === g).map((f) => `<button type="button" data-src="${esc(f.src)}" data-n="${esc(f.name)}"><img loading="lazy" src="${esc(f.src)}" alt="${esc(f.name)}">${esc(f.name.replace(/_/g, " "))}</button>`).join("")}</div>`).join("") || `<p class="small">No figures exported.</p>`;
    box.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; lb.querySelector("img").src = b.dataset.src; lb.querySelector("img").alt = b.dataset.n; lb.querySelector("p").textContent = b.dataset.n.replace(/_/g, " ") + " (click or press Esc to close)"; lb.showModal(); });
    lb.addEventListener("click", () => lb.close());
  }

  /* ========================================================== theme & nav */
  function chrome() {
    const btn = $("#theme"); const root = document.documentElement;
    try { const t = localStorage.getItem("t5-theme"); if (t) root.dataset.theme = t; } catch (e) { /* storage blocked */ }
    btn.addEventListener("click", () => {
      const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
      root.dataset.theme = dark ? "light" : "dark";
      try { localStorage.setItem("t5-theme", root.dataset.theme); } catch (e) { /* ignore */ }
      rerender();
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", rerender);
    const links = [...document.querySelectorAll("nav.top a.l")];
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) links.forEach((l) => l.classList.toggle("on", l.getAttribute("href") === `#${e.target.id}`)); }), { rootMargin: "-45% 0px -50% 0px" });
    document.querySelectorAll("section.s").forEach((s) => io.observe(s));
    if (S.generated) $("#gen").textContent = S.generated;
  }
  let rt; function rerender() { hero(); renderers.forEach((f) => f()); }
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(rerender, 120); });

  chrome(); hero(); coverage(); words(); eventStudy(); themes(); patterns(); controls(); detector(); gallery();
})();

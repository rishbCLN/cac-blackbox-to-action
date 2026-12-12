"use strict";

/* ======================================================================= state */
const METHODS = [
  { id: "wachter", name: "Wachter", tag: "closest flip" },
  { id: "dice", name: "DiCE", tag: "diverse" },
  { id: "oracle", name: "Min-cost", tag: "cheapest" },
  { id: "cac", name: "CAC", tag: "ours · causal" },
  { id: "cac_r", name: "CAC-R", tag: "ours · robust" },
];
const S = {
  ds: "heloc", meta: null, record: null,
  base: [], edit: [], shown: [], p0: 0,
  mode: "try",                // try | describe | play
  plans: {}, results: {},
  view: "one", crowd: null, crowdMode: "first",
  scoreSeq: 0, tweens: {}, touched: false, dragEl: null,
  par: {}, kid: {}, NI: {},
  st: { acted: new Set(), moved: new Set(), culprit: null, path: [], contrib: {}, bad: new Set() },
  pop: null,
};
/* animation pacing — slow enough for a room to follow */
const T = {
  hopTry: 650,       // a knock-on travelling one arrow, while you drag
  hopPlay: 820,      // the same during an advice replay
  feedTry: 1100,     // one reason flowing into the model
  feedPlay: 1500,
  feedStagger: 320,  // biggest reason first, the next one this much later
  needle: 1400,
};
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const SVGNS = "http://www.w3.org/2000/svg";
const h = (tag, attrs = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) el.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined) el.append(k.nodeType ? k : String(k));
  return el;
};
const sv = (tag, attrs = {}) => {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pct = (p) => `${Math.round(p * 100)}%`;
const pts = (d) => {
  const v = d * 100, a = Math.abs(v);
  return `${v >= 0 ? "+" : "−"}${a >= 0.95 ? a.toFixed(0) : a.toFixed(1)}%`;
};
const api = async (url, body) => {
  const r = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body) } : {});
  if (!r.ok) throw new Error(`${url} → ${r.status}`);
  return r.json();
};
function toast(msg, ms = 2400) {
  const t = $("#toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}
const F = () => S.meta.features;
const FN = (n) => F()[S.NI[n]];
const BADGE_MIN = 0.003;   // under 0.3% is noise, not a reason

/* ================================================================== formatting */
function fmt(f, v) {
  if (f.levels) return f.levels[Math.max(0, Math.min(f.levels.length - 1, Math.round(v)))];
  const n = f.step >= 1 ? Math.round(v).toLocaleString() : (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
  return `${f.prefix || ""}${n}${f.unit || ""}`;
}
function fmtDelta(f, d) {
  if (f.levels) return d > 0 ? "▲" : "▼";
  const n = f.step >= 1 ? Math.round(Math.abs(d)).toLocaleString() : Math.abs(d).toFixed(f.step >= .1 ? 1 : 2);
  return `${d > 0 ? "+" : "−"}${n}`;
}
const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

/* ======================================================================== dial */
const G = { cx: 150, cy: 150, r: 122 };
const gaugeState = { p: 0, raf: 0 };
function polar(p, r = G.r) {
  const a = Math.PI * (1 - p);
  return [G.cx + r * Math.cos(a), G.cy - r * Math.sin(a)];
}
function arc(p0, p1, r) {
  const [x0, y0] = polar(p0, r), [x1, y1] = polar(p1, r);
  return `M${x0},${y0} A${r},${r} 0 0 1 ${x1},${y1}`;
}
function buildGauge() {
  const t = S.meta.threshold, svg = $("#gauge");
  svg.setAttribute("viewBox", "0 8 300 222");
  let ticks = "";
  for (let i = 0; i <= 50; i++) {
    const p = i / 50, major = i % 5 === 0;
    const [x0, y0] = polar(p, G.r - 2), [x1, y1] = polar(p, G.r - (major ? 13 : 7));
    ticks += `<line class="tick${major ? "" : " minor"}" x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}"/>`;
    if (i % 10 === 0) {
      const [lx, ly] = polar(p, G.r - 25);
      ticks += `<text class="tick-n" x="${lx}" y="${ly}">${i * 2}</text>`;
    }
  }
  const [tx0, ty0] = polar(t, G.r + 1), [tx1, ty1] = polar(t, G.r + 11);
  const needle = `<path d="M${G.cx - 3.5},${G.cy} L${G.cx},${G.cy - 104} L${G.cx + 3.5},${G.cy} Z" fill="#1d1a15"/>`;
  svg.innerHTML = `
    <path class="dial-face" d="M${G.cx - G.r},${G.cy} A${G.r},${G.r} 0 0 1 ${G.cx + G.r},${G.cy} Z"/>
    <path d="${arc(0, t, G.r - 40)}" stroke="#efc9c2" stroke-width="9" fill="none"/>
    <path d="${arc(t, 1, G.r - 40)}" stroke="#c4e2cf" stroke-width="9" fill="none"/>
    <path id="gFill" d="" stroke-width="9" fill="none"/>
    ${ticks}
    <line x1="${tx0}" y1="${ty0}" x2="${tx1}" y2="${ty1}" stroke="#c2352b" stroke-width="3.5"/>
    <g id="gGhost" opacity="0"><line x1="${G.cx}" y1="${G.cy}" x2="${G.cx}" y2="${G.cy - 104}"
       stroke="#b88a00" stroke-width="3" stroke-dasharray="7 5"/></g>
    <g id="gNeedle">${needle}</g>
    <circle cx="${G.cx}" cy="${G.cy}" r="8" fill="#1d1a15"/><circle cx="${G.cx}" cy="${G.cy}" r="2.6" fill="#fffdf6"/>
    <rect x="${G.cx - 58}" y="${G.cy + 12}" width="116" height="42" rx="3" fill="#fffdf6" stroke="#1d1a15" stroke-width="1.5"/>
    <text id="gNum" class="dial-read" x="${G.cx}" y="${G.cy + 45}">–</text>
    <text class="dial-sub" x="${G.cx}" y="${G.cy + 72}">CHANCE OF ${S.meta.yes === "APPROVED" ? "APPROVAL" : S.meta.yes}</text>`;
  gaugeState.p = 0;
}
function setGauge(p, ms = 700) {
  cancelAnimationFrame(gaugeState.raf);
  const from = gaugeState.p, t0 = performance.now(), thr = S.meta.threshold;
  const step = (now) => {
    const k = ms ? Math.min(1, (now - t0) / ms) : 1;
    const e = k < .5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
    const v = from + (p - from) * e;
    gaugeState.p = v;
    $("#gNeedle").setAttribute("transform", `rotate(${(v - 0.5) * 180} ${G.cx} ${G.cy})`);
    const col = v >= thr ? "#1c7547" : "#c2352b";
    const fill = $("#gFill");
    fill.setAttribute("d", v > 0.002 ? arc(0, v, G.r - 40) : "");
    fill.setAttribute("stroke", col);
    const num = $("#gNum");
    num.textContent = pct(v); num.setAttribute("fill", col);
    const mv = $("#modelV");
    if (mv) { mv.textContent = pct(v); mv.style.fill = v >= thr ? "#8fd6ad" : "#f3a49b"; }
    if (k < 1) gaugeState.raf = requestAnimationFrame(step);
  };
  gaugeState.raf = requestAnimationFrame(step);
}
function setGhost(p, word) {
  const g = $("#gGhost");
  if (p === null || p === undefined) {
    g.setAttribute("opacity", "0"); $("#gaugeLegend").classList.add("no-ghost"); return;
  }
  if (word) $("#ghostWord").textContent = word;
  g.style.transformOrigin = `${G.cx}px ${G.cy}px`;
  g.style.transition = "transform .7s cubic-bezier(.3,1.4,.5,1), opacity .3s";
  g.setAttribute("opacity", "1");
  g.style.transform = `rotate(${(p - 0.5) * 180}deg)`;
  $("#gaugeLegend").classList.remove("no-ghost");
}
function setStamp(p, text, slam = true) {
  const yes = p >= S.meta.threshold, st = $("#stamp");
  st.textContent = text || (yes ? S.meta.yes : S.meta.no);
  st.className = `stamp ${yes ? "yes" : "no"}`;
  if (slam) { void st.offsetWidth; st.classList.add("slam"); }
}

/* ================================================== the receipt: why it moved */
function renderWhy(contrib = {}, p0 = S.p0, p1 = p0, acted = new Set(), culprit = null, world = S.shown) {
  const box = $("#why");
  box.innerHTML = "";
  const items = Object.entries(contrib).filter(([, v]) => Math.abs(v) >= 1e-4)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  if (!items.length) {
    box.append(h("div", { class: "rc-head" }, "WHY IT MOVED", h("small", {}, `now ${pct(p0)}`)),
      h("div", { class: "rc-empty" }, "change anything —", h("br"), h("b", {}, "the reasons print here")));
    return;
  }
  const you = items.filter(([n]) => acted.has(n)).reduce((s, [, v]) => s + v, 0);
  const knock = items.filter(([n]) => !acted.has(n)).reduce((s, [, v]) => s + v, 0);
  const cls = (v) => (Math.abs(v) < 0.0005 ? "zero" : v > 0 ? "pos" : "neg");
  box.append(h("div", { class: "rc-head" }, "WHY IT MOVED", h("small", {}, `${pct(p0)} → ${pct(p1)}`)));
  const lines = h("div", { class: "rc-lines" });
  const top = items.slice(0, 7), rest = items.slice(7);
  const maxAbs = Math.max(...items.map(([, v]) => Math.abs(v)), 0.01);
  top.forEach(([n, v], i) => {
    const j = S.NI[n], f = F()[j], isYou = acted.has(n);
    const sign = v >= 0 ? "pos" : "neg";
    lines.append(h("div", { class: `wr${n === culprit ? " culprit" : ""}`, style: `animation-delay:${i * 90}ms`,
      title: `${f.label}: ${fmt(f, S.base[j])} → ${fmt(f, world[j])}`,
      onmouseenter: () => focusNode(n), onmouseleave: () => unfocus(), onclick: () => openPop(n) },
      h("span", { class: `ic ${isYou ? "you" : "knock"}` }, isYou ? "✋" : "↯"),
      h("span", { class: "nm" }, h("span", { class: "t" }, f.label)),
      h("span", { class: `blk ${sign}` }, "▮".repeat(Math.max(1, Math.round((Math.abs(v) / maxAbs) * 6)))),
      h("span", { class: `num ${sign}` }, pts(v))));
  });
  if (rest.length) {
    const sum = rest.reduce((s, [, v]) => s + v, 0);
    lines.append(h("div", { class: "wr", style: `animation-delay:${top.length * 90}ms` }, h("span", { class: "ic" }, "·"),
      h("span", { class: "nm" }, h("span", { class: "t" }, `${rest.length} more`)), h("span", {}),
      h("span", { class: `num ${sum >= 0 ? "pos" : "neg"}` }, pts(sum))));
  }
  box.append(lines,
    h("div", { class: "rc-sub" },
      h("span", {}, "✋ what you changed"), h("b", { class: cls(you) }, pts(you)),
      h("span", {}, "↯ knock-on effects"), h("b", { class: cls(knock) }, pts(knock))),
    h("div", { class: "rc-total" }, h("span", {}, "NOW"), h("span", {}, pct(p1))));
}

/* ======================================================================= graph */
const GL = { NW: 164, NH: 56, COLW: 188, ROWH: 90, PAD: 18, MH: 50 };
const GR = { pos: {}, edges: {}, dec: {}, nodes: {}, model: null, W: 0, H: 0 };
function buildGraph() {
  const feats = F(), L = S.meta.layers;
  const maxL = Math.max(...feats.map((f) => L[f.name]));
  const rows = Array.from({ length: maxL + 1 }, () => []);
  feats.forEach((f) => rows[L[f.name]].push(f.name));
  const xs = () => {
    const m = {};
    rows.forEach((r) => r.forEach((n, i) => (m[n] = (i - (r.length - 1) / 2) * GL.COLW)));
    return m;
  };
  const bary = (n, rel, pos) => {
    const l = rel[n].filter((x) => x in pos);
    return l.length ? l.reduce((s, x) => s + pos[x], 0) / l.length : pos[n];
  };
  for (let it = 0; it < 8; it++) {   // barycentre sweeps: fewer crossings
    let pos = xs();
    for (let l = 1; l <= maxL; l++) { rows[l].sort((a, b) => bary(a, S.par, pos) - bary(b, S.par, pos)); pos = xs(); }
    for (let l = maxL - 1; l >= 0; l--) { rows[l].sort((a, b) => bary(a, S.kid, pos) - bary(b, S.kid, pos)); pos = xs(); }
  }
  const maxK = Math.max(...rows.map((r) => r.length), 2);
  const W = maxK * GL.COLW + GL.PAD * 2;
  const H = GL.PAD * 2 + (maxL + 1) * GL.ROWH + GL.MH + 6;
  GR.W = W; GR.H = H; GR.pos = {};
  const x0 = xs();
  rows.forEach((r, l) => r.forEach((n) => (GR.pos[n] = [W / 2 + x0[n], GL.PAD + 8 + GL.NH / 2 + l * GL.ROWH])));
  const model = [W / 2, GL.PAD + 8 + (maxL + 1) * GL.ROWH + GL.MH / 2];
  const MW = Math.min(W - 2 * GL.PAD, 400);

  const svg = $("#graph");
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${W} ${H + 8}`);
  const defs = sv("defs");
  defs.innerHTML = [["arr", "#9d917b"], ["arrB", "#1d4fb5"], ["arrR", "#c2352b"], ["arrC", "#6942c4"], ["arrE", "#0b8583"]]
    .map(([id, c]) => `<marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L10,5 L0,9 z" fill="${c}"/></marker>`).join("")
    + `<pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#cbbfa6" stroke-width="1.6"/></pattern>`;
  const gDec = sv("g"), gEdge = sv("g"), gNode = sv("g"), gPulse = sv("g");
  svg.append(defs, gDec, gEdge, gNode, gPulse);
  GR.gPulse = gPulse;

  GR.edges = {};
  for (const [a, b] of S.meta.edges) {
    const [ax, ay] = GR.pos[a], [bx, by] = GR.pos[b];
    const sy = ay + GL.NH / 2, ey = by - GL.NH / 2 - 3, my = (sy + ey) / 2;
    const p = sv("path", { class: "edge", d: `M${ax},${sy} C${ax},${my} ${bx},${my} ${bx},${ey}` });
    gEdge.append(p);
    GR.edges[`${a}|${b}`] = p;
  }
  GR.dec = {};
  for (const f of feats) {
    const [x, y] = GR.pos[f.name];
    const tx = model[0] + Math.max(-MW / 2 + 24, Math.min(MW / 2 - 24, (x - W / 2) * 0.55));
    const sy = y + GL.NH / 2, ey = model[1] - GL.MH / 2;
    const p = sv("path", { class: "dec", d: `M${x},${sy} C${x},${(sy + ey) / 2 + 20} ${tx},${ey - 34} ${tx},${ey}` });
    gDec.append(p);
    GR.dec[f.name] = p;
  }
  GR.nodes = {};
  for (const f of feats) {
    const [x, y] = GR.pos[f.name];
    const outer = sv("g", { transform: `translate(${x},${y})` });
    const g = sv("g", { class: `node${f.locked ? " locked" : ""}`, "data-n": f.name });
    const L0 = -GL.NW / 2, T0 = -GL.NH / 2;
    const name = f.label.length <= 17 ? f.label : f.short;
    g.append(sv("rect", { class: "box", x: L0, y: T0, width: GL.NW, height: GL.NH, rx: 3 }));
    if (f.locked) g.append(sv("rect", { class: "hatch", x: L0 + 1, y: T0 + 1, width: GL.NW - 2, height: 20 }));
    const lab = sv("text", { class: "lab", x: L0 + 10, y: T0 + 15 });
    lab.textContent = (f.locked ? "🔒 " : "") + name.toUpperCase();
    const v = sv("text", { class: "v", x: L0 + 10, y: GL.NH / 2 - 10 });
    const d = sv("text", { class: "d", x: GL.NW / 2 - 9, y: GL.NH / 2 - 11, "text-anchor": "end" });
    const pen = sv("ellipse", { class: "pen", cx: 0, cy: 1, rx: GL.NW / 2 + 12, ry: GL.NH / 2 + 10,
      transform: "rotate(-3)" });
    const badge = sv("g", { class: "badge", transform: `translate(${GL.NW / 2 - 8},${T0})` });
    badge.append(sv("rect", { x: -27, y: -10, width: 54, height: 20, rx: 2 }));
    const bt = sv("text", { x: 0, y: 0 }); badge.append(bt);
    g.append(lab, v, d, pen, badge);
    g.addEventListener("mouseenter", () => focusNode(f.name));
    g.addEventListener("mouseleave", () => unfocus());
    g.addEventListener("click", (e) => { e.stopPropagation(); openPop(f.name); });
    outer.append(g); gNode.append(outer);
    GR.nodes[f.name] = { g, v, d, badge, bt };
  }
  const mo = sv("g", { transform: `translate(${model[0]},${model[1]})` });
  const mg = sv("g", { class: "node model" });
  mg.append(sv("rect", { class: "box", x: -MW / 2, y: -GL.MH / 2, width: MW, height: GL.MH, rx: 3 }));
  const ml = sv("text", { class: "lab", x: -MW / 2 + 18, y: 5 }); ml.textContent = "THE MODEL DECIDES";
  const mv = sv("text", { class: "v", x: MW / 2 - 18, y: 7, "text-anchor": "end", id: "modelV" }); mv.textContent = "–";
  mg.append(ml, mv); mo.append(mg); gNode.append(mo);
  GR.model = mg;
}
function paintNode(j) {
  const f = F()[j], n = GR.nodes[f.name];
  if (!n) return;
  const v = S.shown[j];
  n.v.textContent = clip(fmt(f, v), 15);
  const d = v - S.base[j];
  n.d.textContent = Math.abs(d) > 1e-6 && S.mode !== "describe" ? fmtDelta(f, d) : "";
}
function graphState(st) {
  S.st = { acted: new Set(), moved: new Set(), culprit: null, path: [], contrib: {}, bad: new Set(), ...st };
  const { acted, moved, culprit, path, contrib, bad } = S.st;
  for (const [name, n] of Object.entries(GR.nodes)) {
    n.g.classList.toggle("acted", acted.has(name) && !bad.has(name));
    n.g.classList.toggle("moved", moved.has(name) && name !== culprit);
    n.g.classList.toggle("culprit", name === culprit);
    n.g.classList.toggle("bad", bad.has(name));
    const c = contrib[name] || 0, on = Math.abs(c) >= BADGE_MIN;
    n.badge.setAttribute("class", `badge${on ? " on" : ""} ${c >= 0 ? "pos" : "neg"}`);
    n.bt.textContent = on ? pts(c) : "";
  }
  const live = new Set(path.map(([a, b]) => `${a}|${b}`));
  for (const [k, p] of Object.entries(GR.edges)) {
    const [, b] = k.split("|");
    p.classList.toggle("live", live.has(k));
    p.classList.toggle("bad", live.has(k) && b === culprit);
    p.classList.toggle("cut", acted.has(b) && !live.has(k));
  }
  const maxAbs = Math.max(...Object.values(contrib).map(Math.abs), 0.02);
  for (const [name, p] of Object.entries(GR.dec)) {
    const c = contrib[name] || 0, on = Math.abs(c) >= BADGE_MIN;
    p.setAttribute("class", `dec${on ? " on" : ""} ${c >= 0 ? "pos" : "neg"}`);
    p.style.strokeWidth = on ? 2 + 9 * Math.abs(c) / maxAbs : 0;
    p.style.strokeDasharray = ""; p.style.strokeDashoffset = "";
  }
  F().forEach((f, j) => {
    const row = rowEl(j);
    row.classList.remove("acted", "moved", "culprit");
    if (f.name === culprit || bad.has(f.name)) row.classList.add("culprit");
    else if (acted.has(f.name)) row.classList.add("acted");
    else if (moved.has(f.name)) row.classList.add("moved");
  });
  refreshPop();
}

/* -------------------------------------------- lineage: causes & effects */
function lineage(name) {
  const walk = (start, rel) => {
    const seen = new Set(), q = [start];
    while (q.length) for (const x of rel[q.shift()]) if (!seen.has(x)) { seen.add(x); q.push(x); }
    return seen;
  };
  return { up: walk(name, S.par), down: walk(name, S.kid) };
}
function focusNode(name) {
  const { up, down } = lineage(name);
  $("#graph").classList.add("focusing");
  for (const [n, o] of Object.entries(GR.nodes)) {
    o.g.classList.toggle("up", up.has(n));
    o.g.classList.toggle("down", down.has(n));
    o.g.classList.toggle("me", n === name);
  }
  for (const [k, p] of Object.entries(GR.edges)) {
    const [a, b] = k.split("|");
    p.classList.toggle("up", up.has(a) && (up.has(b) || b === name));
    p.classList.toggle("down", (down.has(a) || a === name) && down.has(b));
  }
  $$(".row").forEach((r) => r.classList.remove("focus"));
  rowEl(S.NI[name]).classList.add("focus");
}
function unfocus() {
  if (S.pop) return focusNode(S.pop);
  $("#graph").classList.remove("focusing");
  for (const o of Object.values(GR.nodes)) o.g.classList.remove("up", "down", "me");
  for (const p of Object.values(GR.edges)) p.classList.remove("up", "down");
  $$(".row").forEach((r) => r.classList.remove("focus"));
}

/* ----------------------------------------------------- ink travelling the graph */
/** a dot with a short comet tail runs the path; with draw, the line inks in behind it */
function pulseAlong(path, color, ms, { draw = false, delay = 0 } = {}) {
  return new Promise((res) => setTimeout(() => {
    const L = path.getTotalLength();
    if (draw) { path.style.strokeDasharray = `${L}`; path.style.strokeDashoffset = `${L}`; }
    const dots = [0, 1, 2, 3].map((i) => {
      const c = sv("circle", { r: [6, 4.4, 3.2, 2.2][i], class: `pulse ${color}`, opacity: [1, .55, .35, .2][i] });
      if (i) c.setAttribute("stroke", "none");
      GR.gPulse.append(c);
      return c;
    });
    const t0 = performance.now();
    const ease = (k) => (k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2);
    const step = (now) => {
      const k = Math.min(1, (now - t0) / ms);
      dots.forEach((c, i) => {
        const e = ease(Math.max(0, k - i * 0.035));
        const pt = path.getPointAtLength(L * e);
        c.setAttribute("cx", pt.x); c.setAttribute("cy", pt.y);
      });
      if (draw) path.style.strokeDashoffset = `${L * (1 - ease(k))}`;
      if (k < 1) requestAnimationFrame(step);
      else {
        dots.forEach((c) => c.remove());
        if (draw) { path.style.strokeDasharray = ""; path.style.strokeDashoffset = ""; }
        res();
      }
    };
    requestAnimationFrame(step);
  }, delay));
}
function flashNode(name, cls = "flash") {
  const g = name ? GR.nodes[name].g : GR.model;
  g.classList.remove(cls); void g.getBBox(); g.classList.add(cls);
  setTimeout(() => g.classList.remove(cls), 1000);
}
/** knock-ons travel hop by hop along the arrows (ink draws in as they go) */
async function ripple(byDepth, path, hop, gone, onHop) {
  for (const d of Object.keys(byDepth).map(Number).sort((a, b) => a - b)) {
    const into = path.filter(([, b]) => byDepth[d].includes(b));
    into.forEach(([a, b]) => GR.edges[`${a}|${b}`].classList.add("live"));
    await Promise.all(into.map(([a, b]) => pulseAlong(GR.edges[`${a}|${b}`], "blue", hop, { draw: true })));
    if (gone()) return false;
    if (onHop) await onHop(byDepth[d]);
    else byDepth[d].forEach((n) => flashNode(n));
    if (gone()) return false;
  }
  return true;
}
/** every reason flows into the model, biggest first, one after another */
async function feedModel(contrib, dur, gone) {
  const movers = Object.entries(contrib || {}).filter(([, v]) => Math.abs(v) >= BADGE_MIN)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  if (!movers.length) return true;
  const maxAbs = Math.max(...movers.map(([, v]) => Math.abs(v)), 0.02);
  const gap = Math.min(T.feedStagger, 1600 / movers.length);
  await Promise.all(movers.map(([n, v], i) => {
    const p = GR.dec[n];
    p.setAttribute("class", `dec drawing ${v >= 0 ? "pos" : "neg"}`);
    p.style.strokeWidth = 2 + 9 * Math.abs(v) / maxAbs;
    p.style.strokeDasharray = "1 99999";
    return pulseAlong(p, v >= 0 ? "green" : "red", dur, { draw: true, delay: i * gap });
  }));
  if (gone()) return false;
  for (const [n] of movers) GR.dec[n].setAttribute("class", `dec on ${contrib[n] >= 0 ? "pos" : "neg"}`);
  flashNode(null);
  return true;
}

/* ======================================================= index card on a node */
function openPop(name) {
  S.touched = true; hideBubble();
  S.pop = name;
  for (const o of Object.values(GR.nodes)) o.g.classList.toggle("sel", o.g.dataset.n === name);
  const pop = $("#pop"), f = FN(name), j = S.NI[name];
  pop.innerHTML = "";
  pop.className = "pop";
  pop.append(h("div", { class: "ph" }, h("b", {}, f.label),
    h("button", { class: "x", title: "close", onclick: (e) => { e.stopPropagation(); closePop(); } }, "×")),
  h("div", { class: "pv" }));
  let input = null;
  if (!f.locked || S.mode === "describe") {
    if (f.kind === "select") input = h("select", {}, f.levels.map((l, i) => h("option", { value: i }, l)));
    else input = h("input", { type: "range", min: f.lo, max: rowInput(j).max, step: f.step });
    wireInput(input, j);
    pop.append(input);
  }
  pop.append(h("div", { class: "note" }));
  const rel = (cls, title, list) => list.length ? h("div", { class: `rel ${cls}` }, h("span", {}, title),
    ...list.map((n) => h("button", { class: "rc", "data-n": n, onclick: (e) => { e.stopPropagation(); openPop(n); } }, FN(n).label))) : null;
  const c = rel("c", "DEPENDS ON", S.par[name]), e = rel("e", "AFFECTS", S.kid[name]);
  if (c) pop.append(c);
  if (e) pop.append(e);
  pop.append(h("div", { class: "push" }));
  pop._input = input;
  pop.hidden = false;
  refreshPop();
  placePop(name);
  focusNode(name);
}
function placePop(name) {
  const pop = $("#pop"), wrap = $("#graphWrap");
  const nb = GR.nodes[name].g.querySelector(".box").getBoundingClientRect();
  const wb = wrap.getBoundingClientRect();
  const pw = pop.offsetWidth || 272, ph = pop.offsetHeight || 200;
  let left = nb.right - wb.left + 14;
  if (left + pw > wb.width - 6) left = nb.left - wb.left - pw - 14;
  left = Math.max(6, left);
  let top = nb.top - wb.top - 6;
  top = Math.max(6, Math.min(top, wb.height - ph - 6));
  pop.style.left = `${left}px`; pop.style.top = `${top}px`;
}
function refreshPop() {
  if (!S.pop) return;
  const pop = $("#pop"), name = S.pop, f = FN(name), j = S.NI[name];
  const { acted, moved, contrib } = S.st;
  pop.classList.toggle("acted", acted.has(name));
  pop.classList.toggle("moved", moved.has(name));
  const d = S.shown[j] - S.base[j];
  const pv = $(".pv", pop);
  pv.innerHTML = "";
  pv.append(fmt(f, S.shown[j]), Math.abs(d) > 1e-6 && S.mode !== "describe" ? h("small", {}, `was ${fmt(f, S.base[j])}`) : "");
  const input = pop._input;
  if (input && S.dragEl !== input) {
    input.value = f.kind === "select" ? Math.round(S.shown[j]) : S.shown[j];
    input.disabled = S.mode === "play";
  }
  const note = $(".note", pop), ps = S.par[name];
  if (f.locked && S.mode !== "describe") {
    note.textContent = ps.length ? `🔒 ${f.why_locked} — can't be set directly; it only moves when what it depends on moves.`
      : `🔒 ${f.why_locked} — fixed.`;
  } else if (acted.has(name) && ps.length) {
    note.textContent = "You set this yourself, so what it depends on no longer drives it.";
  } else if (moved.has(name)) {
    note.textContent = "You didn't touch this — it moved because what it depends on moved.";
  } else note.textContent = "";
  $$(".rc", pop).forEach((b) => {
    const n = b.dataset.n, k = S.NI[n], ch = acted.has(n) || moved.has(n);
    b.classList.toggle("ch", ch);
    b.classList.toggle("you", acted.has(n));
    const dd = S.shown[k] - S.base[k];
    b.textContent = FN(n).label + (ch && Math.abs(dd) > 1e-6 ? (dd > 0 ? " ▲" : " ▼") : "");
  });
  const c = contrib[name] || 0, push = $(".push", pop);
  push.className = `push ${c >= 0 ? "pos" : "neg"}`;
  push.textContent = Math.abs(c) >= BADGE_MIN ? `${c >= 0 ? "pushes the decision" : "drags the decision"} ${pts(c)}` : "";
}
function closePop() {
  S.pop = null;
  $("#pop").hidden = true;
  for (const o of Object.values(GR.nodes)) o.g.classList.remove("sel");
  unfocus();
}
function showBubble() {
  const b = $("#bubble");
  if (S.touched || S.view !== "one") return (b.hidden = true);
  const levers = F().filter((f) => !f.locked && f.kind !== "select");
  if (!levers.length) return;
  const root = levers.reduce((a, f) => (lineage(f.name).down.size > lineage(a.name).down.size ? f : a));
  b.hidden = false;
  requestAnimationFrame(() => {
    const nb = GR.nodes[root.name].g.querySelector(".box").getBoundingClientRect();
    const wb = $("#graphWrap").getBoundingClientRect();
    const right = nb.right - wb.left + 14;
    const fits = right + b.offsetWidth < wb.width - 6;
    b.classList.toggle("flip", !fits);
    b.style.left = `${fits ? right : nb.left - wb.left - b.offsetWidth - 14}px`;
    b.style.top = `${nb.top - wb.top + nb.height / 2 - b.offsetHeight / 2}px`;
  });
}
function hideBubble() { $("#bubble").hidden = true; }

/* ===================================================== side controls (support) */
function wireInput(input, j) {
  input.addEventListener("pointerdown", () => (S.dragEl = input));
  input.addEventListener("input", () => onInput(j, Number(input.value)));
  input.addEventListener("change", () => { S.dragEl = null; onRelease(); });
}
window.addEventListener("pointerup", () => setTimeout(() => (S.dragEl = null), 0));
function buildSliders() {
  const box = $("#sliders");
  box.innerHTML = "";
  const groups = [["you control", F().filter((f) => !f.locked)], ["you can't touch", F().filter((f) => f.locked)]];
  for (const [title, feats] of groups) {
    if (!feats.length) continue;
    const sec = h("div", { class: "side-group" }, h("span", { class: "gh" }, title));
    for (const f of feats) sec.append(buildRow(f));
    box.append(sec);
  }
}
function buildRow(f) {
  const j = S.NI[f.name];
  let input;
  if (f.kind === "select") input = h("select", { "data-j": j }, f.levels.map((l, i) => h("option", { value: i }, l)));
  else input = h("input", { type: "range", min: f.lo, max: f.levels ? f.levels.length - 1 : f.hi_ui, step: f.step, "data-j": j });
  wireInput(input, j);
  return h("div", { class: "row", id: `row-${j}`, onmouseenter: () => focusNode(f.name), onmouseleave: () => unfocus() },
    h("div", { class: "row-top", onclick: () => openPop(f.name) },
      h("span", { class: "name" }, (f.locked ? "🔒 " : "") + f.label),
      h("span", { class: "warn" }),
      h("span", { class: "val" }, "–")),
    h("div", { class: "track" }, input));
}
const rowEl = (j) => $(`#row-${j}`);
const rowInput = (j) => $("[data-j]", rowEl(j));
function paintRow(j) {
  const f = F()[j], input = rowInput(j), v = S.shown[j];
  if (input.type === "range") {
    if (v > Number(input.max)) input.max = Math.min(f.hi, v * 1.15);
    if (S.dragEl !== input) input.value = v;
    const lo = Number(input.min), hi = Number(input.max);
    input.style.setProperty("--pct", `${((v - lo) / (hi - lo || 1)) * 100}%`);
  } else if (S.dragEl !== input) input.value = Math.round(v);
  $(".val", rowEl(j)).textContent = fmt(f, v);
}
function paint(j) { paintRow(j); paintNode(j); if (S.pop === F()[j].name) refreshPop(); }
function tweenVal(j, to, ms = 450, delay = 0) {
  return new Promise((res) => {
    clearTimeout(S.tweens[`d${j}`]); cancelAnimationFrame(S.tweens[j]);
    if (S.tweens[`r${j}`]) S.tweens[`r${j}`]();
    S.tweens[`r${j}`] = res;
    S.tweens[`d${j}`] = setTimeout(() => {
      const from = S.shown[j], t0 = performance.now(), f = F()[j];
      const step = (now) => {
        const k = Math.min(1, (now - t0) / ms);
        let v = from + (to - from) * (1 - Math.pow(1 - k, 3));
        if (f.levels) v = k < 1 ? from : to;
        S.shown[j] = k < 1 ? v : to;
        paint(j);
        if (k < 1) S.tweens[j] = requestAnimationFrame(step); else { S.tweens[`r${j}`] = null; res(); }
      };
      S.tweens[j] = requestAnimationFrame(step);
    }, delay);
  });
}
function setLocks() {
  F().forEach((f, j) => { rowInput(j).disabled = S.mode === "play" || (S.mode === "try" && f.locked); });
  if (S.pop) openPop(S.pop);
}
function clearWarn() {
  F().forEach((_, j) => {
    $(".warn", rowEl(j)).textContent = "";
    $$(".ghostmark", rowEl(j)).forEach((g) => g.remove());
  });
}

/* =================================================================== try mode */
let scoreTimer = 0;
function onInput(j, v) {
  if (S.mode === "play") return;
  S.touched = true; hideBubble();
  if (S.mode === "describe") {
    S.base[j] = v; S.edit[j] = v; S.shown[j] = v; paint(j);
    clearTimeout(scoreTimer);
    const ds = S.ds, x = [...S.base];
    scoreTimer = setTimeout(async () => {
      let r;
      try { r = await api("/api/probe", { ds, base: x, edit: x }); } catch { return; }
      if (ds !== S.ds || S.mode !== "describe") return;
      S.p0 = r.p; setGauge(r.p, 300); setStamp(r.p, null, false); renderWhy({});
    }, 50);
    return;
  }
  S.edit[j] = v; S.shown[j] = v; paint(j);
  resetResults();
  clearTimeout(scoreTimer);
  scoreTimer = setTimeout(() => runScore(false), 40);
}
function onRelease() {
  if (S.mode !== "try") return;
  clearTimeout(scoreTimer);
  scoreTimer = setTimeout(() => runScore(true), 10);
}
async function runScore(animate) {
  const seq = ++S.scoreSeq, gone = () => seq !== S.scoreSeq;
  let r;
  try { r = await api("/api/score", { ds: S.ds, base: S.base, edit: S.edit }); } catch { return; }
  if (gone() || S.mode !== "try") return;
  setGhost(null);
  clearWarn();
  const bad = new Set();
  for (const [n, code] of Object.entries(r.violations)) {
    const f = FN(n);
    bad.add(n);
    $(".warn", rowEl(S.NI[n])).textContent = code === "monotone"
      ? (f.monotone === "increase" ? "only goes up" : "only goes down")
      : code === "immutable" ? "locked" : "out of range";
  }
  const st = { acted: new Set(r.acted), moved: new Set(r.moved), path: r.path, contrib: r.contrib, bad };
  const done = () => {
    graphState(st);
    setGauge(r.p_real, animate ? T.needle : 600);
    renderWhy(r.contrib, S.p0, r.p_real, st.acted, null, r.world);
    const yes = r.p_real >= S.meta.threshold;
    setStamp(r.p_real, null, $("#stamp").classList.contains("yes") !== yes);
  };
  const settle = () => r.world.forEach((v, j) => {
    if (!st.acted.has(F()[j].name) && Math.abs(v - S.shown[j]) > 1e-9) tweenVal(j, v, 260);
  });
  if (!animate || !r.acted.length) { settle(); return done(); }
  // the slow, readable version: knock-ons hop along the arrows, then the reasons feed the model
  graphState({ acted: st.acted, bad, contrib: {} });
  r.acted.forEach((n) => flashNode(n, "tap"));
  const byDepth = {};
  for (const n of r.moved) (byDepth[r.depth[n] || 1] ||= []).push(n);
  const moved = new Set();
  const ok = await ripple(byDepth, r.path, T.hopTry, gone, async (names) => {
    names.forEach((n) => { moved.add(n); flashNode(n); tweenVal(S.NI[n], r.world[S.NI[n]], 380); });
    graphState({ acted: st.acted, moved, bad, path: r.path.filter(([, b]) => moved.has(b)) });
  });
  if (!ok || gone()) return;
  settle();
  graphState({ ...st, contrib: {} });
  if (!(await feedModel(r.contrib, T.feedTry, gone))) return;
  done();
}

/* ===================================================================== person */
async function loadPerson(record, x) {
  cancelPlay();
  S.scoreSeq++;
  S.mode = "try"; $("#btnDescribe").classList.remove("on"); $("#btnDone").hidden = true;
  const ds = S.ds;
  if (x === undefined) x = (await api(`/api/person/${ds}/${record}`)).x;
  if (ds !== S.ds || x.length !== F().length) return;   // dataset switched meanwhile
  S.record = record;
  S.base = [...x]; S.edit = [...x]; S.shown = [...x];
  $$("#people .tag").forEach((c) => c.classList.toggle("on", Number(c.dataset.r) === record));
  closePop(); clearWarn(); setLocks();
  F().forEach((f, j) => {
    const input = rowInput(j);
    if (input.type === "range") input.max = f.levels ? f.levels.length - 1 : f.hi_ui;
    paint(j);
  });
  graphState({});
  let r;
  try { r = await api("/api/probe", { ds, base: S.base, edit: S.base }); } catch { return; }
  if (ds !== S.ds) return;
  S.p0 = r.p;
  gaugeState.p = 0; setGauge(r.p, 900); setGhost(null); setStamp(r.p);
  renderWhy({});
  showBubble();
  fetchAdvice();
}
function resetToBase(ms = 350) {
  S.edit = [...S.base];
  clearWarn(); graphState({}); setGhost(null); renderWhy({});
  return Promise.all(F().map((_, j) => (Math.abs(S.shown[j] - S.base[j]) > 1e-9 ? tweenVal(j, S.base[j], ms) : null)));
}

/* ===================================================================== advice */
const cardHead = (m) => h("div", { class: "card-top" }, h("b", {}, m.name), h("span", { class: "tag2" }, m.tag));
function buildCards() {
  const box = $("#cards"); box.innerHTML = "";
  for (const m of METHODS) box.append(h("div", { class: `card ${m.id}`, id: `card-${m.id}` }));
}
function cardsLoading(text) {
  for (const m of METHODS) {
    const card = $(`#card-${m.id}`); card.innerHTML = "";
    card.append(cardHead(m), h("div", { class: "muted" }, text ? text : h("span", { class: "spin" })));
  }
}
function resetResults() {
  for (const m of METHODS) if (S.results[m.id]) { delete S.results[m.id]; renderCard(m.id); }
}
async function fetchAdvice() {
  S.plans = {}; S.results = {};
  cardsLoading();
  const ds = S.ds, base = [...S.base], record = S.record;
  await Promise.all(METHODS.map(async (m) => {
    let plan;
    try { plan = await api("/api/advise", { ds, base, method: m.id, record }); } catch { plan = { verdict: "none" }; }
    if (ds !== S.ds || base.join() !== S.base.join()) return;
    S.plans[m.id] = plan;
    renderCard(m.id);
  }));
}
function renderCard(id) {
  const m = METHODS.find((x) => x.id === id), card = $(`#card-${id}`), plan = S.plans[id];
  if (!card || !plan) return;
  card.innerHTML = ""; card.append(cardHead(m));
  if (plan.verdict === "already") return card.append(h("div", { class: "muted" }, "already " + S.meta.yes.toLowerCase()));
  if (plan.verdict === "none") return card.append(h("div", { class: "muted" }, "no advice found"));
  const ul = h("ul", { class: "acts" });
  const show = plan.actions.slice(0, plan.actions.length > 3 ? 2 : 3);
  for (const a of show) {
    ul.append(h("li", { class: a.violation ? "bad" : "", title: `${a.label}: ${a.from_txt} → ${a.to_txt}` },
      h("span", { class: "al" }, (a.violation ? "🔒 " : "") + a.label),
      h("span", { class: "ft" }, h("s", {}, a.from_txt, " → "), h("b", {}, a.to_txt))));
  }
  if (plan.actions.length > show.length) ul.append(h("li", { class: "more" }, `+ ${plan.actions.length - show.length} more changes`));
  card.append(ul);
  const tr = trustEl(plan.cert);
  if (tr) card.append(tr);
  if (!S.results[id]) {
    card.append(h("div", { class: "card-foot" },
      h("span", { class: "promise" }, "promises ", h("b", {}, pct(plan.promised))),
      h("button", { class: "do-btn", onclick: () => play(id) }, "▸ do it")));
  } else card.append(...resultEls(plan));
}
/** the certificate: in how many plausible versions of the world the plan still works */
function trustEl(cert) {
  if (!cert) return null;
  const share = cert.k / cert.m;
  const cls = share >= 0.95 ? "hi" : share >= 0.8 ? "mid" : "lo";
  const ticks = h("span", { class: "ticks" }, [...Array(cert.m)].map((_, i) => h("i", { class: i < cert.k ? "on" : "" })));
  return h("div", {
    class: `trust ${cls}`,
    title: `We replayed this plan in ${cert.m} plausible versions of the world — causal models fitted to `
      + `resampled data, which the method never saw. It works in ${cert.k} of them. `
      + `With 95% confidence its chance of working is at least ${pct(cert.lb)}.`,
  }, h("span", { class: "tl" }, "works in"), ticks, h("b", {}, `${cert.k}/${cert.m}`));
}
function resultEls(plan) {
  const replay = h("button", { class: "replay", onclick: () => play(plan.method) }, "replay");
  if (plan.verdict === "impossible") {
    const bad = plan.actions.filter((a) => a.violation).map((a) => a.label);
    const why = [bad.length ? `can't change ${bad.join(", ")}` : null, ...plan.reasons].filter(Boolean).join(" · ");
    return [h("span", { class: "slipstamp impossible" }, "impossible"),
      h("div", { class: "slip-res" }, h("span", { class: "slip-why", title: why }, why), replay)];
  }
  const works = plan.verdict === "works";
  const stamp = h("span", { class: `slipstamp ${plan.verdict}` }, works ? S.meta.yes : `still ${S.meta.no}`);
  const num = h("span", { class: "slip-num" }, h("b", {}, pct(plan.p_real)), ` · promised ${pct(plan.promised)}`);
  const out = [stamp, h("div", { class: "slip-res" }, num, replay)];
  if (!works && plan.culprit) out.push(h("div", { class: "slip-why" }, `broke on: ${FN(plan.culprit).label}`));
  return out;
}

/* ================================================================= the replay */
let playing = false, playTok = 0;
function cancelPlay() {
  playTok++;
  if (!playing) return;
  playing = false; S.mode = "try"; setLocks();
  $$(".card.playing").forEach((c) => c.classList.remove("playing"));
  $$(".do-btn, #btnPlayAll, .replay").forEach((b) => (b.disabled = false));
}
async function play(id) {
  const plan = S.plans[id];
  if (!plan || !plan.actions) return false;
  cancelPlay();
  S.scoreSeq++;
  const tok = playTok, gone = () => tok !== playTok;
  playing = true; S.mode = "play"; S.touched = true; hideBubble(); setLocks();
  $$(".do-btn, #btnPlayAll, .replay").forEach((b) => (b.disabled = true));
  $(`#card-${id}`).classList.add("playing");

  await resetToBase(300); if (gone()) return false;
  setGauge(S.p0, 400); setStamp(S.p0, null, false);
  setGhost(plan.promised, "promised");
  await sleep(800); if (gone()) return false;

  // 1 — the applicant does exactly what the advice says
  const acted = new Set(), bad = new Set();
  for (const a of plan.actions) {
    const j = S.NI[a.name];
    if (a.violation) {
      bad.add(a.name);
      graphState({ acted, bad });
      const g = GR.nodes[a.name].g;
      g.classList.remove("shake"); void g.getBBox(); g.classList.add("shake");
      rowEl(j).classList.remove("shake"); void rowEl(j).offsetWidth; rowEl(j).classList.add("shake");
      $(".warn", rowEl(j)).textContent = a.violation === "immutable" ? "can't change"
        : a.violation === "monotone" ? "wrong way" : "out of range";
      await sleep(750); if (gone()) return false;
      continue;
    }
    acted.add(a.name);
    graphState({ acted, bad });
    flashNode(a.name, "tap");
    S.edit[j] = a.to;
    await tweenVal(j, a.to, plan.verdict === "impossible" ? 380 : 750); if (gone()) return false;
    await sleep(200); if (gone()) return false;
  }
  if (plan.verdict === "impossible") {
    setStamp(0, "IMPOSSIBLE");
    return finish(id);
  }
  await sleep(400); if (gone()) return false;

  // 2 — the world reacts, hop by hop, along the arrows
  const byDepth = {};
  for (const n of plan.moved) (byDepth[plan.depth[n] || 1] ||= []).push(n);
  const moved = new Set();
  const ok = await ripple(byDepth, plan.path, T.hopPlay, gone, async (names) => {
    names.forEach((n) => moved.add(n));
    graphState({ acted, moved, path: plan.path.filter(([, b]) => moved.has(b)) });
    await Promise.all(names.map((n) => { flashNode(n); return tweenVal(S.NI[n], plan.world[S.NI[n]], 600); }));
    await sleep(220);
  });
  if (!ok) return false;

  // 3 — every change feeds the model, biggest first; then the needle answers
  if (!(await feedModel(plan.contrib, T.feedPlay, gone))) return false;
  graphState({ acted, moved, path: plan.path, contrib: plan.contrib });
  setGauge(plan.p_real, T.needle);
  renderWhy(plan.contrib, S.p0, plan.p_real, acted, plan.culprit, plan.world);
  await sleep(T.needle + 100); if (gone()) return false;
  if (plan.culprit) {
    graphState({ acted, moved, path: plan.path, contrib: plan.contrib, culprit: plan.culprit });
    if (plan.culprit in plan.assumed) {
      const j = S.NI[plan.culprit];
      const f = F()[j], input = rowInput(j);
      $(".warn", rowEl(j)).textContent = `advice assumed ${fmt(f, plan.assumed[plan.culprit])}`;
      if (input.type === "range") {
        const k = (plan.assumed[plan.culprit] - Number(input.min)) / ((Number(input.max) - Number(input.min)) || 1);
        $(".track", rowEl(j)).append(h("div", { class: "ghostmark", style: `left:calc(4px + ${Math.max(0, Math.min(1, k))} * (100% - 9px))` }));
      }
    }
    await sleep(600); if (gone()) return false;
  }
  setStamp(plan.p_real, plan.p_real >= S.meta.threshold ? null : `STILL ${S.meta.no}`);
  S.edit = [...plan.do];
  return finish(id);
}
function finish(id) {
  S.results[id] = true;
  $(`#card-${id}`).classList.remove("playing");
  renderCard(id);
  $$(".do-btn, #btnPlayAll, .replay").forEach((b) => (b.disabled = false));
  playing = false; S.mode = "try"; setLocks();
  return true;
}
async function playAll() {
  for (const m of METHODS) {
    if (!S.plans[m.id] || !S.plans[m.id].actions) continue;
    const ok = await play(m.id);
    if (!ok) return;
    const tok = playTok;
    await sleep(1800);
    if (tok !== playTok) return;
  }
}

/* ====================================================================== crowd */
async function showCrowd() {
  const grid = $("#crowdGrid");
  if (!S.crowd || S.crowd.ds !== S.ds) {
    grid.innerHTML = `<div class="muted" style="padding:20px"><span class="spin"></span></div>`;
    const c = await api(`/api/crowd/${S.ds}`);
    c.ds = S.ds; S.crowd = c;
  }
  renderCrowd(false);
}
function renderCrowd(colored) {
  const c = S.crowd, grid = $("#crowdGrid");
  grid.innerHTML = "";
  const n = c.records.length;
  for (const m of METHODS) {
    const res = c.methods[m.id];
    if (!res) continue;
    const dots = h("div", { class: "dots" });
    c.records.forEach((r, i) => {
      const v = res[S.crowdMode][i];
      const b = h("button", { class: colored ? v : "", title: `#${r} · ${pct(c.p[i])}`, onclick: () => openFromCrowd(r, m.id) });
      b.dataset.v = v;
      dots.append(b);
    });
    const works = res[S.crowdMode].filter((v) => v === "works").length;
    grid.append(h("div", { class: `col ${m.id}` }, h("h3", {}, m.name),
      h("div", { class: "promised" }, colored ? h("span", {}, "promised ", h("b", {}, res.promised.filter(Boolean).length)) : ""),
      h("div", { class: `count ${colored ? (works === n ? "good" : "bad") : ""}` },
        h("span", { class: "num" }, colored ? works : 0), h("small", {}, ` / ${n}`)), dots));
  }
}
async function playCrowd() {
  if (!S.crowd) return;
  renderCrowd(false);
  $("#btnCrowdPlay").disabled = true;
  const cols = $$("#crowdGrid .col"), n = S.crowd.records.length;
  const ms = METHODS.filter((x) => S.crowd.methods[x.id]);
  const order = [...Array(n).keys()].sort(() => Math.random() - 0.5);
  const totals = cols.map(() => 0);
  cols.forEach((col, ci) => {
    col.querySelector(".promised").innerHTML = `promised <b>${S.crowd.methods[ms[ci].id].promised.filter(Boolean).length}</b>`;
  });
  for (let k = 0; k < n; k++) {
    const i = order[k];
    cols.forEach((col, ci) => {
      const b = col.querySelectorAll(".dots button")[i];
      b.className = `${b.dataset.v} inked`;
      if (b.dataset.v === "works") totals[ci]++;
      col.querySelector(".num").textContent = totals[ci];
    });
    await sleep(3200 / n);
  }
  cols.forEach((col, ci) => col.querySelector(".count").classList.add(totals[ci] === n ? "good" : "bad"));
  $("#btnCrowdPlay").disabled = false;
}
async function openFromCrowd(record, method) {
  switchView("one");
  await loadPerson(record);
  for (let i = 0; i < 80 && !S.plans[method]; i++) await sleep(100);
  if (S.plans[method] && S.plans[method].actions) play(method);
}

/* ================================================================== top-level */
function switchView(v) {
  S.view = v;
  $$(".switch .view").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  $("#one").hidden = v !== "one"; $("#crowd").hidden = v !== "crowd"; $("#truth").hidden = v !== "truth";
  if (v === "crowd") { closePop(); hideBubble(); showCrowd(); }
  else if (v === "truth") { closePop(); hideBubble(); showTruth(); }
  else showBubble();
}
async function loadDataset(ds) {
  cancelPlay();
  clearTimeout(scoreTimer); S.scoreSeq++;
  S.mode = "try"; $("#btnDescribe").classList.remove("on"); $("#btnDone").hidden = true;
  S.ds = ds; S.crowd = null; S.pop = null; $("#pop").hidden = true;
  $$("#dsTabs button").forEach((b) => b.classList.toggle("on", b.dataset.ds === ds));
  const meta = await api(`/api/meta/${ds}`);
  if (ds !== S.ds) return;   // a newer tab was clicked meanwhile
  S.meta = meta;
  S.NI = Object.fromEntries(F().map((f, j) => [f.name, j]));
  S.par = Object.fromEntries(F().map((f) => [f.name, []]));
  S.kid = Object.fromEntries(F().map((f) => [f.name, []]));
  for (const [a, b] of S.meta.edges) { S.par[b].push(a); S.kid[a].push(b); }
  $("#askWord").textContent = S.meta.ask;
  buildGauge(); buildSliders(); buildGraph(); buildCards();
  const strip = $("#people"); strip.innerHTML = "";
  const feat = S.meta.featured, people = [...S.meta.people];
  if (feat !== null && feat !== undefined) {
    const k = people.findIndex((p) => p.record === feat);
    if (k > 0) people.unshift(people.splice(k, 1)[0]);
  }
  for (const p of people.slice(0, 24)) {
    strip.append(h("button", { class: `tag${p.record === feat ? " star" : ""}`, "data-r": p.record,
      onclick: () => loadPerson(p.record) }, p.record === feat ? "★" : null,
      `#${String(p.record).padStart(3, "0")}`, h("span", { class: "pc" }, pct(p.p))));
  }
  await loadPerson(people[0].record);
  if (S.view === "crowd") showCrowd();
  if (S.view === "truth") showTruth();
}
async function finishDescribe() {
  S.mode = "try"; $("#btnDescribe").classList.remove("on"); $("#btnDone").hidden = true;
  const r = await api("/api/probe", { ds: S.ds, base: S.base, edit: S.base });
  S.base = r.x; S.edit = [...r.x]; S.shown = [...r.x]; S.p0 = r.p;
  F().forEach((_, j) => paint(j));
  setLocks(); setGauge(r.p, 500); setStamp(r.p); renderWhy({});
  fetchAdvice();
}
async function init() {
  const ds = await api("/api/datasets");
  for (const d of ds) $("#dsTabs").append(h("button", { "data-ds": d.ds, onclick: () => loadDataset(d.ds) }, d.title));
  $$(".switch .view").forEach((b) => b.addEventListener("click", () => { cancelPlay(); switchView(b.dataset.view); }));
  $("#btnReset").addEventListener("click", async () => {
    cancelPlay();
    if (S.mode === "describe") return;
    S.scoreSeq++;
    await resetToBase(); resetResults();
    setGauge(S.p0, 600); setStamp(S.p0, null, false);
  });
  $("#btnRandom").addEventListener("click", async () => {
    const p = await api(`/api/random/${S.ds}`);
    await loadPerson(p.record, p.x);
  });
  $("#btnDescribe").addEventListener("click", () => {
    cancelPlay();
    if (S.mode === "describe") return finishDescribe();
    S.scoreSeq++;
    S.mode = "describe"; S.record = null;
    $("#btnDescribe").classList.add("on"); $("#btnDone").hidden = false;
    $$("#people .tag").forEach((c) => c.classList.remove("on"));
    S.edit = [...S.base]; S.shown = [...S.base];
    clearWarn(); graphState({}); setGhost(null); renderWhy({}); setLocks();
    F().forEach((_, j) => paint(j));
    cardsLoading("describe the applicant first…");
    toast("Set the applicant with any slider or box, then ✓ use this applicant");
  });
  $("#btnDone").addEventListener("click", finishDescribe);
  $("#btnPlayAll").addEventListener("click", () => playAll());
  $("#btnCrowdPlay").addEventListener("click", playCrowd);
  $$("#crowdMode button").forEach((b) => b.addEventListener("click", () => {
    S.crowdMode = b.dataset.mode;
    $$("#crowdMode button").forEach((x) => x.classList.toggle("on", x === b));
    if (S.crowd) renderCrowd(false);
  }));
  $("#graph").addEventListener("click", () => closePop());
  $("#pop").addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closePop(); });
  window.addEventListener("resize", () => { if (S.pop) placePop(S.pop); showBubble(); });
  await loadDataset(S.ds);
}
init().catch((e) => { console.error(e); toast("Server not reachable: " + e.message, 8000); });

/* ============================================================== hidden truth */
const TWIN_METHODS = [
  ["random", "Random"], ["wachter", "Wachter"], ["dice", "DiCE"], ["mint", "Min-cost causal (MINT)"],
  ["cac", "CAC"], ["cac_d", "CAC + found links"], ["cac_r", "CAC-R"],
];
const REAL_METHODS = [["wachter", "Wachter"], ["dice", "DiCE"], ["oracle", "Min-cost"], ["mint", "MINT"],
  ["cac", "CAC"], ["cac_r", "CAC-R"]];
async function showTruth() {
  const box = $("#truthBody");
  if (!S.truth) {
    box.innerHTML = `<div class="muted" style="padding:20px"><span class="spin"></span></div>`;
    try { S.truth = await api("/api/truth"); } catch { S.truth = { available: false }; }
  }
  renderTruth();
}
function bar(cls, v, label) {
  const b = h("div", { class: `tbar ${cls}` }, h("i", { style: "width:0%" }), h("span", {}, label ?? pct(v)));
  requestAnimationFrame(() => requestAnimationFrame(() => (b.firstChild.style.width = `${Math.max(0, v) * 100}%`)));
  return b;
}
function renderTruth() {
  const T0 = S.truth, box = $("#truthBody");
  box.innerHTML = "";
  if (!T0 || !T0.available) {
    box.append(h("div", { class: "muted" }, "No twin-world results found. Run run_v2_twin.sh first."));
    return;
  }
  box.append(h("div", { class: "t-intro" },
    h("h2", {}, "What if the judge is a world nobody saw?"),
    h("p", {}, "Every causal method needs a model of how the world reacts. Usually the same model that found the advice also grades it, "
      + "so the grade is partly guaranteed. Here we built a hidden “true” world from the real data — with links the experts missed — "
      + "and replayed every plan in it, with each person's true circumstances. The methods never saw this world.")));

  const inTwin = ["adult", "german", "heloc"].includes(S.ds);
  const left = h("div", { class: "sheet t-card" });
  left.append(h("div", { class: "sheet-head" }, h("span", { class: "sec" }, "A"),
    h("span", { class: "ttl" }, `${S.meta.title}: promised vs. really works`)));
  if (!inTwin) {
    left.append(h("div", { class: "muted", style: "padding:14px" },
      "This dataset is not in the twin-world study (it is a medical benchmark). Switch to Credit line, Bank loan or Salary."));
  } else {
    const rows = h("div", { class: "t-rows" });
    rows.append(h("div", { class: "t-legend" }, h("span", {}, h("i", { class: "k own" }), "its own model says it works"),
      h("span", {}, h("i", { class: "k true" }), "it really works (hidden truth)")));
    for (const [id, name] of TWIN_METHODS) {
      const r = T0.summary.find((x) => x.dataset === S.ds && x.method === id);
      if (!r) continue;
      const drop = r.U_own - r.U_true;
      rows.append(h("div", { class: `t-row ${id}` },
        h("span", { class: "t-name" }, name),
        h("div", { class: "t-bars" }, bar("own", r.U_own), bar("true", r.U_true)),
        h("span", { class: `t-drop ${drop > 0.02 ? "neg" : "ok"}` }, drop > 0.005 ? `−${(drop * 100).toFixed(1)} pts` : "holds")));
    }
    left.append(rows);
    const cr = T0.summary.find((x) => x.dataset === S.ds && x.method === "cac_r");
    const mint = T0.summary.find((x) => x.dataset === S.ds && x.method === "mint");
    if (cr && mint) left.append(h("p", { class: "t-note" },
      `Each world explains ${cr.n / cr.worlds} rejected people, ${cr.n} over ${cr.worlds} worlds. `
      + `The cheapest causal plan (MINT) just clears the bar in its own model, so a small error undoes it: ${pct(mint.U_true)} really work. `
      + `CAC-R only accepts plans that work in most plausible worlds: ${pct(cr.U_true)} really work, and it still works for `
      + `${pct(cr.U_shift)} after the bank retrains its model.`));
  }

  const right = h("div", { class: "sheet t-card" });
  right.append(h("div", { class: "sheet-head" }, h("span", { class: "sec" }, "B"),
    h("span", { class: "ttl" }, "Can you trust the “works in 18/20 worlds” label?")));
  right.append(calibrationSvg(T0.calibration));
  const all = T0.certificate.find((x) => x.dataset === "all");
  if (all) right.append(h("div", { class: "t-stats" },
    h("div", {}, h("b", {}, pct(all.full_true_rate)), h("span", {}, `of plans that work in all 20 worlds really work — the promised floor was ${pct(all.full_bound)}`)),
    h("div", {}, h("b", {}, all.auc_cert.toFixed(2)), h("span", {}, `how well the label predicts success (1 = perfect, 0.5 = coin flip); one model's own replay scores ${all.auc_single.toFixed(2)}`))));

  const real = h("div", { class: "sheet t-card wide" });
  real.append(h("div", { class: "sheet-head" }, h("span", { class: "sec" }, "C"),
    h("span", { class: "ttl" }, `${S.meta.title}, real applicants: who gets a plan that works in all 20 worlds?`)));
  const rr = (T0.real || []).filter((x) => x.dataset === S.ds);
  if (!rr.length) real.append(h("div", { class: "muted", style: "padding:14px" }, "No certificate results for this dataset."));
  else {
    const rows = h("div", { class: "t-rows compact" });
    for (const [id, name] of REAL_METHODS) {
      const r = rr.find((x) => x.method === id);
      if (!r) continue;
      rows.append(h("div", { class: `t-row ${id}` }, h("span", { class: "t-name" }, name),
        h("div", { class: "t-bars" }, bar("own", r.usable, `${pct(r.usable)} usable`), bar("true", r.certified_full, `${pct(r.certified_full)} certified`)),
        h("span", { class: "t-drop ok" }, `n=${r.n}`)));
    }
    real.append(rows, h("p", { class: "t-note" }, "Real data has no hidden truth, but the label still separates fragile advice from sturdy advice. "
      + "Exploratory: not part of the pre-registered plan."));
  }
  box.append(h("div", { class: "t-grid" }, left, right, real));
}
function calibrationSvg(cal) {
  const W = 420, H = 250, L = 46, B = 36, R = 12, Tp = 12;
  const x = (v) => L + v * (W - L - R), y = (v) => H - B - v * (H - B - Tp);
  const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, class: "t-cal" });
  let g = "";
  for (let i = 0; i <= 5; i++) {
    const v = i / 5;
    g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" class="grid"/>`
      + `<text x="${L - 6}" y="${y(v) + 4}" class="ax" text-anchor="end">${i * 20}%</text>`
      + `<text x="${x(v)}" y="${H - B + 16}" class="ax" text-anchor="middle">${i * 4}</text>`;
  }
  g += `<text x="${(L + W - R) / 2}" y="${H - 4}" class="axt" text-anchor="middle">plausible worlds (of 20) where the plan works</text>`;
  g += `<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" class="diag"/>`;
  const pts = cal.map((c) => [x(c.agree_mean), y(c.true_rate), y(c.bound_mean), c]);
  pts.forEach(([px, py, pb, c]) => {
    g += `<line x1="${px}" x2="${px}" y1="${y(c.lo)}" y2="${y(c.hi)}" class="ci"/>`;
  });
  g += `<polyline points="${pts.map(([px, py]) => `${px},${py}`).join(" ")}" class="truthline"/>`;
  g += `<polyline points="${pts.map(([px, , pb]) => `${px},${pb}`).join(" ")}" class="boundline"/>`;
  pts.forEach(([px, py, pb]) => {
    g += `<circle cx="${px}" cy="${py}" r="5" class="truthdot"/><rect x="${px - 4}" y="${pb - 4}" width="8" height="8" class="bounddot"/>`;
  });
  g += `<g class="lg"><circle cx="${L + 14}" cy="${Tp + 10}" r="5" class="truthdot"/><text x="${L + 26}" y="${Tp + 14}">really works</text>`
    + `<rect x="${L + 10}" y="${Tp + 26}" width="8" height="8" class="bounddot"/><text x="${L + 26}" y="${Tp + 34}">guaranteed floor (95%)</text></g>`;
  svg.innerHTML = g;
  return svg;
}

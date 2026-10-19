"use strict";
/* GPU Potato dashboard: one WebSocket stream, generic panels, no build step, no dependencies.
 *
 * Any experiment's outputs (image / series / bars / stats / log / progress) render here without
 * experiment-specific code, which is what makes new plugins show up "for free". */

// ---------------------------------------------------------------- utilities
const $ = (sel, root = document) => root.querySelector(sel);

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "style") el.style.cssText = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}

function fill(el, ...children) {
  el.replaceChildren(...children.flat().filter((c) => c != null && c !== false));
  return el;
}

const PALETTE = ["#ff8a3d", "#5aa9ff", "#3ecf8e", "#f5c451", "#c77dff", "#ff5d8f",
  "#2ed3c6", "#a3e635", "#f97316", "#94a3b8", "#e879f9", "#facc15"];
const MAX_POINTS = 3000;
const MAX_LOG = 500;

function fmt(v) {
  if (v == null || (typeof v === "number" && Number.isNaN(v))) return "–";
  if (typeof v !== "number") return String(v);
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e6 || a < 1e-3) return v.toExponential(2);
  if (Number.isInteger(v)) return a >= 1e4 ? v.toLocaleString() : String(v);
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return String(+v.toFixed(3));
  return String(+v.toPrecision(3));
}

function clip(ctx, text, maxWidth) {
  if (ctx.measureText(text).width <= maxWidth) return text;
  while (text.length > 1 && ctx.measureText(text + "…").width > maxWidth) text = text.slice(0, -1);
  return text + "…";
}

function niceTicks(lo, hi, n = 4) {
  const span = hi - lo;
  if (!(span > 0)) return [lo];
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

function span(seconds) {
  const s = Math.max(0, seconds);
  if (s < 60) return `${Math.round(s)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`;
  return `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;
}

function duration(run) {
  return run.started ? span((run.ended || Date.now() / 1000) - run.started) : "";
}

const storage = {
  get(key, fallback) { try { const v = localStorage.getItem(key); return v == null ? fallback : JSON.parse(v); } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode */ } },
};

function toast(text, bad = false) {
  const el = h("div", { class: "toast" + (bad ? " bad" : "") }, text);
  $("#toast").append(el);
  setTimeout(() => el.remove(), bad ? 6000 : 3000);
}

async function api(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: body ? { "content-type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

let themeCache = null;
function theme() {
  if (!themeCache) {
    const cs = getComputedStyle(document.documentElement);
    const v = (n) => cs.getPropertyValue(n).trim();
    themeCache = { text: v("--text"), muted: v("--muted"), faint: v("--faint"), grid: v("--grid"), panel: v("--panel") };
  }
  return themeCache;
}

function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, hgt = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(hgt * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(hgt * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, hgt);
  return [ctx, w, hgt];
}

// ---------------------------------------------------------------- state
const store = {
  info: null,
  experiments: [],
  byName: {},
  runs: new Map(),
  runData: new Map(),
  route: { page: "home" },
  ws: null,
  connected: false,
};

function runData(id) {
  let rd = store.runData.get(id);
  if (!rd) store.runData.set(id, (rd = { panels: new Map(), progress: null }));
  return rd;
}

function ingest(item) {
  if (item.run === "system") return telemetry.add(item);
  const rd = runData(item.run);
  const slot = item.kind === "log" ? "log" : `${item.kind}:${item.key}`;
  if (item.kind === "progress") {
    rd.progress = item;
    if (view && view.runId === item.run) view.onProgress(item);
    return;
  }
  let p = rd.panels.get(slot);
  if (!p) {
    p = { kind: item.kind, key: item.key, version: 0 };
    if (item.kind === "series") p.series = new Map();
    if (item.kind === "log") p.lines = [];
    rd.panels.set(slot, p);
  }
  if (item.kind === "series") {
    p.title = item.title; p.unit = item.unit;
    for (const [step, values] of item.points) {
      for (const [name, v] of Object.entries(values)) {
        let s = p.series.get(name);
        if (!s) p.series.set(name, (s = { x: [], y: [] }));
        s.x.push(step); s.y.push(v);
        if (s.x.length > MAX_POINTS * 1.2) { s.x.splice(0, s.x.length - MAX_POINTS); s.y.splice(0, s.y.length - MAX_POINTS); }
      }
    }
  } else if (item.kind === "log") {
    p.lines.push(...item.lines);
    if (p.lines.length > MAX_LOG) p.lines.splice(0, p.lines.length - MAX_LOG);
  } else {
    Object.assign(p, item);
  }
  p.version++;
  if (view && view.runId === item.run) view.onPanel(slot, p);
}

// ---------------------------------------------------------------- websocket
let backoff = 500;
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  store.ws = ws;
  ws.onopen = () => { backoff = 500; setConnected(true); sendFocus(); };
  ws.onclose = () => {
    setConnected(false);
    setTimeout(connect, (backoff = Math.min(backoff * 2, 8000)));
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.t === "hello") {
      store.info = msg.info;
      setExperiments(msg.info.experiments);
      setRuns(msg.runs);
      renderDevice();
      route();
    } else if (msg.t === "runs") {
      setRuns(msg.runs);
    } else if (msg.t === "snapshot") {
      // Full resync: rebuild the data model from scratch so nothing is duplicated.
      store.runData.clear();
      telemetry.reset();
      msg.items.forEach(ingest);
      if (view && view.runId) view.rebuild();
    } else if (msg.t === "batch") {
      msg.items.forEach(ingest);
    }
  };
}

function sendFocus() {
  const ws = store.ws;
  if (ws && ws.readyState === 1) {
    ws.send(JSON.stringify({ t: "focus", runs: store.route.page === "run" ? [store.route.id] : [] }));
  }
}

function setConnected(ok) {
  store.connected = ok;
  const chip = $("#conn");
  chip.querySelector(".dot").className = "dot " + (ok ? "ok" : "bad");
  chip.lastElementChild.textContent = ok ? "live" : "reconnecting…";
}

function renderDevice() {
  const d = store.info.device;
  const chip = $("#device-chip");
  chip.querySelector(".dot").className = "dot " + (d.type === "cpu" ? "stopped" : "ok");
  chip.lastElementChild.textContent = `${d.name}${d.total_memory_gb ? ` · ${d.total_memory_gb} GB` : ""}`;
  chip.title = Object.entries(d).map(([k, v]) => `${k}: ${v}`).join("\n");
}

function setExperiments(list) {
  store.experiments = list;
  store.byName = Object.fromEntries(list.map((e) => [e.name, e]));
  renderCatalog();
}

function setRuns(list) {
  const seen = new Set();
  for (const r of list) { store.runs.set(r.id, r); seen.add(r.id); }
  for (const id of [...store.runs.keys()]) {
    if (!seen.has(id)) { store.runs.delete(id); store.runData.delete(id); }
  }
  renderTabs();
  renderCatalog();
  if (view && view.runId) {
    if (!store.runs.has(view.runId)) location.hash = "#/";
    else view.onRun(store.runs.get(view.runId));
  }
}

// ---------------------------------------------------------------- telemetry sidebar
const TELE = {
  gpu_temp_c: ["GPU temp", "°C"], gpu_util: ["GPU util", "%"], gpu_power_w: ["GPU power", "W"],
  gpu_clock_mhz: ["SM clock", "MHz"], gpu_mem_gb: ["VRAM used", "GB"], gpu_fan: ["Fan", "%"],
  torch_alloc_gb: ["Torch alloc", "GB"], cpu_util: ["CPU", "%"], ram_gb: ["RAM", "GB"], cpu_load: ["Load avg", ""],
};

const telemetry = {
  tiles: new Map(),
  reset() { for (const t of this.tiles.values()) t.values.length = 0; },
  add(item) {
    for (const [, values] of item.points) {
      for (const [key, v] of Object.entries(values)) {
        let tile = this.tiles.get(key);
        if (!tile) tile = this.makeTile(key);
        tile.values.push(v);
        if (tile.values.length > 120) tile.values.shift();
        tile.dirty = true;
      }
      this.heat(values);
    }
  },
  makeTile(key) {
    const [label, unit] = TELE[key] || [key, ""];
    const valueEl = h("div", { class: "value" }, "–");
    const canvas = h("canvas");
    const el = h("div", { class: "tile" }, h("div", { class: "label" }, label), valueEl, canvas);
    const tile = { key, unit, el, valueEl, canvas, values: [], dirty: true };
    const order = Object.keys(TELE);
    const rank = (k) => (order.includes(k) ? order.indexOf(k) : 99);
    const after = [...this.tiles.values()].find((t) => rank(t.key) > rank(key));
    $("#telemetry").insertBefore(el, after ? after.el : null);
    this.tiles.set(key, tile);
    return tile;
  },
  heat(values) {
    let heat = 0;
    if (values.gpu_temp_c != null) heat = (values.gpu_temp_c - 40) / 45;
    else if (values.gpu_util != null) heat = values.gpu_util / 100;
    else if (values.cpu_util != null) heat = values.cpu_util / 100;
    document.documentElement.style.setProperty("--heat", Math.max(0, Math.min(1, heat)).toFixed(2));
    const potato = $(".potato");
    potato.title = values.gpu_temp_c != null ? `GPU at ${values.gpu_temp_c.toFixed(0)}°C` : "potato temperature: nominal";
  },
  draw() {
    for (const t of this.tiles.values()) {
      if (!t.dirty || !t.values.length) continue;
      t.dirty = false;
      const last = t.values[t.values.length - 1];
      t.valueEl.textContent = `${fmt(+last.toFixed(last >= 100 ? 0 : 1))} ${t.unit}`;
      const [ctx, w, hgt] = fitCanvas(t.canvas);
      const lo = Math.min(...t.values), hi = Math.max(...t.values);
      const span = hi - lo || 1;
      ctx.beginPath();
      t.values.forEach((v, i) => {
        const x = (i / 119) * w, y = hgt - 2 - ((v - lo) / span) * (hgt - 4);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.strokeStyle = PALETTE[0];
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  },
};

// ---------------------------------------------------------------- panel components
class LineChart {
  constructor() {
    this.legend = h("div", { class: "legend" });
    this.canvas = h("canvas");
    this.tip = h("div", { class: "tooltip hidden" });
    this.el = h("div", {}, this.legend, h("div", { class: "chart" }, this.canvas, this.tip));
    this.hidden = new Set();
    this.hoverX = null;
    this.colors = new Map();
    this.canvas.addEventListener("mousemove", (e) => { this.hoverX = e.offsetX; this.dirty = true; });
    this.canvas.addEventListener("mouseleave", () => { this.hoverX = null; this.tip.classList.add("hidden"); this.dirty = true; });
    this.legendAt = 0;
  }
  color(name) {
    if (!this.colors.has(name)) this.colors.set(name, PALETTE[this.colors.size % PALETTE.length]);
    return this.colors.get(name);
  }
  update(p) { this.p = p; this.dirty = true; }
  renderLegend(force) {
    const now = performance.now();
    if (!force && now - this.legendAt < 250) return;
    this.legendAt = now;
    const p = this.p;
    fill(this.legend, ...[...p.series.entries()].map(([name, s]) => h("span", {
      class: this.hidden.has(name) ? "off" : "",
      title: "click to toggle",
      onclick: () => { this.hidden.has(name) ? this.hidden.delete(name) : this.hidden.add(name); this.renderLegend(true); this.dirty = true; },
    }, h("i", { style: `background:${this.color(name)}` }), name, h("b", {}, fmt(s.y[s.y.length - 1])))));
  }
  draw() {
    const p = this.p;
    if (!p) return;
    this.renderLegend(false);
    const [ctx, w, hgt] = fitCanvas(this.canvas);
    const th = theme();
    const L = 52, R = 10, T = 8, B = 22;
    const visible = [...p.series.entries()].filter(([n, s]) => !this.hidden.has(n) && s.x.length);
    if (!visible.length) return;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [, s] of visible) {
      const start = Math.max(0, s.x.length - MAX_POINTS);
      x0 = Math.min(x0, s.x[start]); x1 = Math.max(x1, s.x[s.x.length - 1]);
      for (let i = start; i < s.y.length; i++) { const v = s.y[i]; if (Number.isFinite(v)) { if (v < y0) y0 = v; if (v > y1) y1 = v; } }
    }
    if (!Number.isFinite(y0)) return;
    if (y1 - y0 < 1e-12) { const pad = Math.abs(y0) * 0.1 || 1; y0 -= pad; y1 += pad; }
    else { const pad = (y1 - y0) * 0.06; y1 += pad; if (y0 < 0 || y0 - pad > 0) y0 -= pad; else y0 = Math.max(0, y0 - pad); }
    if (x1 === x0) x1 = x0 + 1;
    const X = (v) => L + ((v - x0) / (x1 - x0)) * (w - L - R);
    const Y = (v) => T + (1 - (v - y0) / (y1 - y0)) * (hgt - T - B);

    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = th.faint;
    ctx.strokeStyle = th.grid;
    ctx.lineWidth = 1;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const t of niceTicks(y0, y1, 4)) {
      const y = Math.round(Y(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
      ctx.fillText(fmt(t), L - 6, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of niceTicks(x0, x1, Math.max(2, Math.floor((w - L) / 90)))) ctx.fillText(fmt(t), X(t), hgt - B + 6);

    for (const [name, s] of visible) {
      const start = Math.max(0, s.x.length - MAX_POINTS);
      const n = s.x.length - start;
      const stride = Math.max(1, Math.floor(n / ((w - L) * 1.5)));
      ctx.beginPath();
      let first = true;
      for (let i = start; i < s.x.length; i += stride) {
        const v = s.y[i];
        if (!Number.isFinite(v)) { first = true; continue; }
        const x = X(s.x[i]), y = Y(v);
        first ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        first = false;
      }
      ctx.strokeStyle = this.color(name);
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    if (this.hoverX != null && this.hoverX > L) {
      const xv = x0 + ((this.hoverX - L) / (w - L - R)) * (x1 - x0);
      const rows = [];
      for (const [name, s] of visible) {
        let lo = 0, hi = s.x.length - 1;
        while (lo < hi) { const mid = (lo + hi) >> 1; s.x[mid] < xv ? (lo = mid + 1) : (hi = mid); }
        if (lo > 0 && Math.abs(s.x[lo - 1] - xv) < Math.abs(s.x[lo] - xv)) lo--;
        rows.push([name, s.x[lo], s.y[lo]]);
        ctx.beginPath(); ctx.arc(X(s.x[lo]), Y(s.y[lo]), 3, 0, Math.PI * 2); ctx.fillStyle = this.color(name); ctx.fill();
      }
      ctx.strokeStyle = th.faint;
      ctx.beginPath(); ctx.moveTo(this.hoverX + 0.5, T); ctx.lineTo(this.hoverX + 0.5, hgt - B); ctx.stroke();
      fill(this.tip, h("div", { class: "muted" }, `x = ${fmt(rows[0][1])}`),
        ...rows.slice(0, 12).map(([n, , v]) => h("div", {}, h("span", { style: `color:${this.color(n)}` }, "● "), `${n}: ${fmt(v)}`)));
      this.tip.classList.remove("hidden");
      const left = this.hoverX + 14 + this.tip.offsetWidth > w ? this.hoverX - this.tip.offsetWidth - 10 : this.hoverX + 14;
      this.tip.style.left = `${left}px`;
      this.tip.style.top = "6px";
    }
  }
}

class BarChart {
  constructor() {
    this.legend = h("div", { class: "legend" });
    this.canvas = h("canvas");
    this.tip = h("div", { class: "tooltip hidden" });
    this.el = h("div", {}, this.legend, h("div", { class: "chart" }, this.canvas, this.tip));
    this.hover = null;
    this.canvas.addEventListener("mousemove", (e) => { this.hover = e.offsetX; this.dirty = true; });
    this.canvas.addEventListener("mouseleave", () => { this.hover = null; this.tip.classList.add("hidden"); this.dirty = true; });
  }
  update(p) {
    this.p = p;
    this.dirty = true;
    const names = Object.keys(p.series);
    fill(this.legend, ...(names.length > 1 ? names.map((n, i) =>
      h("span", {}, h("i", { style: `background:${PALETTE[i % PALETTE.length]}` }), n)) : []));
  }
  draw() {
    const p = this.p;
    if (!p) return;
    const [ctx, w, hgt] = fitCanvas(this.canvas);
    const th = theme();
    const names = Object.keys(p.series);
    const labels = p.labels;
    if (!labels.length) return;
    const all = names.flatMap((n) => p.series[n]).filter((v) => v != null && Number.isFinite(v));
    let lo = Math.min(0, ...all), hi = Math.max(0, ...all);
    if (hi === lo) hi = lo + 1;
    hi += (hi - lo) * 0.08;
    const L = 52, R = 8, T = 8, B = 26;
    const Y = (v) => T + (1 - (v - lo) / (hi - lo)) * (hgt - T - B);
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillStyle = th.faint;
    ctx.strokeStyle = th.grid;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const t of niceTicks(lo, hi, 4)) {
      const y = Math.round(Y(t)) + 0.5;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
      ctx.fillText(fmt(t), L - 6, y);
    }
    const groupW = (w - L - R) / labels.length;
    const barW = Math.max(1, (groupW * 0.8) / names.length);
    const every = Math.max(1, Math.ceil(labels.length / Math.max(1, (w - L) / 48)));
    const showValues = labels.length * names.length <= 24 && barW > 22;
    let hoverIdx = this.hover != null ? Math.floor((this.hover - L) / groupW) : -1;
    if (hoverIdx < 0 || hoverIdx >= labels.length) hoverIdx = -1;
    labels.forEach((label, i) => {
      const gx = L + i * groupW + groupW * 0.1;
      if (i === hoverIdx) { ctx.fillStyle = th.grid; ctx.fillRect(L + i * groupW, T, groupW, hgt - T - B); }
      names.forEach((n, j) => {
        const v = p.series[n][i];
        if (v == null || !Number.isFinite(v)) return;
        const y = Y(Math.max(v, 0)), y0 = Y(Math.min(v, 0));
        ctx.fillStyle = PALETTE[j % PALETTE.length];
        ctx.fillRect(gx + j * barW, y, Math.max(1, barW - 1), Math.max(1, y0 - y));
        if (showValues) {
          ctx.fillStyle = th.muted; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
          ctx.fillText(fmt(v), gx + j * barW + barW / 2, y - 2);
        }
      });
      if (i % every === 0) {
        ctx.fillStyle = th.faint; ctx.textAlign = "center"; ctx.textBaseline = "top";
        ctx.fillText(clip(ctx, label, groupW * every - 6), L + i * groupW + groupW / 2, hgt - B + 7);
      }
    });
    if (hoverIdx >= 0) {
      fill(this.tip, h("div", { class: "muted" }, labels[hoverIdx]),
        ...names.map((n, j) => h("div", {}, h("span", { style: `color:${PALETTE[j % PALETTE.length]}` }, "● "),
          `${n}: ${fmt(p.series[n][hoverIdx])}${p.unit ? " " + p.unit : ""}`)));
      this.tip.classList.remove("hidden");
      const left = this.hover + 14 + this.tip.offsetWidth > w ? this.hover - this.tip.offsetWidth - 10 : this.hover + 14;
      this.tip.style.left = `${left}px`;
      this.tip.style.top = "6px";
    }
  }
}

const HINTS = {
  zoom: "click: zoom in · right/shift-click: out · scroll: zoom",
  pick: "click to pick",
  paint: "click or drag to paint",
};

class ImagePanel {
  constructor(runId) {
    this.runId = runId;
    this.img = h("img", { alt: "" });
    this.hint = h("div", { class: "hint hidden" });
    this.wrap = h("div", { class: "imgwrap" }, this.img, this.hint);
    this.caption = h("div", { class: "caption" });
    this.el = h("div", {}, this.wrap, this.caption);
    this.lastSend = 0;
    const send = (ev, minGap) => {
      if (!this.interactive) return;
      const now = performance.now();
      if (now - this.lastSend < minGap) return;
      this.lastSend = now;
      api("POST", `/api/runs/${this.runId}/events`, { ...ev, key: this.key }).catch(() => {});
    };
    const pos = (e) => {
      const r = this.img.getBoundingClientRect();
      return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
    };
    this.img.addEventListener("click", (e) => send({ type: "click", button: 0, shift: e.shiftKey, ...pos(e) }, 0));
    this.img.addEventListener("contextmenu", (e) => {
      if (!this.interactive) return;
      e.preventDefault();
      send({ type: "click", button: 2, ...pos(e) }, 0);
    });
    this.img.addEventListener("wheel", (e) => {
      if (this.interactive !== "zoom" && this.interactive !== "pick") return;
      e.preventDefault();
      send({ type: "wheel", delta: Math.sign(e.deltaY), ...pos(e) }, 60);
    }, { passive: false });
    this.img.addEventListener("pointermove", (e) => {
      if (e.buttons === 1 && this.interactive === "paint") send({ type: "drag", shift: e.shiftKey, ...pos(e) }, 35);
    });
  }
  update(p) {
    this.key = p.key;
    this.interactive = p.interactive;
    if (p.src !== this.src) { this.src = p.src; this.img.src = p.src; }
    this.img.classList.toggle("pixelated", p.w < 420);
    this.wrap.classList.toggle("interactive", !!p.interactive);
    this.hint.textContent = HINTS[p.interactive] || "";
    this.hint.classList.toggle("hidden", !p.interactive || this.hintDismissed);
    if (p.interactive && !this.hintTimer) this.hintTimer = setTimeout(() => { this.hintDismissed = true; this.hint.classList.add("hidden"); }, 6000);
    this.caption.textContent = p.caption || "";
  }
  tools() {
    return [
      h("button", { class: "icon-btn", title: "Save frame as PNG", onclick: () => {
        const a = h("a", { href: this.src, download: `${this.key || "frame"}-${Date.now()}.png` });
        a.click();
      } }, "⤓"),
      h("button", { class: "icon-btn", title: "Fullscreen", onclick: () => this.wrap.requestFullscreen?.() }, "⤢"),
    ];
  }
}

class StatsPanel {
  constructor() { this.el = h("div", { class: "stats" }); }
  update(p) {
    fill(this.el, ...Object.entries(p.values).map(([k, v]) =>
      h("div", { class: "stat" }, h("div", { class: "k" }, k), h("div", { class: "v" }, fmt(v)))));
  }
}

class LogPanel {
  constructor() { this.el = h("pre", { class: "log" }); this.count = 0; }
  update(p) {
    const stick = this.el.scrollTop + this.el.clientHeight >= this.el.scrollHeight - 20;
    if (p.lines.length < this.count) { fill(this.el); this.count = 0; }
    const frag = document.createDocumentFragment();
    for (const [ts, level, text] of p.lines.slice(this.count)) {
      const t = new Date(ts * 1000).toLocaleTimeString();
      frag.append(h("div", { class: level }, h("span", { class: "ts" }, t + "  "), text));
    }
    this.el.append(frag);
    while (this.el.childNodes.length > MAX_LOG) this.el.firstChild.remove();
    this.count = p.lines.length;
    if (stick) this.el.scrollTop = this.el.scrollHeight;
  }
}

const KIND_ORDER = { image: 0, bars: 1, series: 2, stats: 3, log: 9 };

// ---------------------------------------------------------------- forms
function paramField(spec, value, { locked, onChange }) {
  const field = h("div", { class: "field" + (locked ? " locked" : ""), title: spec.help || "" });
  field.append(h("label", {}, spec.label, spec.live ? h("span", { class: "live", title: "can change while running" }, "⚡ live") : null));
  let get, set;
  const fire = () => onChange && onChange(spec.name, get());
  const busy = () => document.activeElement && field.contains(document.activeElement) || field.dataset.busy === "1";
  field.addEventListener("pointerdown", () => { field.dataset.busy = "1"; });
  window.addEventListener("pointerup", () => { field.dataset.busy = "0"; });

  if (spec.kind === "int" || spec.kind === "float") {
    const num = h("input", { type: "number", step: spec.kind === "int" ? spec.step || 1 : "any", min: spec.min, max: spec.max, disabled: locked });
    const ranged = spec.min != null && spec.max != null;
    if (ranged) {
      const logScale = !!spec.log;
      const lo = logScale ? Math.log10(spec.min > 0 ? spec.min : spec.max * 1e-6) : spec.min;
      const hi = logScale ? Math.log10(spec.max) : spec.max;
      const slider = h("input", { type: "range", min: lo, max: hi, step: logScale ? (hi - lo) / 1000 : spec.step || (hi - lo) / 1000, disabled: locked });
      const toSlider = (v) => (logScale ? Math.log10(Math.max(v, 10 ** lo)) : v);
      const fromSlider = (s) => {
        let v = logScale ? 10 ** s : +s;
        if (spec.kind === "int") v = Math.round(v);
        else v = +v.toPrecision(5);
        return v;
      };
      slider.addEventListener("input", () => { num.value = fromSlider(slider.value); fire(); });
      num.addEventListener("change", () => { slider.value = toSlider(+num.value); fire(); });
      field.append(h("div", { class: "row" }, slider, num));
      get = () => (spec.kind === "int" ? Math.round(+num.value) : +num.value);
      set = (v) => { if (!busy()) { num.value = v; slider.value = toSlider(v); } };
    } else {
      num.addEventListener("change", fire);
      field.append(num);
      get = () => +num.value;
      set = (v) => { if (!busy()) num.value = v; };
    }
  } else if (spec.kind === "choice") {
    const sel = h("select", { disabled: locked }, spec.options.map((o) => h("option", { value: o }, o.replace(/_/g, " "))));
    sel.addEventListener("change", fire);
    field.append(sel);
    get = () => sel.value;
    set = (v) => { if (!busy()) sel.value = v; };
  } else if (spec.kind === "bool") {
    const box = h("input", { type: "checkbox", disabled: locked });
    box.addEventListener("change", fire);
    field.querySelector("label").prepend(h("label", { class: "switch" }, box, h("span")));
    get = () => box.checked;
    set = (v) => { box.checked = !!v; };
  } else {
    const listId = `dl-${spec.name}-${Math.random().toString(36).slice(2, 7)}`;
    const input = h("input", { type: "text", list: spec.options ? listId : null, disabled: locked, spellcheck: "false" });
    input.addEventListener("change", fire);
    field.append(input);
    if (spec.options) field.append(h("datalist", { id: listId }, spec.options.map((o) => h("option", { value: o }))));
    get = () => input.value;
    set = (v) => { if (!busy()) input.value = v; };
  }
  if (spec.help) field.append(h("div", { class: "help" }, spec.help));
  set(value);
  return { el: field, get, set, spec };
}

function buildForm(exp, values, opts = {}) {
  const fields = exp.params.map((spec) => paramField(spec, values[spec.name] ?? spec.default, {
    locked: opts.liveOnly && !spec.live,
    onChange: opts.onChange,
  }));
  return {
    el: h("div", { class: "form" }, fields.map((f) => f.el)),
    values: () => Object.fromEntries(fields.map((f) => [f.spec.name, f.get()])),
    set: (vals) => fields.forEach((f) => { if (vals[f.spec.name] !== undefined) f.set(vals[f.spec.name]); }),
  };
}

// ---------------------------------------------------------------- views
let view = null;

function mount(next) {
  if (view && view.destroy) view.destroy();
  view = next;
  fill($("#view"), next.el);
  $("#view").scrollTop = 0;
  document.body.classList.remove("menu-open");
}

function homeView() {
  const cats = {};
  for (const e of store.experiments) (cats[e.category] ||= []).push(e);
  const errors = store.info?.load_errors || [];
  const el = h("div", {},
    h("div", { class: "hero" },
      h("div", {},
        h("h1", {}, "Pick something to burn 🔥"),
        h("p", {}, `${store.experiments.length} experiments, from benchmarks to galaxy collisions. Everything streams live; most of them react to your mouse. `,
          "Drop a .py file into ", h("code", {}, "./plugins"), " to add your own.")),
      h("div", { class: "spacer" }),
      h("button", { class: "btn secondary", onclick: reloadPlugins }, "↻ Reload plugins")),
    h("div", { class: "gallery" }, store.experiments.map((e) =>
      h("div", { class: "card", onclick: () => (location.hash = `#/exp/${e.name}`) },
        h("h3", {}, e.title),
        h("p", {}, e.description),
        h("div", { class: "tags" }, h("span", { class: "tag cat" }, e.category), e.tags.slice(0, 3).map((t) => h("span", { class: "tag" }, t)))))),
    errors.length ? h("div", { class: "notice" }, h("b", {}, "Some plugins failed to load"),
      errors.map((e) => h("div", {}, h("div", { class: "mono" }, e.source), h("pre", {}, e.error)))) : null);
  return { el };
}

async function reloadPlugins() {
  try {
    const res = await api("POST", "/api/reload");
    store.info.load_errors = res.load_errors;
    setExperiments(res.experiments);
    route();
    toast(res.load_errors.length ? `Reloaded with ${res.load_errors.length} error(s)` : "Plugins reloaded", !!res.load_errors.length);
  } catch (err) { toast(err.message, true); }
}

function experimentView(name) {
  const exp = store.byName[name];
  const preset = store.pendingPreset?.name === name ? store.pendingPreset.params : null;
  store.pendingPreset = null;
  if (!exp) return { el: h("div", { class: "empty" }, `Unknown experiment “${name}”.`) };
  const saved = storage.get(`potato.params.${name}`, {});
  const form = buildForm(exp, { ...saved, ...(preset || {}) });
  const launch = async (useDefaults) => {
    const params = useDefaults ? {} : form.values();
    if (!useDefaults) storage.set(`potato.params.${name}`, params);
    try {
      const run = await api("POST", "/api/runs", { experiment: name, params });
      store.runs.set(run.id, run);
      renderTabs();
      location.hash = `#/run/${run.id}`;
    } catch (err) { toast(err.message, true); }
  };
  const running = [...store.runs.values()].filter((r) => r.experiment === name && r.status === "running");
  const el = h("div", { class: "launch" },
    h("div", { class: "box" },
      h("div", { class: "tags", style: "margin-bottom:8px" }, h("span", { class: "tag cat" }, exp.category), exp.tags.map((t) => h("span", { class: "tag" }, t))),
      h("h2", {}, exp.title),
      h("p", { class: "desc" }, exp.description),
      h("p", { class: "muted mono", style: "font-size:12px" }, `python -m potato run ${name}`),
      running.length ? h("p", {}, "Already running: ", running.map((r) => h("a", { href: `#/run/${r.id}`, style: "margin-right:8px" }, `#${r.id}`))) : null,
      exp.source !== "builtin" ? h("p", { class: "muted", style: "font-size:12px" }, `plugin: ${exp.source}`) : null),
    h("div", { class: "box" },
      h("h4", {}, "Parameters"),
      exp.params.length ? form.el : h("p", { class: "muted" }, "No parameters."),
      h("div", { class: "actions", style: "margin-top:16px" },
        h("button", { class: "btn", onclick: () => launch(false) }, "▶ Launch"),
        h("button", { class: "btn secondary", onclick: () => { form.set(Object.fromEntries(exp.params.map((p) => [p.name, p.default]))); } }, "Reset"),
        h("button", { class: "btn secondary", onclick: () => launch(true) }, "Launch defaults"))));
  return { el };
}

function runView(id) {
  const run = store.runs.get(id);
  if (!run) return { el: h("div", { class: "empty" }, "This run is gone.") };
  const exp = store.byName[run.experiment];
  const comps = new Map();
  const panels = h("div", { class: "panels" });
  const status = h("span", { class: "status" });
  const dot = h("span", { class: "dot" });
  const elapsed = h("span", { class: "muted mono" });
  const progress = h("div", { class: "progress hidden" }, h("div", { style: "width:0" }));
  const progressLabel = h("span", { class: "muted", style: "font-size:12px" });
  const errorBox = h("div", { class: "error-box hidden" });
  const actions = h("div", { class: "actions" });
  let liveForm = null;
  const patchQueue = {};
  let patchTimer = null;
  const sendPatch = () => {
    const body = { ...patchQueue };
    for (const k of Object.keys(patchQueue)) delete patchQueue[k];
    api("PATCH", `/api/runs/${id}/params`, body).catch((err) => toast(err.message, true));
  };
  const sideTitle = h("h4", {}, "Live controls");
  const side = exp && exp.params.length ? (() => {
    liveForm = buildForm(exp, run.params, {
      liveOnly: true,
      onChange: (name, value) => {
        if (store.runs.get(id)?.status !== "running") return;
        patchQueue[name] = value;
        clearTimeout(patchTimer);
        patchTimer = setTimeout(sendPatch, 120);
      },
    });
    return h("div", { class: "box sidebox" }, sideTitle, liveForm.el);
  })() : null;

  const el = h("div", {},
    h("div", { class: "runbar" }, dot, h("h2", {}, run.title), status, elapsed, progressLabel, h("div", { class: "spacer" }), actions, progress),
    errorBox,
    h("div", { class: "runbody" + (side ? "" : " no-side") }, panels, side));

  const mountPanel = (slot, p) => {
    let comp;
    if (p.kind === "series") comp = new LineChart();
    else if (p.kind === "bars") comp = new BarChart();
    else if (p.kind === "image") comp = new ImagePanel(id);
    else if (p.kind === "stats") comp = new StatsPanel();
    else if (p.kind === "log") comp = new LogPanel();
    else return null;
    const title = h("h3", {});
    const panel = h("div", { class: "panel" + (p.kind === "image" || p.kind === "log" ? " full" : ""), "data-order": KIND_ORDER[p.kind] ?? 5 },
      h("div", { class: "panel-head" }, title, comp.tools ? comp.tools() : null), comp.el);
    comp.titleEl = title;
    comp.panel = panel;
    const order = KIND_ORDER[p.kind] ?? 5;
    const after = [...panels.children].find((c) => +c.dataset.order > order);
    panels.insertBefore(panel, after || null);
    comps.set(slot, comp);
    return comp;
  };

  const onPanel = (slot, p) => {
    const comp = comps.get(slot) || mountPanel(slot, p);
    if (!comp) return;
    comp.titleEl.textContent = p.kind === "log" ? "Log" : (p.title || p.key) + (p.unit && p.kind === "series" ? ` (${p.unit})` : "");
    comp.update(p);
  };

  const onProgress = (item) => {
    progress.classList.remove("hidden");
    progress.firstChild.style.width = `${(item.value * 100).toFixed(1)}%`;
    progressLabel.textContent = item.label ? `${Math.round(item.value * 100)}% · ${item.label}` : `${Math.round(item.value * 100)}%`;
  };

  const onRun = (r) => {
    dot.className = "dot " + r.status;
    status.textContent = r.status;
    status.style.color = r.status === "error" ? "var(--bad)" : "";
    elapsed.textContent = duration(r);
    errorBox.classList.toggle("hidden", !r.error);
    errorBox.textContent = r.error || "";
    const active = r.status === "running" || r.status === "queued";
    fill(actions,
      active ? h("button", { class: "btn danger", onclick: () => api("POST", `/api/runs/${id}/stop`).catch((e) => toast(e.message, true)) }, "■ Stop") : null,
      exp ? h("button", { class: "btn secondary", onclick: () => relaunch(r) }, "↻ Relaunch") : null,
      exp ? h("button", { class: "btn secondary", onclick: () => { store.pendingPreset = { name: r.experiment, params: r.params }; location.hash = `#/exp/${r.experiment}`; } }, "✎ Edit params") : null,
      r.result_file ? h("button", { class: "btn secondary", onclick: () => (location.hash = "#/results") }, "📊 Result") : null);
    sideTitle.textContent = active ? "Live controls" : "Parameters used";
    if (liveForm) liveForm.set(r.params);
  };

  const rebuild = () => {
    fill(panels);
    comps.clear();
    const rd = runData(id);
    for (const [slot, p] of rd.panels) onPanel(slot, p);
    if (rd.progress) onProgress(rd.progress);
    if (!rd.panels.size) panels.append(h("div", { class: "empty", "data-order": 99 }, "Waiting for the first output…"));
  };

  const timer = setInterval(() => { const r = store.runs.get(id); if (r) elapsed.textContent = duration(r); }, 1000);
  onRun(run);
  rebuild();
  return {
    el, runId: id, onPanel: (slot, p) => { panels.querySelector(".empty")?.remove(); onPanel(slot, p); }, onProgress, onRun, rebuild,
    draw() { for (const c of comps.values()) if (c.dirty && c.draw) { c.dirty = false; c.draw(); } },
    redrawAll() { for (const c of comps.values()) if (c.draw) c.dirty = true; },
    destroy() { clearInterval(timer); },
  };
}

async function relaunch(r) {
  try {
    const run = await api("POST", "/api/runs", { experiment: r.experiment, params: r.params });
    store.runs.set(run.id, run);
    renderTabs();
    location.hash = `#/run/${run.id}`;
  } catch (err) { toast(err.message, true); }
}

function headline(record) {
  const r = record.result || {};
  if (r.score != null) return `🥔 ${Math.round(r.score)}`;
  if (r.best_tflops != null) return `${fmt(r.best_tflops)} TFLOPS best`;
  if (r.peak_tflops) return `${fmt(r.peak_tflops)} TFLOPS peak`;
  const nums = Object.entries(r).filter(([, v]) => typeof v === "number").slice(0, 2);
  return nums.map(([k, v]) => `${k}: ${fmt(v)}`).join(" · ") || "–";
}

function resultsView() {
  const body = h("div", {}, h("div", { class: "empty" }, "Loading…"));
  const el = h("div", {},
    h("div", { class: "hero" }, h("div", {}, h("h1", {}, "Results"),
      h("p", {}, "Every benchmark and finished run with a summary is saved as JSON under ", h("code", {}, "./results"), ". Compare machines, drivers and settings over time."))),
    body);
  api("GET", "/api/results").then((records) => {
    if (!records.length) {
      fill(body, h("div", { class: "empty" }, "No results yet. Run a benchmark or the Potato Score to start a leaderboard."));
      return;
    }
    const scores = records.filter((r) => r.experiment === "potato_score" && r.result?.score).sort((a, b) => b.result.score - a.result.score).slice(0, 10);
    const best = scores.length ? scores[0].result.score : 1;
    const filter = h("select", {}, h("option", { value: "" }, "all experiments"),
      [...new Set(records.map((r) => r.experiment))].sort().map((n) => h("option", { value: n }, n)));
    const tbody = h("tbody");
    const renderRows = () => {
      fill(tbody);
      for (const rec of records.filter((r) => !filter.value || r.experiment === filter.value)) {
        const detail = h("tr", { class: "hidden" }, h("td", { colspan: 5 },
          h("div", { class: "actions", style: "margin-bottom:8px" },
            store.byName[rec.experiment] ? h("button", { class: "btn secondary", onclick: () => relaunch(rec) }, "↻ Run again with these params") : null),
          h("pre", { class: "mono" }, JSON.stringify(rec, null, 2))));
        tbody.append(
          h("tr", { class: "result-row", onclick: () => detail.classList.toggle("hidden") },
            h("td", { class: "mono" }, new Date(rec.started * 1000).toLocaleString()),
            h("td", {}, rec.title || rec.experiment),
            h("td", {}, headline(rec)),
            h("td", { class: "muted" }, rec.device?.name || ""),
            h("td", { class: "muted mono" }, `${fmt(rec.duration_s)} s`)),
          detail);
      }
    };
    filter.addEventListener("change", renderRows);
    renderRows();
    fill(body,
      scores.length ? h("div", { class: "box", style: "margin-bottom:16px" }, h("h4", {}, "Potato Score leaderboard"),
        scores.map((r, i) => h("div", { class: "lb-row" },
          h("b", {}, ["🥇", "🥈", "🥉"][i] || `#${i + 1}`),
          h("span", { class: "muted", title: new Date(r.started * 1000).toLocaleString() }, r.device?.name || "?"),
          h("div", { class: "lb-bar", style: `width:${Math.max(2, (r.result.score / best) * 100)}%` }),
          h("b", { class: "mono" }, Math.round(r.result.score))))) : null,
      h("div", { class: "box" }, h("div", { class: "row", style: "margin-bottom:8px" }, h("h4", { style: "margin:0;flex:1" }, `${records.length} saved result${records.length === 1 ? "" : "s"}`), filter),
        h("div", { style: "overflow-x:auto" }, h("table", {}, h("thead", {}, h("tr", {}, ["When", "Experiment", "Headline", "Device", "Duration"].map((t) => h("th", {}, t)))), tbody))));
  }).catch((err) => fill(body, h("div", { class: "empty" }, err.message)));
  return { el };
}

// ---------------------------------------------------------------- chrome: catalog + tabs
function renderCatalog() {
  const q = $("#search").value.trim().toLowerCase();
  const counts = {};
  for (const r of store.runs.values()) if (r.status === "running") counts[r.experiment] = (counts[r.experiment] || 0) + 1;
  const cats = {};
  for (const e of store.experiments) {
    const hay = `${e.name} ${e.title} ${e.category} ${e.tags.join(" ")} ${e.description}`.toLowerCase();
    if (!q || hay.includes(q)) (cats[e.category] ||= []).push(e);
  }
  const current = store.route.page === "exp" ? store.route.id : store.runs.get(store.route.id)?.experiment;
  fill($("#catalog"), ...Object.keys(cats).sort().flatMap((cat) => [
    h("div", { class: "cat-title" }, cat),
    ...cats[cat].map((e) => h("div", {
      class: "exp-item" + (e.name === current ? " active" : ""),
      onclick: () => (location.hash = `#/exp/${e.name}`),
      title: e.description,
    }, e.title, counts[e.name] ? h("span", { class: "count" }, `● ${counts[e.name]}`) : null)),
  ]), ...(Object.keys(cats).length ? [] : [h("div", { class: "empty" }, "Nothing matches.")]));
}

function renderTabs() {
  const runs = [...store.runs.values()].sort((a, b) => a.created - b.created);
  const r = store.route;
  fill($("#tabs"),
    h("div", { class: "tab" + (r.page === "home" || r.page === "exp" ? " active" : ""), onclick: () => (location.hash = "#/") }, "🚀 Launch pad"),
    ...runs.map((run) => h("div", {
      class: "tab" + (r.page === "run" && r.id === run.id ? " active" : ""),
      onclick: () => (location.hash = `#/run/${run.id}`),
      title: `${run.title} · ${run.status}`,
    }, h("span", { class: "dot " + run.status }), h("span", { class: "t" }, run.title),
      h("span", {
        class: "x", title: run.status === "running" ? "stop & close" : "close",
        onclick: (e) => { e.stopPropagation(); api("DELETE", `/api/runs/${run.id}`).catch((err) => toast(err.message, true)); },
      }, "×"))),
    r.page === "results" ? h("div", { class: "tab active" }, "📊 Results") : null);
  $("#tabs .tab.active")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

// ---------------------------------------------------------------- routing
function route() {
  if (!store.info) return;
  const parts = location.hash.replace(/^#\/?/, "").split("/");
  const [page, id] = [parts[0] || "home", decodeURIComponent(parts[1] || "")];
  const prev = store.route;
  store.route = { page, id };
  const same = view && prev.page === page && prev.id === id && page !== "home";
  if (!same) {
    if (page === "exp") mount(experimentView(id));
    else if (page === "run") mount(runView(id));
    else if (page === "results") mount(resultsView());
    else { store.route = { page: "home" }; mount(homeView()); }
  }
  sendFocus();
  renderTabs();
  renderCatalog();
}

function frame() {
  telemetry.draw();
  if (view && view.draw) view.draw();
  requestAnimationFrame(frame);
}

// ---------------------------------------------------------------- boot
function applyTheme(t) {
  if (t) document.documentElement.dataset.theme = t;
  else delete document.documentElement.dataset.theme;
  themeCache = null;
  const dark = getComputedStyle(document.documentElement).colorScheme.includes("dark");
  $("#theme-btn").textContent = dark ? "☀" : "☾";
  if (view && view.redrawAll) view.redrawAll();
  for (const tile of telemetry.tiles.values()) tile.dirty = true;
}

window.addEventListener("hashchange", route);
window.addEventListener("resize", () => { if (view && view.redrawAll) view.redrawAll(); for (const t of telemetry.tiles.values()) t.dirty = true; });
window.matchMedia("(prefers-color-scheme: light)").addEventListener?.("change", () => applyTheme(storage.get("potato.theme", null)));
$("#search").addEventListener("input", renderCatalog);
$("#search").addEventListener("keydown", (e) => {
  if (e.key === "Enter") { const first = $("#catalog .exp-item"); if (first) first.click(); }
});
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); $("#search").focus(); }
  if (e.key === "Escape") document.body.classList.remove("menu-open");
});
$("#brand").addEventListener("click", () => (location.hash = "#/"));
$("#results-btn").addEventListener("click", () => (location.hash = "#/results"));
$("#menu-btn").addEventListener("click", () => document.body.classList.toggle("menu-open"));
$("#theme-btn").addEventListener("click", () => {
  const dark = getComputedStyle(document.documentElement).colorScheme.includes("dark");
  const next = dark ? "light" : "dark";
  storage.set("potato.theme", next);
  applyTheme(next);
});
applyTheme(storage.get("potato.theme", null));
connect();
requestAnimationFrame(frame);

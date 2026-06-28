const $ = (s) => document.querySelector(s);
const fmt = (n) => Math.round(n || 0).toLocaleString();

const STEP_META = {
  plan: { n: 1, title: "Plan", who: "Qwen3 32B Master — research questions & strategy" },
  map: { n: 2, title: "Map", who: "Llama 8B + Qwen3 8B — one structured card per paper" },
  analyze: { n: 3, title: "Analyze", who: "Master taxonomy → 8 analysts + deep-dives → grounding → revision" },
  synthesize: { n: 4, title: "Synthesize", who: "Qwen3 32B Master — final report" },
};

const state = {
  running: false, replaying: false, agents: new Map(), rows: new Map(), endpoints: {}, devices: [], milestones: [],
  tin: 0, tout: 0, active: 0, wh: 0, whDyn: 0, watts: 0,
  series: [], phaseMarks: [], currentStep: null,
  papers: 0, themes: 0, findings: 0,
  t0: 0, replayClock: 0, raf: null, monitorTimer: null, needScroll: false,
  gpuWatts: 5600, furiosaWatts: 1200, currentRunId: null,
};

const el = {
  modeBadge: $("#mode-badge"), dbStatus: $("#db-status"), decodingStatus: $("#decoding-status"),
  status: $("#status"), runId: $("#run-id"),
  topic: $("#topic"), maxPapers: $("#max-papers"), run: $("#run"),
  runHistory: $("#run-history"), replayRun: $("#replay-run"),
  resource: $("#resource"), resourceHint: $("#resource-hint"), steps: $("#steps"), productStep: $("#product-step"),
  resultBody: $("#result-body"),
  statPapers: $("#stat-papers"), statThemes: $("#stat-themes"), statFindings: $("#stat-findings"), statGate: $("#stat-gate"),
  secThemes: $("#sec-themes"), themes: $("#themes"), themesN: $("#themes-n"),
  stream: $("#stream"),
  cTokens: $("#chart-tokens"), cActive: $("#chart-active"), cPower: $("#chart-power"),
  tokIn: $("#tok-in"), tokOut: $("#tok-out"), dlReport: $("#dl-report"),
  pwrWh: $("#pwr-wh"), pwrDynWh: $("#pwr-dyn-wh"),
};

init();
async function init() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    state.gpuWatts = cfg.power.gpuWatts; state.furiosaWatts = cfg.power.furiosaWatts;
    state.milestones = cfg.milestones || Object.keys(STEP_META);
    state.endpoints = cfg.endpoints || {};
    setMode(cfg.mode);
    setDeviceHint(cfg.deviceSummary);
    renderConfig(cfg);
    el.maxPapers.value = cfg.maxPapers;
    buildSteps();
    renderResource();
  } catch (e) { state.milestones = Object.keys(STEP_META); buildSteps(); }
  el.run.addEventListener("click", run);
  el.replayRun.addEventListener("click", replaySelectedRun);
  el.dlReport.addEventListener("click", downloadReport);
  await loadRuns();
  drawAll();
  state.monitorTimer = setInterval(pollMonitor, 3000);
  pollMonitor();
  window.addEventListener("resize", drawAll);
}

function setMode(mode) {
  el.modeBadge.textContent = mode === "mock" ? "Mock" : "Live";
  el.modeBadge.className = "live-badge" + (mode === "mock" ? " mock" : "");
}
function setDeviceHint(summary) {
  if (!summary || !el.resourceHint) return;
  const label = summary.shortLabel || (summary.deviceCount ? `${summary.deviceCount}× ${summary.label || "device"}` : "accelerators");
  el.resourceHint.textContent = `${label} · power`;
}
function renderConfig(cfg) {
  const db = cfg.db || {}; const dec = cfg.decoding || {};
  el.dbStatus.textContent = db.present
    ? `DB ${db.source} · ${db.count}p · ${db.fingerprint || ""}` : "DB missing";
  el.decodingStatus.textContent = `greedy t=${dec.temperature} top_p=${dec.top_p} seed=${dec.seed}`;
}

/* ---------------- milestone steps ---------------- */
function buildSteps() {
  el.steps.innerHTML = state.milestones.map((k) => {
    const m = STEP_META[k] || { n: "", title: k, who: "" };
    return `<div class="step" data-k="${k}">
      <div class="s-n">Step ${m.n}</div>
      <div class="s-t">${m.title}</div>
      <div class="s-w" data-who>${m.who}</div>
      <span class="s-stamp"></span>
    </div>`;
  }).join("");
}
function updateStepCounts() { /* descriptions are static; live counts live in the stream */ }
function setStepActive(key) {
  state.currentStep = key;
  el.steps.querySelectorAll(".step").forEach((s) => {
    if (s.dataset.k === key) s.classList.add("active");
  });
  const m = STEP_META[key];
  if (m) el.productStep.textContent = `Step ${m.n} · ${m.title}`;
  const hint = el.resultBody.querySelector(".result-hint");
  if (hint) hint.remove();
}
function stampStep(d) {
  const s = el.steps.querySelector(`[data-k="${d.key}"]`);
  if (!s) return;
  s.classList.remove("active"); s.classList.add("done");
  s.querySelector(".s-stamp").textContent =
    `${fmt(d.deltaTokensTotal || 0)} tok · ${Number(d.deltaEnergyWh || 0).toFixed(2)} Wh`;
  state.phaseMarks.push({ t: nowT(), cumTok: state.tin + state.tout,
    label: `P${STEP_META[d.key]?.n || ""}` });
}

/* ---------------- result rendering ---------------- */
function show(sec) { if (sec) sec.hidden = false; }

const ROLE_FALLBACK = (id) => {
  if (id === "master") return "Master · Orchestrator";
  if (id === "ingest") return "Fetcher · Ingest";
  if (id === "synth") return "Master · Report writer";
  if (id === "taxonomy") return "Master · Taxonomy";
  if (id === "grounding") return "Grounding critic";
  if (id.startsWith("map-")) return "Worker · Card " + id.slice(4);
  if (id.startsWith("an-")) return "Analyst";
  if (id.startsWith("dd-")) return "Deep-dive";
  return id;
};
function roleLabel(id) {
  const a = state.agents.get(id);
  if (a && (a.role || a.label)) return a.role || a.label;
  return ROLE_FALLBACK(id);
}
function tailText(s, n) {
  const t = (s || "").replace(/\s+/g, " ").trim();
  return t.length > n ? "…" + t.slice(-n) : t;
}
function ensureRow(id) {
  let row = state.rows.get(id);
  if (!row) {
    const wrap = document.createElement("div"); wrap.className = "ag-row";
    wrap.innerHTML = `<div class="ag-role"><span class="ag-dot"></span><span class="ag-name"></span></div><div class="ag-line"></div>`;
    el.stream.appendChild(wrap);
    row = { wrap, name: wrap.querySelector(".ag-name"), line: wrap.querySelector(".ag-line") };
    row.name.textContent = roleLabel(id);
    state.rows.set(id, row);
    state.needScroll = true;
  }
  return row;
}
function updateRow(id) {
  const a = state.agents.get(id); const row = ensureRow(id);
  row.name.textContent = roleLabel(id);
  row.line.textContent = tailText(a ? a.content : "", 180);
}
function setRowState(id, status) {
  const row = ensureRow(id);
  row.wrap.classList.toggle("streaming", status === "streaming");
  row.wrap.classList.toggle("done", status === "done");
}
function renderThemes(clusters) {
  state.themes = clusters.length; el.statThemes.textContent = fmt(state.themes);
  show(el.secThemes); el.themesN.textContent = `(${clusters.length})`;
  el.themes.innerHTML = clusters.map((c) =>
    `<span class="theme-chip"><b>${esc(c.label)}</b><em>${(c.paperIds || []).length}</em></span>`).join("");
}
function addPaper() { state.papers++; el.statPapers.textContent = fmt(state.papers); }
function addFinding() { state.findings++; el.statFindings.textContent = fmt(state.findings); }
function renderGate(g) {
  el.statGate.textContent = g.pass ? "PASS" : "RE-RUN";
  el.statGate.className = "stat-v gate " + (g.pass ? "pass" : "fail");
  el.statGate.title = `coverage ${g.coverage} · grounded ${g.groundedRate} · ${g.citedPapers} papers cited · ${g.reason}`;
}
function setReportAvailable(id, ready) {
  state.currentRunId = id || null;
  el.dlReport.disabled = !(ready && id);
}
function downloadReport() {
  if (!state.currentRunId) return;
  const a = document.createElement("a");
  a.href = `/api/runs/${encodeURIComponent(state.currentRunId)}/report`;
  a.download = `research-report-${state.currentRunId}.md`;
  document.body.appendChild(a); a.click(); a.remove();
}

/* ---------------- run / replay ---------------- */
async function run() {
  if (state.running) return;
  reset(); startClocks();
  el.run.disabled = true; el.replayRun.disabled = true; el.status.textContent = "Running…";
  try {
    const res = await fetch("/api/research", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: el.topic.value.trim(), maxPapers: Number(el.maxPapers.value) || 10 }),
    });
    await consumeSSE(res, onEvent);
  } catch (e) { el.status.textContent = "Error: " + e.message; }
  finally { stopClocks(); el.run.disabled = false; await loadRuns(); }
}
async function replaySelectedRun() {
  const id = el.runHistory.value;
  if (!id || state.running) return;
  reset(); state.replaying = true; state.replayClock = 0;
  el.run.disabled = true; el.replayRun.disabled = true; el.status.textContent = `Replaying ${id}`;
  try {
    const data = await (await fetch(`/api/runs/${encodeURIComponent(id)}`, { cache: "no-store" })).json();
    for (const item of data.events || []) onEvent(item.event, item.data || {});
    el.resultBody.scrollTop = 0;
    drawAll();
    setReportAvailable(id, true);
    el.status.textContent = `Replay loaded · ${id}`;
  } catch (e) { el.status.textContent = "Replay error: " + e.message; }
  finally { state.replaying = false; el.run.disabled = false; await loadRuns(); }
}

let lastSample = 0;
function startClocks() {
  state.running = true; state.t0 = Date.now(); lastSample = 0;
  state.raf = requestAnimationFrame(loop);
}
function loop(ts) {
  if (!state.running) return;
  if (!lastSample || ts - lastSample >= 120) { recordPoint(); drawAll(); lastSample = ts; }
  flushScroll();
  state.raf = requestAnimationFrame(loop);
}
function stopClocks() {
  state.running = false;
  if (state.raf) cancelAnimationFrame(state.raf);
  state.raf = null;
  recordPoint(); flushScroll(); drawAll();
}
function nowT() {
  return state.replaying ? state.replayClock : (state.t0 ? (Date.now() - state.t0) / 1000 : 0);
}
function recordPoint() {
  state.series.push({ t: nowT(), cumTok: state.tin + state.tout, active: state.active, wh: state.wh });
  if (state.series.length > 5000) state.series.shift();
}
function tick() {
  if (state.replaying) { state.replayClock += 0.4; recordPoint(); }
}
function flushScroll() {
  if (!state.needScroll) return;
  state.needScroll = false;
  el.resultBody.scrollTop = el.resultBody.scrollHeight;
}

function reset() {
  state.agents.clear(); state.rows.clear();
  state.tin = state.tout = state.active = state.wh = state.whDyn = 0;
  state.papers = state.themes = state.findings = 0;
  state.series = []; state.phaseMarks = []; state.currentStep = null;
  state.replayClock = 0; state.needScroll = false;
  el.statPapers.textContent = "0"; el.statThemes.textContent = "0"; el.statFindings.textContent = "0";
  el.statGate.textContent = "—"; el.statGate.className = "stat-v gate"; el.statGate.title = "";
  el.dlReport.disabled = true; state.currentRunId = null;
  el.themes.innerHTML = ""; el.stream.innerHTML = "";
  el.secThemes.hidden = true;
  el.productStep.textContent = "running";
  el.tokIn.textContent = "0"; el.tokOut.textContent = "0"; el.runId.textContent = "";
  updatePowerLegend();
  buildSteps(); renderResource(); drawAll();
}

async function loadRuns() {
  try {
    const data = await (await fetch("/api/runs", { cache: "no-store" })).json();
    const runs = data.runs || [];
    el.runHistory.innerHTML = runs.length
      ? runs.map((r) => `<option value="${escAttr(r.runId)}">${esc(r.runId)}</option>`).join("")
      : `<option value="">no runs</option>`;
    el.replayRun.disabled = !runs.length || state.running;
  } catch (_) { el.runHistory.innerHTML = `<option value="">—</option>`; el.replayRun.disabled = true; }
}

async function consumeSSE(res, cb) {
  const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
  while (true) {
    const { value, done } = await reader.read(); if (done) break;
    buf += dec.decode(value, { stream: true });
    const blocks = buf.split("\n\n"); buf = blocks.pop();
    for (const b of blocks) {
      let ev = "message", data = "";
      for (const line of b.split("\n")) {
        if (line.startsWith("event:")) ev = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (data) { try { cb(ev, JSON.parse(data)); } catch (_) {} }
    }
  }
}

/* ---------------- events ---------------- */
function onEvent(ev, d) {
  switch (ev) {
    case "run_start":
      setMode(d.mode); el.runId.textContent = d.runId || "";
      setReportAvailable(d.runId, false);
      el.status.textContent = `Running (${d.mode}) · ~${d.plannedAgents} agents`; break;
    case "agent_register": registerAgent(d); break;
    case "agent_status": setAgentStatus(d.id, d.status); break;
    case "agent_delta": onDelta(d.id, d.delta); break;
    case "token_usage": onTokens(d); break;
    case "milestone_start": setStepActive(d.key); break;
    case "milestone_done": stampStep(d); break;
    case "paper_found": addPaper(); break;
    case "map_progress": el.productStep.textContent = `Map · ${d.completed}/${d.total}`; break;
    case "cluster_done": renderThemes(d.clusters || []); break;
    case "analyst_done": addFinding(); break;
    case "power_sample": onPower(d); break;
    case "gate_result": renderGate(d); break;
    case "run_complete": onComplete(d); break;
    case "error": case "agent_error": el.status.textContent = "! " + (d.message || d.id || ""); break;
  }
}
function registerAgent(d) {
  state.agents.set(d.id, { ...d, status: "queued", tin: 0, tout: 0, content: "" });
  updateStepCounts();
}
function getAgent(id) {
  let a = state.agents.get(id);
  if (!a) { a = { id, status: "queued", tin: 0, tout: 0, content: "" }; state.agents.set(id, a); }
  return a;
}
function setAgentStatus(id, status) {
  const a = getAgent(id); a.status = status;
  state.active = [...state.agents.values()].filter((x) => x.status === "streaming").length;
  setRowState(id, status);
  renderResource();
}
function onDelta(id, delta) {
  const a = getAgent(id);
  a.content = (a.content + delta).slice(-600);
  updateRow(id);
}
function onTokens(d) {
  const a = state.agents.get(d.id);
  if (a) { a.tin = d.promptTokens; a.tout = d.completionTokens; }
  state.tin += d.promptTokens; state.tout += d.completionTokens;
  el.tokIn.textContent = fmt(state.tin); el.tokOut.textContent = fmt(state.tout);
  tick();
}
function onPower(d) {
  state.watts = d.watts; state.wh = d.cumWh;
  if (d.cumDynamicWh != null) state.whDyn = d.cumDynamicWh;
  updatePowerLegend();
  if (Array.isArray(d.devices) && d.devices.length) state.devices = d.devices;
  renderResource(); tick();
}
function updatePowerLegend() {
  if (el.pwrWh) el.pwrWh.textContent = `${Number(state.wh || 0).toFixed(2)} Wh`;
  if (el.pwrDynWh) el.pwrDynWh.textContent = `${Number(state.whDyn || 0).toFixed(2)} Wh`;
}
function onComplete(d) {
  el.status.textContent = `Done · ${d.paperCount} papers · ${d.elapsedSeconds}s · ${d.energyWh} Wh`;
  el.productStep.textContent = "done";
  if (d.runId) el.runId.textContent = d.runId;
  if (d.energyWh != null) state.wh = d.energyWh;
  if (d.dynamicEnergyWh != null) state.whDyn = d.dynamicEnergyWh;
  updatePowerLegend();
  setReportAvailable(d.runId || state.currentRunId, true);
  if (d.totalTokensIn != null) { el.tokIn.textContent = fmt(d.totalTokensIn); el.tokOut.textContent = fmt(d.totalTokensOut); }
}

/* ---------------- resource allocation ---------------- */
function renderResource() {
  const order = [];
  for (const k of ["main", "sub1", "sub2"]) {
    const ep = state.endpoints[k];
    if (ep) for (const d of ep.devices || []) order.push(d);
  }
  if (!order.length) for (let i = 0; i < 8; i++) order.push("npu" + i);

  const known = new Map((state.devices || []).map((x) => [x.device, x]));
  const activeByDev = new Map();
  for (const a of state.agents.values()) {
    if (a.status !== "streaming") continue;
    for (const dv of a.devices || []) activeByDev.set(dv, (activeByDev.get(dv) || 0) + 1);
  }
  el.resource.innerHTML = order.map((name) => {
    const real = known.get(name);
    const act = activeByDev.get(name) || 0;
    const power = real ? (real.powerW || 0) : Math.min(50, 34 + act * 9);
    return `<div class="npu ${act ? "hot" : ""}">
      <div class="npu-id">${esc(name)}</div>
      <div class="npu-vals"><span class="npu-p">${fmt(power)}<i>W</i></span></div>
    </div>`;
  }).join("");
}

async function pollMonitor() {
  if (state.running) return;
  try {
    const d = await (await fetch("/api/monitor", { cache: "no-store" })).json();
    if (d.summary) setDeviceHint(d.summary);
    if (d.devices && d.devices.length) { state.devices = d.devices; renderResource(); }
  } catch (_) {}
}

/* ---------------- charts ---------------- */
function drawAll() {
  drawChart(el.cTokens, (p) => p.cumTok, {
    stroke: "#ff6a45", glow: "rgba(240,80,47,.55)",
    fill: ["rgba(240,80,47,.30)", "rgba(240,80,47,0)"], marks: state.phaseMarks });
  drawChart(el.cActive, (p) => p.active, {
    stroke: "#5aa6f0", glow: "rgba(90,166,240,.5)",
    fill: ["rgba(90,166,240,.24)", "rgba(90,166,240,0)"], step: true, integer: true });
  drawChart(el.cPower, (p) => p.wh, {
    stroke: "#54d6a6", glow: "rgba(43,185,138,.5)",
    fill: ["rgba(43,185,138,.28)", "rgba(43,185,138,0)"] });
}
function fmtNum(v) {
  const a = Math.abs(v);
  if (a >= 1000) return (v / 1000).toFixed(a >= 10000 ? 0 : 1) + "k";
  if (a >= 10 || a === 0 || Number.isInteger(v)) return String(Math.round(v));
  return v.toFixed(1);
}
function drawChart(canvas, yacc, opts = {}) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 480;
  const H = canvas.clientHeight || 140; // fixed by CSS; never read back from the attribute
  const bw = Math.round(W * dpr), bh = Math.round(H * dpr);
  if (canvas.width !== bw) canvas.width = bw;
  if (canvas.height !== bh) canvas.height = bh;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const padL = 44, padR = 26, padT = 14, padB = 26;
  const x0 = padL, y0 = H - padB, x1 = W - padR, y1 = padT;
  const yfmt = opts.yfmt || fmtNum;

  const pts = state.series;
  const maxT = pts.length ? Math.max(pts[pts.length - 1].t, 1) : 1;
  let maxY = 0; for (const p of pts) maxY = Math.max(maxY, yacc(p));
  maxY = maxY > 0 ? maxY * 1.18 : 1;
  const X = (t) => x0 + (t / maxT) * (x1 - x0);
  const Y = (v) => y0 - (v / maxY) * (y0 - y1);

  // horizontal grid + y-axis tick labels
  ctx.font = "10px ui-monospace,Menlo,monospace";
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let g = 0; g <= 3; g++) {
    const yy = y0 - (g / 3) * (y0 - y1);
    ctx.strokeStyle = "rgba(255,255,255,.06)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(x0, yy); ctx.lineTo(x1, yy); ctx.stroke();
    ctx.fillStyle = "#80838f"; ctx.fillText(yfmt(maxY * g / 3), x0 - 7, yy);
  }
  // base axes
  ctx.strokeStyle = "rgba(255,255,255,.18)"; ctx.lineWidth = 1.25;
  ctx.beginPath(); ctx.moveTo(x0, y1 - 2); ctx.lineTo(x0, y0); ctx.lineTo(x1, y0); ctx.stroke();

  // x-axis tick marks + labels
  ctx.textBaseline = "top"; ctx.fillStyle = "#80838f";
  for (let g = 0; g <= 4; g++) {
    const xx = x0 + (g / 4) * (x1 - x0);
    ctx.strokeStyle = "rgba(255,255,255,.18)"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(xx, y0); ctx.lineTo(xx, y0 + 3); ctx.stroke();
    ctx.textAlign = g === 0 ? "left" : g === 4 ? "right" : "center";
    ctx.fillText(fmtNum(maxT * g / 4), xx, y0 + 5);
  }

  if (pts.length < 2) return;

  const linePath = (close) => {
    ctx.beginPath();
    pts.forEach((p, i) => {
      const xx = X(p.t), yy = Y(yacc(p));
      if (i === 0) ctx.moveTo(xx, yy);
      else if (opts.step) { ctx.lineTo(xx, Y(yacc(pts[i - 1]))); ctx.lineTo(xx, yy); }
      else ctx.lineTo(xx, yy);
    });
    if (close) { ctx.lineTo(X(pts[pts.length - 1].t), Y(0)); ctx.lineTo(X(pts[0].t), Y(0)); ctx.closePath(); }
  };

  // area fill
  if (opts.fill) {
    const grad = ctx.createLinearGradient(0, y1, 0, y0);
    grad.addColorStop(0, opts.fill[0]); grad.addColorStop(1, opts.fill[1]);
    linePath(true); ctx.fillStyle = grad; ctx.fill();
  }
  // glow line
  ctx.save();
  ctx.shadowColor = opts.glow || "transparent"; ctx.shadowBlur = 10;
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  linePath(false); ctx.strokeStyle = opts.stroke || "#f2f2f3"; ctx.lineWidth = 2.2; ctx.stroke();
  ctx.restore();

  // leading point
  const last = pts[pts.length - 1];
  const lx = X(last.t), ly = Y(yacc(last));
  ctx.beginPath(); ctx.arc(lx, ly, 6.5, 0, 7); ctx.fillStyle = (opts.glow || "rgba(255,255,255,.3)"); ctx.fill();
  ctx.beginPath(); ctx.arc(lx, ly, 3, 0, 7); ctx.fillStyle = opts.stroke || "#fff"; ctx.fill();

  // phase markers
  if (opts.marks) {
    ctx.font = "10px ui-monospace,Menlo,monospace";
    for (const m of opts.marks) {
      const xx = X(m.t), yy = Y(m.cumTok);
      ctx.strokeStyle = "rgba(255,255,255,.12)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(xx, y0); ctx.lineTo(xx, yy); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = "#ff6a45"; ctx.beginPath(); ctx.arc(xx, yy, 3, 0, 7); ctx.fill();
      ctx.fillStyle = "#9a9aa2"; ctx.textAlign = "center"; ctx.fillText(m.label, xx, yy - 8);
    }
  }
}

/* ---------------- utils ---------------- */
function cssId(id) { return id.replace(/[^a-zA-Z0-9_-]/g, "_"); }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function escAttr(s) { return esc(s).replace(/'/g, "&#39;"); }

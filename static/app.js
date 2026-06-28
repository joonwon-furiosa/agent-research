const $ = (s) => document.querySelector(s);
const fmt = (n) => Math.round(n || 0).toLocaleString();

const STEP_META = {
  plan: { n: 1, title: "Plan", who: "Main agent" },
  ingest: { n: 2, title: "Ingest", who: "Qwen agent" },
  map: { n: 3, title: "Map", who: "map agents" },
  analyze: { n: 4, title: "Analyze", who: "analyst agents" },
  synthesize: { n: 5, title: "Synthesize", who: "Main agent" },
};
const STEP_GROUPS = {
  plan: ["master"], ingest: ["ingest"], map: ["map"],
  analyze: ["analyst", "deepdive", "grounding"], synthesize: ["synthesis"],
};

const state = {
  running: false, agents: new Map(), endpoints: {}, devices: [], milestones: [],
  tin: 0, tout: 0, active: 0, wh: 0, watts: 0,
  series: [], phaseMarks: [], currentStep: null,
  t0: 0, sampler: null, timer: null, monitorTimer: null,
  gpuWatts: 5600, furiosaWatts: 1200,
};

const el = {
  modeBadge: $("#mode-badge"), dbStatus: $("#db-status"), decodingStatus: $("#decoding-status"),
  status: $("#status"), runId: $("#run-id"),
  topic: $("#topic"), maxPapers: $("#max-papers"), run: $("#run"),
  runHistory: $("#run-history"), replayRun: $("#replay-run"),
  resource: $("#resource"), steps: $("#steps"),
  productStep: $("#product-step"), productBody: $("#product-body"),
  cTokens: $("#chart-tokens"), cActive: $("#chart-active"), cPower: $("#chart-power"),
  tokIn: $("#tok-in"), tokOut: $("#tok-out"),
};

init();
async function init() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    state.gpuWatts = cfg.power.gpuWatts; state.furiosaWatts = cfg.power.furiosaWatts;
    state.milestones = cfg.milestones || Object.keys(STEP_META);
    state.endpoints = cfg.endpoints || {};
    setMode(cfg.mode);
    renderConfig(cfg);
    el.maxPapers.value = cfg.maxPapers;
    buildSteps();
    renderResource();
  } catch (e) { state.milestones = Object.keys(STEP_META); buildSteps(); }
  el.run.addEventListener("click", run);
  el.replayRun.addEventListener("click", replaySelectedRun);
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
function updateStepCounts() {
  const cnt = (groups) => [...state.agents.values()].filter((a) => groups.includes(a.group)).length;
  setWho("map", `${cnt(["map"])} agents`);
  setWho("analyze", `${cnt(["analyst", "deepdive", "grounding"])} agents`);
}
function setWho(key, text) {
  const s = el.steps.querySelector(`[data-k="${key}"] [data-who]`);
  if (s) s.textContent = text;
}
function setStepActive(key) {
  state.currentStep = key;
  el.steps.querySelectorAll(".step").forEach((s) => {
    if (s.dataset.k === key) s.classList.add("active");
  });
  const m = STEP_META[key];
  if (m) el.productStep.textContent = `Step ${m.n} · ${m.title}`;
  prepareProductForStep(key);
}
function stampStep(d) {
  const s = el.steps.querySelector(`[data-k="${d.key}"]`);
  if (!s) return;
  s.classList.remove("active"); s.classList.add("done");
  s.querySelector(".s-stamp").textContent =
    `${fmt(d.deltaTokensTotal || 0)} tok · ${Number(d.deltaEnergyWh || 0).toFixed(2)} Wh`;
  state.phaseMarks.push({ t: (Date.now() - state.t0) / 1000, cumTok: state.tin + state.tout,
    label: `Phase ${STEP_META[d.key]?.n || ""}` });
}

/* ---------------- product box ---------------- */
function prepareProductForStep(key) {
  el.productBody.innerHTML = "";
  if (key === "synthesize") {
    const r = document.createElement("div"); r.className = "report-md"; r.id = "report-md";
    el.productBody.appendChild(r);
  }
}
function productUpsertAgent(id) {
  const a = state.agents.get(id); if (!a) return;
  const groups = STEP_GROUPS[state.currentStep] || [];
  if (!groups.includes(a.group)) return;
  let row = document.getElementById(`prod-${cssId(id)}`);
  if (!row) {
    row = document.createElement("div"); row.className = "prod-row"; row.id = `prod-${cssId(id)}`;
    row.innerHTML = `<div class="ph"></div><div class="pt"></div>`;
    el.productBody.appendChild(row);
  }
  row.querySelector(".ph").textContent = `${id} · ${a.role}`;
  row.querySelector(".pt").textContent = (a.content || "").trim();
  el.productBody.scrollTop = el.productBody.scrollHeight;
}
function productAddPaper(p) {
  if (state.currentStep !== "ingest") return;
  const d = document.createElement("div"); d.className = "prod-paper";
  d.innerHTML = `<b>#${p.id}</b>${esc(p.title)} <span style="color:#5f5e5a">(${p.year || "—"})</span>`;
  el.productBody.appendChild(d);
  el.productBody.scrollTop = el.productBody.scrollHeight;
}
function productReport(delta) {
  let r = document.getElementById("report-md");
  if (!r) { r = document.createElement("div"); r.className = "report-md"; r.id = "report-md"; el.productBody.appendChild(r); }
  r.textContent += delta;
  el.productBody.scrollTop = el.productBody.scrollHeight;
}

/* ---------------- run / replay ---------------- */
async function run() {
  if (state.running) return;
  reset(); startClocks();
  el.run.disabled = true; el.status.textContent = "Running…";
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
  reset(); state.running = true; state.t0 = Date.now();
  el.run.disabled = true; el.replayRun.disabled = true; el.status.textContent = `Replaying ${id}`;
  try {
    const data = await (await fetch(`/api/runs/${encodeURIComponent(id)}`, { cache: "no-store" })).json();
    for (const item of data.events || []) onEvent(item.event, item.data || {});
    drawAll();
    el.status.textContent = `Replay loaded · ${id}`;
  } catch (e) { el.status.textContent = "Replay error: " + e.message; }
  finally { state.running = false; el.run.disabled = false; await loadRuns(); }
}
function startClocks() {
  state.running = true; state.t0 = Date.now();
  state.sampler = setInterval(sample, 250);
}
function stopClocks() {
  state.running = false;
  clearInterval(state.sampler); state.sampler = null;
  sample(); drawAll();
}
function sample() {
  const t = (Date.now() - state.t0) / 1000;
  state.series.push({ t, cumTok: state.tin + state.tout, active: state.active, wh: state.wh });
  if (state.series.length > 2000) state.series.shift();
  drawAll();
}

function reset() {
  state.agents.clear(); state.tin = 0; state.tout = 0; state.active = 0; state.wh = 0;
  state.series = []; state.phaseMarks = []; state.currentStep = null;
  el.productBody.innerHTML = `<div class="product-hint">Running…</div>`;
  el.productStep.textContent = "idle";
  el.tokIn.textContent = "0"; el.tokOut.textContent = "0"; el.runId.textContent = "";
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
      el.status.textContent = `Running (${d.mode}) · ~${d.plannedAgents} agents`; break;
    case "agent_register": registerAgent(d); break;
    case "agent_status": setAgentStatus(d.id, d.status); break;
    case "agent_delta": onDelta(d.id, d.delta); break;
    case "token_usage": onTokens(d); break;
    case "milestone_start": setStepActive(d.key); break;
    case "milestone_done": stampStep(d); break;
    case "paper_found": productAddPaper(d); break;
    case "cluster_done": break;
    case "report_delta": productReport(d.delta); break;
    case "power_sample": onPower(d); break;
    case "gate_result": showGate(d); break;
    case "run_complete": onComplete(d); break;
    case "error": case "agent_error": el.status.textContent = "! " + (d.message || d.id || ""); break;
  }
}
function registerAgent(d) {
  state.agents.set(d.id, { ...d, status: "queued", tin: 0, tout: 0, content: "" });
  updateStepCounts();
}
function setAgentStatus(id, status) {
  const a = state.agents.get(id); if (!a) return;
  a.status = status;
  state.active = [...state.agents.values()].filter((x) => x.status === "streaming").length;
  if (status === "streaming") productUpsertAgent(id);
  renderResource();
}
function onDelta(id, delta) {
  const a = state.agents.get(id); if (!a) return;
  a.content = (a.content + delta).slice(-4000);
  if (id === "synth") return; // report handled by report_delta
  productUpsertAgent(id);
}
function onTokens(d) {
  const a = state.agents.get(d.id);
  if (a) { a.tin = d.promptTokens; a.tout = d.completionTokens; }
  state.tin += d.promptTokens; state.tout += d.completionTokens;
  el.tokIn.textContent = fmt(state.tin); el.tokOut.textContent = fmt(state.tout);
}
function onPower(d) {
  state.watts = d.watts; state.wh = d.cumWh;
  if (Array.isArray(d.devices) && d.devices.length) state.devices = d.devices;
  renderResource();
}
function showGate(g) {
  const div = document.createElement("div"); div.className = "gate-line";
  div.style.color = g.pass ? "var(--teal2)" : "var(--amber)";
  div.textContent = `Quality gate: ${g.pass ? "PASS" : "RE-RUN"} · coverage ${(g.coverage * 100).toFixed(0)}% · grounded ${(g.groundedRate * 100).toFixed(0)}%`;
  el.productBody.appendChild(div);
}
function onComplete(d) {
  el.status.textContent = `Done (${d.mode}) · ${d.agentCount} agents · ${d.paperCount} papers · ${d.elapsedSeconds}s · ${d.energyWh} Wh`;
  if (d.runId) el.runId.textContent = d.runId;
  if (d.totalTokensIn != null) { el.tokIn.textContent = fmt(d.totalTokensIn); el.tokOut.textContent = fmt(d.totalTokensOut); }
}

/* ---------------- resource allocation ---------------- */
function renderResource() {
  const order = [["main", "Main"], ["sub1", "Sub 1"], ["sub2", "Sub 2"]];
  const known = new Map((state.devices || []).map((x) => [x.device, x]));
  const activeByDev = new Map();
  for (const a of state.agents.values()) {
    if (a.status !== "streaming") continue;
    for (const dv of a.devices || []) activeByDev.set(dv, (activeByDev.get(dv) || 0) + 1);
  }
  el.resource.innerHTML = order.map(([key, tag]) => {
    const ep = state.endpoints[key]; if (!ep) return "";
    const devs = ep.devices || [];
    const span = devs.length ? `${devs[0]}~${devs[devs.length - 1].replace("npu", "")}` : "";
    const cards = devs.map((name) => {
      const real = known.get(name);
      const act = activeByDev.get(name) || 0;
      let power, temp;
      if (real) { power = real.powerW || 0; temp = real.tempC; }
      else { power = Math.min(50, 35 + act * 9); temp = Math.min(58, 33 + act * 3); }
      const pw = Math.min(100, (power / 50) * 100);
      const tp = temp != null ? Math.min(100, (temp / 80) * 100) : 0;
      return `<div class="res-card ${act ? "hot" : ""}">
        <div class="rc-top"><b>${esc(name)}</b><span class="alive">alive</span></div>
        <div class="rc-val">${fmt(power)} W</div>
        <div class="rc-sub">${temp != null ? Math.round(temp) + " °C" : "— °C"}</div>
        <div class="rc-bar pw"><i style="width:${pw}%"></i></div>
        <div class="rc-bar tp"><i style="width:${tp}%"></i></div>
      </div>`;
    }).join("");
    return `<div class="res-group">
      <div class="res-group-head"><b>${esc(ep.label)}</b><em>${esc(span)}</em></div>
      <div class="res-cards ${devs.length >= 4 ? "n4" : "n2"}">${cards}</div>
    </div>`;
  }).join("");
}

async function pollMonitor() {
  if (state.running) return;
  try {
    const d = await (await fetch("/api/monitor", { cache: "no-store" })).json();
    if (d.devices && d.devices.length) { state.devices = d.devices; renderResource(); }
  } catch (_) {}
}

/* ---------------- charts ---------------- */
function drawAll() {
  drawChart(el.cTokens, (p) => p.cumTok, { color: "#f2f2f3", marks: state.phaseMarks });
  drawChart(el.cActive, (p) => p.active, { color: "#f2f2f3", integer: true });
  drawChart(el.cPower, (p) => p.wh, { color: "#5dcaa5", area: true });
}
function drawChart(canvas, yacc, opts = {}) {
  const ctx = canvas.getContext("2d");
  const W = canvas.clientWidth || 480; canvas.width = W; const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 8, padR = 14, padT = 10, padB = 18;
  const x0 = padL, y0 = H - padB, x1 = W - padR, y1 = padT;
  // axes (white, hand-drawn style with arrowheads)
  ctx.strokeStyle = "#cfcfd4"; ctx.lineWidth = 1.5; ctx.beginPath();
  ctx.moveTo(x0, y1); ctx.lineTo(x0, y0); ctx.lineTo(x1, y0); ctx.stroke();
  ctx.fillStyle = "#cfcfd4";
  ctx.beginPath(); ctx.moveTo(x1, y0); ctx.lineTo(x1 - 6, y0 - 4); ctx.lineTo(x1 - 6, y0 + 4); ctx.fill(); // x arrow
  ctx.beginPath(); ctx.moveTo(x0, y1); ctx.lineTo(x0 - 4, y1 + 6); ctx.lineTo(x0 + 4, y1 + 6); ctx.fill(); // y arrow

  const pts = state.series;
  if (pts.length < 2) return;
  const maxT = Math.max(pts[pts.length - 1].t, 1);
  let maxY = 0; for (const p of pts) maxY = Math.max(maxY, yacc(p));
  maxY = maxY > 0 ? maxY * 1.15 : 1;
  const X = (t) => x0 + (t / maxT) * (x1 - x0);
  const Y = (v) => y0 - (v / maxY) * (y0 - y1);

  if (opts.area) {
    ctx.beginPath(); ctx.moveTo(X(pts[0].t), Y(0));
    pts.forEach((p) => ctx.lineTo(X(p.t), Y(yacc(p))));
    ctx.lineTo(X(pts[pts.length - 1].t), Y(0)); ctx.closePath();
    ctx.fillStyle = "rgba(93,202,165,0.18)"; ctx.fill();
  }
  ctx.beginPath(); pts.forEach((p, i) => { const xx = X(p.t), yy = Y(yacc(p)); i ? ctx.lineTo(xx, yy) : ctx.moveTo(xx, yy); });
  ctx.strokeStyle = opts.color || "#f2f2f3"; ctx.lineWidth = 2; ctx.stroke();

  if (opts.marks) {
    ctx.font = "10px ui-monospace,Menlo,monospace";
    for (const m of opts.marks) {
      const xx = X(m.t), yy = Y(m.cumTok);
      ctx.fillStyle = "#e8482f"; ctx.beginPath(); ctx.arc(xx, yy, 3.2, 0, 7); ctx.fill();
      ctx.fillStyle = "#9a9aa2"; ctx.textAlign = "center"; ctx.fillText(m.label, xx, yy - 7);
    }
  }
}

/* ---------------- utils ---------------- */
function cssId(id) { return id.replace(/[^a-zA-Z0-9_-]/g, "_"); }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function escAttr(s) { return esc(s).replace(/'/g, "&#39;"); }

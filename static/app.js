const $ = (s) => document.querySelector(s);
const state = {
  running: false, agents: new Map(), tin: 0, tout: 0, active: 0,
  watts: 0, wh: 0, t0: 0, timer: null, monitorTimer: null,
  gpuWatts: 5600, furiosaWatts: 1200, powerHist: [], milestones: [],
  endpoints: {}, devices: [],
};
const el = {
  topic: $("#topic"), maxPapers: $("#max-papers"), run: $("#run"), status: $("#status"),
  modeBadge: $("#mode-badge"), steps: $("#steps"),
  dbStatus: $("#db-status"), decodingStatus: $("#decoding-status"), runId: $("#run-id"),
  runHistory: $("#run-history"), replayRun: $("#replay-run"),
  watt: $("#m-watt"), wh: $("#m-wh"), tinEl: $("#m-tin"), toutEl: $("#m-tout"),
  activeEl: $("#m-active"), elapsed: $("#m-elapsed"),
  swarm: $("#swarm"), agentCount: $("#agent-count"), agentDetail: $("#agent-detail"),
  roleLanes: $("#role-lanes"), endpointLoad: $("#endpoint-load"), rngdGrid: $("#rngd-grid"),
  plan: $("#plan"), tails: $("#stream-tail"), papers: $("#papers"), paperCount: $("#paper-count"),
  mapProgress: $("#map-progress"), clusters: $("#clusters"), activity: $("#activity"),
  report: $("#report"), gate: $("#gate"), chart: $("#power-chart"),
};
const fmt = (n) => Math.round(n).toLocaleString();

init();
async function init() {
  try {
    const cfg = await (await fetch("/api/config")).json();
    state.gpuWatts = cfg.power.gpuWatts; state.furiosaWatts = cfg.power.furiosaWatts;
    state.milestones = cfg.milestones || ["plan", "ingest", "map", "analyze", "synthesize"];
    state.endpoints = cfg.endpoints || {};
    setMode(cfg.mode);
    renderConfig(cfg);
    el.maxPapers.value = cfg.maxPapers;
    buildSteps();
    renderRoleLanes();
    renderEndpointLoad();
    renderRngdGrid([]);
  } catch (e) { state.milestones = ["plan", "ingest", "map", "analyze", "synthesize"]; buildSteps(); }
  el.run.addEventListener("click", run);
  el.replayRun.addEventListener("click", replaySelectedRun);
  await loadRuns();
  drawChart();
  state.monitorTimer = setInterval(pollMonitor, 3000);
  pollMonitor();
}

function setMode(mode) {
  el.modeBadge.textContent = mode || "auto";
  el.modeBadge.className = "badge " + (mode === "live" ? "live" : mode === "mock" ? "mock" : "");
}
function buildSteps() {
  el.steps.innerHTML = state.milestones.map((m, i) =>
    `<div class="step" data-k="${m}">
      <span class="n">${i + 1} · ${m}</span>
      <span class="tok">0 tok</span>
      <span class="wh">0.00 Wh</span>
    </div>`).join("");
}

function renderConfig(cfg) {
  const db = cfg.db || {};
  const dec = cfg.decoding || {};
  const text = db.present ? `${db.source} · ${db.count} papers · text ${db.textCount}/${db.count} · ${db.fingerprint}` : "missing";
  el.dbStatus.textContent = text;
  el.decodingStatus.textContent = `greedy temp=${dec.temperature} top_p=${dec.top_p} seed=${dec.seed}`;
}

async function loadRuns() {
  try {
    const data = await (await fetch("/api/runs", { cache: "no-store" })).json();
    const runs = data.runs || [];
    el.runHistory.innerHTML = runs.length
      ? runs.map((r) => `<option value="${escAttr(r.runId)}">${esc(r.runId)} · ${esc(r.status)} · ${esc(r.topic || "")}</option>`).join("")
      : `<option value="">No saved runs</option>`;
    el.replayRun.disabled = !runs.length || state.running;
  } catch (_) {
    el.runHistory.innerHTML = `<option value="">Replay unavailable</option>`;
    el.replayRun.disabled = true;
  }
}

async function run() {
  if (state.running) return;
  reset();
  state.running = true; el.run.disabled = true; el.status.textContent = "Running…";
  state.t0 = Date.now();
  state.timer = setInterval(() => { el.elapsed.textContent = ((Date.now() - state.t0) / 1000).toFixed(1) + "s"; }, 100);
  try {
    const res = await fetch("/api/research", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: el.topic.value.trim(), maxPapers: Number(el.maxPapers.value) || 50 }),
    });
    await consumeSSE(res, onEvent);
  } catch (e) { el.status.textContent = "Error: " + e.message; }
  finally { state.running = false; el.run.disabled = false; clearInterval(state.timer); await loadRuns(); }
}

async function replaySelectedRun() {
  const id = el.runHistory.value;
  if (!id || state.running) return;
  reset();
  state.running = true; el.run.disabled = true; el.replayRun.disabled = true;
  el.status.textContent = `Replaying ${id}`;
  try {
    const data = await (await fetch(`/api/runs/${encodeURIComponent(id)}`, { cache: "no-store" })).json();
    for (const item of data.events || []) onEvent(item.event, item.data || {});
    el.status.textContent = `Replay loaded · ${id}`;
  } catch (e) {
    el.status.textContent = "Replay error: " + e.message;
  } finally {
    state.running = false; el.run.disabled = false; await loadRuns();
  }
}

function reset() {
  state.agents.clear(); state.tin = 0; state.tout = 0; state.active = 0; state.wh = 0; state.powerHist = [];
  el.swarm.innerHTML = ""; el.plan.textContent = ""; el.tails.innerHTML = ""; el.papers.innerHTML = "";
  el.clusters.innerHTML = ""; el.activity.innerHTML = ""; el.report.textContent = ""; el.gate.textContent = "";
  el.runId.textContent = "none";
  el.agentCount.textContent = "0"; el.paperCount.textContent = "0"; el.mapProgress.textContent = "0/0";
  el.tinEl.textContent = "0"; el.toutEl.textContent = "0"; el.activeEl.textContent = "0"; el.wh.textContent = "0.00 Wh";
  document.querySelectorAll(".step").forEach((s) => {
    s.className = "step";
    s.querySelector(".tok").textContent = "0 tok";
    s.querySelector(".wh").textContent = "0.00 Wh";
  });
  renderRoleLanes(); renderEndpointLoad(); renderRngdGrid(state.devices || []);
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

function onEvent(ev, d) {
  switch (ev) {
    case "run_start":
      setMode(d.mode); el.runId.textContent = d.runId || "none";
      if (d.db || d.analysis) renderConfig({ db: d.db || {}, decoding: (d.analysis || {}).decoding || {} });
      el.status.textContent = `Running (${d.mode}) · ~${d.plannedAgents} agents`;
      break;
    case "db_loaded": logAct(`db ✓ ${d.source} · ${d.count} papers · ${d.topic}`); break;
    case "agent_register": registerAgent(d); break;
    case "agent_status": setAgentStatus(d.id, d.status); break;
    case "agent_delta": onDelta(d.id, d.delta); break;
    case "token_usage": onTokens(d); break;
    case "milestone_start": setStep(d.key, "active"); break;
    case "milestone_done": stampStep(d); break;
    case "paper_found": addPaper(d); break;
    case "map_progress": el.mapProgress.textContent = `${d.completed}/${d.total}`; break;
    case "card_done": logAct(`card ✓ #${d.card.paperId} ${trunc(d.card.title, 40)}`); break;
    case "cluster_done": renderClusters(d.clusters); break;
    case "analyst_done": logAct(`analyst ✓ ${d.name}`); break;
    case "report_delta": el.report.textContent += d.delta; el.report.scrollTop = el.report.scrollHeight; break;
    case "power_sample": onPower(d); break;
    case "gate_result": showGate(d); break;
    case "run_complete": onComplete(d); break;
    case "error": case "agent_error": logAct("! " + (d.message || d.id)); break;
  }
}

function registerAgent(d) {
  const cell = document.createElement("div");
  cell.className = `cell queued g-${d.group}`;
  cell.title = `${d.id} · ${d.role}\n${d.endpointLabel || ""} · ${(d.devices || []).join(", ")}\n${d.model || ""}`;
  cell.addEventListener("mouseenter", () => showAgent(d.id));
  el.swarm.appendChild(cell);
  state.agents.set(d.id, { ...d, status: "queued", tin: 0, tout: 0, tail: "", cell });
  el.agentCount.textContent = state.agents.size;
  renderRoleLanes(); renderEndpointLoad(); renderRngdGrid(state.devices || []);
}
function setAgentStatus(id, status) {
  const a = state.agents.get(id); if (!a) return;
  a.cell.className = `cell ${status} g-${a.group}`; a.status = status;
  state.active = [...state.agents.values()].filter((x) => x.status === "streaming").length;
  el.activeEl.textContent = state.active;
  renderRoleLanes(); renderEndpointLoad(); renderRngdGrid(state.devices || []);
  if (status === "streaming" && !isMain(id)) addTail(id);
  if (status === "done" || status === "error") removeTail(id);
}
function onDelta(id, delta) {
  const a = state.agents.get(id); if (a) a.tail = (a.tail + delta).slice(-200);
  if (id === "master") { el.plan.textContent += delta; el.plan.scrollTop = el.plan.scrollHeight; }
  else if (id !== "synth") updateTail(id);
}
function onTokens(d) {
  const a = state.agents.get(d.id);
  if (a) { a.tin = d.promptTokens; a.tout = d.completionTokens; }
  state.tin += d.promptTokens; state.tout += d.completionTokens;
  el.tinEl.textContent = fmt(state.tin); el.toutEl.textContent = fmt(state.tout);
}
function isMain(id) { return id === "master" || id === "synth"; }

function addTail(id) {
  if ($(`#tail-${cssId(id)}`)) return;
  const a = state.agents.get(id);
  const row = document.createElement("div"); row.className = "tail"; row.id = `tail-${cssId(id)}`;
  row.innerHTML = `<b>${id}</b><span></span>`;
  el.tails.prepend(row);
}
function updateTail(id) {
  const row = $(`#tail-${cssId(id)}`); const a = state.agents.get(id);
  if (row && a) row.querySelector("span").textContent = a.tail.replace(/\s+/g, " ").slice(-90);
}
function removeTail(id) { const r = $(`#tail-${cssId(id)}`); if (r) setTimeout(() => r.remove(), 400); }
function cssId(id) { return id.replace(/[^a-zA-Z0-9_-]/g, "_"); }

function showAgent(id) {
  const a = state.agents.get(id); if (!a) return;
  el.agentDetail.textContent = `${a.id} · ${a.role} · ${a.status} · ${a.endpointLabel || "system"} · ${(a.devices || []).join(",") || "no rngd"} · in ${a.tin} / out ${a.tout}${a.model ? " · " + a.model : ""}`;
}
function setStep(key, cls) { const s = el.steps.querySelector(`[data-k="${key}"]`); if (s) s.classList.add(cls); }
function stampStep(d) {
  const s = el.steps.querySelector(`[data-k="${d.key}"]`);
  if (s) {
    s.classList.remove("active"); s.classList.add("done");
    s.querySelector(".tok").textContent = `${fmt(d.deltaTokensTotal || 0)} tok`;
    s.querySelector(".wh").textContent = `${Number(d.deltaEnergyWh || 0).toFixed(2)} Wh`;
  }
}
function addPaper(p) {
  const li = document.createElement("li");
  li.innerHTML = `<b>#${p.id}</b>${esc(p.title)} <span style="color:#5f5e5a">(${p.year || "—"})</span>`;
  el.papers.appendChild(li);
  el.paperCount.textContent = el.papers.children.length;
}
function renderClusters(cs) {
  el.clusters.innerHTML = (cs || []).map((c) => `<div class="cluster"><b>${esc(c.label)}</b> · ${c.paperIds.length}</div>`).join("");
}
function logAct(text) {
  const div = document.createElement("div"); div.textContent = text;
  el.activity.prepend(div);
  while (el.activity.children.length > 60) el.activity.lastChild.remove();
}
function showGate(g) {
  el.gate.textContent = `${g.pass ? "PASS" : "RE-RUN"} · cov ${(g.coverage * 100).toFixed(0)}% · grounded ${(g.groundedRate * 100).toFixed(0)}%`;
  el.gate.style.color = g.pass ? "var(--teal2)" : "var(--amber)";
}
function onComplete(d) {
  el.status.textContent = `Done (${d.mode}) · ${d.agentCount} agents · ${d.paperCount} papers · ${d.elapsedSeconds}s · ${d.energyWh} Wh`;
  if (d.runId) el.runId.textContent = d.runId;
  el.tinEl.textContent = fmt(d.totalTokensIn); el.toutEl.textContent = fmt(d.totalTokensOut);
  if (d.artifacts) logAct(`artifacts ✓ ${d.artifacts.events} · ${d.artifacts.report}`);
}

function onPower(d) {
  state.watts = d.watts; state.wh = d.cumWh;
  if (Array.isArray(d.devices)) state.devices = d.devices;
  el.watt.textContent = `${fmt(d.watts)} W`; el.wh.textContent = `${d.cumWh.toFixed(2)} Wh`;
  state.powerHist.push(d.watts); if (state.powerHist.length > 120) state.powerHist.shift();
  renderRngdGrid(state.devices || []);
  drawChart();
}
async function pollMonitor() {
  if (state.running) return;
  try {
    const d = await (await fetch("/api/monitor", { cache: "no-store" })).json();
    const w = (d.summary && d.summary.totalPowerW) || 0;
    state.devices = d.devices || state.devices || [];
    el.watt.textContent = `${fmt(w)} W`;
    renderRngdGrid(state.devices);
    if (w > 0) { state.powerHist.push(w); if (state.powerHist.length > 120) state.powerHist.shift(); drawChart(); }
  } catch (_) {}
}

function renderRoleLanes() {
  const groups = [
    ["master", "Master"],
    ["ingest", "Ingest"],
    ["map", "Map extractors"],
    ["analyst", "Analysts"],
    ["deepdive", "Deep dives"],
    ["grounding", "Grounding"],
    ["synthesis", "Synthesis"],
  ];
  el.roleLanes.innerHTML = groups.map(([key, label]) => {
    const agents = [...state.agents.values()].filter((a) => a.group === key);
    const streaming = agents.filter((a) => a.status === "streaming").length;
    const done = agents.filter((a) => a.status === "done").length;
    const pct = agents.length ? Math.round((done / agents.length) * 100) : 0;
    return `<div class="role-lane">
      <div class="lane-top"><b>${label}</b><span>${streaming}/${agents.length} active</span></div>
      <div class="lane-bar"><i style="width:${pct}%"></i></div>
    </div>`;
  }).join("");
}

function renderEndpointLoad() {
  const keys = ["main", "sub1", "sub2"];
  el.endpointLoad.innerHTML = keys.map((key) => {
    const ep = state.endpoints[key] || {};
    const agents = [...state.agents.values()].filter((a) => a.endpointKey === key);
    const active = agents.filter((a) => a.status === "streaming").length;
    const tokens = agents.reduce((n, a) => n + (a.tin || 0) + (a.tout || 0), 0);
    return `<div class="endpoint-card ep-${key}">
      <b>${esc(ep.label || key)}</b>
      <span>${esc((ep.devices || []).join(", ") || "no rngd")}</span>
      <em>${active} active · ${agents.length} agents · ${fmt(tokens)} tok</em>
    </div>`;
  }).join("");
}

function renderRngdGrid(devices) {
  const activeByDevice = new Map();
  for (const a of state.agents.values()) {
    if (a.status !== "streaming") continue;
    for (const d of a.devices || []) activeByDevice.set(d, (activeByDevice.get(d) || 0) + 1);
  }
  const known = new Map((devices || []).map((d) => [d.device, d]));
  const names = [...new Set([
    ...Array.from({ length: 8 }, (_, i) => `npu${i}`),
    ...known.keys(),
  ])].sort((a, b) => Number(a.replace("npu", "")) - Number(b.replace("npu", "")));
  el.rngdGrid.innerHTML = names.map((name) => {
    const d = known.get(name) || { device: name, powerW: 0, tempC: null };
    const active = activeByDevice.get(name) || 0;
    const endpoint = endpointForDevice(name);
    return `<div class="rngd-card ${active ? "hot" : ""}">
      <div class="rngd-head"><b>${esc(name)}</b><span>${esc(endpoint)}</span></div>
      <div class="rngd-w">${fmt(d.powerW || 0)} W</div>
      <div class="rngd-foot">${active} active agents${d.tempC != null ? ` · ${Math.round(d.tempC)} C` : ""}</div>
    </div>`;
  }).join("");
}

function endpointForDevice(device) {
  for (const [key, ep] of Object.entries(state.endpoints || {})) {
    if ((ep.devices || []).includes(device)) return key;
  }
  return "idle";
}

function drawChart() {
  const c = el.chart, ctx = c.getContext("2d");
  const W = c.clientWidth || 600; c.width = W; const H = c.height;
  ctx.clearRect(0, 0, W, H);
  const padL = 46, padB = 6, padT = 6, maxV = state.gpuWatts;
  // gridlines + labels
  ctx.font = "10px ui-monospace,Menlo,monospace"; ctx.textBaseline = "middle";
  [0, 0.25, 0.5, 0.75, 1].forEach((f) => {
    const vy = maxV * f, y = (H - padB) - f * (H - padB - padT);
    ctx.strokeStyle = "#1c1c21"; ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W, y); ctx.stroke();
    ctx.fillStyle = "#5f5e5a"; ctx.textAlign = "right"; ctx.fillText(Math.round(vy), padL - 6, y);
  });
  // GPU reference (top)
  const gy = (H - padB) - (state.gpuWatts / maxV) * (H - padB - padT);
  ctx.strokeStyle = "#e24b4a"; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(W, gy); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = "#e24b4a"; ctx.textAlign = "left"; ctx.fillText("GPU ×8 TDP", padL + 4, gy + 8);
  // Furiosa watts line
  const hist = state.powerHist; if (hist.length < 2) return;
  const xx = (i) => padL + (i / (Math.max(hist.length - 1, 1))) * (W - padL);
  const yy = (v) => (H - padB) - (v / maxV) * (H - padB - padT);
  ctx.beginPath(); ctx.moveTo(xx(0), yy(0));
  hist.forEach((v, i) => ctx.lineTo(xx(i), yy(v)));
  ctx.lineTo(xx(hist.length - 1), yy(0)); ctx.closePath();
  ctx.fillStyle = "rgba(29,158,117,0.16)"; ctx.fill();
  ctx.beginPath(); hist.forEach((v, i) => i ? ctx.lineTo(xx(i), yy(v)) : ctx.moveTo(xx(i), yy(v)));
  ctx.strokeStyle = "#1d9e75"; ctx.lineWidth = 2; ctx.stroke();
}

function trunc(s, n) { s = String(s || ""); return s.length > n ? s.slice(0, n - 1) + "…" : s; }
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function escAttr(s) { return esc(s).replace(/'/g, "&#39;"); }

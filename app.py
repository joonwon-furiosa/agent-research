"""Research Swarm v2 — FastAPI backend.

A Qwen3 32B master orchestrates 60+ worker agents (Llama 3.1 8B + Qwen3 8B) to
ingest ~50 papers, extract structured cards (map), cluster, analyze from 8 angles
plus per-cluster deep-dives, ground claims, and synthesize a report — streaming
every agent's tokens over SSE, with live furiosa-smi power integrated into Wh.

Runs in three modes (RESEARCH_MODE env): auto (default; live, falls back to mock),
live, mock. Mock needs no hardware or network.
"""

import asyncio
import datetime as dt
import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import mock

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def env_list(name: str, default: str) -> list[str]:
    return [x.strip() for x in env(name, default).split(",") if x.strip()]


@dataclass(frozen=True)
class ModelEndpoint:
    key: str
    role: str
    label: str
    base_url: str
    model: str
    devices: list[str]

    @property
    def chat_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    @property
    def models_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/models"


ENDPOINTS = {
    "main": ModelEndpoint("main", "master", env("MAIN_LABEL", "Qwen3 32B Master"),
                          env("MAIN_BASE_URL", "http://127.0.0.1:8000/v1"),
                          env("MAIN_MODEL", "furiosa-ai/Qwen3-32B-FP8"),
                          env_list("MAIN_DEVICES", "npu0,npu1,npu2,npu3")),
    "sub1": ModelEndpoint("sub1", "worker", env("SUB1_LABEL", "Llama 3.1 8B Worker"),
                          env("SUB1_BASE_URL", "http://127.0.0.1:8001/v1"),
                          env("SUB1_MODEL", "furiosa-ai/Llama-3.1-8B-Instruct"),
                          env_list("SUB1_DEVICES", "npu4,npu5")),
    "sub2": ModelEndpoint("sub2", "worker", env("SUB2_LABEL", "Qwen3 8B Worker"),
                          env("SUB2_BASE_URL", "http://127.0.0.1:8002/v1"),
                          env("SUB2_MODEL", "Qwen/Qwen3-8B-FP8"),
                          env_list("SUB2_DEVICES", "npu6,npu7")),
}
WORKER_KEYS = ["sub1", "sub2"]

ANALYSTS = [
    {"key": "methodology", "name": "Methodology Analyst", "focus": "Classify approaches and core techniques."},
    {"key": "benchmarks", "name": "Benchmark Aggregator", "focus": "Aggregate performance/efficiency numbers."},
    {"key": "trends", "name": "Trend & Timeline Analyst", "focus": "How the field evolved by year."},
    {"key": "consensus", "name": "Consensus vs Conflict Finder", "focus": "Where papers agree/contradict."},
    {"key": "gaps", "name": "Gap & Open-Problem Finder", "focus": "Open problems not addressed."},
    {"key": "reproducibility", "name": "Reproducibility Checker", "focus": "Code/data/checkpoint availability."},
    {"key": "taxonomy", "name": "Taxonomy / Clustering", "focus": "Theme structure of the corpus."},
    {"key": "grounding", "name": "Evidence-Grounding Critic", "focus": "Map claims to sources; flag unsupported."},
]
MILESTONES = ["plan", "map", "analyze", "synthesize"]

MODE = env("RESEARCH_MODE", "auto")  # auto | live | mock
MAX_PAPERS = int(env("MAX_PAPERS", "50"))
N_CLUSTERS = int(env("N_CLUSTERS", "5"))
MAP_CONCURRENCY = int(env("MAP_CONCURRENCY", "24"))
MAX_TOKENS = int(env("MAX_TOKENS", "1600"))
REPORT_TOKENS = int(env("REPORT_TOKENS", "8192"))  # final report must fit all 6 sections; keep this large
REQUEST_TIMEOUT = float(env("REQUEST_TIMEOUT", "180"))
ARXIV_API = env("ARXIV_API", "https://export.arxiv.org/api/query")
POWER = {"furiosaWatts": int(env("FURIOSA_WATTS", "1200")),
         "gpuWatts": int(env("GPU_WATTS", "5600"))}

# Deterministic decoding: greedy + fixed seed so live runs reproduce and follow
# the same logical path as the GPU baseline.
TEMPERATURE = float(env("TEMPERATURE", "0"))
TOP_P = float(env("TOP_P", "1"))
SEED = int(env("SEED", "0"))
DB_PATH = env("DB_PATH", os.path.join(BASE_DIR, "data", "papers.json"))
ANALYSIS_PATH = env("ANALYSIS_PATH", os.path.join(BASE_DIR, "data", "analysis.json"))
RUNS_DIR = env("RUNS_DIR", os.path.join(BASE_DIR, "data", "runs"))
CARDS_DIR = env("CARDS_DIR", os.path.join(BASE_DIR, "data", "cards"))
REPORTS_DIR = env("REPORTS_DIR", os.path.join(BASE_DIR, "data", "reports"))
CACHE_DIR = env("CACHE_DIR", os.path.join(BASE_DIR, "data", "cache"))
# Default OFF: this demo must always run a REAL agentic workload and measure REAL
# power. Replaying cached text leaves the GPUs idle and makes the energy meaningless.
# Set DETERMINISTIC_CACHE=1 only if you explicitly want an instant offline replay.
DETERMINISTIC_CACHE = env("DETERMINISTIC_CACHE", "0").lower() not in ("0", "false", "no", "off")
CACHE_STREAM_CHARS = int(env("CACHE_STREAM_CHARS", "24"))
CACHE_STREAM_DELAY = float(env("CACHE_STREAM_DELAY", "0.02"))
DB_SOURCE = "none"


def build_paper_text(title: str, authors: list[str], abstract: str) -> str:
    return "\n\n".join([
        f"Title: {title}",
        f"Authors: {', '.join(authors)}",
        f"Abstract: {abstract}",
    ])


def _load_analysis_spec() -> None:
    """Override ANALYSTS / N_CLUSTERS / decoding from data/analysis.json if present."""
    global ANALYSTS, N_CLUSTERS, TEMPERATURE, TOP_P, SEED
    try:
        with open(ANALYSIS_PATH, encoding="utf-8") as f:
            spec = json.load(f)
    except FileNotFoundError:
        return
    except Exception as exc:
        print(f"[analysis] spec load error: {exc}")
        return
    if spec.get("analysts"):
        ANALYSTS = spec["analysts"]
    if spec.get("n_clusters"):
        N_CLUSTERS = int(spec["n_clusters"])
    dec = spec.get("decoding") or {}
    TEMPERATURE = float(dec.get("temperature", TEMPERATURE))
    TOP_P = float(dec.get("top_p", TOP_P))
    SEED = int(dec.get("seed", SEED))


def load_db() -> dict[str, Any] | None:
    """Load the pre-built canonical corpus so every run analyzes the same papers."""
    try:
        with open(DB_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def ensure_artifact_dirs() -> None:
    for path in (RUNS_DIR, CARDS_DIR, REPORTS_DIR, CACHE_DIR):
        os.makedirs(path, exist_ok=True)


def canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def short_hash(data: Any) -> str:
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()[:12]


def db_summary(db: dict[str, Any] | None = None) -> dict[str, Any]:
    db = db if db is not None else load_db()
    papers = (db or {}).get("papers") or []
    text_count = sum(1 for p in papers if str(p.get("text", "")).strip())
    return {
        "present": bool(db),
        "source": (db or {}).get("source"),
        "count": (db or {}).get("count", len(papers) if papers else None),
        "topic": (db or {}).get("topic"),
        "textCount": text_count,
        "fingerprint": short_hash(papers) if papers else None,
        "path": os.path.relpath(DB_PATH, BASE_DIR),
    }


def analysis_summary() -> dict[str, Any]:
    return {
        "path": os.path.relpath(ANALYSIS_PATH, BASE_DIR),
        "analystCount": len(ANALYSTS),
        "clusterCount": N_CLUSTERS,
        "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED},
        "deterministicCache": DETERMINISTIC_CACHE,
        "cacheDir": os.path.relpath(CACHE_DIR, BASE_DIR),
        "fingerprint": short_hash({
            "analysts": ANALYSTS,
            "n_clusters": N_CLUSTERS,
            "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED},
            "deterministic_cache": DETERMINISTIC_CACHE,
        }),
    }


def make_run_id(topic: str, max_papers: int) -> str:
    ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    suffix = short_hash({"topic": topic, "max_papers": max_papers, "db": db_summary(), "analysis": analysis_summary()})[:8]
    return f"{ts}-{suffix}"


def write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def append_jsonl(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(canonical_json(data) + "\n")


def cache_key(endpoint: ModelEndpoint, prompt: str, max_tokens: int) -> str:
    return short_hash({
        "endpoint": endpoint.key,
        "model": endpoint.model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": SEED,
        "n": 1,
    })


def cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, f"{key}.json")


def load_cached_response(key: str) -> dict[str, Any] | None:
    if not DETERMINISTIC_CACHE:
        return None
    try:
        with open(cache_path(key), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_cached_response(key: str, endpoint: ModelEndpoint, prompt: str,
                         max_tokens: int, text: str, usage: dict[str, int]) -> None:
    if not DETERMINISTIC_CACHE:
        return
    write_json(cache_path(key), {
        "key": key,
        "endpoint": endpoint.key,
        "model": endpoint.model,
        "maxTokens": max_tokens,
        "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED, "n": 1},
        "promptHash": short_hash(prompt),
        "text": text,
        "usage": usage,
    })


_load_analysis_spec()

app = FastAPI(title="Research Swarm v2")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

TECH_KEYWORDS = ["quantization", "kv-cache", "speculative", "mixture-of-experts", "moe",
                 "flashattention", "attention", "pruning", "distillation", "batching",
                 "parallelism", "fp8", "int8", "low-rank", "sparse"]


# --------------------------------------------------------------------------- #
# Run state + event emitter
# --------------------------------------------------------------------------- #
@dataclass
class Run:
    topic: str
    max_papers: int
    run_id: str
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    mode: str = "auto"
    client: Any = None
    tokens_in: int = 0
    tokens_out: int = 0
    energy_wh: float = 0.0
    energy_wh_dynamic: float = 0.0
    idle_watts: float = 0.0
    watts: float = 0.0
    active: int = 0
    finished: bool = False
    t0: float = field(default_factory=time.time)
    agent_count: int = 0
    event_seq: int = 0
    milestone_marks: dict[str, dict[str, float]] = field(default_factory=dict)
    cards: list[dict[str, Any]] = field(default_factory=list)
    clusters: list[dict[str, Any]] = field(default_factory=list)
    analyses: dict[str, str] = field(default_factory=dict)
    report: str = ""
    gate: dict[str, Any] = field(default_factory=dict)

    async def emit(self, event: str, data: dict[str, Any]) -> None:
        self.event_seq += 1
        payload = {"seq": self.event_seq, "event": event, "data": data}
        append_jsonl(self.events_path, payload)
        await self.queue.put(payload)

    @property
    def events_path(self) -> str:
        return os.path.join(RUNS_DIR, f"{self.run_id}.jsonl")

    @property
    def manifest_path(self) -> str:
        return os.path.join(RUNS_DIR, f"{self.run_id}.manifest.json")

    @property
    def cards_path(self) -> str:
        return os.path.join(CARDS_DIR, f"{self.run_id}.json")

    @property
    def report_path(self) -> str:
        return os.path.join(REPORTS_DIR, f"{self.run_id}.md")


def run_artifact_refs(run: Run) -> dict[str, str]:
    return {
        "events": os.path.relpath(run.events_path, BASE_DIR),
        "manifest": os.path.relpath(run.manifest_path, BASE_DIR),
        "cards": os.path.relpath(run.cards_path, BASE_DIR),
        "report": os.path.relpath(run.report_path, BASE_DIR),
    }


def write_run_manifest(run: Run, status: str) -> None:
    write_json(run.manifest_path, {
        "runId": run.run_id,
        "status": status,
        "topic": run.topic,
        "mode": run.mode,
        "maxPapers": run.max_papers,
        "paperCount": len(run.cards) or run.max_papers,
        "agentCount": run.agent_count,
        "tokensIn": run.tokens_in,
        "tokensOut": run.tokens_out,
        "energyWh": round(run.energy_wh, 4),
        "dynamicEnergyWh": round(run.energy_wh_dynamic, 4),
        "elapsedSeconds": round(time.time() - run.t0, 2),
        "db": db_summary(),
        "analysis": analysis_summary(),
        "artifacts": run_artifact_refs(run),
        "updated": dt.datetime.utcnow().isoformat() + "Z",
    })


async def register(run: Run, aid: str, role: str, group: str, model: str,
                   paper_id=None, endpoint_key: str | None = None) -> None:
    run.agent_count += 1
    endpoint = ENDPOINTS.get(endpoint_key or "")
    await run.emit("agent_register", {
        "id": aid, "role": role, "group": group, "model": model, "paperId": paper_id,
        "endpointKey": endpoint.key if endpoint else endpoint_key,
        "endpointLabel": endpoint.label if endpoint else "system",
        "devices": endpoint.devices if endpoint else [],
    })
    await run.emit("agent_status", {"id": aid, "status": "queued"})


async def ms_start(run: Run, key: str) -> None:
    run.milestone_marks[key] = {
        "tokens_in": run.tokens_in,
        "tokens_out": run.tokens_out,
        "energy_wh": run.energy_wh,
        "energy_wh_dynamic": run.energy_wh_dynamic,
        "ts": time.time(),
    }
    await run.emit("milestone_start", {"key": key})


async def ms_done(run: Run, key: str) -> None:
    mark = run.milestone_marks.get(key, {})
    delta_in = run.tokens_in - int(mark.get("tokens_in", run.tokens_in))
    delta_out = run.tokens_out - int(mark.get("tokens_out", run.tokens_out))
    delta_wh = run.energy_wh - float(mark.get("energy_wh", run.energy_wh))
    delta_dyn = run.energy_wh_dynamic - float(mark.get("energy_wh_dynamic", run.energy_wh_dynamic))
    await run.emit("milestone_done", {
        "key": key,
        "elapsedSeconds": round(time.time() - run.t0, 2),
        "stepSeconds": round(time.time() - float(mark.get("ts", time.time())), 2),
        "cumTokensIn": run.tokens_in,
        "cumTokensOut": run.tokens_out,
        "deltaTokensIn": delta_in,
        "deltaTokensOut": delta_out,
        "deltaTokensTotal": delta_in + delta_out,
        "energyWh": round(run.energy_wh, 4),
        "deltaEnergyWh": round(delta_wh, 4),
        "deltaDynamicEnergyWh": round(delta_dyn, 4),
    })


# --------------------------------------------------------------------------- #
# HTTP routes
# --------------------------------------------------------------------------- #
@app.get("/")
async def index() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/config")
async def config() -> dict[str, Any]:
    return {
        "endpoints": {k: e.__dict__ for k, e in ENDPOINTS.items()},
        "analysts": ANALYSTS, "milestones": MILESTONES, "power": POWER,
        "deviceSummary": await device_summary(),
        "maxPapers": MAX_PAPERS, "mode": MODE,
        "decoding": {"temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED},
        "db": db_summary(),
        "analysis": analysis_summary(),
        "artifacts": {
            "runsDir": os.path.relpath(RUNS_DIR, BASE_DIR),
            "cardsDir": os.path.relpath(CARDS_DIR, BASE_DIR),
            "reportsDir": os.path.relpath(REPORTS_DIR, BASE_DIR),
        },
    }


@app.get("/api/runs")
async def runs() -> dict[str, Any]:
    ensure_artifact_dirs()
    items: list[dict[str, Any]] = []
    for name in sorted(os.listdir(RUNS_DIR), reverse=True):
        if not name.endswith(".manifest.json"):
            continue
        path = os.path.join(RUNS_DIR, name)
        try:
            with open(path, encoding="utf-8") as f:
                items.append(json.load(f))
        except Exception:
            continue
        if len(items) >= 20:
            break
    return {"runs": items}


@app.get("/api/runs/{run_id}")
async def run_detail(run_id: str) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9TZa-f-]+", run_id):
        raise HTTPException(status_code=400, detail="invalid run id")
    manifest_path = os.path.join(RUNS_DIR, f"{run_id}.manifest.json")
    events_path = os.path.join(RUNS_DIR, f"{run_id}.jsonl")
    if not os.path.exists(events_path):
        raise HTTPException(status_code=404, detail="run not found")
    manifest: dict[str, Any] = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
    events = []
    with open(events_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    return {"run": manifest, "events": events}


@app.get("/api/runs/{run_id}/report")
async def run_report(run_id: str) -> FileResponse:
    if not re.fullmatch(r"[0-9TZa-f-]+", run_id):
        raise HTTPException(status_code=400, detail="invalid run id")
    report_path = os.path.join(REPORTS_DIR, f"{run_id}.md")
    if not os.path.exists(report_path):
        raise HTTPException(status_code=404, detail="report not found")
    return FileResponse(report_path, media_type="text/markdown",
                        filename=f"research-report-{run_id}.md")


@app.post("/api/research")
async def research(request: Request) -> StreamingResponse:
    body = await request.json()
    topic = str(body.get("topic", "")).strip() or "efficient LLM inference on NPUs"
    max_papers = int(body.get("maxPapers", MAX_PAPERS))
    return StreamingResponse(
        sse_stream(event_source(topic, max_papers)),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def sse_stream(events: AsyncIterator[dict[str, Any]]) -> AsyncIterator[str]:
    async for event in events:
        yield f"event: {event['event']}\n"
        yield f"data: {json.dumps(event['data'], ensure_ascii=False)}\n\n"


# --------------------------------------------------------------------------- #
# Orchestration driver
# --------------------------------------------------------------------------- #
async def event_source(topic: str, max_papers: int) -> AsyncIterator[dict[str, Any]]:
    ensure_artifact_dirs()
    run = Run(topic=topic, max_papers=max_papers, run_id=make_run_id(topic, max_papers))
    write_run_manifest(run, status="running")
    worker = asyncio.create_task(_run_all(run))
    while True:
        event = await run.queue.get()
        if event is None:
            break
        yield event
    await worker


async def _run_all(run: Run) -> None:
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT, limits=limits, trust_env=False) as client:
        run.client = client
        run.mode = await resolve_mode(client)
        # plan + map workers + taxonomy + (analysts ×2 revision) + deep-dives + grounding + synth
        planned = 1 + run.max_papers + 1 + len(ANALYSTS) * 2 + N_CLUSTERS + 1 + 1
        await run.emit("run_start", {
            "runId": run.run_id, "topic": run.topic, "mode": run.mode,
            "endpoints": {k: e.__dict__ for k, e in ENDPOINTS.items()},
            "milestones": MILESTONES, "plannedAgents": planned, "power": POWER,
            "db": db_summary(), "analysis": analysis_summary(),
            "artifacts": run_artifact_refs(run),
        })
        sampler = asyncio.create_task(power_sampler(run))
        try:
            await phase_plan(run)
            papers = await phase_ingest(run)
            run.cards = await phase_map(run, papers)
            write_json(run.cards_path, {"runId": run.run_id, "cards": run.cards})
            run.analyses = await phase_analyze(run, run.cards)
            run.report = await phase_synthesize(run, run.cards, run.analyses)
            run.gate = quality_gate(run.cards, run.report, run.clusters)
            await run.emit("gate_result", run.gate)
        except Exception as exc:  # pragma: no cover
            await run.emit("error", {"message": f"{type(exc).__name__}: {exc}"})
        finally:
            run.finished = True
            sampler.cancel()
            if run.report:
                clean = re.sub(r"<think>.*?</think>", "", run.report, flags=re.DOTALL | re.IGNORECASE).strip()
                os.makedirs(os.path.dirname(run.report_path), exist_ok=True)
                with open(run.report_path, "w", encoding="utf-8") as f:
                    f.write(clean + "\n")
            await run.emit("run_complete", {
                "runId": run.run_id, "elapsedSeconds": round(time.time() - run.t0, 2),
                "paperCount": len(run.cards) or run.max_papers, "agentCount": run.agent_count,
                "totalTokensIn": run.tokens_in, "totalTokensOut": run.tokens_out,
                "energyWh": round(run.energy_wh, 4),
                "dynamicEnergyWh": round(run.energy_wh_dynamic, 4),
                "idleWatts": round(run.idle_watts, 1), "mode": run.mode,
                "artifacts": run_artifact_refs(run),
            })
            write_run_manifest(run, status="complete")
            await run.queue.put(None)


async def resolve_mode(client: httpx.AsyncClient) -> str:
    if MODE in ("live", "mock"):
        return MODE
    try:
        r = await client.get(ENDPOINTS["main"].models_url, timeout=3)
        return "live" if r.status_code < 500 else "mock"
    except Exception:
        return "mock"


# --------------------------------------------------------------------------- #
# Power sampler (integrates W -> Wh)
# --------------------------------------------------------------------------- #
async def power_sampler(run: Run) -> None:
    """Integrate live accelerator power (W) into energy (Wh).

    Two numbers are tracked so the result is honest and verifiable:
      * energy_wh         — total board draw of ALL accelerators (what the rack pulls).
      * energy_wh_dynamic — draw ABOVE the measured idle baseline, i.e. the energy
                            actually attributable to this workload.
    The idle baseline is sampled once before inference starts. NOTE: if a run is
    served entirely from the deterministic cache (no real inference), the GPUs stay
    idle and dynamic energy will be ~0 — that is the honest signal that no compute
    happened, not a measurement bug.
    """
    interval = float(env("POWER_SAMPLE_INTERVAL", "0.5"))
    if run.mode == "live":
        run.idle_watts, _ = await live_power_snapshot()
        await run.emit("power_baseline", {"idleWatts": round(run.idle_watts, 1)})
    last = time.time()
    try:
        while not run.finished:
            await asyncio.sleep(interval)
            now = time.time()
            dt = now - last
            last = now
            if run.mode == "live":
                w, devices = await live_power_snapshot()
            else:
                w, devices = mock.mock_power(run.active), []
            dyn = max(0.0, w - run.idle_watts)
            run.watts = w
            run.energy_wh += w * dt / 3600.0
            run.energy_wh_dynamic += dyn * dt / 3600.0
            await run.emit("power_sample", {
                "watts": round(w, 1), "dynamicWatts": round(dyn, 1),
                "idleWatts": round(run.idle_watts, 1),
                "cumWh": round(run.energy_wh, 4),
                "cumDynamicWh": round(run.energy_wh_dynamic, 4),
                "ts": now, "devices": devices,
            })
    except asyncio.CancelledError:
        pass


async def live_total_power() -> float:
    total, _ = await live_power_snapshot()
    return total


async def live_power_snapshot() -> tuple[float, list[dict[str, Any]]]:
    ordered = await probe_devices()
    return round(sum(float(d.get("powerW") or 0) for d in ordered), 2), ordered


# --------------------------------------------------------------------------- #
# Unified streaming agent call (live or mock)
# --------------------------------------------------------------------------- #
async def stream_agent(run: Run, endpoint_key: str, prompt: str, aid: str,
                       kind: str, ctx: Any = "", max_tokens: int = MAX_TOKENS,
                       report: bool = False, system: str | None = None) -> str:
    endpoint = ENDPOINTS[endpoint_key]
    await run.emit("agent_status", {"id": aid, "status": "streaming"})
    run.active += 1
    text = ""
    try:
        if run.mode == "live":
            key = cache_key(endpoint, prompt, max_tokens)
            cached = load_cached_response(key)
            if cached:
                await run.emit("cache_hit", {"id": aid, "key": key, "endpoint": endpoint.key})
                text, usage = await cached_stream(run, cached, aid, report)
            else:
                await run.emit("cache_miss", {"id": aid, "key": key, "endpoint": endpoint.key})
                text, usage = await live_stream(run, endpoint, prompt, aid, max_tokens, report, system)
                save_cached_response(key, endpoint, prompt, max_tokens, text, usage)
        else:
            out = mock.mock_card(ctx) if kind == "card" else mock.mock_text(kind, str(ctx))
            async for d in mock.mock_stream(out):
                text += d
                await run.emit("agent_delta", {"id": aid, "delta": d})
                if report:
                    await run.emit("report_delta", {"delta": d})
            usage = mock.mock_usage(prompt, text)
    except Exception as exc:
        await run.emit("agent_error", {"id": aid, "message": str(exc)})
        usage = {"promptTokens": 0, "completionTokens": 0}
    finally:
        run.active -= 1
    run.tokens_in += usage["promptTokens"]
    run.tokens_out += usage["completionTokens"]
    await run.emit("token_usage", {"id": aid, **usage})
    await run.emit("agent_status", {"id": aid, "status": "done"})
    return text


async def cached_stream(run: Run, cached: dict[str, Any], aid: str,
                        report: bool) -> tuple[str, dict[str, int]]:
    text = str(cached.get("text", ""))
    for i in range(0, len(text), CACHE_STREAM_CHARS):
        delta = text[i:i + CACHE_STREAM_CHARS]
        await run.emit("agent_delta", {"id": aid, "delta": delta})
        if report:
            await run.emit("report_delta", {"delta": delta})
        await asyncio.sleep(CACHE_STREAM_DELAY if CACHE_STREAM_DELAY > 0 else 0)
    usage = cached.get("usage") or {}
    return text, {
        "promptTokens": int(usage.get("promptTokens", 0)),
        "completionTokens": int(usage.get("completionTokens", 0)),
    }


async def live_stream(run: Run, endpoint: ModelEndpoint, prompt: str, aid: str,
                      max_tokens: int, report: bool, system: str | None = None) -> tuple[str, dict[str, int]]:
    sys_msg = system or "You are concise and accurate. Do not reveal chain-of-thought."
    payload = {
        "model": endpoint.model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"/no_think\n{prompt}"},
        ],
        "temperature": TEMPERATURE, "top_p": TOP_P, "seed": SEED, "n": 1,
        "max_tokens": max_tokens, "stream": True,
        "stream_options": {"include_usage": True},
    }
    text = ""
    usage: dict[str, int] | None = None
    async with run.client.stream("POST", endpoint.chat_url, json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                u = chunk["usage"]
                usage = {"promptTokens": int(u.get("prompt_tokens", 0)),
                         "completionTokens": int(u.get("completion_tokens", 0))}
            choices = chunk.get("choices") or [{}]
            content = choices[0].get("delta", {}).get("content")
            if content:
                text += content
                await run.emit("agent_delta", {"id": aid, "delta": content})
                if report:
                    await run.emit("report_delta", {"delta": content})
    if usage is None:
        usage = {"promptTokens": max(1, len(prompt) // 4), "completionTokens": max(1, len(text) // 4)}
    return text, usage


# --------------------------------------------------------------------------- #
# Phases
# --------------------------------------------------------------------------- #
async def phase_plan(run: Run) -> None:
    await ms_start(run, "plan")
    await register(run, "master", "Chief Orchestrator", "master", ENDPOINTS["main"].model, endpoint_key="main")
    prompt = (f"You are the master orchestrator. Topic: {run.topic}. Write a 180-250 word plan covering "
              "corpus ingestion, per-paper card extraction, clustering into themes, 8 analyst angles + "
              "per-cluster deep-dives, grounding checks, and the final grounded synthesis. Be specific "
              "about what each stage should produce.")
    await stream_agent(run, "main", prompt, "master", "plan", run.topic, max_tokens=int(env("PLAN_TOKENS", "360")))
    await ms_done(run, "plan")


async def phase_ingest(run: Run) -> list[dict[str, Any]]:
    # Not a milestone: loading the cached corpus uses no inference/tokens. It just
    # reads the canonical DB (data/papers.json) so every run analyzes the same papers
    # in the same order, regardless of the topic prompt. We never fetch from arXiv/MCP.
    papers: list[dict[str, Any]] = []
    db = load_db()
    if db and db.get("papers"):
        papers = db["papers"][:run.max_papers]
        await run.emit("db_loaded", {"source": db.get("source", "db"), "count": len(papers),
                                     "topic": db.get("topic", run.topic), "cached": True})
    # Fallback (DB file missing only): deterministic synthetic corpus — still no network.
    if not papers:
        await run.emit("agent_error", {"id": "ingest",
                                       "message": "no papers.json cache found; run build_db.py. "
                                                  "Using deterministic offline corpus."})
        papers = mock.generate_mock_papers(run.topic, run.max_papers)
        for p in papers:
            p.setdefault("text", build_paper_text(p.get("title", ""), p.get("authors", []), p.get("abstract", "")))
            p.setdefault("text_source", "synthetic_abstract")
    for p in papers:
        await run.emit("paper_found", {k: p.get(k) for k in ("id", "title", "year", "url", "text_source")})
    return papers


async def phase_map(run: Run, papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    await ms_start(run, "map")
    for i, p in enumerate(papers):
        wkey = WORKER_KEYS[i % len(WORKER_KEYS)]
        await register(run, f"map-{p['id']}", "Extractor", "map", ENDPOINTS[wkey].model, p["id"], endpoint_key=wkey)
    sem = asyncio.Semaphore(MAP_CONCURRENCY)
    cards: list[dict[str, Any] | None] = [None] * len(papers)
    done = {"n": 0}

    async def one(i: int, p: dict[str, Any]) -> None:
        wkey = WORKER_KEYS[i % len(WORKER_KEYS)]
        aid = f"map-{p['id']}"
        source_text = p.get("text") or p.get("abstract", "")
        prompt = ("Extract a structured card from THIS paper only. Return JSON only with keys problem, method, "
                  "datasets, metrics, results, limitations, hardware, findings. "
                  "\"findings\" is a list (max 5) of the paper's OWN headline numeric results, each an object "
                  "{\"metric\": short name, \"value\": the number exactly as written, \"unit\": e.g. x / % / FPS / tokens/s}. "
                  "Include ONLY numbers that literally appear in this document; if there are none, use []. "
                  f"\nDocument:\n{source_text}")
        async with sem:
            text = await stream_agent(run, wkey, prompt, aid, "card", p, max_tokens=int(env("MAP_TOKENS", "512")))
        parsed = parse_json_object(text)
        card = {"paperId": p["id"], "title": p["title"], "year": p.get("year", ""),
                "url": p.get("url", ""), "modelKey": wkey,
                "findings": extract_verified_findings(parsed, source_text),
                **{f: parsed.get(f, "") for f in ("problem", "method", "datasets", "metrics", "results", "limitations", "hardware")}}
        cards[i] = card
        done["n"] += 1
        await run.emit("card_done", {"agentId": aid, "card": card})
        await run.emit("map_progress", {"completed": done["n"], "total": len(papers)})

    await asyncio.gather(*[one(i, p) for i, p in enumerate(papers)])
    await ms_done(run, "map")
    return [c for c in cards if c is not None]


async def build_taxonomy(run: Run, cards: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Master proposes N meaningful themes from the cards; papers are then assigned
    deterministically by keyword/label overlap (no LLM call per paper, fully reproducible)."""
    await register(run, "taxonomy", "Taxonomy Architect", "master", ENDPOINTS["main"].model, endpoint_key="main")
    listing = "\n".join(
        f"[#{c['paperId']}] {c['title']} | {preview(c.get('method',''), 80)}" for c in cards)
    prompt = (f"You are the taxonomy architect for a survey on '{run.topic}'. From the papers below, define "
              f"exactly {n} distinct, non-overlapping themes that best organize this corpus. "
              f'Return JSON only: a list of {n} objects, each {{"label": "<=4 words", '
              f'"keywords": ["5-8 lowercase identifying terms"]}}. No prose.\nPapers:\n{listing}')
    text = await stream_agent(run, "main", prompt, "taxonomy", "plan", "", max_tokens=int(env("TAXONOMY_TOKENS", "512")))

    raw = parse_json_array(text)
    themes: list[dict[str, Any]] = []
    for t in raw[:n]:
        if not isinstance(t, dict):
            continue
        label = str(t.get("label", "")).strip()
        kws = [str(k).lower().strip() for k in (t.get("keywords") or []) if str(k).strip()]
        if label:
            themes.append({"label": label[:48], "keywords": kws})
    if not themes:
        return make_clusters(cards, n)  # robust fallback

    assigned: dict[int, list[int]] = {i: [] for i in range(len(themes))}
    for c in cards:
        hay = " ".join(str(c.get(f, "")) for f in ("title", "method", "problem", "results")).lower()
        best_i, best_score = 0, -1
        for i, t in enumerate(themes):
            score = sum(hay.count(kw) for kw in t["keywords"]) if t["keywords"] else 0
            score += sum(1 for w in t["label"].lower().split() if len(w) > 3 and w in hay)
            if score > best_score:
                best_i, best_score = i, score
        assigned[best_i].append(c["paperId"])

    clusters = [{"id": i + 1, "label": t["label"], "keywords": t["keywords"], "paperIds": assigned[i]}
                for i, t in enumerate(themes)]
    nonempty = [c for c in clusters if c["paperIds"]]
    clusters = nonempty or clusters
    for i, c in enumerate(clusters):
        c["id"] = i + 1
    return clusters


async def phase_analyze(run: Run, cards: list[dict[str, Any]]) -> dict[str, str]:
    await ms_start(run, "analyze")
    blob = compact_cards(cards)

    # 1) Taxonomy: master proposes themes, papers assigned deterministically.
    run.clusters = await build_taxonomy(run, cards, N_CLUSTERS)
    clusters = run.clusters
    await run.emit("cluster_done", {"clusters": clusters})

    for i, a in enumerate(ANALYSTS):
        wkey = WORKER_KEYS[i % len(WORKER_KEYS)]
        await register(run, f"an-{a['key']}", a["name"], "analyst", ENDPOINTS[wkey].model, endpoint_key=wkey)
    for i, c in enumerate(clusters):
        wkey = WORKER_KEYS[i % len(WORKER_KEYS)]
        await register(run, f"dd-{c['id']}", f"Deep-dive: {c['label']}", "deepdive", ENDPOINTS[wkey].model, endpoint_key=wkey)
    await register(run, "grounding", "Grounding Critic", "grounding", ENDPOINTS["sub2"].model, endpoint_key="sub2")

    analyst_tokens = int(env("ANALYST_TOKENS", "1024"))

    # 2) Analysts v1: structured, evidence-cited.
    async def analyst_v1(i: int, a: dict[str, str]) -> tuple[str, str, str]:
        wkey = WORKER_KEYS[i % len(WORKER_KEYS)]
        prompt = (f"You are the {a['name']} for '{run.topic}'. Task: {a['focus']}\n"
                  "Use ONLY the cards; cite EVERY claim with a [#id] that exists in the cards. "
                  "Write Markdown with EXACTLY these sections:\n"
                  "## Key findings (3-6 bullets, each ending with [#id])\n"
                  "## Evidence & numbers (concrete metrics/results from the cards, each with [#id])\n"
                  "## Confidence (high/medium/low + one-line reason)\n"
                  "## Open questions (1-3 bullets)\n"
                  f"350-450 words.\nCards:\n{blob}")
        text = await stream_agent(run, wkey, prompt, f"an-{a['key']}", "analyst", a["name"], max_tokens=analyst_tokens)
        return a["key"], a["name"], text

    async def deepdive(i: int, c: dict[str, Any]) -> tuple[str, str, str]:
        wkey = WORKER_KEYS[i % len(WORKER_KEYS)]
        sub = compact_cards([card for card in cards if card["paperId"] in c["paperIds"]])
        prompt = (f"Deep-dive on the theme '{c['label']}' for '{run.topic}'. Compare the papers' methods and "
                  "results in detail, note the strongest result and the main disagreement. Cite [#id] for every "
                  f"claim. 280-360 words.\nCards:\n{sub}")
        text = await stream_agent(run, wkey, prompt, f"dd-{c['id']}", "analyst", c["label"], max_tokens=int(env("DEEPDIVE_TOKENS", "800")))
        return f"cluster:{c['id']}", f"Deep-dive: {c['label']}", text

    analyst_results = await asyncio.gather(*[analyst_v1(i, a) for i, a in enumerate(ANALYSTS)])
    deepdive_results = await asyncio.gather(*[deepdive(i, c) for i, c in enumerate(clusters)])
    v1 = {key: text for key, _name, text in analyst_results}

    # 3) Grounding critic reviews v1 and flags unsupported claims.
    notes = "\n\n".join(f"### {name}\n{text}" for key, name, text in analyst_results)
    gprompt = ("You are the grounding critic. For each analyst note below, point out claims that are NOT backed by "
               "a valid [#id] citation, that overstate the cards, or that conflict with other analysts. Reference "
               f"the analyst and the [#id]. Be specific. 250-400 words.\n\n{notes[:6000]}")
    critique = await stream_agent(run, "sub2", gprompt, "grounding", "analyst", "grounding",
                                  max_tokens=int(env("GROUNDING_TOKENS", "512")))

    # 4) Revision pass: each analyst rewrites to fix flagged claims (same row re-streams).
    name_by_key = {key: name for key, name, _t in analyst_results}

    async def analyst_v2(i: int, a: dict[str, str]) -> tuple[str, str, str]:
        wkey = WORKER_KEYS[i % len(WORKER_KEYS)]
        prompt = (f"You are the {a['name']}. A grounding critic reviewed the analyses. Revise YOUR analysis: drop or "
                  "fix unsupported/overstated claims, keep only statements with a valid [#id] that exists in the "
                  "cards, and sharpen the Evidence section with concrete numbers. Keep the same four sections.\n\n"
                  f"Critic notes:\n{preview(critique, 1800)}\n\nYour previous analysis:\n{v1[a['key']]}\n\nCards:\n{blob}")
        text = await stream_agent(run, wkey, prompt, f"an-{a['key']}", "analyst", a["name"], max_tokens=analyst_tokens)
        return a["key"], a["name"], text

    revised = await asyncio.gather(*[analyst_v2(i, a) for i, a in enumerate(ANALYSTS)])

    analyses: dict[str, str] = {}
    for key, name, text in revised:
        analyses[key] = text
        await run.emit("analyst_done", {"analyst": key, "name": name, "text": text})
    for key, name, text in deepdive_results:
        analyses[key] = text
        await run.emit("analyst_done", {"analyst": key, "name": name, "text": text})
    analyses["grounding"] = critique

    await ms_done(run, "analyze")
    return analyses


async def phase_synthesize(run: Run, cards: list[dict[str, Any]], analyses: dict[str, str]) -> str:
    await ms_start(run, "synthesize")
    await register(run, "synth", "Report Synthesizer", "synthesis", ENDPOINTS["main"].model, endpoint_key="main")
    # Source notes use their own "## Key findings / Evidence …" headings; rename them
    # to "### NOTE" so the synthesizer does not copy that structure into the report.
    notes = "\n\n".join(f"### NOTE — {k}\n{v}" for k, v in analyses.items())
    report_system = ("You are a senior research scientist writing a COMPREHENSIVE, publication-quality survey "
                     "report. Write in depth and complete every requested section fully — do NOT be brief and do "
                     "NOT stop early. Do not reveal chain-of-thought.")
    # The comparison table is built deterministically from each paper's own verified
    # findings (NOT free-generated), so it cannot borrow numbers across papers. The LLM
    # only emits a placeholder for section 3, which we replace below.
    table, table_warnings = build_comparison_table(cards)
    prompt = (f"Write the COMPLETE final research report on '{run.topic}' in Markdown.\n\n"
              "Your report MUST contain EXACTLY these six top-level sections, in this order, each with its own "
              "`##` heading and substantial content. Use these headings verbatim and DO NOT reuse the headings "
              "from the source notes:\n"
              "## 1. Executive summary\n"
              "## 2. Taxonomy of approaches\n"
              "## 3. Comparison table\n"
              "## 4. Trends over time\n"
              "## 5. Consensus & open debates\n"
              "## 6. Gaps & future directions\n\n"
              "IMPORTANT: Under '## 3. Comparison table' write ONLY this exact placeholder line and nothing else "
              "(no table of your own): {{COMPARISON_TABLE}}\n\n"
              "Requirements: ground every claim with [#id] citations taken from the source notes; reference at "
              "least 15 distinct papers across the report. The source notes below are analysts' working notes — "
              "use them ONLY as evidence, not as a template.\n\n"
              f"SOURCE NOTES:\n{notes[:12000]}")
    report = await stream_agent(run, "main", prompt, "synth", "report", "",
                                max_tokens=REPORT_TOKENS, report=True, system=report_system)
    report = inject_comparison_table(report, table)
    await run.emit("table_audit", {"rows": table.count("| [#"), "warnings": table_warnings})
    await run.emit("synthesis_complete", {"agent": "synth"})
    await ms_done(run, "synthesize")
    return report


# --------------------------------------------------------------------------- #
# Clustering + quality gate
# --------------------------------------------------------------------------- #
def make_clusters(cards: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    buckets: dict[str, list[int]] = {}
    for c in cards:
        text = f"{c['title']} {c.get('method','')}".lower()
        key = next((kw for kw in TECH_KEYWORDS if kw in text), "other")
        buckets.setdefault(key, []).append(c["paperId"])
    ordered = sorted(buckets.items(), key=lambda kv: len(kv[1]), reverse=True)[:n]
    label_map = {"kv-cache": "KV-cache compression", "moe": "Mixture-of-Experts",
                 "fp8": "FP8 quantization", "int8": "INT8 inference"}
    return [{"id": i + 1, "label": label_map.get(k, k.title()), "paperIds": ids}
            for i, (k, ids) in enumerate(ordered)]


def quality_gate(cards: list[dict[str, Any]], report: str, clusters: list[dict[str, Any]]) -> dict[str, Any]:
    if not cards:
        return {"pass": False, "coverage": 0.0, "groundedRate": 0.0, "clusterCoverage": 0.0, "reason": "no cards"}
    filled = sum(1 for c in cards if all(str(c.get(f, "")).strip() for f in ("problem", "method", "results")))
    coverage = round(filled / len(cards), 3)
    valid_ids = {int(c["paperId"]) for c in cards}
    cited = set(int(x) for x in re.findall(r"#(\d+)", report))
    valid_cited = cited & valid_ids
    invalid_citations = len(cited - valid_ids)  # hallucinated references to non-existent papers
    grounded = round(len(valid_cited) / len(cards), 3)
    clustered = sum(len(c["paperIds"]) for c in clusters)
    cluster_cov = round(clustered / len(cards), 3)
    themes_nonempty = sum(1 for c in clusters if c["paperIds"])
    passed = coverage >= 0.6 and grounded >= 0.12 and themes_nonempty >= 2
    reasons = []
    if coverage < 0.6: reasons.append("low card coverage")
    if grounded < 0.12: reasons.append("weak grounding")
    if themes_nonempty < 2: reasons.append("themes collapsed")
    return {"pass": passed, "coverage": coverage, "groundedRate": grounded,
            "clusterCoverage": cluster_cov, "citedPapers": len(valid_cited),
            "invalidCitations": invalid_citations, "themes": themes_nonempty,
            "reason": "ok" if passed else " · ".join(reasons) + " → re-analyze weak themes"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def parse_arxiv_atom(xml_text: str) -> list[dict[str, Any]]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return out
    for idx, e in enumerate(root.findall("a:entry", ns), start=1):
        title = re.sub(r"\s+", " ", (e.findtext("a:title", "", ns) or "").strip())
        authors = [(a.findtext("a:name", "", ns) or "").strip() for a in e.findall("a:author", ns)][:6]
        abstract = re.sub(r"\s+", " ", (e.findtext("a:summary", "", ns) or "").strip())
        out.append({
            "id": idx,
            "title": title,
            "authors": authors,
            "year": (e.findtext("a:published", "", ns) or "")[:4],
            "abstract": abstract,
            "text": build_paper_text(title, authors, abstract),
            "text_source": "arxiv_abstract",
            "url": (e.findtext("a:id", "", ns) or "").strip(),
        })
    return out


def compact_cards(cards: list[dict[str, Any]], limit: int = 120) -> str:
    def nums(c: dict[str, Any]) -> str:
        fs = c.get("findings") or []
        parts = [" ".join(x for x in [str(f.get("value", "")).strip(), str(f.get("unit", "")).strip(),
                                      str(f.get("metric", "")).strip()] if x).strip() for f in fs[:3]]
        parts = [p for p in parts if p]
        return f" | nums: {'; '.join(parts)}" if parts else ""
    return "\n".join(
        f"[#{c['paperId']}] {c['title']} ({c.get('year','')}) | method: {preview(c.get('method',''),limit)} | "
        f"results: {preview(c.get('results',''),limit)}{nums(c)}" for c in cards)


def preview(text: str, limit: int = 120) -> str:
    s = re.sub(r"\s+", " ", str(text)).strip()
    return s if len(s) <= limit else s[:limit - 1].rstrip() + "…"


def extract_verified_findings(parsed: dict[str, Any], source_text: str) -> list[dict[str, str]]:
    """Keep only structured numeric findings whose number actually appears in THIS
    paper's own source text. This is the core anti-hallucination guard: it prevents a
    paper's row from borrowing numbers that belong to a different paper."""
    src = source_text or ""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for f in (parsed.get("findings") or [])[:6]:
        if not isinstance(f, dict):
            continue
        value = str(f.get("value", "")).strip()
        if not value:
            continue
        m = re.search(r"\d+(?:\.\d+)?", value)
        if not m or m.group(0) not in src:  # the bare number must exist in the paper text
            continue
        metric = preview(str(f.get("metric", "")).strip(), 40)
        unit = preview(str(f.get("unit", "")).strip(), 12)
        key = f"{m.group(0)}|{unit}|{metric}".lower()
        if key in seen:
            continue
        seen.add(key)
        out.append({"metric": metric, "value": value, "unit": unit})
    return out


def build_comparison_table(cards: list[dict[str, Any]], max_rows: int = 24) -> tuple[str, list[str]]:
    """Deterministically build the comparison table from each paper's OWN verified
    findings — never free-generated by the LLM, so a row can only ever cite its own
    numbers. Returns (markdown_table, audit_warnings)."""
    def esc(s: Any) -> str:
        return preview(str(s).replace("|", "/").replace("\n", " "), 70)

    def clean_math(s: str) -> str:
        s = s.replace("\\times", "×")
        s = re.sub(r"[\t ]?imes\b", "×", s)  # JSON parsed "\times" -> TAB+"imes"
        s = re.sub(r"\\[a-zA-Z]+", "", s)    # drop any other stray LaTeX command
        s = s.replace("$", "").replace("\\", "")
        return re.sub(r"\s+", " ", s).strip()

    def fmt_result(f: dict[str, Any]) -> str:
        val = clean_math(str(f.get("value", "")).strip())
        unit = clean_math(str(f.get("unit", "")).strip())
        metric = clean_math(str(f.get("metric", "")).strip())
        if unit:  # drop unit when the value already carries it (avoids "86% %", "1.91x x")
            u = unit.lower()
            if val.lower().endswith(u) or (u in ("x", "×", "%") and re.search(r"[x×%]$", val)):
                unit = ""
        num = (val + (" " + unit if unit else "")).strip()
        if metric and metric.lower() not in num.lower() and num.lower() not in metric.lower():
            return f"{num} — {metric}".strip(" —")
        return num or metric

    def clean_hw(s: Any) -> str:
        s = str(s).strip()
        if s.startswith("[") and s.endswith("]"):  # python-list repr leaking through
            s = re.sub(r"['\"]", "", s[1:-1]).strip()
        s = clean_math(s)
        if not s or re.match(r"(?i)^(none|n/?a|unknown|not\b)", s):
            return "—"
        return esc(s)

    selected: list[dict[str, Any]] = []
    for c in sorted(cards, key=lambda x: int(x["paperId"])):
        fs = c.get("findings") or []
        if not fs:
            continue
        result = fmt_result(fs[0])
        if not result:
            continue
        selected.append({"id": int(c["paperId"]), "title": esc(c["title"]),
                         "approach": esc(c.get("method", "")) or "—",
                         "result": result, "hw": clean_hw(c.get("hardware", ""))})
        if len(selected) >= max_rows:
            break

    if not selected:
        return "_No quantitative results could be grounded in the corpus._", ["empty table"]
    lines = ["| Paper | Approach | Key result | Hardware |", "|---|---|---|---|"]
    for r in selected:
        lines.append(f"| [#{r['id']}] {r['title']} | {r['approach']} | {r['result']} | {r['hw']} |")

    counts: dict[str, int] = {}
    for r in selected:
        counts[r["result"]] = counts.get(r["result"], 0) + 1
    warnings = [f"identical result '{v}' on {n} rows (auto-suspect)" for v, n in sorted(counts.items()) if n > 1]
    return "\n".join(lines), warnings


def inject_comparison_table(report: str, table: str) -> str:
    if "{{COMPARISON_TABLE}}" in report:
        return report.replace("{{COMPARISON_TABLE}}", table)
    m = re.search(r"(?im)^#{2,3}\s*3\..*comparison table.*$", report)
    if m:
        return report[:m.end()] + "\n\n" + table + "\n" + report[m.end():]
    return report + "\n\n## 3. Comparison table\n\n" + table + "\n"


def clean_model_text(text: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return t.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = clean_model_text(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def parse_json_array(text: str) -> list[Any]:
    cleaned = clean_model_text(text)
    try:
        v = json.loads(cleaned)
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            for val in v.values():
                if isinstance(val, list):
                    return val
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return []


# --------------------------------------------------------------------------- #
# Hardware monitor — ONE code path that auto-detects the accelerator backend:
#   * NVIDIA GPU  -> nvidia-smi
#   * Furiosa NPU -> furiosa-smi
# Both are normalized to the same device schema so the HUD + energy integrator
# work unchanged on either platform. Force with DEVICE_BACKEND=nvidia|furiosa.
# --------------------------------------------------------------------------- #
DEVICE_BACKEND = env("DEVICE_BACKEND", "auto").lower()  # auto | nvidia | furiosa | none
_BACKEND: dict[str, Any] = {"resolved": None}


async def detect_backend() -> str:
    """Resolve (and cache) which accelerator monitor is actually present."""
    if DEVICE_BACKEND in ("nvidia", "furiosa", "none"):
        return DEVICE_BACKEND
    if _BACKEND["resolved"]:
        return _BACKEND["resolved"]
    nv = await run_command("nvidia-smi", "--query-gpu=index", "--format=csv,noheader")
    if nv and not nv.startswith("ERROR") and re.search(r"\d", nv):
        _BACKEND["resolved"] = "nvidia"
    else:
        fr = await run_command("furiosa-smi", "info")
        _BACKEND["resolved"] = "furiosa" if (fr and not fr.startswith("ERROR") and "npu" in fr.lower()) else "none"
    return _BACKEND["resolved"]


@app.get("/api/monitor")
async def monitor() -> dict[str, Any]:
    devices = await probe_devices()
    return {"timestamp": time.time(), "devices": devices,
            "summary": await device_summary(devices)}


async def probe_devices() -> list[dict[str, Any]]:
    backend = await detect_backend()
    if backend == "nvidia":
        return await nvidia_smi_devices()
    if backend == "furiosa":
        return await furiosa_smi_devices()
    return []


async def device_summary(devices: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    backend = await detect_backend()
    if devices is None:
        devices = await probe_devices()
    archs = [str(d.get("arch")) for d in devices if d.get("arch")]
    default_label = {"nvidia": "GPU", "furiosa": "RNGD", "none": "device"}[backend]
    label = max(set(archs), key=archs.count) if archs else default_label
    vendor = {"nvidia": "NVIDIA", "furiosa": "FuriosaAI", "none": "—"}[backend]
    count = len(devices)
    return {
        "backend": backend,
        "vendor": vendor,
        "label": label,
        "deviceCount": count,
        "shortLabel": f"{count}× {label}" if count else "no accelerators",
        "totalPowerW": round(sum(float(d.get("powerW") or 0) for d in devices), 2),
        "totalPowerLimitW": round(sum(float(d.get("powerLimitW") or 0) for d in devices), 2),
        "avgTempC": round(sum(float(d.get("tempC") or 0) for d in devices) / max(count, 1), 1),
        "rngdCount": count,  # legacy alias kept so old clients don't break
    }


def _num(v: Any) -> float | None:
    m = re.search(r"[-+]?[\d.]+", str(v))
    return float(m.group(0)) if m else None


def _nvidia_arch(name: str) -> str:
    """'NVIDIA RTX PRO 6000 Blackwell Server Edition' -> 'RTX PRO 6000 Blackwell'."""
    s = re.sub(r"^NVIDIA\s+", "", str(name).strip())
    s = re.sub(r"\s+(Server Edition|Workstation Edition|Edition|Laptop GPU)$", "", s, flags=re.I)
    return s.strip() or str(name).strip()


async def nvidia_smi_devices() -> list[dict[str, Any]]:
    """Per-GPU power/temp/util from nvidia-smi, ordered by index, normalized to the
    shared device schema (device=gpu<idx>) so the HUD/grid + energy code are reused."""
    out = await run_command(
        "nvidia-smi",
        "--query-gpu=index,name,power.draw,power.limit,temperature.gpu,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    devices: dict[int, dict[str, Any]] = {}
    for line in out.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 6 or not cells[0].isdigit():
            continue
        idx = int(cells[0])
        devices[idx] = {
            "device": f"gpu{idx}",
            "vendor": "NVIDIA",
            "arch": _nvidia_arch(cells[1]),
            "firmware": None,
            "tempC": _num(cells[4]),
            "powerW": _num(cells[2]),
            "powerLimitW": _num(cells[3]),
            "liveness": "alive",
            "avgCoreUtilization": _num(cells[5]),
        }
    return [devices[k] for k in sorted(devices)]


async def furiosa_smi_devices() -> list[dict[str, Any]]:
    """Per-NPU power/temp/util from furiosa-smi (info + status), normalized to the
    shared schema. Selected automatically on Furiosa RNGD hosts."""
    info = await run_command("furiosa-smi", "info")
    devices = parse_device_info(info)
    status = await run_command("furiosa-smi", "status")
    merge_device_status(devices, status)
    for d in devices.values():
        d.setdefault("vendor", "FuriosaAI")
        d.setdefault("powerLimitW", None)
    return [devices[k] for k in sorted(devices)]


async def run_command(*args: str) -> str:
    try:
        p = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(p.communicate(), timeout=5)
    except Exception as exc:
        return f"ERROR: {exc}"
    return out.decode(errors="replace") if not p.returncode else err.decode(errors="replace")


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")] if line.startswith("|") else []


def parse_device_info(output: str) -> dict[str, dict[str, Any]]:
    devices: dict[str, dict[str, Any]] = {}
    for line in output.splitlines():
        cells = split_row(line)
        if len(cells) < 6 or cells[1] == "Device" or not cells[1].startswith("npu"):
            continue
        pm = re.search(r"([\d.]+)", cells[4])
        tm = re.search(r"([\d.]+)", cells[3])
        devices[cells[1]] = {"arch": cells[0], "device": cells[1], "firmware": cells[2],
                             "tempC": float(tm.group(1)) if tm else None,
                             "powerW": float(pm.group(1)) if pm else None,
                             "liveness": "unknown", "avgCoreUtilization": None}
    return devices


def merge_device_status(devices: dict[str, dict[str, Any]], output: str) -> None:
    current = None
    cores: dict[str, list[float]] = {d: [] for d in devices}
    for line in output.splitlines():
        cells = split_row(line)
        if len(cells) < 5:
            continue
        if cells[0] == "rngd" and cells[1].startswith("npu"):
            current = cells[1]
            if current in devices:
                devices[current]["liveness"] = cells[2]
        um = re.search(r"Core\s+\d+:\s+([\d.]+)%", cells[-1])
        if um and current in cores:
            cores[current].append(float(um.group(1)))
    for d, vals in cores.items():
        if vals:
            devices[d]["avgCoreUtilization"] = round(sum(vals) / len(vals), 2)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(env("PORT", "8080")))

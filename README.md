# Research Swarm

A FuriosaAI live demo of a **large agentic swarm**. A `Qwen3 32B` master
orchestrates **60+ worker agents** (`Llama 3.1 8B` + `Qwen3 8B`) that, for a
single topic, ingest ~50 papers, extract a structured card per paper (map),
cluster them, analyze from **8 angles + 5 per-cluster deep-dives**, ground the
claims, and synthesize a report — streaming every agent's tokens to the browser
over SSE, with **live `furiosa-smi` power** integrated into watt-hours.

The point of the demo: dozens of agents run mass inference concurrently while
total power stays flat (~1.2 kW) — and you can see it, in real time, next to a
GPU comparison.

## Concept workflow

```
Topic
  └─ ① Qwen3 32B Master  — plan · cluster · synthesize · quality gate
       └─ ② Ingest → Knowledge DB        (arXiv 50 papers · mock fallback)
            └─ ③ Map Extractor ×50       (Llama 8B · Qwen3 8B — per-paper cards)
                 └─ Cluster · taxonomy
                      ├─ ④ Analyst bots ×8         (8 angles in parallel)
                      └─    Cluster deep-dive ×5    (top-5 themes)
                           └─ Grounding critic
                                └─ ⑤ Report Synthesizer → Final report

Telemetry (every stage): power (furiosa-smi → Wh) + tokens in/out
                         → SSE → live visualization (swarm grid · streams · HUD · comparator)
```

50 papers → **67 agents**: master 1 · ingest 1 · map 50 · analysts 8 · deep-dives 5 · grounding 1 · synthesis 1. Scales with `MAX_PAPERS` (100 → 117).

## Reproducible runs (fixed DB + greedy decoding)

For a fair GPU-vs-Furiosa comparison every run must analyze the **same papers in
the same order** and decode **deterministically**:

- `data/papers.json` — the canonical corpus (the "DB"), built once with `build_db.py`. `phase_ingest` always loads it, so the input is frozen. Every paper includes a `text` field; today it is `title + authors + abstract` with `text_source=arxiv_abstract`.
- `data/analysis.json` — the fixed analysis spec (8 angles, 5 clusters) and the decoding config.
- Decoding is **greedy**: `temperature=0`, `top_p=1`, `n=1`, fixed `seed=0` (sent on every model call). Clustering, worker assignment, card ordering, and synthesis section ordering are deterministic too. This makes Furiosa and a GPU follow the same logical path (bit-identical output additionally needs identical weights/precision/kernels).
- Exact token in/out repeatability is guaranteed by the deterministic response cache: with `DETERMINISTIC_CACHE=1`, the first successful live model call for a fixed prompt/model/seed is stored in `data/cache/`; later runs stream that cached response and reuse the same usage counts. Use the replay selector for a fully fixed end-to-end demo run.
- Each run writes replayable artifacts: `data/runs/<run_id>.jsonl`, `data/runs/<run_id>.manifest.json`, `data/cards/<run_id>.json`, and `data/reports/<run_id>.md`.

Build / refresh the DB:

```bash
python build_db.py                 # fetch ~50 real arXiv papers (needs network)
python build_db.py --offline       # deterministic synthetic corpus (no network)
python build_db.py --topic "kv-cache compression" --max 80
```

A frozen synthetic `data/papers.json` ships in the repo so the demo runs offline;
run `build_db.py` on the box to replace it with real arXiv metadata.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # edit endpoints if needed
python build_db.py          # (optional) fetch real papers; a synthetic DB already ships
./run.sh                    # or: uvicorn app:app --host 0.0.0.0 --port 8080
```

Open `http://<host>:8080`. The comparator view is at `/static/comparator.html`.
The main UI shows DB fingerprint, greedy decoding settings, the current `run_id`,
and a replay selector for saved runs.

## Run modes — `RESEARCH_MODE`

| mode | behavior |
|------|----------|
| `auto` (default) | health-check the master endpoint; **live** if reachable, else **mock** |
| `live` | call the real Qwen3 32B / Llama 3.1 8B / Qwen3 8B endpoints + arXiv |
| `mock` | bundled 50-paper dataset + synthetic streaming + synthetic power — no hardware/network |

`auto` means the demo always runs: if the FuriosaAI endpoints are up, it uses
them and reports real `furiosa-smi` power; otherwise it falls back to a
deterministic mock so a laptop can still show the full flow.

## Running on the real FuriosaAI box

1. Ensure the three vLLM/OpenAI-compatible endpoints are serving (ports 8000/8001/8002 by default) and `furiosa-smi` is on `PATH`.
2. Set `RESEARCH_MODE=live` (or leave `auto`) and the `*_BASE_URL` / `*_MODEL` in `.env`.
3. `./run.sh` and open the page; the HUD shows measured power and accumulated Wh.

## API

| route | description |
|-------|-------------|
| `POST /api/research` | SSE stream of the whole run (events below) |
| `GET /api/monitor` | `furiosa-smi` device power/temp snapshot |
| `GET /api/config` | endpoints, analysts, milestones, power, mode |
| `GET /api/runs` | latest saved run manifests for replay |
| `GET /api/runs/{run_id}` | saved SSE events for one run |

### SSE events

`run_start` · `agent_register` (builds the 60+ grid) · `agent_status` ·
`agent_delta` (token stream) · `token_usage` · `milestone_start` /
`milestone_done` (elapsed, cumulative tokens, energy Wh) · `paper_found` ·
`map_progress` · `card_done` · `cluster_done` · `analyst_done` ·
`report_delta` / `synthesis_complete` · `power_sample` (watts, cumWh) ·
`gate_result` · `run_complete`.

## Layout

```
app.py              backend orchestration (phases, telemetry, live/mock)
build_db.py         canonical DB builder (arXiv/synthetic + text field)
mock.py             offline dataset + synthetic streaming/power
static/index.html   live demo UI
static/app.js       SSE consumer + swarm grid + HUD + report
static/styles.css   dark FuriosaAI theme
static/comparator.html   Furiosa-vs-GPU energy comparator
data/papers.json    fixed corpus DB
data/analysis.json  fixed analyst/decoding spec
data/runs/          replayable SSE event logs (generated)
data/cards/         per-run extracted cards (generated)
data/reports/       per-run final reports (generated)
data/cache/         deterministic model response cache (generated)
run.sh  .env.example  requirements.txt
```

## Roadmap

- Full-text PDF download + chunking + embeddings (vector-DB RAG) beyond abstracts.
- Quality-gate re-run loop (auto re-ingest / re-analyze weak clusters).
- Replace illustrative GPU power/speed with measured `nvidia-smi` benchmarks.
- Export report to PDF.

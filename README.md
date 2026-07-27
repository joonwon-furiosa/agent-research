# Research Swarm

A FuriosaAI live demo of a **large agentic swarm**. A `Qwen3 32B` master
orchestrates **60+ worker agents** (`Llama 3.1 8B` + `Qwen3 8B`) that, for a
single topic, load ~50 cached papers, extract a structured card per paper (map),
build a 5-theme taxonomy, analyze from **8 angles + 5 per-theme deep-dives**,
ground and revise the claims, then synthesize a report — streaming every agent's
tokens to the browser over SSE, with **live `furiosa-smi` power** integrated into
watt-hours.

The point of the demo: dozens of agents run mass inference concurrently while
total power stays flat (~1.2 kW) — and you can see it, in real time, next to a
GPU comparison.

## Workflow

A single topic flows top-down through four token-spending stages. The `Qwen3 32B`
master **plans**, builds the **taxonomy**, and **synthesizes**; `Llama 3.1 8B` +
`Qwen3 8B` workers do the per-paper and per-angle work in parallel. Every stage
streams power and tokens to the dashboard over SSE.

```mermaid
flowchart TD
  U([Topic · user input]):::io --> P

  P["① Plan — Master · Qwen3-32B<br/>research questions &amp; strategy<br/>npu0–3"]:::master
  P --> DB[("Knowledge DB — cached<br/>fixed 50 papers · no live fetch")]:::data
  DB --> MAP["② Map — Workers · Llama-3.1-8B + Qwen3-8B<br/>one structured card per paper<br/>problem · method · results · limits<br/>parallel ×50, 24 concurrent · npu4–7"]:::worker

  subgraph A["③ Analyze"]
    direction TB
    TAX["Taxonomy — Master · Qwen3-32B<br/>define 5 themes → assign every paper"]:::master
    TAX --> V1["8 Analysts — draft v1<br/>structured, evidence-cited"]:::worker
    V1 --> CR["Grounding critic<br/>flag unsupported / overstated claims"]:::critic
    CR --> V2["8 Analysts — revise v2<br/>keep only valid citations"]:::worker
    TAX --> DD["5 Deep-dives<br/>one per theme"]:::worker
  end

  MAP --> TAX

  V2 --> SY["④ Synthesize — Master · Qwen3-32B<br/>final report: taxonomy · comparison · trends · gaps"]:::master
  DD --> SY

  SY --> G{"Quality gate<br/>coverage · grounding · citation check · theme balance"}:::gate
  G -->|pass| OUT([Final report · downloadable .md]):::io
  G -.->|fail → recommend re-analyze| TAX

  MAP -.-> T
  A -.-> T
  SY -.-> T
  T[/"Telemetry, every stage:<br/>furiosa-smi power → Wh · tokens in/out → SSE → live dashboard"/]:::tel

  classDef io fill:#15151b,stroke:#9aa3b2,color:#ffffff;
  classDef master fill:#0b3b2e,stroke:#2bb98a,color:#d7f5e9;
  classDef worker fill:#0e2a44,stroke:#5aa6f0,color:#cfe6ff;
  classDef critic fill:#3a2a0c,stroke:#e0942f,color:#f4d9ad;
  classDef data fill:#1b1b22,stroke:#8a8f9c,color:#e3e3e8;
  classDef gate fill:#3a1414,stroke:#f0502f,color:#ffd2c6;
  classDef tel fill:#241a33,stroke:#9a90f0,color:#e6e1f7;
```

**50 papers → 67 agents:** master 1 · map 50 · taxonomy 1 · analysts 8 ·
deep-dives 5 · grounding 1 · synthesis 1. The 8 analysts run **twice** (draft →
revise) on the same agent ids, so Analyze performs ~16 analyst inferences plus
the grounding pass. Scales with `MAX_PAPERS`.

> The quality gate is a **signal**: on fail it flags weak grounding / collapsed
> themes and recommends re-analyzing (the auto re-run loop is on the roadmap).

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

1. Install `furiosa-llm`, `screen`, and ensure `furiosa-smi` is on `PATH`.
2. Set `RESEARCH_MODE=live` (or leave `auto`) and the `*_BASE_URL` / `*_MODEL` in `.env`.
3. `./run.sh` — by default this also runs `./serve_models.sh`, which starts the three
   model endpoints in detached `screen` sessions if they are not already up:
   - `qwen32b` → Qwen3-32B-FP8 on `:8000` (npu0–3)
   - `llama8b` → Llama-3.1-8B-Instruct on `:8001` (npu4–5, `-dp 2`)
   - `qwen8b` → Qwen3-8B-FP8 on `:8002` (npu6–7, `-dp 2`)
4. Open the page; the HUD shows measured power and accumulated Wh.

Skip model bring-up with `START_MODEL_SERVES=0 ./run.sh`, or run serves alone via
`./serve_models.sh`. Attach with `screen -r qwen32b` / `llama8b` / `qwen8b`.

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
serve_models.sh     screen + furiosa-llm serve for :8000/:8001/:8002
run.sh              optional model bring-up, then uvicorn on :8080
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
.env.example  requirements.txt
```

## Roadmap

- Full-text PDF download + chunking + embeddings (vector-DB RAG) beyond abstracts.
- Quality-gate re-run loop (auto re-ingest / re-analyze weak clusters).
- Replace illustrative GPU power/speed with measured `nvidia-smi` benchmarks.
- Export report to PDF.

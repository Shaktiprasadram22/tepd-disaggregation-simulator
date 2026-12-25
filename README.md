# TEPD Disaggregation Simulator

A full-stack simulator for the serving architecture in Cloudflare's article
[**Beyond prefill-decode: scaling open-weight multimodal LLMs with TEPD
disaggregation**](https://blog.cloudflare.com/tepd-disaggregation)
(published 2026-12-23; found via my
[ai-learning-daily](https://github.com/Shaktiprasadram22/ai-learning-daily)
reading list).

FastAPI backend + React dashboard over a discrete-event simulation engine
that compares three ways of organising the tokenize → encode → prefill →
decode pipeline: **monolithic**, **prefill-decode (PD)**, and
**tokenize-encode-prefill-decode (TEPD)** disaggregation.

## The idea from the article

Serving a multimodal LLM is not just prefill and decode. Before prefill, a
request must be **tokenized** (CPU work) and its images run through a
**vision encoder** (GPU work). When those stages live on the prefill pod:

- one tokenizer worker can queue every request behind a single large one,
  leaving GPUs idle;
- the vision encoder's GPU memory is mostly idle, yet it shrinks the memory
  available for KV cache;
- an encoder failure can take a whole prefill pod down;
- scaling any stage means scaling the expensive prefill GPUs too.

Cloudflare split all four stages into independently scalable pools —
**tokenize, encode, prefill, decode (TEPD)** — orchestrated by their load
balancer. Two details make it more than "more pools":

1. **KV-cache-aware routing.** With the exact token sequence known up
   front, the balancer estimates each prefill GPU's cached prefix (via a
   page-hash index over GPU/host/distributed cache tiers) and routes to
   minimise time to first token (TTFT), with no session-affinity hints.
2. **Skipping redundant encoding.** Images fully covered by a reusable
   cached prefix are never re-encoded; if the cache view was stale, the
   prefill pod fails fast and the balancer retries.

They report production results of **51.9% lower p95 TTFT** while serving
**24.2% more prompt tokens per second**, with the tokenizer on CPUs and
only four single-GPU encoder replicas for the whole deployment.

## What this project does

```mermaid
flowchart LR
    subgraph frontend["React dashboard (Vite + TypeScript)"]
        UI["Workload designer · charts · sweeps · run history"]
    end
    subgraph backend["FastAPI backend"]
        API["REST API"] --> ENG["Discrete-event engine"]
        API --> DB[("SQLite run store")]
    end
    UI -->|"/api"| API
    ENG --> ARCH["monolithic vs pd vs tepd"]
```

The engine (`tepd_sim/engine.py`, stdlib-only Python) models:

- **Stage pools with FIFO queueing** — tokenizer, encoder (TEPD only),
  prefill (per-worker queues), decode; per-stage utilisation and
  queue-depth time series.
- **Tiered KV-cache pages** — fixed-size (16-token) pages with chained
  prefix hashing; L1 (GPU) / L2 (host DRAM) / L3 (distributed) hit tiers
  with different load costs. Monolithic/PD pods only reuse their local L1.
- **Routing policies** — KV-cache-aware routing vs round-robin (TEPD).
- **Encoder skip + stale-cache retry** — cached images aren't re-encoded;
  a configurable fraction of skips fail fast and retry, as in the article.
- **Chunked prefill** — long prefills requeue between chunks so short
  requests aren't stuck behind them.
- **Continuous-batching decode** — decode workers run batches of
  concurrent sequences with a per-sequence slowdown.
- **Autoscaling** — optional tokenizer/encoder scale-up under queue
  pressure, with scale events and cost accounting.
- **Arrival patterns** — steady, Poisson, and burst traffic; conversation
  follow-ups that re-send cached prefixes and images.

The dashboard lets you design a workload, run all three architectures on
it, compare TTFT percentiles / stage utilisation / queue depth over time /
cache-tier hits, sweep one parameter across values, browse persisted run
history, and export runs as JSON/CSV.

## Quickstart

### Docker (recommended)

```sh
docker compose up --build
# dashboard: http://localhost:5173   API: http://localhost:8000/api/health
```

### Local development

Backend (Python 3.12):

```sh
python3 -m venv .venv && .venv/bin/pip install -r backend/requirements-dev.txt
.venv/bin/uvicorn app.main:app --app-dir backend --port 8000
```

Frontend (Node 24), in another terminal:

```sh
cd frontend && npm ci && npm run dev   # http://localhost:5173
```

### CLI (no server needed)

The v1 command-line interface still works, now on the v2 engine:

```sh
python3 -m tepd_sim
python3 -m tepd_sim --image-share 0.8 --arrival-pattern burst --autoscaling
python3 -m tepd_sim --json
```

### Tests

```sh
.venv/bin/python -m pytest backend/tests tests -q   # engine + API
python3 -m unittest discover -s tests               # engine only, no deps
cd frontend && npm run build                        # typecheck + build
```

## Sample results

Default workload (300 requests, 45% with images, 35% cache-hit follow-ups,
Poisson arrivals, seed 7), actual output of `python3 -m tepd_sim`:

```text
architecture   TTFT p50   TTFT p95  total p95  prompt tok/s   cost  skipped encodes
-----------------------------------------------------------------------------------
monolithic     5364.6ms  10659.7ms  10993.8ms        61,894    7.1                0
pd             1891.6ms   3751.1ms   4211.4ms       115,831    7.2                0
tepd            105.1ms    441.2ms   1185.0ms       214,458    9.0              119

Stage utilisation / max queue depth:
  monolithic   tokenizer=94%/q230, prefill=32%/q3, decode=17%/q1
  pd           tokenizer=88%/q162, prefill=60%/q7, decode=32%/q1
  tepd         tokenizer=41%/q1, encoder=42%/q2, prefill=65%/q14, decode=59%/q4
```

The story matches the article's diagnosis: the monolithic stack is
tokenizer-bound (94% utilised, queue depth 230) while its GPUs idle; PD
helps but tokenization still queues; TEPD's cheap CPU tokenizer pool and
separate encoder pool move the bottleneck back to prefill, where it
belongs. TEPD costs more "cost units" because it runs extra pools — the
article's point is those pools are cheap compared with the prefill
capacity they unblock. Try `--routing-policy round_robin` with a high
`--cache-hit-share` to see what cache-aware routing buys.

## API overview

| Endpoint | Description |
|---|---|
| `GET /api/health` | Liveness check |
| `POST /api/runs` | Run a comparison (workload + options), persist it, return results |
| `GET /api/runs` | List past runs with headline TTFT p95 per architecture |
| `GET /api/runs/{id}` | Full run detail (config, per-arch metrics, time series) |
| `GET /api/runs/{id}/export?format=json\|csv` | Download a run |
| `POST /api/sweeps` | Vary one parameter (`image_share`, `cache_hit_share`, `arrival_gap_ms`, `requests`) across values |

Interactive docs at `http://localhost:8000/docs` when the backend is up.
Run history is stored in SQLite (`TEPD_DB_PATH`, default
`backend/data/runs.db`; a Docker volume under compose).

## Project layout

```text
tepd_sim/            simulation engine (stdlib only) + CLI
  engine.py          discrete-event engine, KV-cache model, sweeps
  simulator.py       v1 compatibility layer over the engine
  __main__.py        python3 -m tepd_sim
backend/
  app/main.py        FastAPI routes
  app/models.py      pydantic request models
  app/store.py       SQLite run store
  tests/             API tests (TestClient)
  Dockerfile
frontend/            React + Vite + TypeScript dashboard
  src/App.tsx        dashboard UI
  src/api.ts         typed API client
  src/charts.tsx     hand-rolled SVG charts
  Dockerfile         node build -> nginx, /api proxied to backend
tests/               engine + compatibility tests (unittest)
docker-compose.yml   backend + frontend stack
.github/workflows/   CI: backend tests, CLI smoke test, frontend build
```

## Honest limitations

- Service-time constants are invented for teaching. The numbers show
  *where* queueing and redundant work appear, not what any real system
  achieves — Cloudflare's measured results are in the article.
- Decode batching, cache tiers, and autoscaling are approximations:
  no real batching scheduler, no network transfer costs, no memory
  capacity limits or eviction policy beyond page identity.
- Requests are synthetic (fixed prompt/output size menus, conversation
  follow-ups with uniformly random cached fractions).
- The API is a local/portfolio service: no auth, no rate limiting beyond
  request-size validation.

## Attribution

Independent learning project, not affiliated with Cloudflare. The article,
its title, and the production figures quoted above belong to Cloudflare;
read the original: <https://blog.cloudflare.com/tepd-disaggregation>

Code is MIT-licensed (see `LICENSE`).

"""FastAPI backend for the TEPD disaggregation simulator.

Endpoints:
    GET  /api/health
    POST /api/runs                      run a comparison, persist it
    GET  /api/runs                      list past runs (summaries)
    GET  /api/runs/{id}                 full run detail
    GET  /api/runs/{id}/export          download run as JSON or CSV
    POST /api/sweeps                    vary one parameter across values

The simulation engine itself lives in the shared ``tepd_sim`` package at
the repository root, so the CLI and the API run identical code.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response

# Make the repo-root tepd_sim package importable in local dev and Docker
# (in Docker the package is copied next to backend/; see backend/Dockerfile).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tepd_sim import engine  # noqa: E402

from .models import RunConfig, SweepRequest  # noqa: E402
from .store import RunStore  # noqa: E402

app = FastAPI(
    title="TEPD Disaggregation Simulator",
    description="Compare monolithic, prefill-decode and TEPD serving for "
                "multimodal LLMs. Showcases Cloudflare's TEPD article.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store = RunStore()


def _workload_config(config: RunConfig) -> engine.WorkloadConfig:
    return engine.WorkloadConfig(
        requests=config.requests, seed=config.seed,
        image_share=config.image_share,
        cache_hit_share=config.cache_hit_share,
        arrival_gap_ms=config.arrival_gap_ms,
        arrival_pattern=config.arrival_pattern)


def _sim_options(config: RunConfig) -> dict:
    return {
        "routing_policy": config.routing_policy,
        "chunked_prefill": config.chunked_prefill,
        "continuous_batching": config.continuous_batching,
        "autoscaling": config.autoscaling,
        "pool_overrides": config.pool_overrides.model_dump(),
    }


def _run_comparison(config: RunConfig) -> list[dict]:
    workload_config = _workload_config(config)
    workload = engine.make_workload(workload_config)
    results = []
    for arch in config.architectures:
        sim_config = engine.SimConfig(
            architecture=arch, workload=workload_config,
            **_sim_options(config))
        results.append(engine.simulate(sim_config, workload).summary())
    return results


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/runs", status_code=201)
def create_run(config: RunConfig) -> dict:
    results = _run_comparison(config)
    return store.create(config.model_dump(), results)


@app.get("/api/runs")
def list_runs(limit: int = Query(default=50, ge=1, le=200)) -> dict:
    return {"runs": store.list(limit)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: int) -> dict:
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return run


@app.get("/api/runs/{run_id}/export")
def export_run(run_id: int,
               format: str = Query(default="json", pattern="^(json|csv)$")):
    run = store.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    if format == "json":
        return Response(
            content=json.dumps(run, indent=2),
            media_type="application/json",
            headers={"Content-Disposition":
                     f'attachment; filename="tepd-run-{run_id}.json"'})
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["architecture", "requests", "ttft_p50_ms", "ttft_p95_ms",
                     "ttft_p99_ms", "total_p50_ms", "total_p95_ms",
                     "prompt_tokens_per_sec", "requests_per_sec",
                     "makespan_ms", "cost_units", "skipped_encodes",
                     "stale_retries", "cache_hit_rate"])
    for r in run["results"]:
        writer.writerow([r["architecture"], r["requests"], r["ttft_p50_ms"],
                         r["ttft_p95_ms"], r["ttft_p99_ms"], r["total_p50_ms"],
                         r["total_p95_ms"], r["prompt_tokens_per_sec"],
                         r["requests_per_sec"], r["makespan_ms"],
                         r["cost_units"], r["skipped_encodes"],
                         r["stale_retries"], r["cache"]["hit_rate"]])
    return PlainTextResponse(
        content=buffer.getvalue(), media_type="text/csv",
        headers={"Content-Disposition":
                 f'attachment; filename="tepd-run-{run_id}.csv"'})


@app.post("/api/sweeps")
def create_sweep(request: SweepRequest) -> dict:
    config = request.config
    try:
        points = engine.sweep(
            _workload_config(config), request.parameter, request.values,
            architectures=tuple(config.architectures),
            **_sim_options(config))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"parameter": request.parameter, "points": points}

"""API tests via FastAPI TestClient with a throwaway SQLite database."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Point the store at a temp DB before importing the app.
_tmp = tempfile.mkdtemp(prefix="tepd-test-")
os.environ["TEPD_DB_PATH"] = str(Path(_tmp) / "runs.db")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_and_fetch_run():
    response = client.post("/api/runs", json={"requests": 60, "seed": 5})
    assert response.status_code == 201
    run = response.json()
    assert run["id"] >= 1
    assert run["config"]["requests"] == 60
    archs = [r["architecture"] for r in run["results"]]
    assert archs == ["monolithic", "pd", "tepd"]
    tepd = run["results"][2]
    assert tepd["ttft_p95_ms"] > 0
    assert "encoder" in tepd["stages"]
    assert len(tepd["time_series"]) == 60

    fetched = client.get(f"/api/runs/{run['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == run["id"]


def test_list_runs_has_headline():
    client.post("/api/runs", json={"requests": 30})
    response = client.get("/api/runs")
    assert response.status_code == 200
    runs = response.json()["runs"]
    assert runs
    assert "tepd_ttft_p95_ms" in runs[0]["headline"]


def test_missing_run_404():
    assert client.get("/api/runs/999999").status_code == 404
    assert client.get("/api/runs/999999/export").status_code == 404


def test_export_json_and_csv():
    run = client.post("/api/runs", json={"requests": 30}).json()
    as_json = client.get(f"/api/runs/{run['id']}/export?format=json")
    assert as_json.status_code == 200
    assert as_json.json()["id"] == run["id"]
    as_csv = client.get(f"/api/runs/{run['id']}/export?format=csv")
    assert as_csv.status_code == 200
    lines = as_csv.text.strip().splitlines()
    assert lines[0].startswith("architecture,requests,ttft_p50_ms")
    assert len(lines) == 4  # header + 3 architectures
    assert client.get(f"/api/runs/{run['id']}/export?format=xml").status_code == 422


def test_sweep():
    response = client.post("/api/sweeps", json={
        "config": {"requests": 50},
        "parameter": "image_share",
        "values": [0.1, 0.9],
    })
    assert response.status_code == 200
    body = response.json()
    assert body["parameter"] == "image_share"
    assert [p["value"] for p in body["points"]] == [0.1, 0.9]
    assert len(body["points"][0]["results"]) == 3


def test_validation_rejects_bad_config():
    assert client.post("/api/runs", json={"requests": 0}).status_code == 422
    assert client.post("/api/runs", json={"image_share": 2}).status_code == 422
    assert client.post("/api/runs",
                       json={"architectures": ["nope"]}).status_code == 422


def test_pool_overrides_and_options_round_trip():
    response = client.post("/api/runs", json={
        "requests": 40, "arrival_pattern": "burst", "autoscaling": True,
        "pool_overrides": {"tokenizer": 4},
        "architectures": ["tepd"],
    })
    assert response.status_code == 201
    result = response.json()["results"][0]
    assert result["architecture"] == "tepd"
    assert result["stages"]["tokenizer"]["workers"] >= 4

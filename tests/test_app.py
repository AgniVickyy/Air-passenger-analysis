"""API + model tests. Run: pytest tests/ -v (requires models/ from train.py)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # lifespan loads artifacts
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["observations"] == 144
    assert body["holdout_metrics"]["mape_pct"] < 10


def test_history(client):
    r = client.get("/api/history")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 144
    assert body["start"] == "1949-01"
    assert body["end"] == "1960-12"
    assert body["series"][0] == {"month": "1949-01", "passengers": 112}


def test_forecast_default(client):
    r = client.post("/api/forecast", json={})
    assert r.status_code == 200
    body = r.json()
    assert body["steps"] == 24
    assert len(body["forecast"]) == 24
    first = body["forecast"][0]
    assert first["month"] == "1961-01"
    # CI ordering and positivity
    for p in body["forecast"]:
        assert p["lower_95"] < p["passengers"] < p["upper_95"]
        assert p["lower_95"] > 0


def test_forecast_growth_and_seasonality(client):
    r = client.post("/api/forecast", json={"steps": 12})
    fc = r.json()["forecast"]
    vals = {p["month"]: p["passengers"] for p in fc}
    # 1961 forecasts should exceed 1960 lows and peak in summer
    peak_month = max(fc, key=lambda p: p["passengers"])["month"]
    assert peak_month in ("1961-06", "1961-07", "1961-08")
    assert vals["1961-01"] > 400  # 1960-01 was 417; trend continues


def test_forecast_validation(client):
    assert client.post("/api/forecast", json={"steps": 0}).status_code == 422
    assert client.post("/api/forecast", json={"steps": 61}).status_code == 422
    assert client.post("/api/forecast", json={"steps": "abc"}).status_code == 422


def test_decompose(client):
    r = client.get("/api/decompose")
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "multiplicative"
    assert len(body["trend"]) == 144
    # First 6 trend values are None (centered MA window)
    assert body["trend"][0]["value"] is None
    assert body["trend"][72]["value"] is not None


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "AirCast" in r.text

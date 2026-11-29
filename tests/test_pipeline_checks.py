import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_app_entrypoint_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_rejects_excessive_charger_kw():
    payload = {
        "battery_start_pct": 25.0,
        "session_minutes": 40.0,
        "charger_kw": 160.0,
        "temp_c": 28.0,
        "vehicle_age_yr": 2,
        "queue_before": 1,
        "vehicle": "Tata Nexon EV",
        "station_type": "Mall",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_rejects_freezing_temperature():
    payload = {
        "battery_start_pct": 30.0,
        "session_minutes": 35.0,
        "charger_kw": 50.0,
        "temp_c": 1.5,
        "vehicle_age_yr": 3,
        "queue_before": 0,
        "vehicle": "MG ZS EV",
        "station_type": "Highway",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_psi_identical_distributions_near_zero():
    rng = np.random.default_rng(42)
    ref = rng.normal(50, 10, size=500)
    cur = rng.normal(50, 10, size=500)
    bins = np.quantile(ref, np.linspace(0, 1, 11))
    bins[0], bins[-1] = -np.inf, np.inf
    ref_pct = np.clip(np.histogram(ref, bins=bins)[0] / len(ref), 1e-6, 1.0)
    cur_pct = np.clip(np.histogram(cur, bins=bins)[0] / len(cur), 1e-6, 1.0)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    assert psi < 0.05

"""Pytest suite covering model loading, FastAPI health, predictions, and validation."""

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.config import DISEASE_NAMES, DISEASES, MODELS_DIR


def _sample_payload(disease: str) -> dict:
    return {field: spec["default"] for field, spec in DISEASES[disease]["fields"].items()}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] == len(DISEASE_NAMES)
    for d in DISEASE_NAMES:
        assert d in body["diseases"]


def test_diseases_endpoint(client):
    resp = client.get("/diseases")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body["diseases"].keys()) == set(DISEASE_NAMES)
    for d in DISEASE_NAMES:
        assert "fields" in body["diseases"][d]
        assert len(body["diseases"][d]["fields"]) > 0


@pytest.mark.parametrize("disease", DISEASE_NAMES)
def test_models_load_and_predict_directly(disease):
    model_path = MODELS_DIR / f"{disease}_model.joblib"
    cols_path = MODELS_DIR / f"{disease}_columns.joblib"
    assert model_path.exists(), f"Missing {model_path}"
    assert cols_path.exists(), f"Missing {cols_path}"

    model = joblib.load(model_path)
    columns = joblib.load(cols_path)
    sample = _sample_payload(disease)
    df = pd.DataFrame([[sample[c] for c in columns]], columns=columns)

    pred = int(model.predict(df)[0])
    prob = float(model.predict_proba(df)[0, 1])
    assert pred in (0, 1)
    assert 0.0 <= prob <= 1.0


@pytest.mark.parametrize("disease", DISEASE_NAMES)
def test_api_predict_valid_sample(client, disease):
    payload = _sample_payload(disease)
    resp = client.post(f"/predict/{disease}", json=payload)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["disease"] == disease
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["risk_level"] in ("low", "medium", "high")
    assert "Not medical advice" in body["disclaimer"]


def test_api_unknown_disease_rejected(client):
    resp = client.post("/predict/flu", json={"age": 30})
    assert resp.status_code == 404
    assert "Unknown disease" in resp.json()["detail"]["error"]


def test_api_out_of_range_value_rejected(client):
    payload = _sample_payload("diabetes")
    payload["Glucose"] = -50.0
    resp = client.post("/predict/diabetes", json=payload)
    assert resp.status_code == 422


def test_api_invalid_category_rejected(client):
    payload = _sample_payload("stroke")
    payload["gender"] = "InvalidOption"
    resp = client.post("/predict/stroke", json=payload)
    assert resp.status_code == 422


def test_api_missing_field_rejected(client):
    payload = _sample_payload("heart")
    payload.pop("age")
    resp = client.post("/predict/heart", json=payload)
    assert resp.status_code == 422

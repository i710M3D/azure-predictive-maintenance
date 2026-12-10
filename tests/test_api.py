"""API tests with FastAPI's TestClient.

A small LightGBM model trained on random data is injected so the tests run
without an MLflow server.
"""

import copy

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier

from api.main import app
from api.schemas import _example_payload
from pdm.config import CLASSES
from pdm.features import FEATURE_COLUMNS
from pdm.predict import Predictor


@pytest.fixture(scope="module")
def client():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = rng.integers(0, len(CLASSES), size=500)
    model = LGBMClassifier(n_estimators=10, verbose=-1).fit(X, y)
    app.state.predictor = Predictor(model=model, alert_threshold=0.5, version="test")
    with TestClient(app) as c:
        yield c
    app.state.predictor = None


@pytest.fixture
def payload():
    return copy.deepcopy(_example_payload())


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True, "model_version": "test"}


def test_predict_returns_valid_response(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["machineID"] == payload["machineID"]
    assert set(body["probabilities"]) == set(CLASSES)
    assert sum(body["probabilities"].values()) == pytest.approx(1.0)
    assert body["predicted_class"] == max(body["probabilities"], key=body["probabilities"].get)
    assert body["failure_probability"] == pytest.approx(1 - body["probabilities"]["none"])
    assert body["alert"] == (body["failure_probability"] >= 0.5)
    assert len(body["top_reasons"]) == 5
    assert body["prediction_time"].startswith("2015-11-20T06:00")


def test_predict_without_errors(client, payload):
    payload["errors"] = []
    assert client.post("/predict", json=payload).status_code == 200


def test_batch(client, payload):
    other = copy.deepcopy(payload)
    other["machineID"] = 7
    r = client.post("/predict/batch", json={"machines": [payload, other]})
    assert r.status_code == 200
    assert [p["machineID"] for p in r.json()["predictions"]] == [42, 7]


def test_rejects_short_telemetry(client, payload):
    payload["telemetry"] = payload["telemetry"][:10]
    assert client.post("/predict", json=payload).status_code == 422


def test_rejects_gap_in_telemetry(client, payload):
    del payload["telemetry"][5]
    payload["telemetry"].append({**payload["telemetry"][-1], "datetime": "2015-11-20T07:00:00"})
    assert client.post("/predict", json=payload).status_code == 422


def test_rejects_future_error_and_unknown_model(client, payload):
    bad = copy.deepcopy(payload)
    bad["errors"] = [{"datetime": "2015-11-21T00:00:00", "errorID": "error1"}]
    assert client.post("/predict", json=bad).status_code == 422
    payload["model"] = "model9"
    assert client.post("/predict", json=payload).status_code == 422


def test_features_match_training_pipeline(payload):
    """The API path and the batch pipeline must produce identical features."""
    from api.main import to_frames
    from api.schemas import PredictRequest
    from pdm.features import build_features
    from pdm.predict import features_for_request

    req = PredictRequest(**payload)
    tel, err, last = to_frames(req)
    api_row = features_for_request(req.machineID, req.model, req.age, tel, err, last)

    maint = pd.DataFrame({"datetime": list(last.values()), "machineID": 42, "comp": list(last)})
    batch = build_features(
        tel.assign(machineID=42), err.assign(machineID=42), maint,
        pd.DataFrame({"machineID": [42], "model": ["model3"], "age": [12]}),
        sampling_freq=None, data_start=tel["datetime"].min(),
    ).tail(1).reset_index(drop=True)
    pd.testing.assert_frame_equal(api_row, batch)

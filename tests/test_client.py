"""The dashboard's request builder must produce payloads the API accepts."""

import numpy as np
import pandas as pd

from api.schemas import PredictRequest
from pdm.client import build_request
from pdm.data import PdMData

T0 = pd.Timestamp("2015-10-01 00:00")


def tiny_data() -> PdMData:
    times = pd.date_range(T0, periods=48, freq="h")
    telemetry = pd.DataFrame({
        "datetime": np.tile(times, 2),
        "machineID": np.repeat([1, 2], 48),
        "volt": 170.0, "rotate": 450.0, "pressure": 100.0, "vibration": 40.0,
    })
    errors = pd.DataFrame({
        "datetime": [T0 + pd.Timedelta(hours=h) for h in (5, 40, 47)],
        "machineID": [1, 1, 2],
        "errorID": ["error1", "error2", "error5"],
    })
    maint = pd.DataFrame({
        "datetime": [T0 - pd.Timedelta(days=d) for d in (10, 20, 30)],
        "machineID": [1, 1, 2],
        "comp": ["comp1", "comp2", "comp1"],
    })
    machines = pd.DataFrame({"machineID": [1, 2], "model": ["model1", "model4"], "age": [3, 15]})
    failures = pd.DataFrame(columns=["datetime", "machineID", "failure"])
    return PdMData(telemetry, errors, maint, machines, failures)


def test_build_request_is_valid_and_uses_only_the_last_24h():
    data = tiny_data()
    at = T0 + pd.Timedelta(hours=47)
    payload = build_request(data, 1, at)

    req = PredictRequest(**payload)  # raises if the API would reject it
    assert len(req.telemetry) == 24
    assert req.prediction_time == at
    assert [e.errorID for e in req.errors] == ["error2"]  # the 05:00 error is older than 24h
    assert req.model == "model1" and req.age == 3
    # comp3/comp4 were never replaced -> fall back to the start of the maintenance log
    assert req.last_replacement.comp3 == pd.Timestamp(T0 - pd.Timedelta(days=30))

"""Small client for the prediction API, used by the dashboard.

``build_request`` turns the raw PdM tables into the JSON payload the API
expects for one machine at a given time, which makes it possible to replay
history as if the data were arriving live.
"""

from __future__ import annotations

import os

import pandas as pd
import requests

from pdm.config import COMPONENTS, SENSORS
from pdm.data import PdMData

DEFAULT_API_URL = "http://localhost:8000"
HISTORY_H = 24


def api_url() -> str:
    return os.environ.get("PDM_API_URL", DEFAULT_API_URL).rstrip("/")


def build_request(data: PdMData, machine_id: int, at: pd.Timestamp) -> dict:
    """Payload for ``POST /predict`` for one machine, as of time ``at``."""
    window_start = at - pd.Timedelta(hours=HISTORY_H)
    tel = data.telemetry[
        (data.telemetry["machineID"] == machine_id)
        & (data.telemetry["datetime"] > window_start)
        & (data.telemetry["datetime"] <= at)
    ]
    if len(tel) < HISTORY_H:
        raise ValueError(f"machine {machine_id}: only {len(tel)} telemetry rows before {at}")
    err = data.errors[
        (data.errors["machineID"] == machine_id)
        & (data.errors["datetime"] > window_start)
        & (data.errors["datetime"] <= at)
    ]
    maint = data.maint[(data.maint["machineID"] == machine_id) & (data.maint["datetime"] <= at)]
    last = maint.groupby("comp")["datetime"].max()
    # Machines with no recorded replacement fall back to the start of the maintenance log.
    fallback = data.maint["datetime"].min()
    machine = data.machines.set_index("machineID").loc[machine_id]

    return {
        "machineID": int(machine_id),
        "model": str(machine["model"]),
        "age": int(machine["age"]),
        "telemetry": [
            {"datetime": r.datetime.isoformat(), **{s: float(getattr(r, s)) for s in SENSORS}}
            for r in tel.itertuples()
        ],
        "errors": [{"datetime": r.datetime.isoformat(), "errorID": r.errorID} for r in err.itertuples()],
        "last_replacement": {c: last.get(c, fallback).isoformat() for c in COMPONENTS},
    }


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 60):
        self.base_url = base_url or api_url()
        self.timeout = timeout

    def _get(self, path: str) -> dict:
        r = requests.get(f"{self.base_url}{path}", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def health(self) -> dict:
        return self._get("/health")

    def model_info(self) -> dict:
        return self._get("/model/info")

    def predict(self, payload: dict) -> dict:
        r = requests.post(f"{self.base_url}/predict", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def predict_batch(self, payloads: list[dict]) -> list[dict]:
        r = requests.post(f"{self.base_url}/predict/batch", json={"machines": payloads}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["predictions"]

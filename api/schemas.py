"""Request and response models for the prediction API."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

MachineModel = Literal["model1", "model2", "model3", "model4"]
ErrorType = Literal["error1", "error2", "error3", "error4", "error5"]
Component = Literal["comp1", "comp2", "comp3", "comp4"]
Label = Literal["none", "comp1", "comp2", "comp3", "comp4"]

MIN_TELEMETRY_HOURS = 24


def _example_payload() -> dict:
    end = datetime(2015, 11, 20, 6)
    telemetry = [
        {
            "datetime": (end - timedelta(hours=23 - h)).isoformat(),
            "volt": 170.0 + (h % 5), "rotate": 450.0 - (h % 7), "pressure": 100.0 + (h % 3), "vibration": 40.0,
        }
        for h in range(24)
    ]
    return {
        "machineID": 42,
        "model": "model3",
        "age": 12,
        "telemetry": telemetry,
        "errors": [{"datetime": (end - timedelta(hours=5)).isoformat(), "errorID": "error1"}],
        "last_replacement": {
            "comp1": "2015-10-05T06:00:00", "comp2": "2015-09-20T06:00:00",
            "comp3": "2015-11-04T06:00:00", "comp4": "2015-08-21T06:00:00",
        },
    }


class TelemetryReading(BaseModel):
    datetime: datetime
    volt: float = Field(gt=0)
    rotate: float = Field(gt=0)
    pressure: float = Field(gt=0)
    vibration: float = Field(gt=0)


class ErrorEvent(BaseModel):
    datetime: datetime
    errorID: ErrorType


class LastReplacement(BaseModel):
    comp1: datetime
    comp2: datetime
    comp3: datetime
    comp4: datetime


class PredictRequest(BaseModel):
    """Everything known about one machine at prediction time.

    The prediction is made at the time of the last telemetry reading.
    """

    model_config = ConfigDict(json_schema_extra={"example": _example_payload()})

    machineID: int = Field(ge=1)
    model: MachineModel
    age: int = Field(ge=0, le=100)
    telemetry: list[TelemetryReading] = Field(
        min_length=MIN_TELEMETRY_HOURS,
        description="Hourly readings, oldest first; at least the last 24 hours.",
    )
    errors: list[ErrorEvent] = Field(default_factory=list, description="Errors logged in the last 24 hours.")
    last_replacement: LastReplacement

    @model_validator(mode="after")
    def check_times(self) -> "PredictRequest":
        times = [r.datetime for r in self.telemetry]
        if any((b - a) != timedelta(hours=1) for a, b in zip(times, times[1:])):
            raise ValueError("telemetry must be hourly, consecutive and sorted oldest first")
        now = times[-1]
        if any(e.datetime > now for e in self.errors):
            raise ValueError("errors cannot be later than the last telemetry reading")
        if any(t > now for t in self.last_replacement.model_dump().values()):
            raise ValueError("last_replacement dates cannot be later than the last telemetry reading")
        return self

    @property
    def prediction_time(self) -> datetime:
        return self.telemetry[-1].datetime


class Reason(BaseModel):
    feature: str
    value: float
    shap: float = Field(description="Contribution towards the explained class (log-odds).")


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    machineID: int
    prediction_time: datetime
    predicted_class: Label
    probabilities: dict[Label, float]
    failure_probability: float = Field(description="P(any component fails in the next 24h)")
    alert: bool
    alert_threshold: float
    explained_class: Component
    top_reasons: list[Reason]
    model_version: str


class BatchPredictRequest(BaseModel):
    machines: list[PredictRequest] = Field(min_length=1, max_length=500)


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name: str
    alias: str
    version: str
    run_id: str | None
    alert_threshold: float
    test_metrics: dict[str, float]

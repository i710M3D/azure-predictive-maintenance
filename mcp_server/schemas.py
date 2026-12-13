"""Pydantic models for what the MCP tools return.

Every tool returns one of these models; FastMCP serialises it to JSON for the client.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class MachineRisk(BaseModel):
    machine_id: int
    machine_model: str
    failure_probability: float = Field(description="P(any component fails in the next 24h)")
    most_likely_component: str
    component_probability: float = Field(description="P(that component fails in the next 24h)")
    alert: bool = Field(description="True when failure_probability is above the model's alert threshold")


class AtRiskResponse(BaseModel):
    as_of: datetime
    horizon_hours: int
    min_probability: float
    machines_scored: int
    machines_above_min_probability: int
    alert_threshold: float
    machines: list[MachineRisk]


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    machine_id: int
    as_of: datetime
    horizon_hours: int
    predicted_class: str = Field(description="'none' or the component predicted to fail")
    probabilities: dict[str, float]
    failure_probability: float
    most_likely_component: str
    alert: bool
    alert_threshold: float
    model_version: str


class Reason(BaseModel):
    feature: str
    value: float
    contribution: float = Field(description="SHAP value in log-odds; > 0 raises the risk")
    text: str


class ExplanationResponse(BaseModel):
    machine_id: int
    as_of: datetime
    predicted_class: str
    failure_probability: float
    explained_component: str
    summary: str
    reasons: list[Reason]


class Event(BaseModel):
    datetime: datetime
    type: Literal["error", "failure", "maintenance"]
    detail: str


class HistoryResponse(BaseModel):
    machine_id: int
    machine_model: str
    age_years: int
    period_start: datetime
    period_end: datetime
    counts: dict[str, int]
    last_replacement: dict[str, datetime | None]
    events: list[Event] = Field(description="Newest first")


class SensorSummary(BaseModel):
    sensor: str
    mean: float
    std: float
    min: float
    max: float
    last: float
    fleet_mean: float
    diff_from_fleet_pct: float = Field(description="(machine mean - fleet mean) / fleet mean, in %")


class TelemetrySummaryResponse(BaseModel):
    machine_id: int
    period_start: datetime
    period_end: datetime
    n_readings: int
    sensors: list[SensorSummary]

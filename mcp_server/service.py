"""Read-only logic behind the MCP tools.

Everything here reuses the existing project code:
- raw data:      pdm.data.load_all
- one machine:   pdm.client.build_request -> api.schemas.PredictRequest -> api.main.to_frames
                 -> pdm.predict.features_for_request  (the exact path the API uses)
- model:         pdm.predict.Predictor.from_registry  (models:/pdm-lightgbm@production)

The functions only read the CSV files and the registered model; nothing is written.
Invalid input raises ``ToolInputError`` with a message meant to be shown to the user.
"""

from __future__ import annotations

import json
import re

import pandas as pd

from api.main import to_frames
from api.schemas import PredictRequest
from mcp_server.schemas import (
    AtRiskResponse,
    Event,
    ExplanationResponse,
    HistoryResponse,
    MachineRisk,
    PredictionResponse,
    Reason,
    SensorSummary,
    TelemetrySummaryResponse,
)
from pdm.client import build_request
from pdm.config import COMPONENTS, HORIZON_H, METRICS_PATH, SENSORS, tracking_uri
from pdm.data import PdMData, load_all, summarize
from pdm.features import FEATURE_COLUMNS, build_features
from pdm.predict import Predictor, features_for_request

SENSOR_NAMES = {"volt": "voltage", "rotate": "rotation", "pressure": "pressure", "vibration": "vibration"}
LIMITS = {"top_k": (1, 100), "min_probability": (0.0, 1.0), "history_days": (1, 365), "telemetry_days": (1, 90)}


class ToolInputError(ValueError):
    """Bad input from the client. The message is returned to the user as is."""


class PdmService:
    def __init__(self, data: PdMData | None = None, predictor: Predictor | None = None):
        # Both are loaded lazily so the server starts instantly and the history tools
        # work even when the model registry is down.
        self._data = data
        self._predictor = predictor

    # --- Lazy resources ------------------------------------------------------------

    @property
    def data(self) -> PdMData:
        if self._data is None:
            try:
                self._data = load_all()
            except FileNotFoundError as exc:
                raise ToolInputError(
                    "The raw data is missing. Run `python scripts/download_data.py` first."
                ) from exc
        return self._data

    @property
    def predictor(self) -> Predictor:
        if self._predictor is None:
            try:
                self._predictor = Predictor.from_registry()
            except Exception as exc:
                raise ToolInputError(
                    f"Could not load the model from the MLflow registry at {tracking_uri()}. "
                    "Start it with `docker compose up -d mlflow` (and train with `make train` if needed)."
                ) from exc
        return self._predictor

    def warm_up(self) -> None:
        """Load the data and the model before serving (takes ~10 s), so tool calls answer quickly."""
        try:
            self.data
            self.predictor
        except ToolInputError:
            pass  # the tool calls will report the problem with a clear message

    # --- Validation -------------------------------------------------------------------

    def check_machine(self, machine_id: int) -> int:
        valid = set(self.data.machines["machineID"])
        if isinstance(machine_id, bool) or not isinstance(machine_id, int) or machine_id not in valid:
            raise ToolInputError(
                f"Unknown machine_id {machine_id!r}. Valid machine IDs are {min(valid)} to {max(valid)}."
            )
        return machine_id

    def resolve_time(self, timestamp: str | None) -> pd.Timestamp:
        """Parse ``timestamp`` (or use the latest data time) and check 24h of history exists before it."""
        tel_times = self.data.telemetry["datetime"]
        earliest = tel_times.min() + pd.Timedelta(hours=HORIZON_H - 1)
        latest = tel_times.max()
        if timestamp is None or str(timestamp).strip() == "":
            return latest
        try:
            at = pd.Timestamp(timestamp)
        except (ValueError, TypeError):
            raise ToolInputError(
                f"Invalid timestamp {timestamp!r}. Use ISO format, e.g. '2015-11-20 06:00'."
            ) from None
        if at is pd.NaT:
            raise ToolInputError(f"Invalid timestamp {timestamp!r}.")
        if at.tzinfo is not None:
            raise ToolInputError("Use a timestamp without a time zone, e.g. '2015-11-20 06:00'.")
        at = at.floor("h")
        if not earliest <= at <= latest:
            raise ToolInputError(
                f"Timestamp {at} is outside the available data. Use a time between {earliest} and {latest}."
            )
        return at

    @staticmethod
    def check_range(name: str, value, limit_key: str | None = None):
        low, high = LIMITS[limit_key or name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ToolInputError(f"{name} must be between {low} and {high}, got {value!r}.")
        return value

    # --- Features and predictions (reuse the API code path) -----------------------

    def feature_row(self, machine_id: int, at: pd.Timestamp) -> pd.DataFrame:
        req = PredictRequest(**build_request(self.data, machine_id, at))
        telemetry, errors, last_replacement = to_frames(req)
        return features_for_request(req.machineID, req.model, req.age, telemetry, errors, last_replacement)

    def fleet_features(self, at: pd.Timestamp) -> pd.DataFrame:
        """Feature rows for every machine at ``at``, with one call to ``build_features``.

        Same inputs as ``feature_row`` (the last 24h of telemetry and errors, replacements
        up to ``at``), but computed for the whole fleet at once, which is ~20x faster than
        100 separate calls. A test checks both give identical features.
        """
        d = self.data
        start = at - pd.Timedelta(hours=HORIZON_H)

        def last_24h(df):
            return df[(df["datetime"] > start) & (df["datetime"] <= at)]

        feats = build_features(
            last_24h(d.telemetry), last_24h(d.errors), d.maint[d.maint["datetime"] <= at], d.machines,
            sampling_freq=None,
            data_start=d.maint["datetime"].min(),  # same fallback as pdm.client.build_request
        )
        return feats[feats["datetime"] == at].reset_index(drop=True)

    def _predict(self, machine_ids: list[int], at: pd.Timestamp, explain: bool) -> tuple[pd.DataFrame, list[dict]]:
        features = pd.concat([self.feature_row(m, at) for m in machine_ids], ignore_index=True)
        return features, self.predictor.predict(features, explain=explain)

    # --- Tools ------------------------------------------------------------------------

    def list_machines_at_risk(self, horizon_hours: int = 24, top_k: int = 10,
                              min_probability: float = 0.5, timestamp: str | None = None) -> AtRiskResponse:
        if horizon_hours != HORIZON_H:
            raise ToolInputError(
                f"The model only predicts failures in the next {HORIZON_H} hours; "
                f"horizon_hours={horizon_hours!r} is not supported."
            )
        self.check_range("top_k", top_k)
        if not isinstance(top_k, int):
            raise ToolInputError(f"top_k must be an integer, got {top_k!r}.")
        self.check_range("min_probability", min_probability)
        at = self.resolve_time(timestamp)

        machines = self.data.machines.set_index("machineID")
        features = self.fleet_features(at)
        ids = features["machineID"].tolist()
        preds = self.predictor.predict(features, explain=False)

        rows = []
        for machine_id, p in zip(ids, preds):
            comp = p["explained_class"]
            rows.append(MachineRisk(
                machine_id=machine_id,
                machine_model=machines.loc[machine_id, "model"],
                failure_probability=round(p["failure_probability"], 4),
                most_likely_component=comp,
                component_probability=round(p["probabilities"][comp], 4),
                alert=p["alert"],
            ))
        at_risk = sorted((r for r in rows if r.failure_probability >= min_probability),
                         key=lambda r: r.failure_probability, reverse=True)
        return AtRiskResponse(
            as_of=at, horizon_hours=HORIZON_H, min_probability=min_probability,
            machines_scored=len(rows), machines_above_min_probability=len(at_risk),
            alert_threshold=self.predictor.alert_threshold, machines=at_risk[:top_k],
        )

    def predict_machine(self, machine_id: int, timestamp: str | None = None) -> PredictionResponse:
        self.check_machine(machine_id)
        at = self.resolve_time(timestamp)
        _, (p,) = self._predict([machine_id], at, explain=False)
        return PredictionResponse(
            machine_id=machine_id, as_of=at, horizon_hours=HORIZON_H,
            predicted_class=p["predicted_class"],
            probabilities={c: round(v, 4) for c, v in p["probabilities"].items()},
            failure_probability=round(p["failure_probability"], 4),
            most_likely_component=p["explained_class"],
            alert=p["alert"], alert_threshold=self.predictor.alert_threshold,
            model_version=self.predictor.version,
        )

    def explain_prediction(self, machine_id: int, timestamp: str | None = None, top_k: int = 5) -> ExplanationResponse:
        self.check_machine(machine_id)
        at = self.resolve_time(timestamp)
        features, (p,) = self._predict([machine_id], at, explain=True)
        comp = p["explained_class"]
        fleet = self.data.telemetry[SENSORS].mean()

        reasons = [
            Reason(
                feature=r["feature"], value=round(r["value"], 3), contribution=round(r["shap"], 3),
                text=f"{describe_feature(r['feature'], r['value'], fleet)} "
                     f"-> {'raises' if r['shap'] > 0 else 'lowers'} the risk of a {comp} failure",
            )
            for r in p["top_reasons"][:top_k]
        ]
        if p["alert"]:
            summary = (f"Machine {machine_id} is flagged: {p['failure_probability']:.2%} probability of a failure "
                       f"in the next {HORIZON_H}h, most likely {comp}.")
        else:
            summary = (f"Machine {machine_id} is not flagged: {p['failure_probability']:.2%} probability of a "
                       f"failure in the next {HORIZON_H}h. The reasons below explain the main risk, {comp}.")
        return ExplanationResponse(
            machine_id=machine_id, as_of=at, predicted_class=p["predicted_class"],
            failure_probability=round(p["failure_probability"], 4), explained_component=comp,
            summary=summary, reasons=reasons,
        )

    def get_machine_history(self, machine_id: int, days: int = 30, timestamp: str | None = None) -> HistoryResponse:
        self.check_machine(machine_id)
        self.check_range("days", days, "history_days")
        end = self.resolve_time(timestamp)
        start = end - pd.Timedelta(days=days)
        d = self.data

        def window(df):
            return df[(df["machineID"] == machine_id) & (df["datetime"] > start) & (df["datetime"] <= end)]

        errors, failures, maint = window(d.errors), window(d.failures), window(d.maint)
        failure_times = set(zip(failures["datetime"], failures["failure"]))
        events = (
            [Event(datetime=r.datetime, type="error", detail=r.errorID) for r in errors.itertuples()]
            + [Event(datetime=r.datetime, type="failure", detail=f"{r.failure} failed") for r in failures.itertuples()]
            + [Event(datetime=r.datetime, type="maintenance",
                     detail=f"{r.comp} replaced ({'after failure' if (r.datetime, r.comp) in failure_times else 'scheduled'})")
               for r in maint.itertuples()]
        )
        events.sort(key=lambda e: (e.datetime, e.type), reverse=True)

        all_maint = d.maint[(d.maint["machineID"] == machine_id) & (d.maint["datetime"] <= end)]
        last = all_maint.groupby("comp")["datetime"].max()
        machine = d.machines.set_index("machineID").loc[machine_id]
        return HistoryResponse(
            machine_id=machine_id, machine_model=machine["model"], age_years=int(machine["age"]),
            period_start=start, period_end=end,
            counts={"errors": len(errors), "failures": len(failures), "maintenance": len(maint)},
            last_replacement={c: (last[c] if c in last else None) for c in COMPONENTS},
            events=events,
        )

    def get_telemetry_summary(self, machine_id: int, days: int = 7, timestamp: str | None = None) -> TelemetrySummaryResponse:
        self.check_machine(machine_id)
        self.check_range("days", days, "telemetry_days")
        end = self.resolve_time(timestamp)
        start = end - pd.Timedelta(days=days)
        tel = self.data.telemetry
        tel = tel[(tel["machineID"] == machine_id) & (tel["datetime"] > start) & (tel["datetime"] <= end)]
        fleet = self.data.telemetry[SENSORS].mean()

        sensors = []
        for s in SENSORS:
            col = tel[s]
            sensors.append(SensorSummary(
                sensor=s, mean=round(col.mean(), 2), std=round(col.std(), 2), min=round(col.min(), 2),
                max=round(col.max(), 2), last=round(col.iloc[-1], 2), fleet_mean=round(fleet[s], 2),
                diff_from_fleet_pct=round(100 * (col.mean() - fleet[s]) / fleet[s], 1),
            ))
        return TelemetrySummaryResponse(machine_id=machine_id, period_start=start, period_end=end,
                                        n_readings=len(tel), sensors=sensors)

    # --- Resources ----------------------------------------------------------------------

    def model_card(self) -> str:
        report = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
        lines = ["# Model card: pdm-lightgbm", ""]
        try:
            p = self.predictor
            lines += [f"- Registered version: {p.version} (alias `production`)",
                      f"- Training run: {p.run_id}", f"- Trained on: {self._training_date(p.run_id)}",
                      f"- Alert threshold on P(any failure): {p.alert_threshold:.3f}"]
        except ToolInputError as exc:
            lines += [f"- Registry not reachable: {exc}"]
        lines += [
            "- Task: multiclass, which component (comp1-comp4) fails in the next 24h, or 'none'",
            "- Algorithm: LightGBM with balanced class weights; baseline: logistic regression",
            "- Data split: train Jan-Aug 2015, validation Sep 2015, test Oct-Dec 2015 (time-based)",
            "- Data is synthetic: scores are much higher than on real plant data.",
            "", f"## Features ({len(FEATURE_COLUMNS)})", ", ".join(FEATURE_COLUMNS),
        ]
        if report:
            t = report["test"]["lightgbm"]
            lines += ["", "## Test metrics (Oct-Dec 2015)", "| class | precision | recall | f1 |", "|---|---|---|---|"]
            lines += [f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |" for c, v in t["per_class"].items()]
            a, b = t["alert"], report["test"]["baseline"]
            lines += ["", f"- Macro F1: {t['macro_f1']:.3f} (baseline {b['macro_f1']:.3f})",
                      f"- Alerts: precision {a['precision']:.3f}, recall {a['recall']:.3f}, "
                      f"{a['false_alerts']} false alerts, {a['missed_failures']} missed failures"]
        return "\n".join(lines)

    @staticmethod
    def _training_date(run_id: str | None) -> str:
        if not run_id:
            return "unknown"
        try:
            from mlflow.tracking import MlflowClient

            start_ms = MlflowClient().get_run(run_id).info.start_time
            return pd.Timestamp(start_ms, unit="ms").strftime("%Y-%m-%d %H:%M UTC")
        except Exception:  # noqa: BLE001 - registry down: the card is still useful without the date
            return "unknown"

    def dataset_description(self) -> str:
        table = summarize(self.data)
        lines = [
            "# Dataset: Microsoft Azure Predictive Maintenance (Kaggle)", "",
            "Synthetic data generated by Microsoft: 100 machines, hourly data for 2015.", "",
            "| table | rows | machines | start | end |", "|---|---|---|---|---|",
        ]
        for r in table.itertuples():
            start, end = ('-' if pd.isna(t) else t for t in (r.start, r.end))
            lines.append(f"| {r.table} | {r.rows} | {r.machines} | {start} | {end} |")
        lines += [
            "", "- telemetry: hourly volt, rotate, pressure, vibration",
            "- errors: non-fatal errors error1-error5", "- maint: component replacements (scheduled or after failure)",
            "- machines: model (model1-model4) and age in years", "- failures: component failures comp1-comp4",
            "", f"Tools answer 'now' as the last telemetry time ({self.data.telemetry['datetime'].max()}), "
            "because the data is historical.",
        ]
        return "\n".join(lines)


def describe_feature(feature: str, value: float, fleet_means: pd.Series) -> str:
    """Turn a feature name and value into a short sentence."""
    if m := re.fullmatch(r"(volt|rotate|pressure|vibration)_(mean|std)_(\d+)h", feature):
        sensor, stat, hours = m.groups()
        name = SENSOR_NAMES[sensor]
        if stat == "mean":
            return f"average {name} over the last {hours}h is {value:.1f} (fleet average {fleet_means[sensor]:.1f})"
        return f"{name} variability (std) over the last {hours}h is {value:.1f}"
    if m := re.fullmatch(r"(error\d)_count_24h", feature):
        return f"{int(value)} {m.group(1)} error(s) logged in the last 24h"
    if m := re.fullmatch(r"days_since_(comp\d)", feature):
        return f"{value:.1f} days since {m.group(1)} was last replaced"
    if m := re.fullmatch(r"model_(model\d)", feature):
        return f"machine {'is' if value else 'is not'} a {m.group(1)}"
    if feature == "age":
        return f"machine age is {int(value)} years"
    return f"{feature} = {value:.2f}"

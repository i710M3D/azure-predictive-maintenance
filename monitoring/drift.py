"""Data drift monitoring with Evidently.

Two scenarios are compared against the training features (reference):

1. ``test_period``: the real Oct–Dec 2015 features. This is what monitoring
   would see in production after deployment.
2. ``simulated_drift``: the same period, but a quarter of the machines get a
   sensor degradation (vibration x1.15, pressure x1.10) applied to the raw
   telemetry before the features are rebuilt with the normal pipeline. This
   checks that the alert actually fires.

For each scenario an HTML report is written to ``reports/drift/`` together with
a JSON summary. When the share of drifted features exceeds
``DRIFT_SHARE_THRESHOLD`` a "retrain" message is printed.

Usage:  python -m monitoring.drift
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from pdm.config import DRIFT_DIR, RANDOM_SEED, TEST_START
from pdm.data import load_all
from pdm.features import FEATURE_COLUMNS, MACHINE_FEATURES, build_features
from pdm.split import load_split

# Retrain when more than this share of the monitored features has drifted.
DRIFT_SHARE_THRESHOLD = 0.2
# Per-feature test threshold (Evidently's default for large samples: normalised Wasserstein distance).
STATTEST = "wasserstein"
STATTEST_THRESHOLD = 0.1
# Static machine descriptors cannot drift for a fixed fleet, so they are not monitored.
MONITORED = [c for c in FEATURE_COLUMNS if c not in MACHINE_FEATURES]
SAMPLE_SIZE = 5_000

SIMULATED_SHARE_OF_MACHINES = 0.25
SIMULATED_FACTORS = {"vibration": 1.15, "pressure": 1.10}


def sample(df: pd.DataFrame, n: int = SAMPLE_SIZE) -> pd.DataFrame:
    """Sample rows to keep the HTML report light; drift statistics are stable at this size."""
    return df.sample(min(n, len(df)), random_state=RANDOM_SEED)[MONITORED].reset_index(drop=True)


def simulate_sensor_drift(seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, list[int]]:
    """Rebuild test-period features after degrading the sensors of some machines."""
    data = load_all()
    rng = np.random.default_rng(seed)
    machines = sorted(data.machines["machineID"].to_numpy())
    drifted = sorted(rng.choice(machines, size=int(len(machines) * SIMULATED_SHARE_OF_MACHINES), replace=False))

    tel = data.telemetry.copy()
    mask = tel["machineID"].isin(drifted) & (tel["datetime"] >= TEST_START)
    for sensor, factor in SIMULATED_FACTORS.items():
        tel.loc[mask, sensor] *= factor

    feats = build_features(tel, data.errors, data.maint, data.machines,
                           data_start=data.telemetry["datetime"].min())
    test_rows = load_split("test")[["machineID", "datetime"]]
    return feats.merge(test_rows, on=["machineID", "datetime"]), [int(m) for m in drifted]


def run_drift_report(reference: pd.DataFrame, current: pd.DataFrame, name: str) -> dict:
    report = Report(metrics=[DataDriftPreset(
        drift_share=DRIFT_SHARE_THRESHOLD, stattest=STATTEST, stattest_threshold=STATTEST_THRESHOLD,
    )])
    report.run(
        reference_data=sample(reference),
        current_data=sample(current),
        column_mapping=ColumnMapping(numerical_features=MONITORED, categorical_features=[]),
    )
    DRIFT_DIR.mkdir(parents=True, exist_ok=True)
    report.save_html(str(DRIFT_DIR / f"drift_{name}.html"))

    result = {m["metric"]: m["result"] for m in report.as_dict()["metrics"]}
    table = result["DataDriftTable"]["drift_by_columns"]
    drifted = sorted(c for c, v in table.items() if v["drift_detected"])
    share = len(drifted) / len(MONITORED)
    return {
        "scenario": name,
        "n_features": len(MONITORED),
        "n_drifted": len(drifted),
        "share_drifted": round(share, 3),
        "threshold": DRIFT_SHARE_THRESHOLD,
        "retrain": share > DRIFT_SHARE_THRESHOLD,
        "drifted_features": drifted,
        "drift_scores": {c: round(float(v["drift_score"]), 4) for c, v in sorted(table.items())},
    }


def print_summary(s: dict) -> None:
    status = "DRIFT DETECTED -> retrain the model" if s["retrain"] else "no significant drift"
    print(f"[{s['scenario']}] {s['n_drifted']}/{s['n_features']} features drifted "
          f"({s['share_drifted']:.0%}, threshold {s['threshold']:.0%}): {status}")
    if s["drifted_features"]:
        print("    drifted: " + ", ".join(s["drifted_features"]))


def main() -> None:
    reference = load_split("train")
    summaries = [run_drift_report(reference, load_split("test"), "test_period")]

    simulated, drifted_machines = simulate_sensor_drift()
    sim_summary = run_drift_report(reference, simulated, "simulated_drift")
    sim_summary["simulation"] = {"machines": drifted_machines, "factors": SIMULATED_FACTORS}
    summaries.append(sim_summary)

    (DRIFT_DIR / "drift_summary.json").write_text(json.dumps(summaries, indent=2))
    for s in summaries:
        print_summary(s)
    print(f"Reports written to {DRIFT_DIR}")


if __name__ == "__main__":
    main()

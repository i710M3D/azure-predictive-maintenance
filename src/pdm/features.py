"""Feature engineering.

The output has one row per machine every ``SAMPLING_FREQ`` (3 hours). A row at
time ``t`` only uses information available at ``t`` (readings, errors and
replacements with a timestamp ``<= t``), so there is no look-ahead leakage.

The same ``build_features`` function is used to create the training table and,
in the API, to turn a single request into one feature row.
"""

from __future__ import annotations

import pandas as pd

from pdm.config import (
    COMPONENTS,
    ERROR_TYPES,
    ERROR_WINDOW_H,
    FEATURES_PATH,
    LONG_WINDOW_H,
    MACHINE_MODELS,
    SAMPLING_FREQ,
    SENSORS,
    SHORT_WINDOW_H,
)

WINDOWS_H = (SHORT_WINDOW_H, LONG_WINDOW_H)
KEYS = ["machineID", "datetime"]

TELEMETRY_FEATURES = [
    f"{sensor}_{stat}_{w}h" for w in WINDOWS_H for stat in ("mean", "std") for sensor in SENSORS
]
ERROR_FEATURES = [f"{e}_count_{ERROR_WINDOW_H}h" for e in ERROR_TYPES]
MAINT_FEATURES = [f"days_since_{c}" for c in COMPONENTS]
MACHINE_FEATURES = [f"model_{m}" for m in MACHINE_MODELS] + ["age"]
FEATURE_COLUMNS = TELEMETRY_FEATURES + ERROR_FEATURES + MAINT_FEATURES + MACHINE_FEATURES


def telemetry_features(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Rolling mean and std of each sensor over the short and long windows.

    Windows are time based and right-closed: the value at ``t`` summarises the
    readings in ``(t - w, t]``. A window is only computed once it is complete
    (``w`` hourly readings), otherwise the value is NaN.
    """
    tel = telemetry.sort_values(KEYS).reset_index(drop=True)
    grouped = tel.set_index("datetime").groupby("machineID")[SENSORS]
    parts = [tel[KEYS]]
    for w in WINDOWS_H:
        rolling = grouped.rolling(f"{w}h", min_periods=w)
        # groupby().rolling() returns rows ordered by (machineID, datetime),
        # which is the order of `tel`, so positional alignment is safe.
        mean = rolling.mean().reset_index(drop=True)
        std = rolling.std().reset_index(drop=True)
        parts.append(mean.rename(columns=lambda s: f"{s}_mean_{w}h"))
        parts.append(std.rename(columns=lambda s: f"{s}_std_{w}h"))
    return pd.concat(parts, axis=1)


def error_features(errors: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Count of each error type in ``(t - 24h, t]`` for every (machineID, datetime) in ``grid``.

    ``grid`` must be hourly per machine (the telemetry timestamps).
    """
    err = errors.assign(datetime=errors["datetime"].dt.floor("h"))
    hourly = (
        pd.crosstab([err["machineID"], err["datetime"]], err["errorID"])
        .reindex(columns=ERROR_TYPES, fill_value=0)
        .reset_index()
    )
    hourly.columns.name = None
    on_grid = grid[KEYS].merge(hourly, on=KEYS, how="left").fillna({e: 0 for e in ERROR_TYPES})
    on_grid = on_grid.sort_values(KEYS).reset_index(drop=True)
    counts = (
        on_grid.set_index("datetime")
        .groupby("machineID")[ERROR_TYPES]
        .rolling(f"{ERROR_WINDOW_H}h")
        .sum()
        .reset_index(drop=True)
    )
    counts.columns = ERROR_FEATURES
    return pd.concat([on_grid[KEYS], counts.astype(int)], axis=1)


def maintenance_features(
    maint: pd.DataFrame, grid: pd.DataFrame, data_start: pd.Timestamp
) -> pd.DataFrame:
    """Days since the last replacement of each component, as of each grid row.

    Scheduled and failure-driven replacements are treated the same way. A
    replacement logged at exactly ``t`` counts as known at ``t``. If a machine
    has no replacement of a component yet, the time since ``data_start`` is
    used instead.
    """
    out = grid[KEYS].sort_values("datetime").reset_index(drop=True)
    for comp in COMPONENTS:
        repl = (
            maint.loc[maint["comp"] == comp, ["machineID", "datetime"]]
            .rename(columns={"datetime": "last_repl"})
            .sort_values("last_repl")
        )
        out = pd.merge_asof(
            out, repl, left_on="datetime", right_on="last_repl",
            by="machineID", direction="backward", allow_exact_matches=True,
        )
        last = out.pop("last_repl").fillna(data_start)
        out[f"days_since_{comp}"] = (out["datetime"] - last).dt.total_seconds() / 86400
    return out.sort_values(KEYS).reset_index(drop=True)


def machine_features(machines: pd.DataFrame) -> pd.DataFrame:
    """One-hot encoded machine model plus age."""
    out = machines[["machineID", "age"]].copy()
    for m in MACHINE_MODELS:
        out[f"model_{m}"] = (machines["model"] == m).astype(int)
    return out


def build_features(
    telemetry: pd.DataFrame,
    errors: pd.DataFrame,
    maint: pd.DataFrame,
    machines: pd.DataFrame,
    sampling_freq: str | None = SAMPLING_FREQ,
    data_start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Assemble the full feature table.

    Args:
        sampling_freq: keep one row per machine at timestamps aligned on this
            frequency (e.g. "3h"). ``None`` keeps every hourly row.
        data_start: fallback reference for "days since replacement" when a
            component was never replaced. Defaults to the first telemetry time.
    """
    if data_start is None:
        data_start = telemetry["datetime"].min()

    tel = telemetry_features(telemetry)
    err = error_features(errors, tel)
    mnt = maintenance_features(maint, tel, data_start)

    feats = tel.merge(err, on=KEYS).merge(mnt, on=KEYS).merge(machine_features(machines), on="machineID")
    if sampling_freq is not None:
        feats = feats[feats["datetime"] == feats["datetime"].dt.floor(sampling_freq)]
    # Drop rows whose long window is not complete yet (first hours of data).
    feats = feats.dropna(subset=TELEMETRY_FEATURES)
    return feats[KEYS + FEATURE_COLUMNS].sort_values(KEYS).reset_index(drop=True)


def main() -> None:
    from pdm.data import load_all

    data = load_all()
    feats = build_features(data.telemetry, data.errors, data.maint, data.machines)
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(FEATURES_PATH, index=False)
    print(f"Saved {len(feats):,} rows x {len(FEATURE_COLUMNS)} features to {FEATURES_PATH}")


if __name__ == "__main__":
    main()

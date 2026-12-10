"""Load and validate the five raw PdM tables.

Every loader parses datetimes, sorts by machine and time, and runs a set of
checks that raise a ``DataValidationError`` as soon as something unexpected
shows up (missing values, duplicates, unknown categories, wrong machine
count, ...). Failing loudly here is cheaper than debugging a silent shift in
the features later on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pdm.config import (
    COMPONENTS,
    ERROR_TYPES,
    MACHINE_MODELS,
    N_MACHINES,
    RAW_DIR,
    RAW_FILES,
    SENSORS,
)


class DataValidationError(ValueError):
    """Raised when a raw table does not look like the expected PdM data."""


@dataclass
class PdMData:
    telemetry: pd.DataFrame
    errors: pd.DataFrame
    maint: pd.DataFrame
    machines: pd.DataFrame
    failures: pd.DataFrame


# --- Generic checks -----------------------------------------------------------

def _check_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    if list(df.columns) != expected:
        raise DataValidationError(f"{name}: expected columns {expected}, got {list(df.columns)}")


def _check_no_missing(df: pd.DataFrame, name: str) -> None:
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        raise DataValidationError(f"{name}: {n_missing} missing values")


def _check_no_duplicates(df: pd.DataFrame, subset: list[str], name: str) -> None:
    n_dup = int(df.duplicated(subset=subset).sum())
    if n_dup:
        raise DataValidationError(f"{name}: {n_dup} duplicated rows on {subset}")


def _check_categories(series: pd.Series, allowed: list[str], name: str) -> None:
    unknown = set(series.unique()) - set(allowed)
    if unknown:
        raise DataValidationError(f"{name}: unknown values in '{series.name}': {sorted(unknown)}")


def _check_machine_ids(df: pd.DataFrame, name: str, require_all: bool = False) -> None:
    ids = set(df["machineID"].unique())
    valid = set(range(1, N_MACHINES + 1))
    if not ids <= valid:
        raise DataValidationError(f"{name}: unexpected machineIDs {sorted(ids - valid)[:10]}")
    if require_all and ids != valid:
        raise DataValidationError(f"{name}: expected {N_MACHINES} machines, got {len(ids)}")


def _read(raw_dir: Path, key: str, parse_dates: bool = True) -> pd.DataFrame:
    path = raw_dir / RAW_FILES[key]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_data.py` first.")
    df = pd.read_csv(path)
    if parse_dates:
        df["datetime"] = pd.to_datetime(df["datetime"], format="%Y-%m-%d %H:%M:%S")
    return df


def _sort(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["machineID", "datetime"]).reset_index(drop=True)


# --- Loaders ------------------------------------------------------------------

def load_telemetry(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = _read(raw_dir, "telemetry")
    name = "telemetry"
    _check_columns(df, ["datetime", "machineID", *SENSORS], name)
    _check_no_missing(df, name)
    _check_no_duplicates(df, ["machineID", "datetime"], name)
    _check_machine_ids(df, name, require_all=True)
    for col in SENSORS:
        if not pd.api.types.is_float_dtype(df[col]):
            raise DataValidationError(f"{name}: column {col} is not numeric")
        if (df[col] <= 0).any():
            raise DataValidationError(f"{name}: non-positive values in {col}")
    # The table is supposed to be hourly with no gaps.
    steps = df.sort_values(["machineID", "datetime"]).groupby("machineID")["datetime"].diff().dropna()
    if not (steps == pd.Timedelta(hours=1)).all():
        raise DataValidationError(f"{name}: telemetry is not strictly hourly")
    return _sort(df)


def load_errors(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = _read(raw_dir, "errors")
    name = "errors"
    _check_columns(df, ["datetime", "machineID", "errorID"], name)
    _check_no_missing(df, name)
    _check_categories(df["errorID"], ERROR_TYPES, name)
    _check_machine_ids(df, name)
    # Several different errors can occur in the same hour; exact duplicates cannot.
    _check_no_duplicates(df, ["machineID", "datetime", "errorID"], name)
    return _sort(df)


def load_maint(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = _read(raw_dir, "maint")
    name = "maint"
    _check_columns(df, ["datetime", "machineID", "comp"], name)
    _check_no_missing(df, name)
    _check_categories(df["comp"], COMPONENTS, name)
    _check_machine_ids(df, name)
    _check_no_duplicates(df, ["machineID", "datetime", "comp"], name)
    return _sort(df)


def load_machines(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = _read(raw_dir, "machines", parse_dates=False)
    name = "machines"
    _check_columns(df, ["machineID", "model", "age"], name)
    _check_no_missing(df, name)
    _check_categories(df["model"], MACHINE_MODELS, name)
    _check_machine_ids(df, name, require_all=True)
    _check_no_duplicates(df, ["machineID"], name)
    if (df["age"] < 0).any():
        raise DataValidationError(f"{name}: negative machine age")
    return df.sort_values("machineID").reset_index(drop=True)


def load_failures(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    df = _read(raw_dir, "failures")
    name = "failures"
    _check_columns(df, ["datetime", "machineID", "failure"], name)
    _check_no_missing(df, name)
    _check_categories(df["failure"], COMPONENTS, name)
    _check_machine_ids(df, name)
    _check_no_duplicates(df, ["machineID", "datetime", "failure"], name)
    return _sort(df)


def load_all(raw_dir: Path = RAW_DIR) -> PdMData:
    """Load and validate all five tables, then run cross-table checks."""
    data = PdMData(
        telemetry=load_telemetry(raw_dir),
        errors=load_errors(raw_dir),
        maint=load_maint(raw_dir),
        machines=load_machines(raw_dir),
        failures=load_failures(raw_dir),
    )

    start, end = data.telemetry["datetime"].min(), data.telemetry["datetime"].max()
    for name in ("errors", "failures"):
        df = getattr(data, name)
        if df["datetime"].min() < start or df["datetime"].max() > end:
            raise DataValidationError(f"{name}: events outside the telemetry range {start} – {end}")
    if data.maint["datetime"].max() > end:
        raise DataValidationError("maint: records after the end of telemetry")
    return data


def summarize(data: PdMData) -> pd.DataFrame:
    """One line per table: rows, machines and date range."""
    rows = []
    for name in ("telemetry", "errors", "maint", "machines", "failures"):
        df = getattr(data, name)
        has_dt = "datetime" in df
        rows.append({
            "table": name,
            "rows": len(df),
            "machines": df["machineID"].nunique(),
            "start": df["datetime"].min() if has_dt else None,
            "end": df["datetime"].max() if has_dt else None,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(summarize(load_all()).to_string(index=False))

"""Unit tests for the feature engineering on tiny hand-made tables."""

import numpy as np
import pandas as pd
import pytest

from pdm.features import (
    FEATURE_COLUMNS,
    build_features,
    error_features,
    maintenance_features,
    telemetry_features,
)

T0 = pd.Timestamp("2015-01-01 00:00")


def hours(n):
    return pd.date_range(T0, periods=n, freq="h")


def make_telemetry(n=30, machine_id=1, volt=None):
    volt = np.arange(n, dtype=float) if volt is None else volt
    return pd.DataFrame({
        "datetime": hours(n),
        "machineID": machine_id,
        "volt": volt,
        "rotate": 400.0,
        "pressure": 100.0,
        "vibration": 40.0,
    })


def test_rolling_windows_use_only_past_values():
    feats = telemetry_features(make_telemetry()).set_index("datetime")

    # 3h window at 05:00 covers 03:00, 04:00, 05:00 -> values 3, 4, 5
    assert feats.loc[T0 + pd.Timedelta(hours=5), "volt_mean_3h"] == pytest.approx(4.0)
    assert feats.loc[T0 + pd.Timedelta(hours=5), "volt_std_3h"] == pytest.approx(1.0)

    # 24h window at 23:00 covers 0..23 -> mean 11.5
    assert feats.loc[T0 + pd.Timedelta(hours=23), "volt_mean_24h"] == pytest.approx(11.5)
    # and at 29:00 covers 6..29 -> mean 17.5
    assert feats.loc[T0 + pd.Timedelta(hours=29), "volt_mean_24h"] == pytest.approx(17.5)


def test_incomplete_windows_are_nan():
    feats = telemetry_features(make_telemetry()).set_index("datetime")
    assert np.isnan(feats.loc[T0 + pd.Timedelta(hours=1), "volt_mean_3h"])
    assert np.isnan(feats.loc[T0 + pd.Timedelta(hours=22), "volt_mean_24h"])
    assert not np.isnan(feats.loc[T0 + pd.Timedelta(hours=2), "volt_mean_3h"])


def test_rolling_does_not_mix_machines():
    tel = pd.concat([make_telemetry(machine_id=1), make_telemetry(machine_id=2, volt=np.full(30, 100.0))])
    feats = telemetry_features(tel).set_index(["machineID", "datetime"])
    assert feats.loc[(2, T0 + pd.Timedelta(hours=5)), "volt_mean_3h"] == pytest.approx(100.0)
    assert feats.loc[(1, T0 + pd.Timedelta(hours=5)), "volt_mean_3h"] == pytest.approx(4.0)


def test_error_counts_over_last_24h():
    grid = make_telemetry(n=40)[["machineID", "datetime"]]
    errors = pd.DataFrame({
        "datetime": [T0 + pd.Timedelta(hours=h) for h in (2, 2, 10, 30)],
        "machineID": 1,
        "errorID": ["error1", "error2", "error1", "error1"],
    })
    feats = error_features(errors, grid).set_index("datetime")

    assert feats.loc[T0 + pd.Timedelta(hours=1), "error1_count_24h"] == 0
    assert feats.loc[T0 + pd.Timedelta(hours=2), "error1_count_24h"] == 1  # counted at its own hour
    assert feats.loc[T0 + pd.Timedelta(hours=12), "error1_count_24h"] == 2
    assert feats.loc[T0 + pd.Timedelta(hours=12), "error2_count_24h"] == 1
    # the 02:00 error leaves the (t-24h, t] window at 26:00
    assert feats.loc[T0 + pd.Timedelta(hours=26), "error1_count_24h"] == 1
    assert feats.loc[T0 + pd.Timedelta(hours=30), "error1_count_24h"] == 2


def test_days_since_last_replacement():
    grid = pd.DataFrame({
        "machineID": 1,
        "datetime": [T0, T0 + pd.Timedelta(days=2), T0 + pd.Timedelta(days=5), T0 + pd.Timedelta(days=6)],
    })
    maint = pd.DataFrame({
        "datetime": [T0 - pd.Timedelta(days=10), T0 + pd.Timedelta(days=5)],
        "machineID": 1,
        "comp": ["comp1", "comp1"],
    })
    data_start = T0 - pd.Timedelta(days=30)
    feats = maintenance_features(maint, grid, data_start).set_index("datetime")

    assert feats.loc[T0, "days_since_comp1"] == pytest.approx(10)
    assert feats.loc[T0 + pd.Timedelta(days=2), "days_since_comp1"] == pytest.approx(12)
    # a replacement at exactly t is already known at t
    assert feats.loc[T0 + pd.Timedelta(days=5), "days_since_comp1"] == pytest.approx(0)
    assert feats.loc[T0 + pd.Timedelta(days=6), "days_since_comp1"] == pytest.approx(1)
    # comp2 was never replaced -> time since data_start
    assert feats.loc[T0, "days_since_comp2"] == pytest.approx(30)


def test_build_features_shape_and_sampling():
    tel = make_telemetry(n=48)
    errors = pd.DataFrame(columns=["datetime", "machineID", "errorID"]).astype(
        {"datetime": "datetime64[ns]", "machineID": int, "errorID": str}
    )
    maint = pd.DataFrame({"datetime": [T0], "machineID": [1], "comp": ["comp3"]})
    machines = pd.DataFrame({"machineID": [1], "model": ["model2"], "age": [7]})

    feats = build_features(tel, errors, maint, machines, sampling_freq="3h")

    assert list(feats.columns) == ["machineID", "datetime", *FEATURE_COLUMNS]
    assert (feats["datetime"].dt.hour % 3 == 0).all()
    assert feats["datetime"].min() == T0 + pd.Timedelta(hours=24)  # first complete 24h window at 23:00 -> next 3h tick
    assert feats[FEATURE_COLUMNS].notna().all().all()
    assert (feats["model_model2"] == 1).all() and (feats["model_model1"] == 0).all()

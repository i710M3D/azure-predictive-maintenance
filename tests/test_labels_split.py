"""Tests for the 24h labels and the time-based split."""

import pandas as pd

from pdm.labels import add_labels
from pdm.split import assign_split

T0 = pd.Timestamp("2015-03-01 00:00")


def rows(machine_id, hours):
    return pd.DataFrame({"machineID": machine_id, "datetime": [T0 + pd.Timedelta(hours=h) for h in hours]})


def test_label_window_is_next_24h():
    feats = rows(1, [0, 3, 6, 27, 30])
    failures = pd.DataFrame({"datetime": [T0 + pd.Timedelta(hours=27)], "machineID": [1], "failure": ["comp2"]})
    labeled = add_labels(feats, failures).set_index("datetime")["label"]

    assert labeled[T0] == "none"                              # failure 27h ahead
    assert labeled[T0 + pd.Timedelta(hours=3)] == "comp2"     # exactly 24h ahead -> included
    assert labeled[T0 + pd.Timedelta(hours=6)] == "comp2"
    assert labeled[T0 + pd.Timedelta(hours=27)] == "none"     # failure at t itself is not "in the future"
    assert labeled[T0 + pd.Timedelta(hours=30)] == "none"


def test_first_failure_wins_and_machines_are_separate():
    feats = pd.concat([rows(1, [0]), rows(2, [0])])
    failures = pd.DataFrame({
        "datetime": [T0 + pd.Timedelta(hours=h) for h in (10, 5, 5)],
        "machineID": [1, 1, 2],
        "failure": ["comp1", "comp4", "comp3"],
    })
    labeled = add_labels(feats, failures).set_index("machineID")["label"]
    assert labeled[1] == "comp4"   # comp4 at +5h comes before comp1 at +10h
    assert labeled[2] == "comp3"


def test_rows_past_data_end_are_dropped():
    feats = rows(1, [0, 3, 6])
    failures = pd.DataFrame(columns=["datetime", "machineID", "failure"]).astype(
        {"datetime": "datetime64[ns]", "machineID": "int64", "failure": str}
    )
    labeled = add_labels(feats, failures, data_end=T0 + pd.Timedelta(hours=28))
    assert labeled["datetime"].max() == T0 + pd.Timedelta(hours=3)


def test_split_drops_rows_crossing_boundaries():
    df = pd.DataFrame({
        "machineID": 1,
        "datetime": pd.to_datetime([
            "2015-08-30 00:00",  # window ends 08-31 -> train
            "2015-08-31 00:00",  # window ends exactly 09-01 00:00 -> train
            "2015-08-31 03:00",  # crosses into September -> dropped
            "2015-09-01 00:00",  # val
            "2015-09-30 12:00",  # crosses into October -> dropped
            "2015-10-01 00:00",  # test
            "2015-12-31 06:00",  # crosses past the end of the test period -> dropped
        ]),
    })
    split = assign_split(df).set_index("datetime")["split"]
    assert split.to_dict() == {
        pd.Timestamp("2015-08-30 00:00"): "train",
        pd.Timestamp("2015-08-31 00:00"): "train",
        pd.Timestamp("2015-09-01 00:00"): "val",
        pd.Timestamp("2015-10-01 00:00"): "test",
    }

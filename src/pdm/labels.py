"""24h failure labels.

For a feature row at time ``t``, the label is the component that fails in the
window ``(t, t + 24h]``, or ``"none"`` if no failure happens in that window.

If more than one failure falls in the same window (rare), the **earliest** one
is kept, because that is the failure the maintenance team would have to act on
first. Ties at the exact same timestamp are broken by component name, so the
labels are deterministic.
"""

from __future__ import annotations

import pandas as pd

from pdm.config import FEATURES_PATH, HORIZON_H, LABELED_PATH, NO_FAILURE


def add_labels(
    features: pd.DataFrame,
    failures: pd.DataFrame,
    horizon_h: int = HORIZON_H,
    data_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return ``features`` with a ``label`` column (and ``failure_time`` for analysis).

    Rows whose label window extends past ``data_end`` are dropped, since we
    cannot know whether a failure happens there.
    """
    horizon = pd.Timedelta(hours=horizon_h)
    fails = (
        failures.rename(columns={"datetime": "failure_time", "failure": "next_failure"})
        .sort_values(["failure_time", "machineID", "next_failure"])
        .drop_duplicates(["machineID", "failure_time"], keep="first")
    )

    rows = features.sort_values("datetime").reset_index(drop=True)
    labeled = pd.merge_asof(
        rows, fails, left_on="datetime", right_on="failure_time",
        by="machineID", direction="forward", allow_exact_matches=False,
    )
    within = (labeled["failure_time"] - labeled["datetime"]) <= horizon
    labeled["label"] = labeled["next_failure"].where(within, NO_FAILURE)
    labeled["failure_time"] = labeled["failure_time"].where(within)
    labeled = labeled.drop(columns="next_failure")

    if data_end is not None:
        labeled = labeled[labeled["datetime"] + horizon <= data_end]
    return labeled.sort_values(["machineID", "datetime"]).reset_index(drop=True)


def main() -> None:
    from pdm.data import load_failures, load_telemetry

    features = pd.read_parquet(FEATURES_PATH)
    data_end = load_telemetry()["datetime"].max()
    labeled = add_labels(features, load_failures(), data_end=data_end)
    labeled.to_parquet(LABELED_PATH, index=False)
    print(f"Saved {len(labeled):,} labeled rows to {LABELED_PATH}")
    print(labeled["label"].value_counts().to_string())


if __name__ == "__main__":
    main()

"""Time-based train / validation / test split.

- train:      Jan – Aug 2015
- validation: Sep 2015
- test:       Oct – Dec 2015

Random splitting would leak information: neighbouring 3h rows of the same
machine are almost identical, so a random split would put near-duplicates in
train and test. A time split also mirrors how the model is used: trained on
the past, applied to the future.

Rows whose 24h label window crosses a split boundary are dropped, so that no
label in one split depends on events from the next one.
"""

from __future__ import annotations

import pandas as pd

from pdm.config import (
    CLASS_DIST_PATH,
    CLASSES,
    HORIZON_H,
    LABELED_PATH,
    SPLITS_DIR,
    TEST_END,
    TEST_START,
    TRAIN_START,
    VAL_START,
)

SPLITS = ("train", "val", "test")
BOUNDARIES = [(TRAIN_START, VAL_START, "train"), (VAL_START, TEST_START, "val"), (TEST_START, TEST_END, "test")]


def assign_split(df: pd.DataFrame, horizon_h: int = HORIZON_H) -> pd.DataFrame:
    """Add a ``split`` column and drop rows whose label window leaves their split."""
    horizon = pd.Timedelta(hours=horizon_h)
    out = df.copy()
    out["split"] = None
    for start, end, name in BOUNDARIES:
        inside = (out["datetime"] >= start) & (out["datetime"] + horizon <= end)
        out.loc[inside, "split"] = name
    return out.dropna(subset=["split"]).reset_index(drop=True)


def load_split(name: str) -> pd.DataFrame:
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}, expected one of {SPLITS}")
    path = SPLITS_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m pdm.split` first.")
    return pd.read_parquet(path)


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(df["split"], df["label"]).reindex(index=list(SPLITS), columns=CLASSES, fill_value=0)
    counts["total"] = counts.sum(axis=1)
    counts["failure_rate_%"] = (100 * (1 - counts["none"] / counts["total"])).round(2)
    return counts


def main() -> None:
    labeled = pd.read_parquet(LABELED_PATH)
    split = assign_split(labeled)
    n_dropped = len(labeled) - len(split)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        part = split[split["split"] == name].drop(columns="split")
        part.to_parquet(SPLITS_DIR / f"{name}.parquet", index=False)

    dist = class_distribution(split)
    CLASS_DIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    dist.to_csv(CLASS_DIST_PATH)
    print(f"Dropped {n_dropped} rows whose label window crosses a split boundary")
    print(dist.to_string())


if __name__ == "__main__":
    main()

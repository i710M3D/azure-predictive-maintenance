"""Feature-group ablation on the validation set.

How much does each feature family contribute? This matters here because the
synthetic data logs a component-specific error exactly 24h before most
failures, which lines up with the prediction horizon. The ablation shows how
the model does with and without those error features.

Uses the validation split only, so the test set stays untouched.
Writes reports/ablation.csv.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score

from pdm.config import CLASSES, COMPONENTS, RANDOM_SEED, REPORTS_DIR
from pdm.features import (
    ERROR_FEATURES,
    FEATURE_COLUMNS,
    MACHINE_FEATURES,
    MAINT_FEATURES,
    TELEMETRY_FEATURES,
)
from pdm.split import load_split
from pdm.train import sample_weights

GROUPS = {
    "all features": FEATURE_COLUMNS,
    "without error counts": TELEMETRY_FEATURES + MAINT_FEATURES + MACHINE_FEATURES,
    "telemetry + machine": TELEMETRY_FEATURES + MACHINE_FEATURES,
    "error counts + machine": ERROR_FEATURES + MACHINE_FEATURES,
}


def main() -> None:
    train, val = load_split("train"), load_split("val")
    y_tr = train["label"].map(CLASSES.index).to_numpy()
    y_val = val["label"].map(CLASSES.index).to_numpy()
    weights = sample_weights(y_tr, "balanced")
    component_ids = [CLASSES.index(c) for c in COMPONENTS]

    rows = []
    for name, cols in GROUPS.items():
        model = LGBMClassifier(
            objective="multiclass", n_estimators=300, num_leaves=15, learning_rate=0.03,
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=RANDOM_SEED, verbose=-1,
        )
        model.fit(train[cols], y_tr, sample_weight=weights)
        pred = model.predict(val[cols])
        rows.append({
            "features": name,
            "n_features": len(cols),
            "val_macro_f1": f1_score(y_val, pred, average="macro"),
            "val_macro_f1_components": f1_score(y_val, pred, labels=component_ids, average="macro"),
            "val_failure_recall": float(np.mean(pred[y_val != 0] != 0)),
        })
        print(rows[-1])

    out = pd.DataFrame(rows).round(3)
    out.to_csv(REPORTS_DIR / "ablation.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

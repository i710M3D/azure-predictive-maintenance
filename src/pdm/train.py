"""Train the baseline and LightGBM models, log everything to MLflow, register the best model.

Workflow:
1. Fit a scaled logistic regression baseline on train, evaluate on validation.
2. Fit a small grid of LightGBM multiclass models on train, evaluate on validation.
3. Select the LightGBM run with the best validation macro F1 and choose the
   alert threshold on validation.
4. Evaluate the baseline and the selected model on the test set, once.
5. Register the selected model as ``pdm-lightgbm`` and point the
   ``production`` alias at it.

Requires a running MLflow server (``make mlflow`` or ``docker compose up mlflow``).
"""

from __future__ import annotations

import itertools
import json
import warnings

import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pdm import evaluate as ev
from pdm.config import (
    CLASSES,
    FIGURES_DIR,
    METRICS_PATH,
    MLFLOW_EXPERIMENT,
    MODEL_ALIAS,
    NO_FAILURE,
    RANDOM_SEED,
    REGISTERED_MODEL,
    tracking_uri,
)
from pdm.features import FEATURE_COLUMNS
from pdm.split import load_split

warnings.filterwarnings("ignore", category=UserWarning, module="mlflow")

LGBM_GRID = {
    "num_leaves": [15, 31, 63],
    "learning_rate": [0.03, 0.1],
    "class_weighting": ["balanced", "sqrt_balanced"],
}
LGBM_FIXED = {
    "n_estimators": 300,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}


# --- Data -----------------------------------------------------------------------

def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Features and integer labels (index into CLASSES, so predict_proba columns follow CLASSES)."""
    return df[FEATURE_COLUMNS].astype(float), df["label"].map(CLASSES.index).to_numpy()


def sample_weights(y: np.ndarray, scheme: str) -> np.ndarray:
    counts = np.bincount(y, minlength=len(CLASSES))
    balanced = len(y) / (len(CLASSES) * counts)
    if scheme == "sqrt_balanced":
        balanced = np.sqrt(balanced)
    elif scheme != "balanced":
        raise ValueError(f"unknown class weighting {scheme!r}")
    return balanced[y]


def to_names(y_idx: np.ndarray) -> np.ndarray:
    return np.asarray(CLASSES)[y_idx]


# --- Runs -----------------------------------------------------------------------

def evaluate_split(model, X, y, split: str, threshold: float | None = None) -> tuple[dict, dict]:
    """Metrics and figures for one split. Returns (metrics, figures)."""
    proba = model.predict_proba(X)
    y_true, y_pred = to_names(y), to_names(proba.argmax(axis=1))
    metrics = ev.classification_metrics(y_true, y_pred, proba)
    if threshold is None:
        threshold = ev.choose_alert_threshold(y_true, proba)
    metrics["alert"] = ev.alert_metrics(y_true, proba, threshold)
    figures = {
        f"confusion_matrix_{split}.png": ev.plot_confusion_matrix(y_true, y_pred, f"Confusion matrix ({split})"),
        f"pr_curves_{split}.png": ev.plot_pr_curves(y_true, proba, f"Precision-recall per component ({split})"),
    }
    return metrics, figures


def log_split(metrics: dict, figures: dict, split: str) -> None:
    mlflow.log_metrics(ev.flat_metrics(metrics, split))
    for name, fig in figures.items():
        mlflow.log_figure(fig, f"figures/{name}")
        ev.plt.close(fig)


def run_model(name: str, model, params: dict, train, val, weights=None) -> dict:
    X_tr, y_tr = train
    X_val, y_val = val
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("model_family", name.split("-")[0])
        mlflow.log_params(params)
        fit_kwargs = {}
        if weights is not None:
            # Pipelines route sample weights to a named step; plain estimators take them directly.
            key = f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
            fit_kwargs[key] = weights
        model.fit(X_tr, y_tr, **fit_kwargs)

        metrics, figures = evaluate_split(model, X_val, y_val, "val")
        log_split(metrics, figures, "val")
        mlflow.log_param("alert_threshold", metrics["alert"]["threshold"])
        mlflow.sklearn.log_model(
            model, artifact_path="model",
            signature=infer_signature(X_val.head(100), model.predict_proba(X_val.head(100))),
            input_example=X_val.head(3),
        )
        print(f"{name:45s} val macro F1 = {metrics['macro_f1']:.3f} "
              f"(components {metrics['macro_f1_components']:.3f})")
        return {"name": name, "run_id": run.info.run_id, "model": model, "val": metrics, "params": params}


def train_baseline(train, val) -> dict:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED),
    )
    params = {"model": "logistic_regression", "class_weight": "balanced", "scaler": "standard"}
    return run_model("baseline-logreg", model, params, train, val)


def train_lightgbm_grid(train, val) -> list[dict]:
    results = []
    keys = list(LGBM_GRID)
    for values in itertools.product(*LGBM_GRID.values()):
        grid_params = dict(zip(keys, values))
        weighting = grid_params.pop("class_weighting")
        params = {**LGBM_FIXED, **grid_params}
        model = LGBMClassifier(objective="multiclass", random_state=RANDOM_SEED, verbose=-1, **params)
        name = f"lightgbm-leaves{params['num_leaves']}-lr{params['learning_rate']}-{weighting}"
        results.append(run_model(
            name, model, {"model": "lightgbm", "class_weighting": weighting, **params},
            train, val, weights=sample_weights(train[1], weighting),
        ))
    return results


# --- Final evaluation ---------------------------------------------------------------

def shap_figures(model, X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
    """SHAP on all test failure rows plus a sample of normal rows."""
    rng = np.random.default_rng(RANDOM_SEED)
    fail_idx = np.flatnonzero(y_test != CLASSES.index(NO_FAILURE))
    none_idx = rng.choice(np.flatnonzero(y_test == CLASSES.index(NO_FAILURE)), size=3000, replace=False)
    X_s = X_test.iloc[np.concatenate([fail_idx, none_idx])]
    values = ev.shap_values_by_class(model, X_s)
    return {
        "shap_summary.png": ev.plot_shap_summary(values, FEATURE_COLUMNS),
        "shap_per_component.png": ev.plot_shap_per_component(values, X_s),
    }


def final_evaluation(result: dict, test, threshold: float, save_figures: bool) -> dict:
    """Evaluate on test (once) inside the original run, so val and test metrics live together."""
    X_te, y_te = test
    with mlflow.start_run(run_id=result["run_id"]):
        metrics, figures = evaluate_split(result["model"], X_te, y_te, "test", threshold=threshold)
        if save_figures:
            figures.update(shap_figures(result["model"], X_te, y_te))
        mlflow.log_metrics(ev.flat_metrics(metrics, "test"))
        for name, fig in figures.items():
            mlflow.log_figure(fig, f"figures/{name}")
            if save_figures:
                ev.save_figure(fig, FIGURES_DIR / name)
            else:
                ev.plt.close(fig)
    return metrics


def register(result: dict, threshold: float) -> int:
    client = MlflowClient()
    version = mlflow.register_model(f"runs:/{result['run_id']}/model", REGISTERED_MODEL)
    client.set_model_version_tag(REGISTERED_MODEL, version.version, "alert_threshold", f"{threshold:.6f}")
    client.set_model_version_tag(REGISTERED_MODEL, version.version, "classes", json.dumps(CLASSES))
    client.set_model_version_tag(REGISTERED_MODEL, version.version, "features", json.dumps(FEATURE_COLUMNS))
    client.set_registered_model_alias(REGISTERED_MODEL, MODEL_ALIAS, version.version)
    return int(version.version)


def main() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    print(f"Logging to MLflow at {tracking_uri()}")

    train, val, test = (xy(load_split(s)) for s in ("train", "val", "test"))

    baseline = train_baseline(train, val)
    lgbm_runs = train_lightgbm_grid(train, val)
    best = max(lgbm_runs, key=lambda r: r["val"]["macro_f1"])
    threshold = best["val"]["alert"]["threshold"]
    print(f"\nSelected {best['name']} (val macro F1 {best['val']['macro_f1']:.3f}), "
          f"alert threshold {threshold:.3f}")

    # Test set: used once, for the baseline and the selected model only.
    baseline_test = final_evaluation(baseline, test, baseline["val"]["alert"]["threshold"], save_figures=False)
    best_test = final_evaluation(best, test, threshold, save_figures=True)
    version = register(best, threshold)
    print(f"Registered {REGISTERED_MODEL} v{version} with alias '{MODEL_ALIAS}'")

    report = {
        "selected_run": best["name"],
        "run_id": best["run_id"],
        "model_version": version,
        "params": best["params"],
        "alert_threshold": threshold,
        "validation": {"lightgbm": best["val"], "baseline": baseline["val"]},
        "test": {"lightgbm": best_test, "baseline": baseline_test},
        "grid": [{"name": r["name"], "val_macro_f1": r["val"]["macro_f1"]} for r in lgbm_runs],
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2, default=float))
    print("\nTest set — LightGBM")
    print(ev.metrics_table(best_test).round(3).to_string())
    print(f"macro F1 {best_test['macro_f1']:.3f} | baseline macro F1 {baseline_test['macro_f1']:.3f}")
    print(f"alert: {json.dumps({k: round(v, 3) for k, v in best_test['alert'].items()})}")


if __name__ == "__main__":
    main()

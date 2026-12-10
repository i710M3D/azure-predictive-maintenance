"""Load the production model from the MLflow registry and make predictions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pdm.config import CLASSES, MODEL_ALIAS, NO_FAILURE, REGISTERED_MODEL, tracking_uri
from pdm.features import FEATURE_COLUMNS, build_features


def top_reasons(values_row: np.ndarray, feature_row: pd.Series, class_idx: int, k: int = 5) -> list[dict]:
    """Top-k features by |SHAP| for one prediction, towards class ``class_idx``."""
    contrib = pd.Series(values_row[:, class_idx], index=feature_row.index)
    top = contrib.abs().sort_values(ascending=False).head(k).index
    return [{"feature": f, "value": float(feature_row[f]), "shap": float(contrib[f])} for f in top]


@dataclass
class Predictor:
    model: object
    alert_threshold: float
    version: str = "local"
    run_id: str | None = None
    _explainer: object = field(default=None, init=False, repr=False)

    @classmethod
    def from_registry(
        cls, name: str = REGISTERED_MODEL, alias: str = MODEL_ALIAS, uri: str | None = None
    ) -> "Predictor":
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(uri or tracking_uri())
        client = MlflowClient()
        mv = client.get_model_version_by_alias(name, alias)
        if json.loads(mv.tags.get("features", "null")) not in (None, FEATURE_COLUMNS):
            raise ValueError("Registered model was trained on a different feature set")
        model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        return cls(model=model, alert_threshold=float(mv.tags["alert_threshold"]),
                   version=str(mv.version), run_id=mv.run_id)

    @property
    def explainer(self):
        if self._explainer is None:
            import shap

            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def predict(self, features: pd.DataFrame, explain: bool = True, top_k: int = 5) -> list[dict]:
        """Predict for each row of a feature table (must contain FEATURE_COLUMNS)."""
        X = features[FEATURE_COLUMNS].astype(float)
        proba = self.model.predict_proba(X)
        shap_values = None
        if explain:
            shap_values = self.explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = np.stack(shap_values, axis=-1)

        results = []
        for i in range(len(X)):
            pred_idx = int(proba[i].argmax())
            p_fail = float(1.0 - proba[i, CLASSES.index(NO_FAILURE)])
            # Explain the most likely component, even when "none" wins, so the
            # reasons always describe the main risk.
            comp_idx = 1 + int(proba[i, 1:].argmax())
            results.append({
                "probabilities": {c: float(proba[i, j]) for j, c in enumerate(CLASSES)},
                "predicted_class": CLASSES[pred_idx],
                "failure_probability": p_fail,
                "alert": p_fail >= self.alert_threshold,
                "top_reasons": (
                    top_reasons(shap_values[i], X.iloc[i], comp_idx, k=top_k) if explain else []
                ),
                "explained_class": CLASSES[comp_idx],
            })
        return results


def features_for_request(
    machine_id: int,
    model: str,
    age: int,
    telemetry: pd.DataFrame,
    errors: pd.DataFrame,
    last_replacement: dict[str, pd.Timestamp],
) -> pd.DataFrame:
    """Turn the raw inputs for one machine into a single feature row at the last telemetry time.

    Reuses ``build_features`` so the API computes exactly the same features as training.
    """
    tel = telemetry.assign(machineID=machine_id)[["datetime", "machineID", "volt", "rotate", "pressure", "vibration"]]
    err = errors.assign(machineID=machine_id)[["datetime", "machineID", "errorID"]]
    maint = pd.DataFrame({
        "datetime": list(last_replacement.values()),
        "machineID": machine_id,
        "comp": list(last_replacement.keys()),
    })
    machines = pd.DataFrame({"machineID": [machine_id], "model": [model], "age": [age]})
    feats = build_features(tel, err, maint, machines, sampling_freq=None, data_start=tel["datetime"].min())
    if feats.empty:
        raise ValueError("Not enough telemetry to compute 24h features")
    return feats.tail(1).reset_index(drop=True)

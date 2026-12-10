"""Metrics, plots and SHAP explanations.

Accuracy is deliberately not used as a headline metric: predicting "none"
for every row already gives ~98% accuracy. The focus is per-component
precision / recall / F1, macro F1, and an operational "alert" view.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
)

from pdm.config import CLASSES, COMPONENTS, NO_FAILURE  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})


# --- Metrics --------------------------------------------------------------------

def classification_metrics(y_true, y_pred, proba: np.ndarray | None = None) -> dict:
    """Per-class precision/recall/F1, macro F1 (all classes and components only), PR-AUC."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    metrics = {
        "macro_f1": f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0),
        "macro_f1_components": f1_score(y_true, y_pred, labels=COMPONENTS, average="macro", zero_division=0),
        "per_class": {
            c: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
            for i, c in enumerate(CLASSES)
        },
    }
    if proba is not None:
        y_true = np.asarray(y_true)
        for i, c in enumerate(CLASSES):
            if c != NO_FAILURE:
                metrics["per_class"][c]["pr_auc"] = average_precision_score(y_true == c, proba[:, i])
    return metrics


def failure_probability(proba: np.ndarray) -> np.ndarray:
    """P(any component fails in the next 24h) = 1 - P(none)."""
    return 1.0 - proba[:, CLASSES.index(NO_FAILURE)]


def choose_alert_threshold(y_true, proba: np.ndarray) -> float:
    """Threshold on P(any failure) that maximises the binary F1 (chosen on validation)."""
    y_bin = np.asarray(y_true) != NO_FAILURE
    precision, recall, thresholds = precision_recall_curve(y_bin, failure_probability(proba))
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def alert_metrics(y_true, proba: np.ndarray, threshold: float) -> dict:
    y_bin = np.asarray(y_true) != NO_FAILURE
    p_fail = failure_probability(proba)
    alert = p_fail >= threshold
    tp = int((alert & y_bin).sum())
    fp = int((alert & ~y_bin).sum())
    fn = int((~alert & y_bin).sum())
    return {
        "threshold": threshold,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "pr_auc": float(average_precision_score(y_bin, p_fail)),
        "alerts": int(alert.sum()),
        "true_alerts": tp,
        "false_alerts": fp,
        "missed_failures": fn,
    }


def flat_metrics(metrics: dict, prefix: str) -> dict:
    """Flatten nested metrics into MLflow-friendly ``{name: float}``."""
    flat = {f"{prefix}_macro_f1": metrics["macro_f1"], f"{prefix}_macro_f1_components": metrics["macro_f1_components"]}
    for c, vals in metrics["per_class"].items():
        for k, v in vals.items():
            if k != "support":
                flat[f"{prefix}_{c}_{k}"] = float(v)
    for k, v in metrics.get("alert", {}).items():
        flat[f"{prefix}_alert_{k}"] = float(v)
    return flat


def metrics_table(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame(metrics["per_class"]).T[["precision", "recall", "f1", "support"]]


# --- Plots ----------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, title: str = "Confusion matrix") -> plt.Figure:
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    # Row-normalised colours (recall per class), raw counts as text.
    norm = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of actual class")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_pr_curves(y_true, proba: np.ndarray, title: str = "Precision-recall per component") -> plt.Figure:
    y_true = np.asarray(y_true)
    fig, ax = plt.subplots(figsize=(5.5, 4.4))
    for comp in COMPONENTS:
        i = CLASSES.index(comp)
        precision, recall, _ = precision_recall_curve(y_true == comp, proba[:, i])
        ap = average_precision_score(y_true == comp, proba[:, i])
        ax.plot(recall, precision, label=f"{comp} (AP={ap:.2f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.legend(frameon=False, loc="lower left")
    ax.set_title(title)
    fig.tight_layout()
    return fig


# --- SHAP -----------------------------------------------------------------------

def shap_values_by_class(model, X: pd.DataFrame) -> np.ndarray:
    """SHAP values with shape (n_rows, n_features, n_classes)."""
    import shap

    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):  # older SHAP versions return one array per class
        values = np.stack(values, axis=-1)
    return values


def plot_shap_summary(values: np.ndarray, feature_names: list[str], top_n: int = 15) -> plt.Figure:
    """Global importance: mean |SHAP| per feature, stacked by class."""
    imp = pd.DataFrame(np.abs(values).mean(axis=0), index=feature_names, columns=CLASSES)
    imp = imp.loc[imp.sum(axis=1).sort_values(ascending=False).index[:top_n]][::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    imp.plot.barh(stacked=True, ax=ax, width=0.8)
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("Global feature importance (SHAP)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def plot_shap_per_component(values: np.ndarray, X: pd.DataFrame, top_n: int = 8) -> plt.Figure:
    """Top features pushing towards each component, computed on rows where it actually fails."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, comp in zip(axes.ravel(), COMPONENTS):
        i = CLASSES.index(comp)
        mean_abs = pd.Series(np.abs(values[:, :, i]).mean(axis=0), index=X.columns)
        top = mean_abs.sort_values(ascending=False).head(top_n)[::-1]
        ax.barh(top.index, top.values, color="#4C72B0")
        ax.set_title(comp)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Top SHAP features per component (mean |SHAP|)")
    fig.tight_layout()
    return fig


def top_reasons(values_row: np.ndarray, feature_row: pd.Series, class_idx: int, k: int = 5) -> list[dict]:
    """Top-k features pushing a single prediction towards ``class_idx``."""
    contrib = pd.Series(values_row[:, class_idx], index=feature_row.index)
    top = contrib.abs().sort_values(ascending=False).head(k).index
    return [
        {"feature": f, "value": float(feature_row[f]), "shap": float(contrib[f])}
        for f in top
    ]


def save_figure(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path

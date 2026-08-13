"""Metrics — the exact set the organisers specified, and nothing renamed.

Classification (section 5.1): accuracy, precision (per-class and macro), recall
/ sensitivity, F1 (per-class), **macro-F1**, weighted-F1, ROC-AUC (one-vs-rest,
macro), confusion matrix.

Regression (section 5.2): MAE, MSE, RMSE, R^2, explained variance — each
reported per target and averaged.

Two conventions that matter for honesty:

**Macro-F1 is the headline.** With a 16.5:1 facial imbalance, accuracy rewards a
model for ignoring the rare classes. Every selection decision, every headline
figure and every "best" in this project refers to macro-F1.

**Regression metrics are computed in original units.** Training standardises the
three scores so Depression (0-34) does not dominate Anxiety (0-24); predictions
are inverse-transformed before scoring. Predictions are *not* clipped to the
declared ranges before scoring either — clipping would discard exactly the
errors MAE and R^2 exist to measure. Clipping happens only for display.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, explained_variance_score, f1_score,
    precision_recall_curve, precision_score, r2_score, recall_score,
    roc_auc_score, roc_curve,
)

__all__ = [
    "classification_metrics",
    "regression_metrics",
    "confusion_matrix_payload",
    "roc_curve_payload",
    "pr_curve_payload",
    "calibration_payload",
    "expected_calibration_error",
]


def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> dict:
    """Every metric in section 5.1, computed from probabilities.

    Probabilities rather than hard predictions, because ROC-AUC and the
    calibration plot need the full distribution and recomputing the argmax here
    guarantees the reported accuracy corresponds to the reported AUC.
    """
    y_true = np.asarray(y_true).ravel()
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = probabilities.argmax(axis=1)
    labels = list(range(len(class_names)))

    per_class_precision = precision_score(y_true, predictions, average=None, labels=labels, zero_division=0)
    per_class_recall = recall_score(y_true, predictions, average=None, labels=labels, zero_division=0)
    per_class_f1 = f1_score(y_true, predictions, average=None, labels=labels, zero_division=0)
    support = np.bincount(y_true, minlength=len(class_names))

    try:
        roc_auc = float(roc_auc_score(y_true, probabilities, multi_class="ovr",
                                      average="macro", labels=labels))
    except ValueError:
        # Raised when a class is absent from y_true; AUC is undefined there.
        roc_auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predictions, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, predictions, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": roc_auc,
        "per_class": {
            name: {
                "precision": float(per_class_precision[i]),
                "recall": float(per_class_recall[i]),
                "f1": float(per_class_f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(y_true, predictions, labels=labels).tolist(),
        "class_names": list(class_names),
        "n_samples": int(len(y_true)),
    }


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
) -> dict:
    """Every metric in section 5.2, per target and averaged. Original units."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")

    per_target = {}
    for i, name in enumerate(target_names):
        error = y_pred[:, i] - y_true[:, i]
        per_target[name] = {
            "mae": float(np.abs(error).mean()),
            "mse": float((error ** 2).mean()),
            "rmse": float(np.sqrt((error ** 2).mean())),
            "r2": float(r2_score(y_true[:, i], y_pred[:, i])),
            "explained_variance": float(explained_variance_score(y_true[:, i], y_pred[:, i])),
        }

    keys = ("mae", "mse", "rmse", "r2", "explained_variance")
    averaged = {k: float(np.mean([per_target[n][k] for n in target_names])) for k in keys}
    return {"per_target": per_target, "averaged": averaged, "n_samples": int(len(y_true))}


def confusion_matrix_payload(y_true: np.ndarray, predictions: np.ndarray, class_names: list[str]) -> dict:
    """Counts plus row-normalised rates, so the website can show either."""
    labels = list(range(len(class_names)))
    counts = confusion_matrix(y_true, predictions, labels=labels)
    row_sums = counts.sum(axis=1, keepdims=True)
    normalised = np.divide(counts, row_sums, out=np.zeros_like(counts, dtype=float), where=row_sums > 0)
    return {
        "class_names": list(class_names),
        "counts": counts.tolist(),
        "normalised": normalised.tolist(),
        "n_samples": int(len(y_true)),
    }


def roc_curve_payload(y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str]) -> dict:
    """One-vs-rest ROC curve per class, thinned for transport to the browser."""
    y_true = np.asarray(y_true).ravel()
    curves = {}
    for i, name in enumerate(class_names):
        binary = (y_true == i).astype(int)
        if binary.sum() == 0 or binary.sum() == len(binary):
            continue
        fpr, tpr, _ = roc_curve(binary, probabilities[:, i])
        fpr, tpr = _thin(fpr, tpr)
        curves[name] = {
            "fpr": fpr.tolist(), "tpr": tpr.tolist(),
            "auc": float(roc_auc_score(binary, probabilities[:, i])),
        }
    macro = float(np.mean([c["auc"] for c in curves.values()])) if curves else float("nan")
    return {"per_class": curves, "macro_auc": macro}


def pr_curve_payload(y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str]) -> dict:
    """One-vs-rest precision-recall curve per class.

    More informative than ROC for the rare classes: with `Disgust` at 1.5% of
    the data, a ROC curve looks respectable while precision is poor.
    """
    y_true = np.asarray(y_true).ravel()
    curves = {}
    for i, name in enumerate(class_names):
        binary = (y_true == i).astype(int)
        if binary.sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(binary, probabilities[:, i])
        precision, recall = _thin(precision, recall)
        curves[name] = {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "baseline": float(binary.mean()),
        }
    return {"per_class": curves}


def calibration_payload(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 15) -> dict:
    """Reliability diagram data plus ECE."""
    y_true = np.asarray(y_true).ravel()
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bins = []
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lower) & (confidence <= upper)
        count = int(in_bin.sum())
        if count == 0:
            bins.append({"lower": float(lower), "upper": float(upper), "count": 0,
                         "confidence": None, "accuracy": None})
            continue
        mean_confidence = float(confidence[in_bin].mean())
        mean_accuracy = float(correct[in_bin].mean())
        ece += (count / len(y_true)) * abs(mean_accuracy - mean_confidence)
        bins.append({"lower": float(lower), "upper": float(upper), "count": count,
                     "confidence": mean_confidence, "accuracy": mean_accuracy})

    return {
        "bins": bins,
        "ece": float(ece),
        "n_bins": int(n_bins),
        "mean_confidence": float(confidence.mean()),
        "accuracy": float(correct.mean()),
    }


def expected_calibration_error(probabilities: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    return calibration_payload(y_true, np.asarray(probabilities), n_bins)["ece"]


def _thin(x: np.ndarray, y: np.ndarray, max_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Subsample a curve for transport, always keeping the endpoints.

    A ROC curve over 1500 test samples has 1500 points; the browser cannot
    render a visual difference beyond a couple of hundred, and the artifact
    JSON is downloaded on every page load.
    """
    if len(x) <= max_points:
        return np.asarray(x), np.asarray(y)
    indices = np.unique(np.linspace(0, len(x) - 1, max_points).astype(int))
    return np.asarray(x)[indices], np.asarray(y)[indices]

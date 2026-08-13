"""Bootstrap confidence intervals for every headline number.

A single macro-F1 computed on 1500 test participants is a point estimate with
real sampling uncertainty. Reporting it bare invites over-reading a 0.01
difference between two ablation rows that the data cannot distinguish.

Percentile bootstrap over 1000 resamples of the test set, seeded so the
intervals are reproducible. Resampling is **stratified by true class** by
default: with the rare classes at a few percent of the data, an unstratified
resample occasionally contains zero instances of a class, which makes macro-F1
undefined for that draw and biases the interval.

The intervals are what let the report say "the attention row is better than the
concat row" only when the intervals actually separate — and say so plainly when
they do not.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from src.config import get_logger

__all__ = ["bootstrap_metric", "bootstrap_classification", "bootstrap_regression",
           "intervals_overlap", "format_ci"]

logger = get_logger(__name__)


def bootstrap_metric(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 2024,
    stratify: bool = True,
) -> dict:
    """Percentile bootstrap CI for one metric.

    ``metric_fn`` receives the resampled ``(y_true, y_pred)`` pair. Draws that
    produce an undefined metric (e.g. a class missing entirely) are skipped and
    counted rather than silently contributing NaN to the percentiles.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    rng = np.random.default_rng(int(seed))

    if stratify:
        classes = np.unique(y_true)
        class_indices = {c: np.flatnonzero(y_true == c) for c in classes}

    values = []
    n_skipped = 0
    for _ in range(int(n_resamples)):
        if stratify:
            indices = np.concatenate([
                rng.choice(idx, size=len(idx), replace=True) for idx in class_indices.values()
            ])
        else:
            indices = rng.integers(0, n, size=n)
        try:
            value = float(metric_fn(y_true[indices], y_pred[indices]))
        except (ValueError, ZeroDivisionError):
            n_skipped += 1
            continue
        if np.isfinite(value):
            values.append(value)
        else:
            n_skipped += 1

    if not values:
        return {"point": float("nan"), "lower": float("nan"), "upper": float("nan"),
                "n_resamples": 0, "n_skipped": int(n_skipped)}

    values = np.asarray(values)
    alpha = (1.0 - float(confidence)) / 2.0
    point = float(metric_fn(y_true, y_pred))
    result = {
        "point": point,
        "lower": float(np.quantile(values, alpha)),
        "upper": float(np.quantile(values, 1.0 - alpha)),
        "std": float(values.std()),
        "confidence": float(confidence),
        "n_resamples": int(len(values)),
        "n_skipped": int(n_skipped),
        "stratified": bool(stratify),
    }
    if n_skipped > 0.05 * n_resamples:
        logger.warning(
            "%d of %d bootstrap draws produced an undefined metric — the interval is "
            "based on the remainder and should be read cautiously.",
            n_skipped, n_resamples,
        )
    return result


def bootstrap_classification(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    metrics: list[str],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 2024,
) -> dict:
    """CIs for the classification metrics named in ``evaluation.bootstrap.apply_to``."""
    from sklearn.metrics import f1_score, roc_auc_score

    n_classes = probabilities.shape[1]
    labels = list(range(n_classes))

    def _wrap(name):
        if name == "macro_f1":
            return lambda t, p: f1_score(t, p.argmax(axis=1), average="macro", zero_division=0)
        if name == "weighted_f1":
            return lambda t, p: f1_score(t, p.argmax(axis=1), average="weighted", zero_division=0)
        if name == "accuracy":
            return lambda t, p: (p.argmax(axis=1) == t).mean()
        if name in ("roc_auc", "roc_auc_ovr_macro"):
            return lambda t, p: roc_auc_score(t, p, multi_class="ovr", average="macro", labels=labels)
        return None

    out = {}
    for name in metrics:
        fn = _wrap(name)
        if fn is None:
            continue
        out[name] = bootstrap_metric(fn, y_true, probabilities, n_resamples, confidence, seed)
    return out


def bootstrap_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: list[str],
    metrics: list[str],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 2024,
) -> dict:
    """CIs for the regression metrics, per target. Not stratified — no classes here."""
    from sklearn.metrics import r2_score

    out: dict = {}
    for i, name in enumerate(target_names):
        out[name] = {}
        for metric in metrics:
            if metric == "mae":
                fn = lambda t, p: np.abs(p - t).mean()  # noqa: E731
            elif metric == "rmse":
                fn = lambda t, p: np.sqrt(((p - t) ** 2).mean())  # noqa: E731
            elif metric == "r2":
                fn = r2_score
            else:
                continue
            out[name][metric] = bootstrap_metric(
                fn, y_true[:, i], y_pred[:, i], n_resamples, confidence, seed, stratify=False
            )
    return out


def intervals_overlap(a: dict, b: dict) -> bool:
    """True when two CIs overlap — i.e. the difference is not resolvable.

    Used by the report generator so a claim like "attention beats concat" is
    only made when the data supports it.
    """
    return not (a["upper"] < b["lower"] or b["upper"] < a["lower"])


def format_ci(result: dict, decimals: int = 4) -> str:
    """Render as ``0.7123 [0.6890, 0.7355]`` for tables."""
    if not np.isfinite(result.get("point", float("nan"))):
        return "n/a"
    return (f"{result['point']:.{decimals}f} "
            f"[{result['lower']:.{decimals}f}, {result['upper']:.{decimals}f}]")

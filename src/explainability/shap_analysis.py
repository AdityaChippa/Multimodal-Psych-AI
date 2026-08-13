"""SHAP analysis for the numeric branch (Objective 3).

Exact TreeSHAP, computed through **LightGBM's own** ``pred_contrib=True`` rather
than through the ``shap`` package. Three reasons:

* it is the same exact TreeSHAP algorithm, not an approximation,
* it removes a heavyweight dependency from the critical path, so a judge whose
  ``pip install shap`` fails still gets full numeric explanations,
* it runs inside the live inference endpoint fast enough to compute a fresh
  waterfall per request, which is what the website's ``/numeric`` page needs.

The ``shap`` package is still used when present, but only for the optional
beeswarm rendering — never for the numbers.

Everything is exported as **structured JSON as well as images**, so the website
re-renders the charts client-side rather than displaying server-generated PNGs.

Feature-group aggregation
-------------------------
Objective 3 asks for the contribution of *facial, speech, behavioural, acoustic
and physiological* indicators. The 18 numeric features map onto four of those
groups (``numeric.feature_groups`` in config), so per-feature SHAP values are
also summed within group. That group-level view is what makes the numeric
explanation comparable to the modality-level attention weights.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.config import Config, get_logger
from src.data.loaders import DataError

__all__ = [
    "tree_shap_values",
    "global_importance",
    "waterfall_payload",
    "dependence_payload",
    "aggregate_by_group",
    "SHAPExplainer",
]

logger = get_logger(__name__)


def tree_shap_values(model, x: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact TreeSHAP contributions from a fitted LightGBM classifier.

    Returns ``(values, base_values)`` where ``values`` is
    ``(n_samples, n_features, n_classes)`` and ``base_values`` is ``(n_classes,)``.

    LightGBM returns a flat ``(n_samples, (n_features + 1) * n_classes)`` matrix
    for multiclass, with the expected value appended as the last column of each
    class block. Reshaping it correctly is the whole subtlety here — getting the
    stride wrong silently attributes one class's contributions to another.
    """
    x = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    raw = model.predict(x, pred_contrib=True)
    raw = np.asarray(raw, dtype=np.float64)

    n_samples = x.shape[0]
    n_features = x.shape[1]
    expected_width = (n_features + 1) * n_classes
    if raw.shape[1] != expected_width:
        raise DataError(
            f"Unexpected SHAP contribution shape {raw.shape}; expected "
            f"(n_samples, {expected_width}) for {n_features} features and "
            f"{n_classes} classes."
        )

    blocks = raw.reshape(n_samples, n_classes, n_features + 1)
    values = np.transpose(blocks[:, :, :n_features], (0, 2, 1))  # (n, f, c)
    base_values = blocks[0, :, n_features]                        # identical per row
    return values.astype(np.float64), base_values.astype(np.float64)


def global_importance(
    values: np.ndarray,
    feature_names: list[str],
    class_names: list[str],
    top_k: int | None = None,
) -> dict:
    """Mean absolute SHAP value per feature, overall and per class.

    Mean |SHAP| rather than mean SHAP: contributions are signed and cancel
    across samples, so averaging the signed values would rank a strongly
    bidirectional feature as unimportant.
    """
    values = np.asarray(values)
    per_class = np.abs(values).mean(axis=0)          # (n_features, n_classes)
    overall = per_class.mean(axis=1)                 # (n_features,)

    order = np.argsort(overall)[::-1]
    if top_k is not None:
        order = order[:int(top_k)]

    return {
        "feature_names": [feature_names[i] for i in order],
        "mean_abs_shap": [float(overall[i]) for i in order],
        "per_class": {
            name: [float(per_class[i, c]) for i in order]
            for c, name in enumerate(class_names)
        },
        "class_names": list(class_names),
        "n_samples": int(values.shape[0]),
        "note": "Mean absolute SHAP; signed values cancel across samples.",
    }


def waterfall_payload(
    values: np.ndarray,
    base_values: np.ndarray,
    features: np.ndarray,
    feature_names: list[str],
    class_index: int,
    class_names: list[str],
    top_k: int = 12,
) -> dict:
    """Per-sample waterfall data for one predicted class.

    Features beyond ``top_k`` are collapsed into a single "other features" bar
    whose value is their exact sum, so the waterfall still reconciles: base
    value + all contributions = the model's raw output for that class.
    """
    contributions = np.asarray(values)[:, class_index]
    order = np.argsort(np.abs(contributions))[::-1]
    top = order[:int(top_k)]
    rest = order[int(top_k):]

    items = [
        {
            "feature": feature_names[i],
            "value": float(features[i]),
            "shap": float(contributions[i]),
        }
        for i in top
    ]
    if len(rest):
        items.append({
            "feature": f"{len(rest)} other features",
            "value": None,
            "shap": float(contributions[rest].sum()),
        })

    return {
        "base_value": float(base_values[class_index]),
        "items": items,
        "sum_contributions": float(contributions.sum()),
        "output": float(base_values[class_index] + contributions.sum()),
        "class_index": int(class_index),
        "class_name": class_names[int(class_index)],
    }


def dependence_payload(
    values: np.ndarray,
    features: np.ndarray,
    feature_names: list[str],
    class_index: int,
    top_k: int = 6,
    max_points: int = 400,
) -> dict:
    """Feature value vs SHAP value for the top-k features."""
    values = np.asarray(values)
    features = np.asarray(features)
    contributions = values[:, :, class_index]
    importance = np.abs(contributions).mean(axis=0)
    order = np.argsort(importance)[::-1][:int(top_k)]

    rng = np.random.default_rng(0)
    n = features.shape[0]
    sample = np.arange(n) if n <= max_points else np.sort(rng.choice(n, max_points, replace=False))

    return {
        "class_index": int(class_index),
        "features": {
            feature_names[i]: {
                "x": features[sample, i].astype(float).tolist(),
                "shap": contributions[sample, i].astype(float).tolist(),
                "mean_abs_shap": float(importance[i]),
            }
            for i in order
        },
    }


def aggregate_by_group(
    values: np.ndarray,
    feature_names: list[str],
    groups: dict[str, list[str]],
) -> dict:
    """Sum |SHAP| within each indicator group (Objective 3's categories).

    A feature absent from every group is collected into ``ungrouped`` rather
    than dropped — silently discarding contributions would make the group totals
    fail to reconcile with the per-feature values.
    """
    values = np.asarray(values)
    index = {name: i for i, name in enumerate(feature_names)}
    magnitude = np.abs(values).mean(axis=(0, 2))  # mean over samples and classes

    assigned: set[str] = set()
    totals: dict[str, float] = {}
    for group, members in groups.items():
        indices = [index[m] for m in members if m in index]
        assigned.update(m for m in members if m in index)
        totals[group] = float(magnitude[indices].sum()) if indices else 0.0

    leftover = [i for name, i in index.items() if name not in assigned]
    if leftover:
        totals["ungrouped"] = float(magnitude[leftover].sum())

    total = sum(totals.values()) or 1.0
    return {
        "absolute": totals,
        "share": {k: float(v / total) for k, v in totals.items()},
        "note": "Mean absolute SHAP summed within each indicator group.",
    }


class SHAPExplainer:
    """Bundles a fitted LightGBM classifier with everything needed to explain it.

    The same object serves the offline artifact export and the live
    ``/predict/numeric`` endpoint, so a waterfall computed in the browser is
    guaranteed to match the one in the training artifacts.
    """

    def __init__(self, cfg: Config, model, feature_names: list[str]):
        self.cfg = cfg
        self.model = model
        self.feature_names = list(feature_names)
        self.class_names = list(cfg.labels.stress_classes)

    def explain(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return tree_shap_values(self.model, x, len(self.class_names))

    def explain_one(self, x_row: np.ndarray, class_index: int | None = None) -> dict:
        """Full explanation for a single row — the live-inference entry point."""
        x = np.asarray(x_row, dtype=np.float64).reshape(1, -1)
        values, base = self.explain(x)
        probabilities = np.asarray(self.model.predict_proba(x))[0]
        if class_index is None:
            class_index = int(probabilities.argmax())

        return {
            "probabilities": probabilities.astype(float).tolist(),
            "class_names": self.class_names,
            "predicted_class": self.class_names[class_index],
            "predicted_index": int(class_index),
            "waterfall": waterfall_payload(
                values[0], base, x[0], self.feature_names, class_index, self.class_names
            ),
            "shap_values": values[0].astype(float).tolist(),
            "base_values": base.astype(float).tolist(),
            "feature_names": self.feature_names,
            "groups": aggregate_by_group(
                values, self.feature_names,
                {k: list(v) for k, v in self.cfg.numeric.feature_groups.to_dict().items()},
            ),
        }

    def global_payload(self, x: np.ndarray, max_samples: int | None = None) -> dict:
        """Global importance, dependence and group aggregation in one payload."""
        x = np.asarray(x, dtype=np.float64)
        if max_samples is not None and len(x) > max_samples:
            rng = np.random.default_rng(int(self.cfg.seed.global_))
            x = x[rng.choice(len(x), int(max_samples), replace=False)]

        values, base = self.explain(x)
        top_k = int(self.cfg.explainability.shap.dependence_top_k)
        return {
            "global": global_importance(values, self.feature_names, self.class_names),
            "dependence": dependence_payload(values, x, self.feature_names, 0, top_k),
            "groups": aggregate_by_group(
                values, self.feature_names,
                {k: list(v) for k, v in self.cfg.numeric.feature_groups.to_dict().items()},
            ),
            "base_values": base.astype(float).tolist(),
            "n_samples": int(len(x)),
            "method": "exact TreeSHAP via LightGBM pred_contrib",
        }

    def sample_payloads(self, x: np.ndarray, n: int) -> list[dict]:
        """``n`` per-sample waterfalls for ``shap_samples.json``."""
        x = np.asarray(x, dtype=np.float64)
        rng = np.random.default_rng(int(self.cfg.seed.global_))
        indices = rng.choice(len(x), size=min(int(n), len(x)), replace=False)
        values, base = self.explain(x[indices])
        probabilities = np.asarray(self.model.predict_proba(x[indices]))

        out = []
        for i, row in enumerate(indices):
            class_index = int(probabilities[i].argmax())
            out.append({
                "sample_index": int(row),
                "probabilities": probabilities[i].astype(float).tolist(),
                "waterfall": waterfall_payload(
                    values[i], base, x[row], self.feature_names, class_index, self.class_names
                ),
            })
        return out


def save_beeswarm(values: np.ndarray, x: np.ndarray, feature_names: list[str], path: Path) -> Path | None:
    """Optional beeswarm image. Returns None when the shap package is absent.

    The JSON payloads above carry the same information, so a missing shap
    install costs a picture, not an explanation.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
    except ImportError:
        logger.info("shap package not installed; skipping the beeswarm image "
                    "(all SHAP numbers are still exported as JSON).")
        return None

    plt.figure(figsize=(8, 6))
    shap.summary_plot(values.mean(axis=2), x, feature_names=feature_names, show=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()
    return path

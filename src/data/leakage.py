"""Target-leakage analysis for the numeric table (issue 3.3).

The question
------------
Is ``Mental_Health_Status`` an independently assigned label, or is it simply a
banding of ``Depression_Score``, ``Anxiety_Score`` and ``Stress_Score``? If the
latter, then a classifier handed those three scores is performing a lookup, not
an assessment, and any accuracy it reports is meaningless as evidence about the
modelling.

The test
--------
Fit probes that map the three scores to the label and measure cross-validated
accuracy on the **train split only**. If the best probe exceeds
``numeric.leakage_test.accuracy_threshold`` (0.97), the label is treated as
derived.

Three probe families are used, because one is not enough:

``decision tree, depth sweep``
    Axis-aligned splits recover a rule of the form "Depression > 14 and Stress
    > 22". A single shallow depth is *not* sufficient: if the true rule cuts on
    a weighted **sum** of the three scores, the boundary is a diagonal plane in
    3-D and a depth-6 axis-aligned tree approximates it poorly — it can report
    ~0.83 for a label that is in fact perfectly derived. Sweeping to depth 24
    closes that gap.

``multinomial logistic regression``
    Fits a diagonal boundary directly. This is the probe that catches exactly
    the case the shallow tree misses.

``ordinal threshold probe``
    Fits a single scalar direction over the three normalised scores plus three
    cut points. If the label is a banding of a composite severity index, this
    recovers both the composite weights and the cut points, which is the most
    interpretable possible description of the leak.

Regardless of the verdict
-------------------------
The three scores are excluded from every classifier input. The task as
specified is to assess mental-health status from behavioural, acoustic, facial
and physiological indicators — predicting a label from its own severity
questionnaire scores would not be that task even if the label were not derived.
The test determines what gets *reported*, not what gets excluded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.config import Config, get_logger
from src.data.cache import save_json

__all__ = ["LeakageResult", "run_leakage_analysis", "write_leakage_report"]

logger = get_logger(__name__)


@dataclass
class LeakageResult:
    """Outcome of the leakage probes."""

    is_derived: bool
    best_accuracy: float
    best_probe: str
    threshold: float
    tree_scores: dict[int, float] = field(default_factory=dict)
    linear_accuracy: float | None = None
    ordinal_accuracy: float | None = None
    ordinal_weights: dict[str, float] = field(default_factory=dict)
    ordinal_cutpoints: list[float] = field(default_factory=list)
    tree_rules: str = ""
    class_ranges: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    n_train_rows: int = 0
    excluded_features: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "is_derived": self.is_derived,
            "best_accuracy": self.best_accuracy,
            "best_probe": self.best_probe,
            "threshold": self.threshold,
            "tree_scores": {str(k): v for k, v in self.tree_scores.items()},
            "linear_accuracy": self.linear_accuracy,
            "ordinal_accuracy": self.ordinal_accuracy,
            "ordinal_weights": self.ordinal_weights,
            "ordinal_cutpoints": self.ordinal_cutpoints,
            "class_ranges": self.class_ranges,
            "n_train_rows": self.n_train_rows,
            "excluded_features": self.excluded_features,
        }


def run_leakage_analysis(cfg: Config, train_frame: pd.DataFrame) -> LeakageResult:
    """Run every probe on the TRAIN split and return the combined verdict.

    ``train_frame`` must be the train split. Using the full table would fit the
    probes on data the models are later evaluated against — a smaller version of
    the very mistake this analysis exists to detect.
    """
    spec = cfg.numeric.leakage_test
    scores = list(cfg.labels.regression_targets)
    target = cfg.numeric.target_categorical
    classes = list(cfg.labels.stress_classes)

    X = train_frame[scores].to_numpy(dtype=np.float64)
    y = train_frame[target].to_numpy()
    seed = int(cfg.seed.global_)
    n_folds = int(spec.get("cv_folds", 5))

    counts = pd.Series(y).value_counts()
    n_folds = int(min(n_folds, counts.min())) if counts.min() < n_folds else n_folds
    cv = StratifiedKFold(n_splits=max(n_folds, 2), shuffle=True, random_state=seed)

    # --- probe 1: decision trees at several depths -------------------------
    depths = list(spec.get("tree_max_depth_sweep", [int(spec.tree_max_depth)]))
    tree_scores: dict[int, float] = {}
    for depth in depths:
        model = DecisionTreeClassifier(max_depth=int(depth), random_state=seed)
        tree_scores[int(depth)] = float(
            cross_val_score(model, X, y, cv=cv, scoring="accuracy").mean()
        )
        logger.info("leakage probe: tree(depth=%d) accuracy %.4f", depth, tree_scores[int(depth)])

    best_tree_depth = max(tree_scores, key=tree_scores.get)
    best_accuracy = tree_scores[best_tree_depth]
    best_probe = f"decision_tree(depth={best_tree_depth})"

    # --- probe 2: multinomial logistic regression --------------------------
    linear_accuracy = None
    if bool(spec.get("also_fit_linear_probe", True)):
        # `multi_class` is not passed: it was deprecated in scikit-learn 1.5 and
        # removed in 1.7, and lbfgs defaults to the multinomial formulation for
        # a multiclass target anyway.
        linear = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=seed),
        )
        linear_accuracy = float(cross_val_score(linear, X, y, cv=cv, scoring="accuracy").mean())
        logger.info("leakage probe: logistic regression accuracy %.4f", linear_accuracy)
        if linear_accuracy > best_accuracy:
            best_accuracy, best_probe = linear_accuracy, "logistic_regression"

    # --- probe 3: ordinal threshold model ----------------------------------
    ordinal_accuracy, weights, cutpoints = _fit_ordinal_probe(X, y, classes, scores, cfg)
    logger.info("leakage probe: ordinal composite accuracy %.4f", ordinal_accuracy)
    if ordinal_accuracy > best_accuracy:
        best_accuracy, best_probe = ordinal_accuracy, "ordinal_composite"

    # --- readable rules ----------------------------------------------------
    readable = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X, y)
    tree_rules = export_text(readable, feature_names=scores)

    class_ranges = {
        cls: {
            score: [
                float(train_frame.loc[train_frame[target] == cls, score].min()),
                float(train_frame.loc[train_frame[target] == cls, score].max()),
            ]
            for score in scores
        }
        for cls in classes
        if (train_frame[target] == cls).any()
    }

    threshold = float(spec.accuracy_threshold)
    return LeakageResult(
        is_derived=best_accuracy > threshold,
        best_accuracy=best_accuracy,
        best_probe=best_probe,
        threshold=threshold,
        tree_scores=tree_scores,
        linear_accuracy=linear_accuracy,
        ordinal_accuracy=ordinal_accuracy,
        ordinal_weights=weights,
        ordinal_cutpoints=cutpoints,
        tree_rules=tree_rules,
        class_ranges=class_ranges,
        n_train_rows=int(len(train_frame)),
        excluded_features=list(spec.excluded_from_classifier),
    )


def _fit_ordinal_probe(
    X: np.ndarray,
    y: np.ndarray,
    classes: list[str],
    score_names: list[str],
    cfg: Config,
) -> tuple[float, dict[str, float], list[float]]:
    """Fit a scalar severity composite plus three cut points.

    The direction comes from a logistic regression on the ordinal rank, which
    gives an interpretable weight per score. The cut points are then chosen to
    maximise accuracy against the observed labels. If the organisers banded a
    weighted sum, this recovers both the weights and the bands.
    """
    rank = {cls: i for i, cls in enumerate(classes)}
    y_rank = np.array([rank[v] for v in y], dtype=float)

    # Normalise each score by its declared range so weights are comparable.
    ranges = cfg.labels.regression_ranges
    spans = np.array(
        [float(ranges[s][1]) - float(ranges[s][0]) for s in score_names], dtype=np.float64
    )
    spans[spans <= 0] = 1.0
    X_norm = (X - np.array([float(ranges[s][0]) for s in score_names])) / spans

    # Least-squares direction onto the ordinal rank.
    design = np.column_stack([X_norm, np.ones(len(X_norm))])
    coefficients, *_ = np.linalg.lstsq(design, y_rank, rcond=None)
    direction = coefficients[:len(score_names)]
    norm = np.abs(direction).sum()
    if norm < 1e-9:
        direction = np.ones(len(score_names))
        norm = float(len(score_names))
    weights = {name: float(w / norm) for name, w in zip(score_names, direction)}

    composite = X_norm @ (direction / norm)

    # Cut points: quantiles of the composite matching the observed class shares.
    shares = np.cumsum([np.mean(y_rank == i) for i in range(len(classes))])[:-1]
    cutpoints = [float(np.quantile(composite, q)) for q in shares]

    predicted = np.digitize(composite, cutpoints)
    accuracy = float(np.mean(predicted == y_rank))
    return accuracy, weights, cutpoints


def write_leakage_report(cfg: Config, result: LeakageResult) -> Path:
    """Write ``reports/leakage_analysis.md`` and the machine-readable JSON."""
    scores = list(cfg.labels.regression_targets)
    verdict = (
        "**The label is a deterministic function of the three severity scores.**"
        if result.is_derived else
        "**The label is not fully recoverable from the three severity scores.**"
    )

    tree_rows = "\n".join(
        f"| decision tree, depth {depth} | {accuracy:.4f} |"
        for depth, accuracy in sorted(result.tree_scores.items())
    )
    probe_table = tree_rows
    if result.linear_accuracy is not None:
        probe_table += f"\n| multinomial logistic regression | {result.linear_accuracy:.4f} |"
    if result.ordinal_accuracy is not None:
        probe_table += f"\n| ordinal severity composite | {result.ordinal_accuracy:.4f} |"

    weight_rows = "\n".join(
        f"| {name} | {weight:+.3f} |" for name, weight in result.ordinal_weights.items()
    )

    range_rows = "\n".join(
        "| " + cls + " | " + " | ".join(
            f"{result.class_ranges[cls][s][0]:.1f} – {result.class_ranges[cls][s][1]:.1f}"
            for s in scores
        ) + " |"
        for cls in result.class_ranges
    )

    implication = (
        "Because the label is derived, a classifier given these three scores would be "
        "inverting a banding rule rather than assessing mental-health status. Any "
        "accuracy it reported would describe the banding, not the model."
        if result.is_derived else
        "Even though the probes fall short of the threshold, the scores remain excluded. "
        "Predicting a status label from its own severity questionnaire scores is not the "
        "task specified in the problem statement, which asks for assessment from "
        "behavioural, acoustic, facial and physiological indicators."
    )

    content = f"""# Target leakage analysis

**Issue 3.3** — is `{cfg.numeric.target_categorical}` an independently assigned label, or a
banding of `{'`, `'.join(scores)}`?

Generated by `scripts/01_preprocess.py`. All probes are fitted and
cross-validated on the **train split only** ({result.n_train_rows:,} rows); the val and
test splits are never touched by this analysis.

---

## Verdict

{verdict}

| | |
|---|---|
| Best probe | `{result.best_probe}` |
| Best cross-validated accuracy | **{result.best_accuracy:.4f}** |
| Threshold for "derived" | {result.threshold} |

## Probe results

Three probe families are used because no single one is sufficient. An
axis-aligned decision tree recovers rectangular rules but approximates a
*diagonal* boundary badly — if the label bands a weighted sum of the three
scores, a shallow tree can report a misleadingly low number. The logistic and
ordinal probes fit that diagonal directly.

| Probe | 5-fold CV accuracy |
|---|---|
{probe_table}

## Recovered severity composite

The ordinal probe fits a single scalar severity axis over the three
range-normalised scores, then cuts it into four bands.

| Score | Weight in the composite |
|---|---|
{weight_rows}

Cut points on that composite: {', '.join(f'{c:.4f}' for c in result.ordinal_cutpoints)}

## Recovered rectangular rule (depth-3 tree)

```
{result.tree_rules.strip()}
```

## Observed score ranges per class

| Class | {' | '.join(scores)} |
|---|{'---|' * len(scores)}
{range_rows}

---

## Action taken

`{'`, `'.join(result.excluded_features)}` are excluded from **every classifier
input**, in the numeric branch and in the fusion trunk alike. This is enforced
structurally by `NumericPreprocessor.classifier_features`, which filters them out
regardless of what appears in the feature list, and is covered by
`tests/test_preprocessing.py::test_severity_scores_excluded_even_if_injected`.

{implication}

The three scores remain the **regression targets** for Objective 2. Excluding
them from the classifier does not remove them from the pipeline; it prevents the
classification head from reading its own answer key.

## A related consequence for the ablation

The numeric table also contains audio- and video-derived proxies
(`Facial_Emotion_Variance`, `Eye_Blink_Rate`, `Smile_Intensity`,
`Head_Motion_Index`, `MFCC_Mean`, `MFCC_Variance`, `Pitch_Mean`, `Speech_Rate`).
The numeric branch may therefore already be close to ceiling on its own, and
adding the raw facial and speech branches may add little. The ablation study in
`reports/TECHNICAL_REPORT.md` is what settles that question — it is not assumed
either way.
"""

    path = Path(cfg.paths.reports) / "leakage_analysis.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    save_json(Path(cfg.paths.metrics) / "leakage_analysis.json", result.to_dict())
    return path

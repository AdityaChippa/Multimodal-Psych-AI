"""Numeric-branch preprocessing.

Turns the 18-column raw table into model-ready matrices, with two guarantees
that matter for the credibility of every downstream number:

1. **Every statistic is fitted on the train split only.** Medians for
   imputation, means and standard deviations for z-scoring and for the two
   composite features — all come from train and are then applied unchanged to
   val, test and to live inference from the website. Fitting on the full table
   would leak test information into training and inflate the results.

2. **The three severity scores never reach a classifier.** They are targets for
   the regression head and are excluded from classifier inputs by construction
   (see :attr:`NumericPreprocessor.classifier_features`), independently of what
   the leakage test in stage 3 concludes.

Two feature matrices are produced from the same fitted state:

``X_tree``
    Engineered features, unscaled. Gradient-boosted trees are invariant to
    monotone rescaling, and leaving them unscaled keeps SHAP values in the
    original units, so a waterfall plot on the website reads in bpm and
    minutes rather than in standard deviations.

``X_scaled``
    The same columns, standardised. Used by the MLP, whose optimisation does
    depend on feature scale.

Engineered features (four, deliberately few — each is a documented ratio or
composite from ``config.yaml``, not a search over interactions):

==========================  =================================================
``idle_usage_ratio``        disengagement independent of total usage volume
``hrv_hr_ratio``            autonomic variability normalised by baseline HR
``physio_composite``        one sympathetic-arousal axis (HRV inverted)
``engagement_composite``    one behavioural-engagement axis
==========================  =================================================
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, get_logger
from src.data.loaders import DataError

__all__ = ["NumericPreprocessor", "ENGINEERED_FEATURES"]

logger = get_logger(__name__)

EPS = 1e-6

#: Names of the engineered columns, in the order they are appended.
ENGINEERED_FEATURES = [
    "idle_usage_ratio",
    "hrv_hr_ratio",
    "physio_composite",
    "engagement_composite",
]

# Raw columns each composite is built from. Kept here (not in config.yaml)
# because they are the *implementation* of the formulas the config documents;
# config.yaml records the formula and the rationale, this records the operands.
_PHYSIO_TERMS = [
    ("Heart_Rate_BPM", +1.0),
    ("HRV_Index", -1.0),    # low HRV indicates sympathetic dominance
    ("GSR_Level", +1.0),
    ("Skin_Temperature", +1.0),
]
_ENGAGEMENT_TERMS = [
    ("Social_Engagement", +1.0),
    ("Session_Frequency", +1.0),
    ("Idle_Time_Min", -1.0),
]


@dataclass
class NumericPreprocessor:
    """Fit-on-train, apply-everywhere transformer for the numeric branch.

    Usage::

        pre = NumericPreprocessor(cfg).fit(train_df)
        X_tree, X_scaled = pre.transform(test_df)
        y_cls = pre.encode_labels(test_df)
        y_reg = pre.regression_targets(test_df)
        pre.save(cfg.paths.numeric_processed / "preprocessor.json")
    """

    cfg: Config
    base_features: list[str] = field(default_factory=list)
    feature_names: list[str] = field(default_factory=list)
    medians_: dict[str, float] = field(default_factory=dict)
    raw_mean_: dict[str, float] = field(default_factory=dict)
    raw_std_: dict[str, float] = field(default_factory=dict)
    scale_mean_: dict[str, float] = field(default_factory=dict)
    scale_std_: dict[str, float] = field(default_factory=dict)
    target_mean_: dict[str, float] = field(default_factory=dict)
    target_std_: dict[str, float] = field(default_factory=dict)
    fitted_: bool = False
    n_fit_rows_: int = 0

    def __post_init__(self) -> None:
        if not self.base_features:
            self.base_features = list(self.cfg.numeric.base_features)

    # -- properties ---------------------------------------------------------
    @property
    def classes(self) -> list[str]:
        return list(self.cfg.labels.stress_classes)

    @property
    def regression_target_names(self) -> list[str]:
        return list(self.cfg.labels.regression_targets)

    @property
    def classifier_features(self) -> list[str]:
        """Feature names permitted as classifier input.

        The three severity scores are removed here even though they are not in
        ``base_features`` — the check is cheap and makes the guarantee explicit
        and testable rather than implicit in a column list.
        """
        excluded = set(self.cfg.numeric.leakage_test.excluded_from_classifier)
        return [f for f in self.feature_names if f not in excluded]

    @property
    def feature_groups(self) -> dict[str, list[str]]:
        """Raw features grouped by indicator type, plus the engineered ones.

        Used by Objective 3 to aggregate SHAP values into the four categories
        the problem statement names (behavioural, facial, acoustic,
        physiological).
        """
        groups = {k: list(v) for k, v in self.cfg.numeric.feature_groups.to_dict().items()}
        groups["engineered"] = list(ENGINEERED_FEATURES)
        return groups

    # -- fit ----------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame) -> "NumericPreprocessor":
        """Learn imputation medians, z-score statistics and target statistics.

        ``train_df`` must be the TRAIN split only. Passing the full table is a
        silent correctness bug, so the row count is logged loudly.
        """
        self._require_columns(train_df)
        self.n_fit_rows_ = int(len(train_df))
        logger.info("Fitting numeric preprocessor on %d train rows", self.n_fit_rows_)

        self.medians_ = {
            c: float(train_df[c].median()) if train_df[c].notna().any() else 0.0
            for c in self.base_features
        }

        filled = self._impute(train_df[self.base_features].copy())
        self.raw_mean_ = {c: float(filled[c].mean()) for c in self.base_features}
        self.raw_std_ = {c: self._safe_std(filled[c]) for c in self.base_features}

        engineered = self._engineer(filled)
        self.feature_names = list(engineered.columns)
        self.scale_mean_ = {c: float(engineered[c].mean()) for c in self.feature_names}
        self.scale_std_ = {c: self._safe_std(engineered[c]) for c in self.feature_names}

        for target in self.regression_target_names:
            if target in train_df.columns:
                self.target_mean_[target] = float(train_df[target].mean())
                self.target_std_[target] = self._safe_std(train_df[target])

        self.fitted_ = True
        return self

    # -- transform ----------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(X_tree, X_scaled)`` as float32 arrays.

        Both have shape ``(len(df), len(self.feature_names))`` and identical
        column order, so a SHAP value computed on ``X_tree`` lines up with an
        MLP gradient computed on ``X_scaled``.
        """
        self._require_fitted()
        self._require_columns(df)
        engineered = self._engineer(self._impute(df[self.base_features].copy()))
        engineered = engineered[self.feature_names]  # enforce column order

        x_tree = engineered.to_numpy(dtype=np.float32)
        mean = np.array([self.scale_mean_[c] for c in self.feature_names], dtype=np.float32)
        std = np.array([self.scale_std_[c] for c in self.feature_names], dtype=np.float32)
        x_scaled = ((x_tree - mean) / std).astype(np.float32)
        return x_tree, x_scaled

    def transform_single(self, values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """Transform one record given as a plain dict.

        This is the path the website's ``/numeric`` sliders and the backend's
        ``/predict/numeric`` endpoint take, so live inference uses exactly the
        same code and the same fitted statistics as training.
        """
        self._require_fitted()
        missing = [c for c in self.base_features if c not in values]
        if missing:
            raise DataError(f"transform_single is missing feature(s): {missing}")
        frame = pd.DataFrame([{c: values[c] for c in self.base_features}])
        return self.transform(frame)

    def fit_transform(self, train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(train_df).transform(train_df)

    # -- targets ------------------------------------------------------------
    def encode_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Map ``Mental_Health_Status`` to int64 indices in canonical order."""
        column = self.cfg.numeric.target_categorical
        if column not in df.columns:
            raise DataError(f"Column {column!r} not present; cannot encode labels.")
        lookup = {name: i for i, name in enumerate(self.classes)}
        unknown = set(df[column].unique()) - set(lookup)
        if unknown:
            raise DataError(f"Unknown class label(s) {sorted(unknown)}")
        return df[column].map(lookup).to_numpy(dtype=np.int64)

    def decode_labels(self, indices: np.ndarray) -> list[str]:
        return [self.classes[int(i)] for i in np.asarray(indices).ravel()]

    def regression_targets(self, df: pd.DataFrame, standardized: bool = False) -> np.ndarray:
        """Return the ``(n, 3)`` score matrix, raw or standardised."""
        names = self.regression_target_names
        missing = [t for t in names if t not in df.columns]
        if missing:
            raise DataError(f"Regression target(s) {missing} not present.")
        y = df[names].to_numpy(dtype=np.float32)
        return self.standardize_targets(y) if standardized else y

    def standardize_targets(self, y: np.ndarray) -> np.ndarray:
        self._require_fitted()
        mean = np.array([self.target_mean_[t] for t in self.regression_target_names], dtype=np.float32)
        std = np.array([self.target_std_[t] for t in self.regression_target_names], dtype=np.float32)
        return ((np.asarray(y, dtype=np.float32) - mean) / std).astype(np.float32)

    def inverse_standardize_targets(self, y: np.ndarray) -> np.ndarray:
        """Undo standardisation. Always applied before any regression metric."""
        self._require_fitted()
        mean = np.array([self.target_mean_[t] for t in self.regression_target_names], dtype=np.float32)
        std = np.array([self.target_std_[t] for t in self.regression_target_names], dtype=np.float32)
        return (np.asarray(y, dtype=np.float32) * std + mean).astype(np.float32)

    def clip_to_declared_range(self, y: np.ndarray) -> np.ndarray:
        """Clip predicted scores into the organisers' declared ranges.

        Applied only for display on the website, never before metric
        computation — clipping predictions before scoring would flatter MAE and
        R^2 by discarding exactly the errors those metrics exist to measure.
        """
        ranges = self.cfg.labels.regression_ranges
        lo = np.array([ranges[t][0] for t in self.regression_target_names], dtype=np.float32)
        hi = np.array([ranges[t][1] for t in self.regression_target_names], dtype=np.float32)
        return np.clip(np.asarray(y, dtype=np.float32), lo, hi)

    def class_weights(self, y: np.ndarray) -> np.ndarray:
        """Balanced class weights, ``n / (k * count_c)``, in canonical order."""
        y = np.asarray(y).ravel()
        counts = np.bincount(y, minlength=len(self.classes)).astype(np.float64)
        counts[counts == 0] = 1.0
        return (len(y) / (len(self.classes) * counts)).astype(np.float32)

    # -- persistence --------------------------------------------------------
    def save(self, path: Path | str) -> Path:
        """Serialise the fitted state to JSON (human-readable and diffable)."""
        self._require_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "base_features": self.base_features,
            "feature_names": self.feature_names,
            "engineered_features": ENGINEERED_FEATURES,
            "medians": self.medians_,
            "raw_mean": self.raw_mean_,
            "raw_std": self.raw_std_,
            "scale_mean": self.scale_mean_,
            "scale_std": self.scale_std_,
            "target_mean": self.target_mean_,
            "target_std": self.target_std_,
            "classes": self.classes,
            "regression_targets": self.regression_target_names,
            "n_fit_rows": self.n_fit_rows_,
            "fitted_on": "train split only",
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return path

    @classmethod
    def load(cls, cfg: Config, path: Path | str) -> "NumericPreprocessor":
        path = Path(path)
        if not path.exists():
            raise DataError(
                f"Numeric preprocessor state not found at {path}. Run "
                "`python scripts/01_preprocess.py` first."
            )
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        obj = cls(cfg, base_features=payload["base_features"])
        obj.feature_names = payload["feature_names"]
        obj.medians_ = payload["medians"]
        obj.raw_mean_ = payload["raw_mean"]
        obj.raw_std_ = payload["raw_std"]
        obj.scale_mean_ = payload["scale_mean"]
        obj.scale_std_ = payload["scale_std"]
        obj.target_mean_ = payload["target_mean"]
        obj.target_std_ = payload["target_std"]
        obj.n_fit_rows_ = payload.get("n_fit_rows", 0)
        obj.fitted_ = True
        return obj

    # -- internals ----------------------------------------------------------
    def _impute(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.medians_:
            raise DataError("Imputation medians unavailable — call fit() first.")
        for column in self.base_features:
            if frame[column].isna().any():
                frame[column] = frame[column].fillna(self.medians_[column])
        return frame.astype(np.float64)

    def _z(self, series: pd.Series, column: str) -> pd.Series:
        return (series - self.raw_mean_[column]) / self.raw_std_[column]

    def _engineer(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Append the four engineered columns. Formulas mirror ``config.yaml``."""
        out = frame.copy()

        out["idle_usage_ratio"] = frame["Idle_Time_Min"] / (frame["Daily_App_Usage_Min"] + EPS)
        out["hrv_hr_ratio"] = frame["HRV_Index"] / (frame["Heart_Rate_BPM"] + EPS)

        physio = sum(sign * self._z(frame[col], col) for col, sign in _PHYSIO_TERMS)
        out["physio_composite"] = physio / len(_PHYSIO_TERMS)

        engagement = sum(sign * self._z(frame[col], col) for col, sign in _ENGAGEMENT_TERMS)
        out["engagement_composite"] = engagement / len(_ENGAGEMENT_TERMS)

        # A division by a near-zero denominator can produce inf; replace with the
        # column median so a single degenerate row cannot poison tree splits.
        out = out.replace([np.inf, -np.inf], np.nan)
        for column in ENGINEERED_FEATURES:
            if out[column].isna().any():
                fill = float(out[column].median()) if out[column].notna().any() else 0.0
                n_bad = int(out[column].isna().sum())
                logger.warning("%s: %d non-finite value(s) replaced with %.4f",
                               column, n_bad, fill)
                out[column] = out[column].fillna(fill)

        return out.astype(np.float64)

    def _require_columns(self, df: pd.DataFrame) -> None:
        missing = [c for c in self.base_features if c not in df.columns]
        if missing:
            raise DataError(
                f"Numeric frame is missing feature column(s): {missing}. "
                "Load it with src.data.loaders.load_numeric_raw()."
            )

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise DataError(
                "NumericPreprocessor is not fitted. Call fit(train_df) or "
                "NumericPreprocessor.load(cfg, path)."
            )

    @staticmethod
    def _safe_std(series: pd.Series) -> float:
        """Standard deviation that never returns zero.

        A constant column would otherwise divide by zero during z-scoring and
        turn the whole feature matrix into NaN.
        """
        std = float(series.std(ddof=0))
        return std if std > EPS else 1.0

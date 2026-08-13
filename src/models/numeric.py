"""Numeric branch — LightGBM, CatBoost and an MLP, soft-voted.

Three model families, each reported individually as well as in the ensemble:

``LightGBM``
    Primary. Fast, strong on tabular data, and the only member that supports
    exact TreeSHAP — which is what Objective 3's numeric explanations are built
    from. One classifier plus one regressor per target.

``CatBoost``
    A second, differently-regularised GBM. Included because two independent GBM
    implementations agreeing is weak but real evidence that a result is not an
    artefact of one library's defaults.

``MLP``
    256 -> 128 -> 64, dual-headed. The 64-d penultimate layer is the numeric
    embedding the fusion model consumes, so the MLP is not optional even when
    the GBMs outperform it.

The three severity scores are never in the classifier's input — see
``reports/leakage_analysis.md``. They are the regression targets.

Trees consume the **unscaled** feature matrix so SHAP values come back in
original units (bpm, minutes) and the website's waterfall plot reads in
quantities a person can interpret. The MLP consumes the standardised matrix.
Both matrices have identical column order.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.config import Config, get_logger
from src.data.loaders import DataError

__all__ = ["NumericMLP", "GBMEnsemble", "SoftVoteEnsemble", "build_lightgbm", "build_catboost"]

logger = get_logger(__name__)


class NumericMLP(nn.Module):
    """Dual-headed MLP: 4-class logits + 3 standardised regression outputs."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        n_classes: int = 4,
        n_regression: int = 3,
        dropout: float = 0.3,
        batch_norm: bool = True,
        embedding_dim: int = 64,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.n_classes = int(n_classes)
        self.embedding_dim = int(embedding_dim)

        layers: list[nn.Module] = []
        prev = self.input_dim
        for width in hidden_dims:
            layers.append(nn.Linear(prev, int(width)))
            if batch_norm:
                layers.append(nn.BatchNorm1d(int(width)))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(float(dropout)))
            prev = int(width)
        self.encoder = nn.Sequential(*layers)

        # The last hidden width is the embedding unless config overrides it.
        self.project = (
            nn.Identity() if prev == self.embedding_dim
            else nn.Sequential(nn.Linear(prev, self.embedding_dim), nn.GELU())
        )
        self.classifier = nn.Linear(self.embedding_dim, self.n_classes)
        self.regressor = nn.Linear(self.embedding_dim, int(n_regression))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.encoder(x))

    def forward(
        self, x: torch.Tensor, return_embedding: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding = self.features(x)
        logits = self.classifier(embedding)
        scores = self.regressor(embedding)
        return (logits, scores, embedding) if return_embedding else (logits, scores)

    @torch.no_grad()
    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.features(x)


def build_lightgbm(cfg: Config, task: str, class_weights: dict | None = None):
    """Construct a LightGBM estimator from config. ``task`` is 'classifier'/'regressor'."""
    import lightgbm as lgb

    params = dict(cfg.numeric_models.lightgbm[task].to_dict())
    params.pop("early_stopping_rounds", None)
    params["random_state"] = int(cfg.seed.global_)
    params["n_jobs"] = max(1, min(int(cfg.runtime.num_workers) or 1, os.cpu_count() or 1))

    if task == "classifier":
        if class_weights is not None:
            params["class_weight"] = class_weights
        return lgb.LGBMClassifier(**params)
    params.pop("class_weight", None)
    params.pop("num_class", None)
    return lgb.LGBMRegressor(**params)


def build_catboost(cfg: Config, task: str):
    """Construct a CatBoost estimator from config."""
    from catboost import CatBoostClassifier, CatBoostRegressor

    params = dict(cfg.numeric_models.catboost[task].to_dict())
    params.pop("early_stopping_rounds", None)
    params["random_seed"] = int(cfg.seed.global_)
    params["allow_writing_files"] = False
    if task == "classifier":
        return CatBoostClassifier(**params)
    return CatBoostRegressor(**params)


@dataclass
class GBMEnsemble:
    """Fits and serves the LightGBM and CatBoost members.

    Regression is one estimator per target for LightGBM (it has no native
    multi-output objective) and a single ``MultiRMSE`` model for CatBoost.
    Targets are standardised during fitting and inverse-transformed before any
    metric is computed, so that Depression (0-34) does not dominate Anxiety
    (0-24) purely through its wider range.
    """

    cfg: Config
    classifiers: dict = field(default_factory=dict)
    regressors: dict = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)
    fitted_: bool = False

    @property
    def classes(self) -> list[str]:
        return list(self.cfg.labels.stress_classes)

    @property
    def targets(self) -> list[str]:
        return list(self.cfg.labels.regression_targets)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        y_reg_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        y_reg_val: np.ndarray,
        feature_names: list[str],
    ) -> "GBMEnsemble":
        self.feature_names = list(feature_names)
        n_classes = len(self.classes)
        counts = np.bincount(y_train, minlength=n_classes).astype(float)
        counts[counts == 0] = 1.0
        weights = {i: float(len(y_train) / (n_classes * counts[i])) for i in range(n_classes)}

        # --- LightGBM classifier ---
        import lightgbm as lgb

        rounds = int(self.cfg.numeric_models.lightgbm.classifier.early_stopping_rounds)
        model = build_lightgbm(self.cfg, "classifier", class_weights=weights)
        model.fit(
            x_train, y_train,
            eval_set=[(x_val, y_val)],
            eval_metric="multi_logloss",
            callbacks=[lgb.early_stopping(rounds, verbose=False), lgb.log_evaluation(0)],
        )
        self.classifiers["lightgbm"] = model
        logger.info("LightGBM classifier fitted (best iteration %s)", model.best_iteration_)

        # --- CatBoost classifier ---
        try:
            model = build_catboost(self.cfg, "classifier")
            model.fit(
                x_train, y_train, eval_set=(x_val, y_val),
                early_stopping_rounds=int(self.cfg.numeric_models.catboost.classifier.early_stopping_rounds),
                verbose=False,
            )
            self.classifiers["catboost"] = model
            logger.info("CatBoost classifier fitted (%d trees)", model.tree_count_)
        except ImportError:
            logger.warning("CatBoost unavailable; the ensemble continues without it.")

        # --- regressors, one LightGBM per target ---
        reg_rounds = int(self.cfg.numeric_models.lightgbm.regressor.early_stopping_rounds)
        lgb_regressors = {}
        for i, target in enumerate(self.targets):
            model = build_lightgbm(self.cfg, "regressor")
            model.fit(
                x_train, y_reg_train[:, i],
                eval_set=[(x_val, y_reg_val[:, i])],
                eval_metric="l2",
                callbacks=[lgb.early_stopping(reg_rounds, verbose=False), lgb.log_evaluation(0)],
            )
            lgb_regressors[target] = model
        self.regressors["lightgbm"] = lgb_regressors
        logger.info("LightGBM regressors fitted for %s", ", ".join(self.targets))

        try:
            model = build_catboost(self.cfg, "regressor")
            model.fit(
                x_train, y_reg_train, eval_set=(x_val, y_reg_val),
                early_stopping_rounds=int(self.cfg.numeric_models.catboost.regressor.early_stopping_rounds),
                verbose=False,
            )
            self.regressors["catboost"] = model
        except (ImportError, Exception) as exc:  # noqa: BLE001 - MultiRMSE availability varies
            logger.warning("CatBoost regressor unavailable (%s); continuing.", type(exc).__name__)

        self.fitted_ = True
        return self

    def predict_proba(self, x: np.ndarray, member: str | None = None) -> np.ndarray:
        self._require_fitted()
        if member is not None:
            return np.asarray(self.classifiers[member].predict_proba(x), dtype=np.float64)
        return np.mean(
            [np.asarray(m.predict_proba(x), dtype=np.float64) for m in self.classifiers.values()],
            axis=0,
        )

    def predict_scores(self, x: np.ndarray, member: str = "lightgbm") -> np.ndarray:
        """Predict the three standardised severity scores."""
        self._require_fitted()
        if member == "lightgbm":
            return np.column_stack(
                [self.regressors["lightgbm"][t].predict(x) for t in self.targets]
            ).astype(np.float64)
        prediction = np.asarray(self.regressors[member].predict(x), dtype=np.float64)
        return prediction.reshape(len(x), len(self.targets))

    def save(self, directory: Path) -> None:
        import joblib

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "classifiers": self.classifiers,
                "regressors": self.regressors,
                "feature_names": self.feature_names,
            },
            directory / "gbm_ensemble.pkl",
        )

    @classmethod
    def load(cls, cfg: Config, directory: Path) -> "GBMEnsemble":
        import joblib

        path = Path(directory) / "gbm_ensemble.pkl"
        if not path.exists():
            raise DataError(
                f"{path} not found. Run `python scripts/02_train_numeric.py` first."
            )
        payload = joblib.load(path)
        obj = cls(cfg, **payload)
        obj.fitted_ = True
        return obj

    def _require_fitted(self) -> None:
        if not self.fitted_:
            raise DataError("GBMEnsemble is not fitted. Call fit() or load().")


@dataclass
class SoftVoteEnsemble:
    """Weighted soft vote over the GBM members and the MLP.

    Weights come from ``numeric_models.ensemble.weights`` and are renormalised
    over whichever members are actually present, so a missing CatBoost install
    degrades the ensemble rather than silently skewing it.
    """

    weights: dict[str, float]

    def combine(self, member_probabilities: dict[str, np.ndarray]) -> np.ndarray:
        present = {k: v for k, v in member_probabilities.items() if v is not None}
        if not present:
            raise DataError("SoftVoteEnsemble received no member predictions.")
        total = sum(self.weights.get(k, 0.0) for k in present) or float(len(present))
        stacked = np.zeros_like(next(iter(present.values())), dtype=np.float64)
        for name, probabilities in present.items():
            weight = self.weights.get(name, 1.0 / len(present))
            stacked += (weight / total) * np.asarray(probabilities, dtype=np.float64)
        return stacked / stacked.sum(axis=1, keepdims=True)

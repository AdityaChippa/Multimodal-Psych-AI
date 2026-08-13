"""Ablation study — all ten rows, all on the identical test set.

The table this produces is the argument of the whole submission, so its design
matters more than its convenience:

**Every row goes through the same fusion trunk and heads.** Including the
single-modality rows. It would be easier to fill "Numeric only" with the
standalone LightGBM number, but that row would then differ from the fusion rows
in architecture, capacity, loss and calibration as well as in modality — and no
conclusion could be drawn about the modality. Routing a single modality through
the same trunk makes the comparison about the thing being ablated. It also means
every row reports the three regression scores, which a bare facial classifier
could not.

**Every row is scored on the same participants.** The same 1500 test virtual
participants, the same seed, the same preprocessing.

**The control row is not a model variant.** ``shuffled_control`` is the
best fused model — attention plus modality dropout — evaluated on the
label-shuffled test set. It is the only row where the *data* changes rather than
the model, which is precisely what makes it interpretable: the gap between it
and ``all_attention_mdrop`` is attributable to the pairing rule alone.

**Missing-modality robustness is separate.** Zeroing a modality at inference on
a model trained with all three answers a different question from training
without it: how gracefully the deployed system degrades when a recording is
unavailable. Both tables are produced.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import Config, get_logger
from src.data.loaders import DataError
from src.models.fusion import MODALITIES, build_fusion_model
from src.evaluation.metrics import classification_metrics, regression_metrics
from src.training.losses import build_classification_loss
from src.training.trainer import Trainer

__all__ = ["AblationRunner", "AblationRow"]

logger = get_logger(__name__)


@dataclass
class AblationRow:
    """One row of the ablation table."""

    id: str
    modalities: list[str]
    fusion: str
    modality_dropout: bool
    test_set: str
    classification: dict = field(default_factory=dict)
    regression: dict = field(default_factory=dict)
    mean_alpha: dict = field(default_factory=dict)
    train_seconds: float = 0.0
    best_epoch: int = -1

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "modalities": self.modalities,
            "fusion": self.fusion,
            "modality_dropout": self.modality_dropout,
            "test_set": self.test_set,
            "macro_f1": self.classification.get("macro_f1"),
            "accuracy": self.classification.get("accuracy"),
            "weighted_f1": self.classification.get("weighted_f1"),
            "roc_auc": self.classification.get("roc_auc_ovr_macro"),
            "regression": self.regression.get("per_target", {}),
            "regression_averaged": self.regression.get("averaged", {}),
            "mean_alpha": self.mean_alpha,
            "classification_full": self.classification,
            "train_seconds": round(self.train_seconds, 1),
            "best_epoch": self.best_epoch,
        }


class AblationRunner:
    """Trains and evaluates every configured ablation variant."""

    def __init__(
        self,
        cfg: Config,
        datasets: dict,
        device: torch.device,
        preprocessor,
        max_batches: int | None = None,
    ):
        self.cfg = cfg
        self.datasets = datasets
        self.device = device
        self.pre = preprocessor
        self.max_batches = max_batches
        self.classes = list(cfg.labels.stress_classes)
        self.targets = list(cfg.labels.regression_targets)

    # -- one variant --------------------------------------------------------
    def run_row(self, spec: dict, cache_dir: Path, force: bool = False) -> AblationRow:
        row_id = str(spec["id"])
        modalities = tuple(spec.get("modalities", MODALITIES))
        fusion_type = str(spec.get("fusion", "attention"))
        dropout_on = bool(spec.get("modality_dropout", False))
        test_set = str(spec.get("test_set", "standard"))

        # The control row reuses the fully-featured model; it is a data change,
        # not a model change.
        source_row = "all_attention_mdrop" if test_set == "shuffled" else row_id
        checkpoint = cache_dir / f"ablation_{source_row}.pt"

        started = time.time()
        if fusion_type == "none":
            # A single modality still goes through the fusion trunk — see the
            # module docstring for why the alternative would be uninterpretable.
            fusion_type = "attention"

        model = build_fusion_model(
            self.cfg, modalities=modalities, fusion_type=fusion_type,
            modality_dropout=float(self.cfg.fusion.modality_dropout.p) if dropout_on else 0.0,
        )

        best_epoch = -1
        if checkpoint.exists() and not force:
            payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
            model.load_state_dict(payload["model_state"])
            model.to(self.device)
            best_epoch = int(payload.get("epoch", -1))
            logger.info("ablation %-24s reusing cached checkpoint", row_id)
        else:
            trainer = self._make_trainer(model, modalities, checkpoint)
            trainer.fit(
                self._loader("train", modalities, shuffle=True),
                self._loader("val", modalities),
            )
            trainer.load_best()
            best_epoch = trainer.state.best_epoch

        evaluation_split = "test_shuffled" if test_set == "shuffled" else "test"
        outputs = self._predict(model, modalities, evaluation_split)

        labels = self.datasets[evaluation_split]["labels"]
        raw_scores = self.datasets[evaluation_split]["raw_scores"]
        predicted_scores = self.pre.inverse_standardize_targets(outputs["scores"])

        return AblationRow(
            id=row_id,
            modalities=list(modalities),
            fusion=str(spec.get("fusion", "attention")),
            modality_dropout=dropout_on,
            test_set=test_set,
            classification=classification_metrics(labels, outputs["probabilities"], self.classes),
            regression=regression_metrics(raw_scores, predicted_scores, self.targets),
            mean_alpha={m: float(outputs["alpha"][:, i].mean()) for i, m in enumerate(modalities)},
            train_seconds=time.time() - started,
            best_epoch=best_epoch,
        )

    def run_all(self, cache_dir: Path, force: bool = False) -> list[AblationRow]:
        rows: list[AblationRow] = []
        specs = [dict(s) for s in self.cfg.ablation.rows]
        # Train the full model first so the control row can reuse it.
        specs.sort(key=lambda s: 0 if s.get("id") == "all_attention_mdrop" else 1)

        for spec in specs:
            logger.info("--- ablation row: %s ---", spec["id"])
            rows.append(self.run_row(spec, cache_dir, force=force))

        order = {str(s["id"]): i for i, s in enumerate(self.cfg.ablation.rows)}
        rows.sort(key=lambda r: order.get(r.id, 99))
        return rows

    # -- missing-modality robustness ----------------------------------------
    def missing_modality_table(self, cache_dir: Path) -> dict:
        """Zero each modality at inference on the fully-trained model."""
        checkpoint = cache_dir / "ablation_all_attention_mdrop.pt"
        if not checkpoint.exists():
            raise DataError(
                f"{checkpoint} not found — run the ablation rows before the robustness table."
            )
        model = build_fusion_model(self.cfg)
        payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
        model.load_state_dict(payload["model_state"])
        model.to(self.device)

        labels = self.datasets["test"]["labels"]
        results = {}

        full = self._predict(model, MODALITIES, "test")
        results["all_present"] = classification_metrics(labels, full["probabilities"], self.classes)

        for missing in self.cfg.ablation.missing_modality.zero_out:
            available = {m: (m != missing) for m in MODALITIES}
            out = self._predict(model, MODALITIES, "test", available=available)
            metrics = classification_metrics(labels, out["probabilities"], self.classes)
            metrics["delta_macro_f1"] = (
                metrics["macro_f1"] - results["all_present"]["macro_f1"]
            )
            metrics["mean_alpha"] = {
                m: float(out["alpha"][:, i].mean()) for i, m in enumerate(MODALITIES)
            }
            results[f"without_{missing}"] = metrics

        results["note"] = (
            "The model was trained with all three modalities and modality dropout "
            "p=0.15, then evaluated with one branch zeroed and masked out of the "
            "attention softmax. This measures graceful degradation of the deployed "
            "system, which is a different question from training without a modality "
            "(the single-modality ablation rows answer that)."
        )
        return results

    # -- internals ----------------------------------------------------------
    def _make_trainer(self, model, modalities, checkpoint: Path) -> Trainer:
        criterion = build_classification_loss(
            str(self.cfg.fusion.loss.classification),
            self.datasets["train"]["labels"], len(self.classes),
            gamma=float(self.cfg.fusion.loss.focal_gamma), device=self.device,
        )
        trainer = _AblationTrainer(
            cfg=self.cfg, model=model, spec=self.cfg.fusion.train, device=self.device,
            criterion=criterion, n_classes=len(self.classes),
            regression_criterion=torch.nn.SmoothL1Loss(beta=float(self.cfg.fusion.loss.smooth_l1_beta)),
            regression_weight=float(self.cfg.fusion.loss.regression_weight),
            checkpoint_path=checkpoint, max_batches=self.max_batches,
        )
        trainer.modalities = modalities
        return trainer

    def _loader(self, split: str, modalities, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            self.datasets[split]["dataset"],
            batch_size=int(self.cfg.fusion.train.batch_size),
            shuffle=shuffle, drop_last=shuffle,
        )

    @torch.no_grad()
    def _predict(self, model, modalities, split: str, available: dict | None = None) -> dict:
        model.eval()
        loader = self._loader(split, modalities)
        logits_all, alpha_all, scores_all = [], [], []
        index = {m: i for i, m in enumerate(MODALITIES)}
        for batch in loader:
            tensors = [batch[0], batch[1], batch[2]]
            kwargs = {m: tensors[index[m]].to(self.device) for m in modalities}
            logits, scores, alpha = model(
                **kwargs, available=available, return_alpha=True, apply_temperature=True
            )
            logits_all.append(logits.cpu().numpy())
            alpha_all.append(alpha.cpu().numpy())
            scores_all.append(scores.cpu().numpy())
        logits = np.concatenate(logits_all)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return {
            "logits": logits,
            "probabilities": exp / exp.sum(axis=1, keepdims=True),
            "alpha": np.concatenate(alpha_all),
            "scores": np.concatenate(scores_all),
        }


class _AblationTrainer(Trainer):
    """Trainer that feeds only the modalities its variant was configured for."""

    modalities: tuple = MODALITIES

    def _unpack(self, batch):
        numeric, speech, facial, labels, scores = batch
        tensors = {"numeric": numeric, "speech": speech, "facial": facial}
        inputs = {m: tensors[m].to(self.device) for m in self.modalities}
        return inputs, labels.to(self.device), scores.to(self.device)

    def _forward(self, inputs):
        logits, scores = self.model(**inputs)
        return logits, scores

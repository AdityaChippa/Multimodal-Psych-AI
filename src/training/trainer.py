"""Shared training loop for every torch model in the project.

One trainer serves the speech branch, the facial branch, the numeric MLP and
the fusion network. They differ in what a batch contains and whether there is a
regression head, which is handled by a small step function rather than by four
near-duplicate training scripts.

What it provides:

* linear warmup then cosine decay, applied per **step** rather than per epoch so
  short runs (the fast profile trains for 3 epochs) still get a usable schedule,
* early stopping on macro-F1, never on accuracy — the whole point of the
  imbalance handling would be lost if model selection optimised accuracy,
* mixed precision when CUDA is present, silently off otherwise,
* MixUp for the facial branch, applied at batch level with soft-target loss,
* checkpointing that records the config hash, the metric it was selected on and
  whether pretrained weights actually loaded,
* a per-epoch history that becomes ``training_curves.json`` for the website.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.config import Config, get_logger
from src.data.cache import progress
from src.data.loaders import DataError

__all__ = ["Trainer", "TrainState", "build_optimizer", "build_scheduler", "load_checkpoint"]

logger = get_logger(__name__)


@dataclass
class TrainState:
    """Per-epoch history, serialised into the website's training curves."""

    history: list[dict] = field(default_factory=list)
    best_metric: float = -np.inf
    best_epoch: int = -1
    epochs_without_improvement: int = 0
    stopped_early: bool = False

    def to_dict(self) -> dict:
        return {
            "history": self.history,
            "best_metric": float(self.best_metric),
            "best_epoch": int(self.best_epoch),
            "stopped_early": bool(self.stopped_early),
        }


def build_optimizer(parameters, spec, base_lr: float | None = None) -> torch.optim.Optimizer:
    name = str(spec.optimizer).lower()
    lr = float(base_lr if base_lr is not None else spec.lr)
    weight_decay = float(spec.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Unknown optimizer {name!r}; expected adamw, adam or sgd.")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    spec,
    steps_per_epoch: int,
    epochs: int,
) -> Callable[[int], float]:
    """Return a per-step LR multiplier: linear warmup, then cosine decay.

    Scheduling per step matters here — with 3 epochs in the fast profile, a
    per-epoch cosine would have only three points and effectively do nothing.
    """
    warmup_epochs = float(spec.get("warmup_epochs", 0) or 0)
    warmup_steps = max(int(warmup_epochs * steps_per_epoch), 0)
    total_steps = max(int(epochs * steps_per_epoch), 1)
    schedule = str(spec.get("scheduler", "cosine")).lower()

    def multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "none":
            return 1.0
        progress_fraction = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress_fraction = min(max(progress_fraction, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress_fraction))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


@dataclass
class Trainer:
    """Trains one torch model and keeps the best checkpoint by macro-F1."""

    cfg: Config
    model: nn.Module
    spec: object                      # the model's `train:` config block
    device: torch.device
    criterion: nn.Module
    n_classes: int
    optimizer: torch.optim.Optimizer | None = None
    regression_criterion: nn.Module | None = None
    regression_weight: float = 0.0
    mixup_alpha: float = 0.0
    checkpoint_path: Path | None = None
    max_batches: int | None = None
    metadata: dict = field(default_factory=dict)
    state: TrainState = field(default_factory=TrainState)

    def __post_init__(self) -> None:
        self.model.to(self.device)
        self.use_amp = bool(self.cfg.runtime.mixed_precision) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.use_amp)
        self._rng = np.random.default_rng(int(self.cfg.seed.global_))

    # -- one batch ----------------------------------------------------------
    def _unpack(self, batch) -> tuple:
        """Normalise the three batch shapes into ``(inputs, labels, scores)``."""
        inputs, labels, extra = batch
        if isinstance(inputs, dict):
            inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}
        else:
            inputs = inputs.to(self.device, non_blocking=True)
        labels = torch.as_tensor(labels).to(self.device, non_blocking=True)
        extra = torch.as_tensor(extra).to(self.device, non_blocking=True)
        return inputs, labels, extra

    def _forward(self, inputs):
        """Run the model and normalise the output to ``(logits, scores)``."""
        output = self.model(inputs) if not isinstance(inputs, dict) else self.model(**inputs)
        if isinstance(output, tuple):
            return output[0], output[1]
        return output, None

    def _compute_loss(self, logits, scores, labels, targets, soft_labels=None):
        target = soft_labels if soft_labels is not None else labels
        loss = self.criterion(logits, target)
        parts = {"loss_cls": float(loss.detach())}
        if scores is not None and self.regression_criterion is not None and self.regression_weight > 0:
            reg = self.regression_criterion(scores, targets)
            loss = loss + self.regression_weight * reg
            parts["loss_reg"] = float(reg.detach())
        parts["loss"] = float(loss.detach())
        return loss, parts

    # -- epochs -------------------------------------------------------------
    def train_epoch(self, loader: DataLoader, epoch: int, scheduler) -> dict:
        self.model.train()
        totals: dict[str, float] = {}
        n_batches = 0
        grad_clip = float(self.spec.get("grad_clip", 0) or 0)

        for batch_index, batch in enumerate(
            progress(loader, self.cfg, desc=f"epoch {epoch} train", unit="batch")
        ):
            if self.max_batches is not None and batch_index >= self.max_batches:
                break
            inputs, labels, targets = self._unpack(batch)
            soft_labels = None

            if self.mixup_alpha > 0 and not isinstance(inputs, dict):
                inputs, soft_labels = self._mixup(inputs, labels)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits, scores = self._forward(inputs)
                loss, parts = self._compute_loss(logits, scores, labels, targets, soft_labels)

            self.scaler.scale(loss).backward()
            if grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            scheduler.step()

            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value
            n_batches += 1

        result = {f"train_{k}": v / max(n_batches, 1) for k, v in totals.items()}
        result["lr"] = float(self.optimizer.param_groups[-1]["lr"])
        return result

    def _mixup(self, inputs: torch.Tensor, labels: torch.Tensor):
        """Batch-level MixUp producing soft targets."""
        lam = float(self._rng.beta(self.mixup_alpha, self.mixup_alpha))
        lam = max(lam, 1.0 - lam)
        perm = torch.randperm(inputs.size(0), device=inputs.device)
        mixed = lam * inputs + (1.0 - lam) * inputs[perm]
        onehot = torch.zeros(len(labels), self.n_classes, device=inputs.device)
        onehot.scatter_(1, labels.unsqueeze(1), 1.0)
        soft = lam * onehot + (1.0 - lam) * onehot[perm]
        return mixed, soft

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, epoch: int = 0, tag: str = "val") -> dict:
        self.model.eval()
        totals: dict[str, float] = {}
        n_batches = 0
        all_predictions, all_labels = [], []
        all_scores, all_targets = [], []

        for batch_index, batch in enumerate(
            progress(loader, self.cfg, desc=f"epoch {epoch} {tag}", unit="batch")
        ):
            if self.max_batches is not None and batch_index >= self.max_batches:
                break
            inputs, labels, targets = self._unpack(batch)
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits, scores = self._forward(inputs)
                _, parts = self._compute_loss(logits, scores, labels, targets)
            for key, value in parts.items():
                totals[key] = totals.get(key, 0.0) + value
            n_batches += 1
            all_predictions.append(logits.argmax(dim=-1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            if scores is not None:
                all_scores.append(scores.float().cpu().numpy())
                all_targets.append(targets.float().cpu().numpy())

        predictions = np.concatenate(all_predictions)
        labels = np.concatenate(all_labels)
        result = {f"{tag}_{k}": v / max(n_batches, 1) for k, v in totals.items()}
        result[f"{tag}_macro_f1"] = float(f1_score(labels, predictions, average="macro", zero_division=0))
        result[f"{tag}_accuracy"] = float((predictions == labels).mean())
        if all_scores:
            scores = np.concatenate(all_scores)
            targets = np.concatenate(all_targets)
            result[f"{tag}_mae_standardised"] = float(np.abs(scores - targets).mean())
        return result

    # -- fit ----------------------------------------------------------------
    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> TrainState:
        epochs = int(self.spec.epochs)
        patience = int(self.spec.get("early_stopping_patience", epochs))
        monitor = str(self.spec.get("monitor", "val_macro_f1"))

        if self.optimizer is None:
            self.optimizer = build_optimizer(self.model.parameters(), self.spec)
        scheduler = build_scheduler(self.optimizer, self.spec, len(train_loader), epochs)

        logger.info(
            "Training %s for up to %d epochs on %s (monitor=%s, patience=%d, amp=%s)",
            type(self.model).__name__, epochs, self.device, monitor, patience, self.use_amp,
        )

        for epoch in range(1, epochs + 1):
            started = time.time()
            train_metrics = self.train_epoch(train_loader, epoch, scheduler)
            val_metrics = self.evaluate(val_loader, epoch, tag="val")
            entry = {"epoch": epoch, "seconds": round(time.time() - started, 2),
                     **train_metrics, **val_metrics}
            self.state.history.append(entry)

            current = val_metrics.get(monitor)
            if current is None:
                raise DataError(f"Monitored metric {monitor!r} not produced by evaluate().")

            improved = current > self.state.best_metric
            if improved:
                self.state.best_metric = current
                self.state.best_epoch = epoch
                self.state.epochs_without_improvement = 0
                self.save_checkpoint(epoch, val_metrics)
            else:
                self.state.epochs_without_improvement += 1

            logger.info(
                "epoch %2d/%d  loss %.4f  val_loss %.4f  val_macro_f1 %.4f  val_acc %.4f  %s",
                epoch, epochs, train_metrics.get("train_loss", float("nan")),
                val_metrics.get("val_loss", float("nan")),
                val_metrics.get("val_macro_f1", float("nan")),
                val_metrics.get("val_accuracy", float("nan")),
                "*" if improved else f"({self.state.epochs_without_improvement}/{patience})",
            )

            if self.state.epochs_without_improvement >= patience:
                self.state.stopped_early = True
                logger.info("Early stopping at epoch %d (best epoch %d, %s %.4f)",
                            epoch, self.state.best_epoch, monitor, self.state.best_metric)
                break

        if self.state.best_epoch < 0:
            raise DataError("Training completed without a single evaluated epoch.")
        return self.state

    # -- checkpoints --------------------------------------------------------
    def save_checkpoint(self, epoch: int, metrics: dict) -> Path | None:
        if self.checkpoint_path is None:
            return None
        path = Path(self.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "epoch": epoch,
                "metrics": metrics,
                "profile": self.cfg.active_profile,
                "seed": int(self.cfg.seed.global_),
                "metadata": self.metadata,
            },
            path,
        )
        return path

    def load_best(self) -> None:
        """Restore the best checkpoint — always called before final evaluation."""
        if self.checkpoint_path is None or not Path(self.checkpoint_path).exists():
            logger.warning("No checkpoint to restore; using the final-epoch weights.")
            return
        payload = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        self.model.to(self.device)
        logger.info("Restored checkpoint from epoch %d", payload.get("epoch", -1))


def load_checkpoint(model: nn.Module, path: Path | str, device: torch.device) -> dict:
    """Load weights into ``model`` and return the checkpoint metadata."""
    path = Path(path)
    if not path.exists():
        raise DataError(
            f"Checkpoint {path} not found. Run the corresponding training script first."
        )
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return payload

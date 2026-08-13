"""Loss functions for imbalanced multi-class training (issue 3.5).

The facial set is imbalanced 16.5:1 (`Happy` 7215 vs `Disgust` 436) and the
speech and numeric sets are imbalanced more mildly. Plain cross-entropy on that
data yields a model that quietly declines to predict the rare classes while
still scoring well on accuracy — which is why macro-F1 is the headline metric
everywhere and why the losses below exist.

Three mechanisms, used in combination:

``class_balanced_weights``
    Effective-number reweighting (Cui et al., 2019). Inverse frequency is too
    aggressive at a 16.5:1 ratio — it hands Disgust a weight large enough to
    destabilise training. The effective-number formulation saturates instead,
    because the 7000th `Happy` image carries far less new information than the
    50th `Disgust` one.

``FocalLoss``
    Down-weights already-confident predictions so the gradient concentrates on
    hard examples. Combined with class weights this is "class-balanced focal
    loss".

``SoftTargetCrossEntropy``
    Needed because MixUp produces genuinely soft targets. Standard
    cross-entropy takes hard indices and cannot express "0.7 Happy, 0.3 Sad".

All three accept the same ``(logits, target)`` call signature so the trainer
can swap between them without special-casing.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "FocalLoss",
    "SoftTargetCrossEntropy",
    "MultiTaskLoss",
    "class_balanced_weights",
    "balanced_weights",
    "build_classification_loss",
]


def balanced_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Standard balanced weights, ``n / (k * count_c)``."""
    counts = np.bincount(np.asarray(labels).ravel(), minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    return (len(np.asarray(labels).ravel()) / (n_classes * counts)).astype(np.float32)


def class_balanced_weights(labels: np.ndarray, n_classes: int, beta: float = 0.9999) -> np.ndarray:
    """Effective-number class weights, normalised to mean 1.

    ``w_c = (1 - beta) / (1 - beta^{n_c})``. As ``beta -> 1`` this approaches
    inverse frequency; at 0.9999 it is markedly gentler on the rarest class,
    which is what keeps a 16.5:1 imbalance trainable.
    """
    counts = np.bincount(np.asarray(labels).ravel(), minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    effective = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    weights = 1.0 / effective
    return (weights / weights.mean()).astype(np.float32)


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional per-class weights.

    ``FL = -alpha_c * (1 - p_t)^gamma * log(p_t)``

    ``gamma=0`` reduces exactly to weighted cross-entropy, which is what makes
    this usable as the single classification loss throughout the project.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.reduction = reduction
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)

        if self.label_smoothing > 0:
            n_classes = logits.shape[-1]
            smooth = self.label_smoothing / n_classes
            true_dist = torch.full_like(log_probs, smooth)
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.label_smoothing + smooth)
            ce = -(true_dist * log_probs).sum(dim=-1)
        else:
            ce = F.nll_loss(log_probs, target, reduction="none")

        p_t = log_probs.gather(1, target.unsqueeze(1)).squeeze(1).exp()
        loss = ((1.0 - p_t) ** self.gamma) * ce

        if self.weight is not None:
            loss = loss * self.weight.to(logits.device)[target]

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class SoftTargetCrossEntropy(nn.Module):
    """Cross-entropy against a soft target distribution — required by MixUp.

    Accepts hard integer targets too, so the trainer can use one loss object for
    both mixed and unmixed batches without branching.
    """

    def __init__(self, weight: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        if target.ndim == 1 or target.dtype in (torch.int64, torch.int32, torch.long):
            target = F.one_hot(target.long(), num_classes=logits.shape[-1]).to(log_probs.dtype)

        per_class = -target * log_probs
        if self.weight is not None:
            per_class = per_class * self.weight.to(logits.device).unsqueeze(0)
        return per_class.sum(dim=-1).mean()


class MultiTaskLoss(nn.Module):
    """Joint classification + multi-output regression objective.

    ``total = classification + regression_weight * SmoothL1(standardised scores)``

    The regression term is computed on **standardised** targets so that
    Depression (0-34), Anxiety (0-24) and Stress (0-39) contribute comparably;
    predictions are inverse-transformed before any metric is computed. Smooth L1
    rather than MSE because a handful of extreme questionnaire scores should not
    dominate the gradient.
    """

    def __init__(
        self,
        classification_loss: nn.Module,
        regression_weight: float = 0.5,
        smooth_l1_beta: float = 1.0,
    ):
        super().__init__()
        self.classification_loss = classification_loss
        self.regression_weight = float(regression_weight)
        self.smooth_l1_beta = float(smooth_l1_beta)

    def forward(
        self,
        logits: torch.Tensor,
        scores: torch.Tensor,
        target_labels: torch.Tensor,
        target_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cls = self.classification_loss(logits, target_labels)
        reg = F.smooth_l1_loss(scores, target_scores, beta=self.smooth_l1_beta)
        total = cls + self.regression_weight * reg
        return total, {
            "loss": float(total.detach()),
            "loss_cls": float(cls.detach()),
            "loss_reg": float(reg.detach()),
        }


def build_classification_loss(
    strategy: str,
    labels: np.ndarray,
    n_classes: int,
    gamma: float = 2.0,
    beta: float = 0.9999,
    label_smoothing: float = 0.0,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Construct the configured classification loss with weights from ``labels``.

    ``strategy`` is one of ``focal`` (class-balanced focal),
    ``weighted_ce`` (balanced cross-entropy) or ``plain``.
    """
    strategy = str(strategy).lower()
    if strategy == "focal":
        weights = torch.tensor(class_balanced_weights(labels, n_classes, beta), device=device)
        return FocalLoss(gamma=gamma, weight=weights, label_smoothing=label_smoothing)
    if strategy in ("weighted_ce", "balanced", "weighted"):
        weights = torch.tensor(balanced_weights(labels, n_classes), device=device)
        return FocalLoss(gamma=0.0, weight=weights, label_smoothing=label_smoothing)
    if strategy == "plain":
        return FocalLoss(gamma=0.0, weight=None, label_smoothing=label_smoothing)
    raise ValueError(
        f"Unknown classification loss strategy {strategy!r}. "
        "Expected 'focal', 'weighted_ce' or 'plain'."
    )

"""Fusion model — gated cross-modal attention with dual heads.

This is the centrepiece. Three frozen branch embeddings (numeric 64-d, speech
128-d, facial 128-d) are projected to a common width, allowed to attend to one
another, and combined with per-sample weights that sum to 1::

    numeric  (64)  ->|
    speech  (128)  ->|-- project(128) -- cross-attend -- gate -> alpha_m
    facial  (128)  ->|                                      |
                                                            v
                          fused = sum_m alpha_m * h'_m  -- trunk MLP
                                                            |
                                              +-------------+-------------+
                                              v                           v
                                    4-class softmax            3-dim regression

**The attention weights are the explanation.** ``alpha_numeric``,
``alpha_speech`` and ``alpha_facial`` are simultaneously the fusion mechanism
and the per-sample modality attribution Objective 3 asks for. Nothing is fitted
after the fact — the website's modality donut reads the same numbers the forward
pass used to produce the prediction. That is a stronger form of explainability
than a post-hoc attribution method, because the explanation cannot disagree with
the model.

Modality dropout
----------------
During training each branch is independently zeroed with probability 0.15. Two
things follow. The model cannot collapse onto a single modality, because that
modality is periodically absent. And it degrades gracefully at inference when a
modality is genuinely missing — which matches the decision-support framing,
where a clinician may have a questionnaire but no recording.

Dropped modalities are masked **before** the softmax, so the surviving weights
still sum to 1 rather than summing to 0.85. Without that, the fused vector would
shrink whenever a modality dropped out and the trunk would have to learn to
compensate for an artefact of the regulariser.

Calibration
-----------
A single temperature is fitted on the validation split after training and
divides the logits at inference. Raw softmax outputs from a network trained with
focal loss are not calibrated, and the website displays a confidence number next
to a mental-health-related prediction — that number should mean something.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import Config, get_logger

__all__ = ["FusionModel", "TemperatureScaler", "MODALITIES"]

logger = get_logger(__name__)

MODALITIES = ("numeric", "speech", "facial")


class GatedCrossModalAttention(nn.Module):
    """Cross-attention between modality tokens, then a per-modality gate.

    The gate sees both the modality's own projection and its cross-attended
    version, so it can express "this modality is informative in itself" and
    "this modality agrees with the others" as separate reasons to be weighted
    highly. That distinction is what makes the alpha weights interpretable
    rather than just a learned constant.
    """

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = int(dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=self.dim, num_heads=int(n_heads), dropout=float(dropout), batch_first=True
        )
        self.norm = nn.LayerNorm(self.dim)
        self.gate = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim // 2),
            nn.GELU(),
            nn.Linear(self.dim // 2, 1),
        )

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``tokens`` is ``(B, M, D)``; ``mask`` is ``(B, M)`` with True = present.

        Returns ``(fused (B, D), alpha (B, M))`` where alpha sums to 1 per sample.
        """
        key_padding_mask = None if mask is None else ~mask
        attended, _ = self.attention(
            tokens, tokens, tokens, key_padding_mask=key_padding_mask, need_weights=False
        )
        # A row whose keys are all masked returns NaN from MultiheadAttention.
        attended = torch.nan_to_num(attended, nan=0.0)
        contextual = self.norm(tokens + attended)

        scores = self.gate(torch.cat([tokens, contextual], dim=-1)).squeeze(-1)  # (B, M)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(scores, dim=-1)
        # If every modality were masked the softmax would be NaN; fall back to a
        # zero-weight (and therefore zero) fused vector rather than propagating it.
        alpha = torch.nan_to_num(alpha, nan=0.0)

        fused = torch.bmm(alpha.unsqueeze(1), contextual).squeeze(1)
        return fused, alpha


class FusionModel(nn.Module):
    """Three branch embeddings -> 4-class logits + 3 severity scores + alphas."""

    def __init__(
        self,
        input_dims: dict[str, int],
        projection_dim: int = 128,
        n_heads: int = 4,
        attention_dropout: float = 0.1,
        trunk_dims: tuple[int, ...] = (256, 128),
        trunk_dropout: float = 0.3,
        batch_norm: bool = True,
        n_classes: int = 4,
        n_regression: int = 3,
        modality_dropout: float = 0.15,
        fusion_type: str = "attention",
        modalities: tuple[str, ...] = MODALITIES,
    ):
        super().__init__()
        self.modalities = tuple(modalities)
        self.fusion_type = str(fusion_type)
        self.modality_dropout = float(modality_dropout)
        self.projection_dim = int(projection_dim)
        self.n_classes = int(n_classes)

        unknown = set(self.modalities) - set(MODALITIES)
        if unknown:
            raise ValueError(f"Unknown modality/modalities {sorted(unknown)}")

        self.projections = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(int(input_dims[name]), self.projection_dim),
                nn.LayerNorm(self.projection_dim),
                nn.GELU(),
            )
            for name in self.modalities
        })

        if self.fusion_type == "attention":
            self.fuser = GatedCrossModalAttention(self.projection_dim, n_heads, attention_dropout)
            trunk_input = self.projection_dim
        elif self.fusion_type == "concat":
            self.fuser = None
            trunk_input = self.projection_dim * len(self.modalities)
        else:
            raise ValueError(
                f"Unknown fusion_type {fusion_type!r}; expected 'attention' or 'concat'."
            )

        layers: list[nn.Module] = []
        prev = trunk_input
        for width in trunk_dims:
            layers.append(nn.Linear(prev, int(width)))
            if batch_norm:
                layers.append(nn.BatchNorm1d(int(width)))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(float(trunk_dropout)))
            prev = int(width)
        self.trunk = nn.Sequential(*layers)
        self.trunk_dim = prev

        self.classifier = nn.Linear(prev, self.n_classes)
        self.regressor = nn.Linear(prev, int(n_regression))
        self.register_buffer("temperature", torch.ones(1))

    # -- forward ------------------------------------------------------------
    def _build_mask(
        self, batch_size: int, device: torch.device, available: dict[str, bool] | None
    ) -> torch.Tensor:
        mask = torch.ones(batch_size, len(self.modalities), dtype=torch.bool, device=device)
        if available is not None:
            for i, name in enumerate(self.modalities):
                if not available.get(name, True):
                    mask[:, i] = False
        if self.training and self.modality_dropout > 0 and len(self.modalities) > 1:
            drops = torch.rand(batch_size, len(self.modalities), device=device) < self.modality_dropout
            candidate = mask & ~drops
            # Never drop every modality from a sample — an all-masked row has no
            # signal at all and only contributes noise to the gradient.
            empty = ~candidate.any(dim=1)
            if empty.any():
                keep = torch.randint(0, len(self.modalities), (int(empty.sum()),), device=device)
                candidate[empty, keep] = True
            mask = candidate
        return mask

    def forward(
        self,
        numeric: torch.Tensor | None = None,
        speech: torch.Tensor | None = None,
        facial: torch.Tensor | None = None,
        available: dict[str, bool] | None = None,
        return_alpha: bool = False,
        apply_temperature: bool = False,
    ):
        inputs = {"numeric": numeric, "speech": speech, "facial": facial}
        present = [inputs[name] for name in self.modalities]
        if any(x is None for x in present):
            missing = [n for n in self.modalities if inputs[n] is None]
            raise ValueError(
                f"FusionModel was configured for {self.modalities} but received no tensor for "
                f"{missing}. Pass a zero tensor and mark it absent via `available` to "
                "evaluate missing-modality robustness."
            )

        batch_size = present[0].shape[0]
        device = present[0].device
        tokens = torch.stack(
            [self.projections[name](inputs[name]) for name in self.modalities], dim=1
        )

        if self.fusion_type == "attention":
            mask = self._build_mask(batch_size, device, available)
            tokens = tokens * mask.unsqueeze(-1)
            fused, alpha = self.fuser(tokens, mask)
        else:
            mask = self._build_mask(batch_size, device, available)
            tokens = tokens * mask.unsqueeze(-1)
            fused = tokens.reshape(batch_size, -1)
            # Concat fusion has no learned weighting; report the uniform split
            # over present modalities so downstream code has an alpha to read.
            alpha = mask.float() / mask.float().sum(dim=1, keepdim=True).clamp(min=1)

        hidden = self.trunk(fused)
        logits = self.classifier(hidden)
        scores = self.regressor(hidden)

        if apply_temperature:
            logits = logits / self.temperature.clamp(min=1e-3)

        return (logits, scores, alpha) if return_alpha else (logits, scores)

    @torch.no_grad()
    def predict(
        self,
        embeddings: dict[str, torch.Tensor],
        available: dict[str, bool] | None = None,
    ) -> dict[str, np.ndarray]:
        """Calibrated inference returning everything the website needs at once."""
        self.eval()
        logits, scores, alpha = self.forward(
            **{name: embeddings[name] for name in self.modalities},
            available=available, return_alpha=True, apply_temperature=True,
        )
        probabilities = torch.softmax(logits, dim=-1)
        return {
            "logits": logits.cpu().numpy(),
            "probabilities": probabilities.cpu().numpy(),
            "predicted_class": probabilities.argmax(dim=-1).cpu().numpy(),
            "confidence": probabilities.max(dim=-1).values.cpu().numpy(),
            "scores_standardised": scores.cpu().numpy(),
            "modality_weights": alpha.cpu().numpy(),
        }

    def trunk_embedding(self, **embeddings) -> torch.Tensor:
        """Fused representation before the heads — the 3-D scatter's source."""
        tokens = torch.stack(
            [self.projections[name](embeddings[name]) for name in self.modalities], dim=1
        )
        if self.fusion_type == "attention":
            mask = torch.ones(tokens.shape[0], len(self.modalities), dtype=torch.bool,
                              device=tokens.device)
            fused, _ = self.fuser(tokens, mask)
        else:
            fused = tokens.reshape(tokens.shape[0], -1)
        return self.trunk(fused)


class TemperatureScaler:
    """Fits a single scalar temperature on the validation split.

    Minimises negative log-likelihood over ``log T`` with LBFGS. Optimising the
    log keeps the temperature strictly positive without a constraint, which is
    what makes the optimisation well-behaved. Temperature scaling cannot change
    the argmax, so accuracy and macro-F1 are unaffected — only the confidence
    numbers move, which is exactly the intent.
    """

    def __init__(self, max_iter: int = 200, lr: float = 0.01):
        self.max_iter = int(max_iter)
        self.lr = float(lr)
        self.temperature_ = 1.0
        self.nll_before_ = float("nan")
        self.nll_after_ = float("nan")
        self.ece_before_ = float("nan")
        self.ece_after_ = float("nan")

    def fit(self, logits: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> "TemperatureScaler":
        logits_t = torch.as_tensor(np.asarray(logits), dtype=torch.float32)
        labels_t = torch.as_tensor(np.asarray(labels), dtype=torch.long)

        self.nll_before_ = float(F.cross_entropy(logits_t, labels_t))
        self.ece_before_ = expected_calibration_error(
            torch.softmax(logits_t, dim=-1).numpy(), labels, n_bins
        )

        log_temperature = torch.zeros(1, requires_grad=True)
        optimizer = torch.optim.LBFGS([log_temperature], lr=self.lr, max_iter=self.max_iter)

        def closure():
            optimizer.zero_grad()
            loss = F.cross_entropy(logits_t / log_temperature.exp(), labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)

        self.temperature_ = float(log_temperature.detach().exp())
        scaled = logits_t / self.temperature_
        self.nll_after_ = float(F.cross_entropy(scaled, labels_t))
        self.ece_after_ = expected_calibration_error(
            torch.softmax(scaled, dim=-1).numpy(), labels, n_bins
        )

        if not math.isfinite(self.temperature_) or self.temperature_ <= 0:
            logger.warning("Temperature fitting diverged; falling back to T=1 (uncalibrated).")
            self.temperature_ = 1.0

        logger.info(
            "Temperature %.4f — NLL %.4f -> %.4f, ECE %.4f -> %.4f",
            self.temperature_, self.nll_before_, self.nll_after_,
            self.ece_before_, self.ece_after_,
        )
        return self

    def apply_to(self, model: FusionModel) -> None:
        model.temperature.fill_(float(self.temperature_))

    def to_dict(self) -> dict:
        return {
            "temperature": self.temperature_,
            "nll_before": self.nll_before_, "nll_after": self.nll_after_,
            "ece_before": self.ece_before_, "ece_after": self.ece_after_,
            "note": (
                "Temperature scaling is monotone, so it cannot change the predicted "
                "class. Accuracy and macro-F1 are identical before and after; only the "
                "confidence values change."
            ),
        }


def expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Standard ECE over equal-width confidence bins."""
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels)
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == labels).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lower) & (confidence <= upper)
        if in_bin.sum() == 0:
            continue
        error += (in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean()))
    return float(error)


def build_fusion_model(
    cfg: Config,
    modalities: tuple[str, ...] = MODALITIES,
    fusion_type: str | None = None,
    modality_dropout: float | None = None,
) -> FusionModel:
    """Construct a fusion model from config, optionally for an ablation variant."""
    spec = cfg.fusion
    if modality_dropout is None:
        modality_dropout = float(spec.modality_dropout.p) if spec.modality_dropout.enabled else 0.0
    return FusionModel(
        input_dims={k: int(v) for k, v in spec.input_dims.to_dict().items()},
        projection_dim=int(spec.projection_dim),
        n_heads=int(spec.attention.n_heads),
        attention_dropout=float(spec.attention.dropout),
        trunk_dims=tuple(int(h) for h in spec.trunk.hidden_dims),
        trunk_dropout=float(spec.trunk.dropout),
        batch_norm=bool(spec.trunk.batch_norm),
        n_classes=int(spec.heads.classification.n_classes),
        n_regression=int(spec.heads.regression.n_outputs),
        modality_dropout=float(modality_dropout),
        fusion_type=fusion_type or str(spec.attention.type).replace("gated_cross_modal", "attention"),
        modalities=tuple(modalities),
    )

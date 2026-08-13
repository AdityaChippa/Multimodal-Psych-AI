"""Speech explainability — attention over time plus gradient saliency.

Two complementary views of the same utterance:

``attention``
    The pooling weights the model actually used, one per time frame, summing to
    1. This is not a post-hoc estimate: it is read straight out of the forward
    pass, so it cannot disagree with the prediction. It answers "which moments
    did the model pool from".

``gradient saliency``
    The magnitude of the class score's gradient with respect to the input
    log-mel, aggregated over frequency. It answers a different question —
    "which time-frequency regions would change the prediction if perturbed" —
    and can highlight evidence the attention pooling passed over.

Reporting both is deliberate. Attention alone is a well-known trap: a weight
being high does not by itself prove the model used that frame causally.
Gradient saliency is the causal check, and where the two agree the explanation
is much stronger than either alone.

Everything is exported as JSON alongside the mel PNG, so the website overlays a
live saliency curve on the spectrogram rather than showing a fixed image.
"""

from __future__ import annotations

import numpy as np
import torch

from src.config import get_logger

__all__ = ["attention_weights", "gradient_saliency", "saliency_payload", "mel_to_png"]

logger = get_logger(__name__)


@torch.no_grad()
def attention_weights(model, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(attention (B, T'), probabilities (B, C))`` from one forward pass."""
    model.eval()
    logits, weights = model(x, return_attention=True)
    return weights.cpu().numpy(), torch.softmax(logits, dim=-1).cpu().numpy()


def gradient_saliency(
    model,
    x: torch.Tensor,
    class_index: int | None = None,
    aggregate: str = "max",
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient of the class score w.r.t. the input log-mel.

    Returns ``(saliency (B, n_mels, T), per_frame (B, T))``. ``aggregate``
    controls how frequency is collapsed for the per-frame curve: ``max`` keeps a
    narrow-band cue visible, which ``mean`` would dilute across 128 bins.
    """
    was_training = model.training
    model.eval()

    x = x.clone().detach().requires_grad_(True)
    logits = model(x)
    if class_index is None:
        targets = logits.argmax(dim=-1)
    else:
        targets = torch.full((x.shape[0],), int(class_index), device=x.device, dtype=torch.long)

    score = logits.gather(1, targets.unsqueeze(1)).sum()
    model.zero_grad(set_to_none=True)
    score.backward()

    grads = x.grad.detach().abs()
    if grads.ndim == 4:          # (B, 1, n_mels, T)
        grads = grads.squeeze(1)

    per_frame = grads.max(dim=1).values if aggregate == "max" else grads.mean(dim=1)

    # Per-sample normalisation so curves from different clips are comparable.
    maximum = per_frame.max(dim=1, keepdim=True).values.clamp(min=1e-12)
    per_frame = per_frame / maximum

    if was_training:
        model.train()
    return grads.cpu().numpy(), per_frame.cpu().numpy()


def saliency_payload(
    attention: np.ndarray,
    per_frame_saliency: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    duration_sec: float,
    true_label: str | None = None,
    mel_shape: tuple[int, int] | None = None,
) -> dict:
    """Structured payload aligning both curves to a time axis in seconds."""
    attention = np.asarray(attention, dtype=float).ravel()
    saliency = np.asarray(per_frame_saliency, dtype=float).ravel()
    predicted = int(np.argmax(probabilities))

    attention_times = (np.arange(len(attention)) + 0.5) * duration_sec / max(len(attention), 1)
    saliency_times = (np.arange(len(saliency)) + 0.5) * duration_sec / max(len(saliency), 1)

    # Agreement between the two explanations, on a common time grid.
    grid = np.linspace(0, duration_sec, 64)
    a = np.interp(grid, attention_times, attention)
    s = np.interp(grid, saliency_times, saliency)
    a = (a - a.mean()) / (a.std() + 1e-12)
    s = (s - s.mean()) / (s.std() + 1e-12)
    agreement = float(np.clip(np.mean(a * s), -1.0, 1.0))

    return {
        "attention": np.round(attention, 6).tolist(),
        "attention_times": np.round(attention_times, 4).tolist(),
        "saliency": np.round(saliency, 6).tolist(),
        "saliency_times": np.round(saliency_times, 4).tolist(),
        "attention_saliency_agreement": agreement,
        "probabilities": np.asarray(probabilities, dtype=float).round(6).tolist(),
        "class_names": list(class_names),
        "predicted_class": class_names[predicted],
        "predicted_index": predicted,
        "confidence": float(probabilities[predicted]),
        "true_label": true_label,
        "correct": None if true_label is None else bool(class_names[predicted] == true_label),
        "duration_sec": float(duration_sec),
        "mel_shape": list(mel_shape) if mel_shape else None,
        "note": (
            "Attention is read from the forward pass and is what the model pooled. "
            "Gradient saliency is a separate causal check. Agreement between them is "
            "reported because a high attention weight alone does not prove causal use."
        ),
    }


def mel_to_png(mel: np.ndarray, path, colormap: str = "magma") -> "Path":
    """Render a log-mel spectrogram to a PNG for the website's background layer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mel = np.asarray(mel, dtype=np.float32)
    if mel.ndim == 3:
        mel = mel[0]

    figure, axis = plt.subplots(figsize=(6, 2.4), dpi=110)
    axis.imshow(mel, aspect="auto", origin="lower", cmap=colormap)
    axis.axis("off")
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    figure.savefig(path, bbox_inches="tight", pad_inches=0)
    plt.close(figure)
    return path

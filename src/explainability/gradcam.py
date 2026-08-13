"""Grad-CAM++ for the facial branch (Objective 3).

Implemented directly with forward/backward hooks rather than through the
``grad-cam`` package. The package is pinned in ``requirements.txt``, but the
method is forty lines and the direct implementation removes a dependency from
the live-inference path in the backend, where a failed import would break a page
of the website rather than a build step.

Grad-CAM++ rather than plain Grad-CAM because facial expression cues are often
spatially disjoint — a raised brow *and* a tightened mouth. Grad-CAM weights a
channel by its mean gradient, which under-weights a channel that fires strongly
in a small region; Grad-CAM++ weights each spatial position individually, so
multiple small evidence regions all survive into the map.

The weights are::

    a_ij = g_ij^2 / (2 g_ij^2 + sum_ab(A_ab) * g_ij^3)
    w_k  = sum_ij a_ij * relu(g_ij)
    CAM  = relu(sum_k w_k * A_k)

where ``A`` is the target layer's activation and ``g`` its gradient with respect
to the class score. Both the raw CAM array and the rendered overlay are
exported, so the website can re-colour the heatmap client-side instead of being
handed a fixed PNG.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.config import get_logger

__all__ = ["GradCAMPlusPlus", "overlay_heatmap", "cam_payload"]

logger = get_logger(__name__)


class GradCAMPlusPlus:
    """Grad-CAM++ over a chosen convolutional layer.

    Use as a context manager so the hooks are always removed — a leaked forward
    hook keeps every activation alive and turns a long explainability run into
    an out-of-memory failure.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles: list = []

    def __enter__(self) -> "GradCAMPlusPlus":
        self._handles.append(self.target_layer.register_forward_hook(self._save_activation))
        self._handles.append(self.target_layer.register_full_backward_hook(self._save_gradient))
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.activations = None
        self.gradients = None

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(
        self,
        x: torch.Tensor,
        class_index: int | torch.Tensor | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(cam, probabilities)``.

        ``cam`` has shape ``(B, H, W)``, normalised to [0, 1] per sample and
        upsampled to the input resolution. ``class_index`` defaults to the
        predicted class.
        """
        was_training = self.model.training
        self.model.eval()

        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        probabilities = torch.softmax(logits, dim=-1)

        if class_index is None:
            targets = logits.argmax(dim=-1)
        elif isinstance(class_index, int):
            targets = torch.full((x.shape[0],), int(class_index), device=x.device, dtype=torch.long)
        else:
            targets = class_index.to(x.device)

        score = logits.gather(1, targets.unsqueeze(1)).sum()
        self.model.zero_grad(set_to_none=True)
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM++ captured no activations. The target layer is probably not "
                "on the forward path of this model."
            )

        activations = self.activations          # (B, K, H, W)
        gradients = self.gradients              # (B, K, H, W)

        grads_2 = gradients ** 2
        grads_3 = grads_2 * gradients
        activation_sum = activations.sum(dim=(2, 3), keepdim=True)
        denominator = 2.0 * grads_2 + activation_sum * grads_3
        # A channel that never activates gives 0/0; treat its alpha as 0 rather
        # than letting a NaN propagate into the whole heatmap.
        alpha = grads_2 / torch.where(denominator != 0, denominator, torch.ones_like(denominator))
        alpha = torch.where(denominator != 0, alpha, torch.zeros_like(alpha))

        weights = (alpha * F.relu(gradients)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)

        # Per-sample min-max normalisation. A completely flat map (no evidence
        # anywhere) would divide by zero; it is returned as all-zeros.
        flat = cam.flatten(1)
        minimum = flat.min(dim=1).values.view(-1, 1, 1)
        maximum = flat.max(dim=1).values.view(-1, 1, 1)
        span = (maximum - minimum)
        cam = torch.where(span > 1e-8, (cam - minimum) / span.clamp(min=1e-8),
                          torch.zeros_like(cam))

        if was_training:
            self.model.train()

        return cam.detach().cpu().numpy(), probabilities.detach().cpu().numpy()


def overlay_heatmap(
    image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "inferno",
) -> np.ndarray:
    """Blend a CAM over a grayscale image, returning uint8 RGB."""
    import matplotlib

    matplotlib.use("Agg")

    image = np.asarray(image, dtype=np.float32)
    if image.max() > 1.5:
        image = image / 255.0
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

    heat = matplotlib.colormaps[colormap](np.asarray(cam, dtype=np.float32))[..., :3]
    if heat.shape[:2] != image.shape[:2]:
        import cv2

        heat = cv2.resize(heat, (image.shape[1], image.shape[0]))

    blended = (1.0 - alpha) * image + alpha * heat
    return (np.clip(blended, 0.0, 1.0) * 255).astype(np.uint8)


def cam_payload(
    cam: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    true_label: str | None = None,
    downsample_to: int = 28,
) -> dict:
    """Structured JSON for one CAM, so the site re-renders it client-side.

    The map is downsampled before export: the underlying CAM comes from a 4x4
    feature grid upsampled to 112x112, so a 28x28 grid loses no real information
    while cutting the payload by 16x.
    """
    import cv2

    cam = np.asarray(cam, dtype=np.float32)
    if cam.shape[0] != downsample_to:
        cam = cv2.resize(cam, (downsample_to, downsample_to), interpolation=cv2.INTER_AREA)

    predicted = int(np.argmax(probabilities))
    return {
        "cam": np.round(cam, 4).tolist(),
        "cam_size": int(downsample_to),
        "probabilities": np.asarray(probabilities, dtype=float).round(6).tolist(),
        "class_names": list(class_names),
        "predicted_class": class_names[predicted],
        "predicted_index": predicted,
        "confidence": float(probabilities[predicted]),
        "true_label": true_label,
        "correct": None if true_label is None else bool(class_names[predicted] == true_label),
        "method": "Grad-CAM++",
    }

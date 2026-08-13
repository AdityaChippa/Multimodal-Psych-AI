"""ONNX export for client-side inference (onnxruntime-web).

Vercel cannot run PyTorch, and shipping every prediction to the backend would
make the site unusable when the backend is cold or unreachable. The facial
classifier and the numeric classifier/regressor are therefore exported to ONNX
and run **in the browser**, leaving only the genuinely PyTorch-dependent work
(speech inference, fusion, Grad-CAM++, gradient saliency) on the server.

Every export is verified against the PyTorch model on real inputs before it is
written to the web artifacts. An ONNX file that silently disagrees with the
model that produced the reported metrics would make the whole website a
misrepresentation, so a parity failure is a hard error, not a warning.

Pre/post-processing is exported alongside each model as JSON, because the
browser has to reproduce it exactly: resize to 112, replicate to 3 channels,
subtract the ImageNet mean, divide by the std — in that order.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.config import Config, get_logger
from src.data.loaders import DataError

__all__ = ["export_model", "verify_parity", "export_all", "preprocessing_manifest"]

logger = get_logger(__name__)


class _NumericClassifierWrapper(torch.nn.Module):
    """Exposes only the classification head — ONNX graphs take one output well."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        logits, _ = self.model(features)
        return torch.softmax(logits, dim=-1)


class _NumericRegressorWrapper(torch.nn.Module):
    """Exposes only the 3-output regression head, in standardised units.

    Inverse standardisation happens in the browser using the mean and std
    exported in the preprocessing manifest, so the ONNX graph stays a pure
    function of the model.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        _, scores = self.model(features)
        return scores


class _FacialWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return torch.softmax(self.model(image), dim=-1)


def export_model(
    model: torch.nn.Module,
    dummy_input: torch.Tensor,
    path: Path,
    input_name: str,
    output_name: str = "output",
    opset: int = 17,
    dynamic_batch: bool = False,
) -> Path:
    """Export one model to ONNX with fixed (or batch-dynamic) input shapes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    dynamic_axes = (
        {input_name: {0: "batch"}, output_name: {0: "batch"}} if dynamic_batch else None
    )
    torch.onnx.export(
        model, dummy_input, str(path),
        input_names=[input_name], output_names=[output_name],
        opset_version=int(opset), dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )
    logger.info("exported %s (%.1f KB)", path.name, path.stat().st_size / 1024)
    return path


def verify_parity(
    torch_model: torch.nn.Module,
    onnx_path: Path,
    inputs: np.ndarray,
    input_name: str,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> dict:
    """Compare ONNX and PyTorch outputs on real inputs. Raises on mismatch."""
    try:
        import onnxruntime as ort
    except ImportError:
        logger.warning(
            "onnxruntime is not installed, so ONNX parity could not be verified. "
            "The exported files may still be correct, but this run cannot confirm it."
        )
        return {"verified": False, "reason": "onnxruntime not installed"}

    torch_model.eval()
    with torch.no_grad():
        expected = torch_model(torch.from_numpy(inputs)).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {input_name: inputs.astype(np.float32)})[0]

    difference = np.abs(expected - actual)
    max_absolute = float(difference.max())
    matches = bool(np.allclose(expected, actual, atol=atol, rtol=rtol))

    if not matches:
        raise DataError(
            f"ONNX export {Path(onnx_path).name} does not match the PyTorch model "
            f"(max absolute difference {max_absolute:.3e} > atol {atol}). The website "
            "would then show predictions that differ from the reported metrics. "
            "Refusing to ship a mismatched export."
        )

    return {
        "verified": True,
        "n_samples": int(len(inputs)),
        "max_abs_diff": max_absolute,
        "mean_abs_diff": float(difference.mean()),
        "atol": float(atol), "rtol": float(rtol),
    }


def preprocessing_manifest(cfg: Config, numeric_preprocessor) -> dict:
    """Everything the browser needs to reproduce training-time preprocessing."""
    return {
        "facial": {
            "input_name": "image",
            "input_shape": [1, int(cfg.facial.channels), int(cfg.facial.resize_to),
                            int(cfg.facial.resize_to)],
            "steps": [
                "decode to grayscale",
                f"resize to {int(cfg.facial.resize_to)}x{int(cfg.facial.resize_to)} (bilinear)",
                "scale to [0, 1]",
                f"replicate to {int(cfg.facial.channels)} channels",
                "subtract mean, divide by std (per channel)",
            ],
            "normalize_mean": list(cfg.facial.normalize_mean),
            "normalize_std": list(cfg.facial.normalize_std),
            "class_names": list(cfg.labels.facial_emotions),
            "stress_mapping": dict(cfg.mappings.facial_to_stress.to_dict()),
        },
        "numeric": {
            "input_name": "features",
            "feature_names": list(numeric_preprocessor.feature_names),
            "base_features": list(numeric_preprocessor.base_features),
            "engineered_note": (
                "The four engineered features are derived in the browser from the 18 raw "
                "inputs using the formulas below, then the whole vector is standardised "
                "with scale_mean / scale_std."
            ),
            "medians": numeric_preprocessor.medians_,
            "raw_mean": numeric_preprocessor.raw_mean_,
            "raw_std": numeric_preprocessor.raw_std_,
            "scale_mean": numeric_preprocessor.scale_mean_,
            "scale_std": numeric_preprocessor.scale_std_,
            "target_mean": numeric_preprocessor.target_mean_,
            "target_std": numeric_preprocessor.target_std_,
            "class_names": list(cfg.labels.stress_classes),
            "regression_targets": list(cfg.labels.regression_targets),
            "regression_ranges": {
                k: list(v) for k, v in cfg.labels.regression_ranges.to_dict().items()
            },
            "engineered_formulas": {
                k: v["formula"] for k, v in cfg.numeric.engineered_features.to_dict().items()
            },
        },
    }


def export_all(
    cfg: Config,
    facial_model: torch.nn.Module,
    numeric_model: torch.nn.Module,
    numeric_preprocessor,
    numeric_sample: np.ndarray,
    facial_sample: np.ndarray,
    output_dir: Path,
) -> dict:
    """Export and verify every browser-side model. Returns the report."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = cfg.onnx
    opset = int(spec.opset)
    n_verify = int(spec.verification.n_samples)
    report: dict = {"opset": opset, "models": {}}

    # --- facial classifier ---
    wrapper = _FacialWrapper(facial_model)
    facial_batch = facial_sample[:n_verify].astype(np.float32)
    path = export_model(
        wrapper, torch.from_numpy(facial_batch[:1]), output_dir / "facial_classifier.onnx",
        input_name="image", output_name="probabilities", opset=opset, dynamic_batch=True,
    )
    report["models"]["facial_classifier"] = {
        "file": path.name,
        "input_shape": list(facial_batch[:1].shape),
        "output": "7-class softmax over FER2013 emotions",
        **(verify_parity(wrapper, path, facial_batch, "image",
                         float(spec.verification.atol), float(spec.verification.rtol))
           if spec.verification.enabled else {"verified": False, "reason": "disabled"}),
    }

    # --- numeric classifier ---
    wrapper = _NumericClassifierWrapper(numeric_model)
    numeric_batch = numeric_sample[:n_verify].astype(np.float32)
    path = export_model(
        wrapper, torch.from_numpy(numeric_batch[:1]), output_dir / "numeric_classifier.onnx",
        input_name="features", output_name="probabilities", opset=opset, dynamic_batch=True,
    )
    report["models"]["numeric_classifier"] = {
        "file": path.name,
        "input_shape": list(numeric_batch[:1].shape),
        "output": "4-class softmax over stress levels",
        **(verify_parity(wrapper, path, numeric_batch, "features",
                         float(spec.verification.atol), float(spec.verification.rtol))
           if spec.verification.enabled else {"verified": False, "reason": "disabled"}),
    }

    # --- numeric regressor ---
    wrapper = _NumericRegressorWrapper(numeric_model)
    path = export_model(
        wrapper, torch.from_numpy(numeric_batch[:1]), output_dir / "numeric_regressor.onnx",
        input_name="features", output_name="scores", opset=opset, dynamic_batch=True,
    )
    report["models"]["numeric_regressor"] = {
        "file": path.name,
        "input_shape": list(numeric_batch[:1].shape),
        "output": "3 standardised severity scores (inverse-transform in the browser)",
        **(verify_parity(wrapper, path, numeric_batch, "features",
                         float(spec.verification.atol), float(spec.verification.rtol))
           if spec.verification.enabled else {"verified": False, "reason": "disabled"}),
    }

    manifest = preprocessing_manifest(cfg, numeric_preprocessor)
    with open(output_dir / "preprocessing.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    report["preprocessing_manifest"] = "preprocessing.json"

    return report

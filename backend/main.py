"""FastAPI inference service.

Vercel cannot run PyTorch, so the website splits its inference in two. The
facial and numeric models run **in the browser** via onnxruntime-web; anything
that needs autograd or the full PyTorch runtime runs here:

=========================  ===================================================
``POST /predict/facial``   7-emotion probabilities, mapped stress level,
                           confidence, and a live Grad-CAM++ overlay
``POST /predict/speech``   8-emotion probabilities, mapped stress level,
                           mel-spectrogram, attention weights and saliency
``POST /predict/numeric``  4-class prediction, three severity scores, and a
                           freshly computed SHAP waterfall
``POST /predict/fusion``   fused classification, scores, per-sample modality
                           attention weights, and each branch's own output
``GET /health``            which models loaded, and why any did not
=========================  ===================================================

Two design rules run through all of it.

**Every response returns raw numeric arrays alongside any image.** The PNGs are
a convenience; the arrays are the contract. The frontend renders its charts from
the arrays client-side, so the site is not reduced to displaying pictures the
server drew, and a judge can inspect the numbers directly.

**A missing model degrades one endpoint, not the service.** Models are loaded
independently at startup and failures are recorded rather than raised, so a
half-trained checkpoint directory still gives a working ``/health`` and whatever
endpoints it can serve. The frontend reads ``/health`` and falls back to
precomputed samples for the rest.

Run locally::

    uvicorn backend.main:app --reload --port 7860

Deployment to Hugging Face Spaces is covered in ``backend/README.md``.
"""

from __future__ import annotations

import base64
import io
import sys
import time
import traceback
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.config import get_device, get_logger, load_config  # noqa: E402

logger = get_logger("backend")

# --------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------
class NumericRequest(BaseModel):
    """The 18 raw features. Engineered features are derived server-side using
    the same fitted statistics as training, so a browser cannot get them wrong."""

    features: dict[str, float] = Field(
        ..., description="The 18 raw numeric features, keyed by column name."
    )


class FusionRequest(BaseModel):
    """A fusion request may supply any subset of the three modalities.

    Anything omitted is masked out of the attention softmax rather than zeroed
    silently, so the returned modality weights still sum to 1 and describe what
    was actually used.
    """

    features: dict[str, float] | None = None
    facial_sample_index: int | None = Field(
        None, description="Index into the test-split facial gallery."
    )
    speech_sample_index: int | None = Field(
        None, description="Index into the test-split speech gallery."
    )


# --------------------------------------------------------------------------
# Model registry
# --------------------------------------------------------------------------
class ModelRegistry:
    """Loads every model once, recording per-model success or failure."""

    def __init__(self) -> None:
        self.cfg = load_config(profile="full")
        self.device = get_device(self.cfg, prefer=str(self.cfg.backend.device))
        self.status: dict[str, dict[str, Any]] = {}
        self.numeric_pre = None
        self.numeric_mlp = None
        self.gbm = None
        self.shap_explainer = None
        self.speech_pre = None
        self.speech_model = None
        self.facial_pre = None
        self.facial_model = None
        self.fusion_model = None
        self.loaded_at: float | None = None

    def _try(self, name: str, loader) -> Any:
        try:
            value = loader()
            self.status[name] = {"loaded": True}
            logger.info("loaded %s", name)
            return value
        except Exception as error:  # noqa: BLE001 - one failure must not stop the rest
            self.status[name] = {
                "loaded": False,
                "error": f"{type(error).__name__}: {error}",
                "hint": "Run `python run_all.py --fast` to produce the missing artifact.",
            }
            logger.warning("could not load %s: %s", name, error)
            logger.debug("%s", traceback.format_exc())
            return None

    def load(self) -> None:
        started = time.time()
        cfg = self.cfg
        models = Path(cfg.paths.models)

        from src.preprocessing.facial import FacialPreprocessor
        from src.preprocessing.numeric import NumericPreprocessor
        from src.preprocessing.speech import SpeechPreprocessor
        from src.training.trainer import load_checkpoint

        self.numeric_pre = self._try("numeric_preprocessor", lambda: NumericPreprocessor.load(
            cfg, Path(cfg.paths.numeric_processed) / "preprocessor.json"
        ))

        def _numeric_mlp():
            from src.models.numeric import NumericMLP

            spec = cfg.numeric_models.mlp
            n_features = len(self.numeric_pre.feature_names)
            model = NumericMLP(
                input_dim=n_features, hidden_dims=tuple(int(h) for h in spec.hidden_dims),
                n_classes=len(cfg.labels.stress_classes),
                n_regression=int(spec.regression_head_units), dropout=float(spec.dropout),
                batch_norm=bool(spec.batch_norm), embedding_dim=int(spec.embedding_dim),
            )
            load_checkpoint(model, models / "numeric_mlp.pt", self.device)
            return model

        self.numeric_mlp = self._try("numeric_mlp", _numeric_mlp)

        def _gbm():
            from src.explainability.shap_analysis import SHAPExplainer
            from src.models.numeric import GBMEnsemble

            ensemble = GBMEnsemble.load(cfg, models / "numeric")
            self.shap_explainer = SHAPExplainer(
                cfg, ensemble.classifiers["lightgbm"], self.numeric_pre.feature_names
            )
            return ensemble

        self.gbm = self._try("numeric_gbm_and_shap", _gbm)

        self.speech_pre = self._try("speech_preprocessor", lambda: SpeechPreprocessor.load(
            cfg, Path(cfg.paths.speech_processed) / "speech_preprocessor.json"
        ))

        def _speech():
            from src.models.speech import SpeechBranch

            mc = cfg.speech.model
            model = SpeechBranch(
                n_mels=int(cfg.speech.mel.n_mels), n_classes=int(mc.n_classes),
                channels=tuple(int(c) for c in mc.cnn_channels), kernel=int(mc.cnn_kernel),
                conv_dropout=float(mc.cnn_dropout),
                time_pool=tuple(bool(t) for t in mc.cnn_time_pool),
                gru_hidden=int(mc.gru_hidden), gru_layers=int(mc.gru_layers),
                bidirectional=bool(mc.gru_bidirectional),
                attention_dim=int(mc.attention_dim), embedding_dim=int(mc.embedding_dim),
            )
            load_checkpoint(model, models / "speech_branch.pt", self.device)
            return model

        self.speech_model = self._try("speech_branch", _speech)

        self.facial_pre = self._try("facial_preprocessor", lambda: FacialPreprocessor(cfg))

        def _facial():
            from src.models.facial import FacialBranch

            fc = cfg.facial.model
            model = FacialBranch(
                backbone=str(fc.backbone), pretrained=False, n_classes=int(fc.n_classes),
                embedding_dim=int(fc.embedding_dim), dropout=float(fc.dropout),
            )
            load_checkpoint(model, models / "facial_branch.pt", self.device)
            return model

        self.facial_model = self._try("facial_branch", _facial)

        def _fusion():
            from src.models.fusion import build_fusion_model

            checkpoint = models / "ablation" / "ablation_all_attention_mdrop.pt"
            if not checkpoint.exists():
                checkpoint = models / "fusion_model.pt"
            model = build_fusion_model(cfg)
            payload = torch.load(checkpoint, map_location=self.device, weights_only=False)
            model.load_state_dict(payload["model_state"])
            return model.to(self.device).eval()

        self.fusion_model = self._try("fusion", _fusion)
        self.loaded_at = time.time()
        logger.info("model loading finished in %.1fs", self.loaded_at - started)

    @property
    def ready(self) -> bool:
        return any(entry.get("loaded") for entry in self.status.values())


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if registry.cfg.backend.warm_models_on_startup:
        registry.load()
    else:
        logger.info("warm_models_on_startup is false; models load on first request.")
    yield


app = FastAPI(
    title="Multimodal Psychiatric Assessment — Inference API",
    description=(
        "Research decision-support prototype. NOT a diagnostic tool and not a "
        "substitute for professional mental-health assessment."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o for o in registry.cfg.backend.cors_origins if "*" not in o],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "Research decision-support prototype. Not a diagnostic tool, and not a "
    "substitute for professional mental-health assessment."
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _require(name: str, value: Any) -> Any:
    if value is None:
        detail = registry.status.get(name, {})
        raise HTTPException(
            status_code=503,
            detail={
                "error": f"The {name} model is not available on this server.",
                "reason": detail.get("error", "not loaded"),
                "hint": detail.get("hint", "Run the training pipeline first."),
                "fallback": "The website serves precomputed sample predictions instead.",
            },
        )
    return value


def _png_base64(array: np.ndarray) -> str:
    """Encode a uint8 RGB or grayscale array as a base64 PNG."""
    import cv2

    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", array)
    if not ok:
        raise HTTPException(status_code=500, detail="PNG encoding failed.")
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def _stress_for(emotion: str, table: str) -> str:
    mapping = dict(registry.cfg.mappings[table].to_dict())
    return mapping.get(emotion, "unknown")


def _softmax_summary(probabilities: np.ndarray, class_names: list[str], table: str) -> dict:
    index = int(np.argmax(probabilities))
    emotion = class_names[index]
    return {
        "probabilities": np.asarray(probabilities, dtype=float).round(6).tolist(),
        "class_names": list(class_names),
        "predicted_emotion": emotion,
        "predicted_index": index,
        "confidence": float(probabilities[index]),
        "stress_level": _stress_for(emotion, table),
        "stress_classes": list(registry.cfg.labels.stress_classes),
    }


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    """Per-model load status. The frontend reads this to decide on demo mode."""
    return {
        "status": "ok" if registry.ready else "degraded",
        "device": str(registry.device),
        "profile": registry.cfg.active_profile,
        "models": registry.status,
        "endpoints": {
            "/predict/facial": bool(registry.status.get("facial_branch", {}).get("loaded")),
            "/predict/speech": bool(registry.status.get("speech_branch", {}).get("loaded")),
            "/predict/numeric": bool(registry.status.get("numeric_gbm_and_shap", {}).get("loaded")),
            "/predict/fusion": bool(registry.status.get("fusion", {}).get("loaded")),
        },
        "loaded_at": registry.loaded_at,
        "disclaimer": DISCLAIMER,
    }


@app.get("/")
def index() -> dict:
    return {
        "service": "Multimodal Psychiatric Assessment — Inference API",
        "docs": "/docs",
        "health": "/health",
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict/facial")
async def predict_facial(file: UploadFile = File(...)) -> dict:
    """7-emotion probabilities plus a live Grad-CAM++ overlay.

    Grad-CAM++ is computed per request rather than served from a cache — the
    website's claim is that explanations are generated live, and a cached
    heatmap would make that false.
    """
    model = _require("facial_branch", registry.facial_model)
    pre = _require("facial_preprocessor", registry.facial_pre)

    from src.explainability.gradcam import GradCAMPlusPlus, cam_payload, overlay_heatmap
    from src.preprocessing.facial import load_image_gray

    raw = await file.read()
    _check_size(raw)
    try:
        import cv2

        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            raise ValueError("not a decodable image")
        image = cv2.resize(decoded, (pre.input_size, pre.input_size), interpolation=cv2.INTER_AREA)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not read the image: {error}") from error

    tensor = torch.from_numpy(pre.to_model_input(image, train=False)[np.newaxis]).to(registry.device)
    with GradCAMPlusPlus(model, model.target_layer()) as cam:
        maps, probabilities = cam(tensor)

    emotions = list(registry.cfg.labels.facial_emotions)
    payload = _softmax_summary(probabilities[0], emotions, "facial_to_stress")
    overlay = overlay_heatmap(
        pre.denormalize(pre.to_model_input(image, train=False)), maps[0],
        alpha=float(registry.cfg.explainability.gradcam.alpha),
        colormap=str(registry.cfg.explainability.gradcam.colormap),
    )
    structured = cam_payload(maps[0], probabilities[0], emotions)

    return {
        **payload,
        "gradcam": structured["cam"],           # raw array — the frontend re-renders it
        "gradcam_size": structured["cam_size"],
        "gradcam_png_base64": _png_base64(overlay),
        "input_png_base64": _png_base64(image),
        "method": "Grad-CAM++",
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict/speech")
async def predict_speech(file: UploadFile = File(...)) -> dict:
    """8-emotion probabilities, mel-spectrogram, attention weights and saliency."""
    model = _require("speech_branch", registry.speech_model)
    pre = _require("speech_preprocessor", registry.speech_pre)

    from src.explainability.audio_saliency import (
        attention_weights, gradient_saliency, saliency_payload,
    )
    from src.preprocessing.speech import load_waveform

    raw = await file.read()
    _check_size(raw)
    # tempfile.gettempdir() rather than a hardcoded "/tmp": on Windows that path
    # does not exist, and every upload fails with a confusing decode error.
    # MediaRecorder also produces webm/ogg rather than wav, so the suffix is
    # taken from the upload and librosa is left to dispatch on it.
    suffix = Path(file.filename or "clip.wav").suffix or ".wav"
    temporary = Path(tempfile.gettempdir()) / f"upload_{int(time.time() * 1e6)}{suffix}"
    try:
        temporary.write_bytes(raw)
        waveform = load_waveform(
            temporary, sample_rate=int(registry.cfg.speech.sample_rate),
            duration_sec=float(registry.cfg.speech.duration_sec),
            trim_top_db=int(registry.cfg.speech.trim_top_db),
        )
    except Exception as error:  # noqa: BLE001
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode the audio: {error}. Send a mono wav file.",
        ) from error
    finally:
        temporary.unlink(missing_ok=True)

    mel = pre.to_model_input(waveform, train=False)
    tensor = torch.from_numpy(mel[np.newaxis]).to(registry.device)
    attention, probabilities = attention_weights(model, tensor)
    _, per_frame = gradient_saliency(model, tensor)

    emotions = list(registry.cfg.labels.speech_emotions)
    summary = _softmax_summary(probabilities[0], emotions, "speech_to_stress")
    saliency = saliency_payload(
        attention[0], per_frame[0], probabilities[0], emotions,
        duration_sec=float(registry.cfg.speech.duration_sec), mel_shape=pre.mel_shape,
    )

    return {
        **summary,
        "attention": saliency["attention"],
        "attention_times": saliency["attention_times"],
        "saliency": saliency["saliency"],
        "saliency_times": saliency["saliency_times"],
        "attention_saliency_agreement": saliency["attention_saliency_agreement"],
        "mel": np.round(mel[0], 3).tolist(),      # raw array, so the site can re-plot it
        "mel_shape": list(pre.mel_shape),
        "mel_png_base64": _mel_png(mel[0]),
        "duration_sec": float(registry.cfg.speech.duration_sec),
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict/numeric")
def predict_numeric(request: NumericRequest) -> dict:
    """4-class prediction, three severity scores, and a live SHAP waterfall."""
    pre = _require("numeric_preprocessor", registry.numeric_pre)
    explainer = _require("numeric_gbm_and_shap", registry.shap_explainer)

    missing = [f for f in pre.base_features if f not in request.features]
    if missing:
        raise HTTPException(
            status_code=400,
            detail={"error": "Missing feature(s).", "missing": missing,
                    "expected": list(pre.base_features)},
        )

    x_tree, x_scaled = pre.transform_single(request.features)
    explanation = explainer.explain_one(x_tree[0])

    scores_raw = None
    if registry.numeric_mlp is not None:
        with torch.no_grad():
            _, standardised = registry.numeric_mlp(
                torch.from_numpy(x_scaled).to(registry.device)
            )
        scores_raw = pre.inverse_standardize_targets(standardised.cpu().numpy())[0]
    elif registry.gbm is not None:
        scores_raw = pre.inverse_standardize_targets(
            registry.gbm.predict_scores(x_tree)
        )[0]

    targets = list(registry.cfg.labels.regression_targets)
    ranges = registry.cfg.labels.regression_ranges

    return {
        "predicted_class": explanation["predicted_class"],
        "predicted_index": explanation["predicted_index"],
        "probabilities": explanation["probabilities"],
        "class_names": explanation["class_names"],
        "confidence": float(max(explanation["probabilities"])),
        "scores": None if scores_raw is None else {
            name: {
                "value": float(scores_raw[i]),
                # Clipped for display only; metrics are computed unclipped.
                "display": float(np.clip(scores_raw[i], ranges[name][0], ranges[name][1])),
                "range": list(ranges[name]),
            }
            for i, name in enumerate(targets)
        },
        "shap_values": explanation["shap_values"],
        "base_values": explanation["base_values"],
        "feature_names": explanation["feature_names"],
        "waterfall": explanation["waterfall"],
        "group_contributions": explanation["groups"],
        "method": "exact TreeSHAP via LightGBM",
        "disclaimer": DISCLAIMER,
    }


@app.post("/predict/fusion")
def predict_fusion(request: FusionRequest) -> dict:
    """Fused prediction with per-sample modality weights and per-branch outputs."""
    model = _require("fusion", registry.fusion_model)
    pre = _require("numeric_preprocessor", registry.numeric_pre)

    from src.models.fusion import MODALITIES

    embeddings: dict[str, torch.Tensor] = {}
    available: dict[str, bool] = {}
    branches: dict[str, Any] = {}
    dims = {k: int(v) for k, v in registry.cfg.fusion.input_dims.to_dict().items()}

    # --- numeric ---
    if request.features and registry.numeric_mlp is not None:
        missing = [f for f in pre.base_features if f not in request.features]
        if missing:
            raise HTTPException(status_code=400, detail={"error": "Missing feature(s).",
                                                         "missing": missing})
        _, x_scaled = pre.transform_single(request.features)
        tensor = torch.from_numpy(x_scaled).to(registry.device)
        with torch.no_grad():
            logits, standardised, embedding = registry.numeric_mlp(tensor, return_embedding=True)
        embeddings["numeric"] = embedding
        available["numeric"] = True
        branches["numeric"] = {
            "probabilities": torch.softmax(logits, dim=-1)[0].cpu().numpy().round(6).tolist(),
            "class_names": list(registry.cfg.labels.stress_classes),
            "scores": pre.inverse_standardize_targets(
                standardised.cpu().numpy()
            )[0].round(3).tolist(),
        }
    else:
        embeddings["numeric"] = torch.zeros(1, dims["numeric"], device=registry.device)
        available["numeric"] = False

    # --- speech and facial come from the gallery, by index ---
    for name, index, loader in (
        ("speech", request.speech_sample_index, _speech_embedding),
        ("facial", request.facial_sample_index, _facial_embedding),
    ):
        if index is None:
            embeddings[name] = torch.zeros(1, dims[name], device=registry.device)
            available[name] = False
            continue
        result = loader(index)
        if result is None:
            embeddings[name] = torch.zeros(1, dims[name], device=registry.device)
            available[name] = False
            continue
        embeddings[name], branches[name] = result
        available[name] = True

    if not any(available.values()):
        raise HTTPException(
            status_code=400,
            detail="Supply at least one modality: numeric features, a speech index, "
                   "or a facial index.",
        )

    with torch.no_grad():
        logits, standardised, alpha = model(
            **{m: embeddings[m] for m in MODALITIES},
            available=available, return_alpha=True, apply_temperature=True,
        )
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    scores = pre.inverse_standardize_targets(standardised.cpu().numpy())[0]
    targets = list(registry.cfg.labels.regression_targets)
    ranges = registry.cfg.labels.regression_ranges
    classes = list(registry.cfg.labels.stress_classes)
    index = int(probabilities.argmax())
    weights = alpha[0].cpu().numpy()

    return {
        "predicted_class": classes[index],
        "predicted_index": index,
        "probabilities": probabilities.round(6).tolist(),
        "class_names": classes,
        "confidence": float(probabilities[index]),
        "calibrated": True,
        "temperature": float(model.temperature),
        "scores": {
            name: {
                "value": float(scores[i]),
                "display": float(np.clip(scores[i], ranges[name][0], ranges[name][1])),
                "range": list(ranges[name]),
            }
            for i, name in enumerate(targets)
        },
        "modality_weights": {m: float(weights[i]) for i, m in enumerate(MODALITIES)},
        "modalities_used": {m: bool(available[m]) for m in MODALITIES},
        "branches": branches,
        "note": (
            "Modality weights are the attention weights the model actually used, not a "
            "post-hoc attribution. They sum to 1 over the modalities that were supplied."
        ),
        "disclaimer": DISCLAIMER,
    }


# --------------------------------------------------------------------------
# Gallery-backed embedding lookups
# --------------------------------------------------------------------------
def _speech_embedding(index: int):
    if registry.speech_model is None or registry.speech_pre is None:
        return None
    try:
        from src.training.datasets import load_waveform_cache

        waveforms = load_waveform_cache(registry.cfg)
        mel = registry.speech_pre.to_model_input(np.asarray(waveforms[int(index)]), train=False)
        tensor = torch.from_numpy(mel[np.newaxis]).to(registry.device)
        with torch.no_grad():
            embedding, _ = registry.speech_model.features(tensor)
            logits = registry.speech_model.head(embedding)
        emotions = list(registry.cfg.labels.speech_emotions)
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        return embedding, _softmax_summary(probabilities, emotions, "speech_to_stress")
    except (IndexError, OSError, RuntimeError) as error:
        logger.warning("speech embedding for index %s failed: %s", index, error)
        return None


def _facial_embedding(index: int):
    if registry.facial_model is None or registry.facial_pre is None:
        return None
    try:
        from src.training.datasets import load_image_cache

        images = load_image_cache(registry.cfg)
        tensor = torch.from_numpy(
            registry.facial_pre.to_model_input(np.asarray(images[int(index)]), train=False)[np.newaxis]
        ).to(registry.device)
        with torch.no_grad():
            embedding = registry.facial_model.features(tensor)
            logits = registry.facial_model.head(embedding)
        emotions = list(registry.cfg.labels.facial_emotions)
        probabilities = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        return embedding, _softmax_summary(probabilities, emotions, "facial_to_stress")
    except (IndexError, OSError, RuntimeError) as error:
        logger.warning("facial embedding for index %s failed: %s", index, error)
        return None


def _mel_png(mel: np.ndarray) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 2.4), dpi=100)
    axis.imshow(mel, aspect="auto", origin="lower", cmap="magma")
    axis.axis("off")
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(figure)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _check_size(raw: bytes) -> None:
    limit = int(registry.cfg.backend.max_upload_mb) * 1024 * 1024
    if len(raw) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"Upload is {len(raw) / 1e6:.1f} MB; the limit is "
                   f"{registry.cfg.backend.max_upload_mb} MB.",
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app, host=str(registry.cfg.backend.host), port=int(registry.cfg.backend.port)
    )

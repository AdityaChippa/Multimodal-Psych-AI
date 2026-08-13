"""Tests for stage 08 — the FastAPI inference service.

These check the contract the website depends on:

* every response carries raw numeric arrays, not only images,
* a missing model degrades one endpoint rather than the service,
* /health reports per-model status so the frontend can choose demo mode,
* bad input produces a clear 4xx, not a 500,
* the disclaimer is on every prediction response.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app, registry  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def _png_bytes(size: int = 48) -> bytes:
    import cv2

    image = (np.random.default_rng(0).random((size, size)) * 255).astype(np.uint8)
    return cv2.imencode(".png", image)[1].tobytes()


def _wav_bytes(seconds: float = 3.0, sample_rate: int = 22050) -> bytes:
    import soundfile as sf

    t = np.linspace(0, seconds, int(seconds * sample_rate), endpoint=False)
    y = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, y, sample_rate, format="WAV")
    return buffer.getvalue()


class TestHealth:
    def test_reports_per_model_status(self, client):
        payload = client.get("/health").json()
        assert payload["status"] in ("ok", "degraded")
        assert isinstance(payload["models"], dict)
        for entry in payload["models"].values():
            assert "loaded" in entry
            if not entry["loaded"]:
                assert "error" in entry and "hint" in entry

    def test_lists_endpoint_availability(self, client):
        endpoints = client.get("/health").json()["endpoints"]
        for path in ("/predict/facial", "/predict/speech", "/predict/numeric", "/predict/fusion"):
            assert path in endpoints
            assert isinstance(endpoints[path], bool)

    def test_carries_the_disclaimer(self, client):
        assert "not a diagnostic tool" in client.get("/health").json()["disclaimer"].lower()

    def test_index_points_at_docs(self, client):
        payload = client.get("/").json()
        assert payload["health"] == "/health" and payload["docs"] == "/docs"


class TestFacial:
    def test_returns_raw_arrays_alongside_the_image(self, client):
        if not registry.status.get("facial_branch", {}).get("loaded"):
            pytest.skip("facial branch not trained in this environment")
        response = client.post("/predict/facial", files={"file": ("f.png", _png_bytes(), "image/png")})
        assert response.status_code == 200
        payload = response.json()
        assert len(payload["probabilities"]) == 7
        assert abs(sum(payload["probabilities"]) - 1.0) < 1e-4
        # The contract is the array; the PNG is a convenience.
        assert isinstance(payload["gradcam"], list)
        assert len(payload["gradcam"]) == payload["gradcam_size"]
        base64.b64decode(payload["gradcam_png_base64"])
        assert payload["stress_level"] in payload["stress_classes"]
        assert "disclaimer" in payload

    def test_rejects_a_non_image(self, client):
        if not registry.status.get("facial_branch", {}).get("loaded"):
            pytest.skip("facial branch not trained in this environment")
        response = client.post("/predict/facial", files={"file": ("x.png", b"not an image", "image/png")})
        assert response.status_code == 400


class TestSpeech:
    def test_returns_attention_and_mel_arrays(self, client):
        if not registry.status.get("speech_branch", {}).get("loaded"):
            pytest.skip("speech branch not trained in this environment")
        response = client.post("/predict/speech", files={"file": ("c.wav", _wav_bytes(), "audio/wav")})
        assert response.status_code == 200
        payload = response.json()
        assert len(payload["probabilities"]) == 8
        assert len(payload["attention"]) == len(payload["attention_times"])
        assert len(payload["saliency"]) == len(payload["saliency_times"])
        assert abs(sum(payload["attention"]) - 1.0) < 1e-3, "attention is not a distribution"
        assert len(payload["mel"]) == payload["mel_shape"][0]
        base64.b64decode(payload["mel_png_base64"])

    def test_rejects_undecodable_audio(self, client):
        if not registry.status.get("speech_branch", {}).get("loaded"):
            pytest.skip("speech branch not trained in this environment")
        response = client.post("/predict/speech", files={"file": ("c.wav", b"\x00\x01", "audio/wav")})
        assert response.status_code == 400


class TestNumeric:
    @pytest.fixture
    def features(self):
        if registry.numeric_pre is None:
            pytest.skip("numeric preprocessor unavailable")
        return {name: 1.0 for name in registry.numeric_pre.base_features}

    def test_returns_scores_and_a_reconciling_waterfall(self, client, features):
        if not registry.status.get("numeric_gbm_and_shap", {}).get("loaded"):
            pytest.skip("numeric GBM not trained in this environment")
        response = client.post("/predict/numeric", json={"features": features})
        assert response.status_code == 200
        payload = response.json()
        assert payload["predicted_class"] in payload["class_names"]
        waterfall = payload["waterfall"]
        assert abs(waterfall["base_value"] + waterfall["sum_contributions"]
                   - waterfall["output"]) < 1e-6
        assert len(payload["shap_values"]) == len(payload["feature_names"])
        if payload["scores"] is not None:
            for entry in payload["scores"].values():
                low, high = entry["range"]
                assert low <= entry["display"] <= high

    def test_missing_features_give_a_clear_400(self, client, features):
        if not registry.status.get("numeric_gbm_and_shap", {}).get("loaded"):
            pytest.skip("numeric GBM not trained in this environment")
        partial = dict(list(features.items())[:5])
        response = client.post("/predict/numeric", json={"features": partial})
        assert response.status_code == 400
        assert "missing" in response.json()["detail"]


class TestFusion:
    def test_modality_weights_sum_to_one(self, client):
        if not registry.status.get("fusion", {}).get("loaded") or registry.numeric_pre is None:
            pytest.skip("fusion model not trained in this environment")
        features = {name: 1.0 for name in registry.numeric_pre.base_features}
        response = client.post("/predict/fusion", json={
            "features": features, "facial_sample_index": 0, "speech_sample_index": 0,
        })
        assert response.status_code == 200
        payload = response.json()
        weights = payload["modality_weights"]
        assert abs(sum(weights.values()) - 1.0) < 1e-4
        assert set(weights) == {"numeric", "speech", "facial"}
        assert payload["predicted_class"] in payload["class_names"]

    def test_partial_modalities_still_sum_to_one(self, client):
        """Omitting a modality must redistribute the weights, not shrink them."""
        if not registry.status.get("fusion", {}).get("loaded") or registry.numeric_pre is None:
            pytest.skip("fusion model not trained in this environment")
        features = {name: 1.0 for name in registry.numeric_pre.base_features}
        payload = client.post("/predict/fusion", json={"features": features}).json()
        assert abs(sum(payload["modality_weights"].values()) - 1.0) < 1e-4
        assert payload["modalities_used"]["numeric"] is True
        assert payload["modalities_used"]["speech"] is False

    def test_no_modality_is_a_400(self, client):
        if not registry.status.get("fusion", {}).get("loaded"):
            pytest.skip("fusion model not trained in this environment")
        assert client.post("/predict/fusion", json={}).status_code == 400


class TestDegradation:
    def test_unavailable_model_returns_503_with_a_hint(self, client, monkeypatch):
        """A missing model must degrade one endpoint, not crash the service."""
        monkeypatch.setattr(registry, "facial_model", None)
        monkeypatch.setitem(registry.status, "facial_branch",
                            {"loaded": False, "error": "simulated", "hint": "train it"})
        response = client.post("/predict/facial",
                               files={"file": ("f.png", _png_bytes(), "image/png")})
        assert response.status_code == 503
        detail = response.json()["detail"]
        assert "fallback" in detail and "hint" in detail
        # The rest of the service is unaffected.
        assert client.get("/health").status_code == 200

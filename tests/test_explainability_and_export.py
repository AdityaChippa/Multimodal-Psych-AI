"""Tests for stage 07 — explainability and export.

The properties that matter here are about *correctness of the explanation*, not
just that code runs: a SHAP waterfall whose bars do not sum to the prediction,
or an ONNX file that disagrees with the model, would make the website an active
misrepresentation rather than a broken page.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.config import load_config
from src.explainability.audio_saliency import gradient_saliency, saliency_payload
from src.explainability.gradcam import GradCAMPlusPlus, cam_payload, overlay_heatmap
from src.explainability.shap_analysis import (
    aggregate_by_group, global_importance, tree_shap_values, waterfall_payload,
)
from src.export.artifact_writer import REQUIRED_FILES, ArtifactWriter, write_placeholders
from src.export.onnx_export import export_model, verify_parity
from src.models.facial import FacialBranch
from src.models.numeric import NumericMLP
from src.models.speech import SpeechBranch


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="fast")


@pytest.fixture(scope="module")
def lightgbm_model():
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 6))
    y = (x[:, 0] + x[:, 1] > 0).astype(int) + (x[:, 2] > 1).astype(int)
    model = lgb.LGBMClassifier(n_estimators=30, num_leaves=7, verbosity=-1, random_state=0)
    model.fit(x, y)
    return model, x, int(len(np.unique(y)))


class TestSHAP:
    def test_shape_is_samples_features_classes(self, lightgbm_model):
        model, x, n_classes = lightgbm_model
        values, base = tree_shap_values(model, x[:20], n_classes)
        assert values.shape == (20, x.shape[1], n_classes)
        assert base.shape == (n_classes,)

    def test_contributions_reconcile_with_raw_output(self, lightgbm_model):
        """base + sum(contributions) must equal the model's raw score."""
        model, x, n_classes = lightgbm_model
        values, base = tree_shap_values(model, x[:10], n_classes)
        raw = model.predict_proba(x[:10], raw_score=True)
        reconstructed = base[None, :] + values.sum(axis=1)
        assert np.allclose(reconstructed, raw, atol=1e-5)

    def test_waterfall_reconciles(self, lightgbm_model):
        model, x, n_classes = lightgbm_model
        values, base = tree_shap_values(model, x[:1], n_classes)
        names = [f"f{i}" for i in range(x.shape[1])]
        payload = waterfall_payload(values[0], base, x[0], names, 0, ["a", "b", "c"][:n_classes])
        assert payload["output"] == pytest.approx(
            payload["base_value"] + payload["sum_contributions"], abs=1e-9
        )

    def test_waterfall_collapses_the_tail_without_losing_mass(self, lightgbm_model):
        """The 'other features' bar must carry the exact remaining sum."""
        model, x, n_classes = lightgbm_model
        values, base = tree_shap_values(model, x[:1], n_classes)
        names = [f"f{i}" for i in range(x.shape[1])]
        payload = waterfall_payload(values[0], base, x[0], names, 0,
                                    ["a", "b", "c"][:n_classes], top_k=2)
        assert payload["sum_contributions"] == pytest.approx(
            sum(item["shap"] for item in payload["items"]), abs=1e-9
        )

    def test_global_importance_uses_absolute_values(self, lightgbm_model):
        """Signed SHAP cancels across samples; a bidirectional feature must rank."""
        model, x, n_classes = lightgbm_model
        values, _ = tree_shap_values(model, x, n_classes)
        names = [f"f{i}" for i in range(x.shape[1])]
        payload = global_importance(values, names, ["a", "b", "c"][:n_classes])
        assert all(v >= 0 for v in payload["mean_abs_shap"])
        assert payload["mean_abs_shap"] == sorted(payload["mean_abs_shap"], reverse=True)

    def test_group_aggregation_keeps_every_feature(self):
        values = np.abs(np.random.default_rng(0).normal(size=(30, 5, 3)))
        names = [f"f{i}" for i in range(5)]
        payload = aggregate_by_group(values, names, {"g1": ["f0", "f1"]})
        assert "ungrouped" in payload["absolute"], "unassigned features were silently dropped"
        assert sum(payload["share"].values()) == pytest.approx(1.0, abs=1e-6)


class TestGradCAM:
    @pytest.fixture(scope="class")
    def model(self):
        return FacialBranch(backbone="resnet18", pretrained=False, n_classes=7, embedding_dim=128)

    def test_output_shape_and_range(self, model):
        x = torch.randn(2, 3, 96, 96)
        with GradCAMPlusPlus(model, model.target_layer()) as cam:
            maps, probabilities = cam(x)
        assert maps.shape == (2, 96, 96)
        assert maps.min() >= 0.0 and maps.max() <= 1.0
        assert probabilities.shape == (2, 7)

    def test_hooks_are_removed_on_exit(self, model):
        explainer = GradCAMPlusPlus(model, model.target_layer())
        with explainer:
            explainer(torch.randn(1, 3, 96, 96))
        assert explainer._handles == []
        assert explainer.activations is None

    def test_targeting_a_class_changes_the_map(self, model):
        x = torch.randn(1, 3, 96, 96)
        with GradCAMPlusPlus(model, model.target_layer()) as cam:
            a, _ = cam(x, class_index=0)
        with GradCAMPlusPlus(model, model.target_layer()) as cam:
            b, _ = cam(x, class_index=5)
        assert not np.allclose(a, b), "the CAM ignored the requested class"

    def test_payload_is_downsampled_and_labelled(self, model):
        x = torch.randn(1, 3, 96, 96)
        with GradCAMPlusPlus(model, model.target_layer()) as cam:
            maps, probabilities = cam(x)
        names = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
        payload = cam_payload(maps[0], probabilities[0], names, true_label="Happy")
        assert len(payload["cam"]) == payload["cam_size"] == 28
        assert payload["correct"] in (True, False)
        assert payload["method"] == "Grad-CAM++"

    def test_overlay_returns_uint8_rgb(self, model):
        overlay = overlay_heatmap(np.random.rand(96, 96), np.random.rand(96, 96))
        assert overlay.shape == (96, 96, 3) and overlay.dtype == np.uint8

    def test_model_left_in_original_mode(self, model):
        model.train()
        with GradCAMPlusPlus(model, model.target_layer()) as cam:
            cam(torch.randn(1, 3, 96, 96))
        assert model.training, "Grad-CAM left the model in eval mode"


class TestAudioSaliency:
    @pytest.fixture(scope="class")
    def model(self, cfg):
        mc = cfg.speech.model
        return SpeechBranch(
            n_mels=int(cfg.speech.mel.n_mels), n_classes=8,
            channels=tuple(int(c) for c in mc.cnn_channels),
            time_pool=tuple(bool(t) for t in mc.cnn_time_pool),
            gru_hidden=32, attention_dim=32, embedding_dim=128,
        )

    def test_saliency_shapes(self, model, cfg):
        x = torch.randn(2, 1, int(cfg.speech.mel.n_mels), 259)
        grads, per_frame = gradient_saliency(model, x)
        assert grads.shape == (2, int(cfg.speech.mel.n_mels), 259)
        assert per_frame.shape == (2, 259)
        assert per_frame.max() == pytest.approx(1.0, abs=1e-5)

    def test_payload_aligns_both_curves_to_seconds(self, cfg):
        attention = np.random.rand(64)
        attention /= attention.sum()
        payload = saliency_payload(
            attention, np.random.rand(259), np.random.dirichlet([1] * 8),
            list(cfg.labels.speech_emotions), duration_sec=3.0, true_label="sad",
        )
        assert len(payload["attention_times"]) == 64
        assert len(payload["saliency_times"]) == 259
        assert payload["attention_times"][-1] < 3.0
        assert -1.0 <= payload["attention_saliency_agreement"] <= 1.0

    def test_agreement_is_one_for_identical_curves(self, cfg):
        curve = np.abs(np.sin(np.linspace(0, 6, 64)))
        payload = saliency_payload(
            curve, curve, np.random.dirichlet([1] * 8),
            list(cfg.labels.speech_emotions), duration_sec=3.0,
        )
        assert payload["attention_saliency_agreement"] > 0.95


class TestONNXExport:
    def test_parity_with_pytorch(self, tmp_path):
        pytest.importorskip("onnxruntime")
        torch.manual_seed(0)
        model = NumericMLP(input_dim=10, hidden_dims=(16, 8), n_classes=4, embedding_dim=8).eval()

        class Wrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, features):
                logits, _ = self.inner(features)
                return torch.softmax(logits, dim=-1)

        wrapper = Wrapper(model).eval()
        x = np.random.default_rng(0).normal(size=(16, 10)).astype(np.float32)
        path = export_model(wrapper, torch.from_numpy(x[:1]), tmp_path / "m.onnx",
                            input_name="features", output_name="probabilities",
                            dynamic_batch=True)
        report = verify_parity(wrapper, path, x, "features")
        assert report["verified"]
        assert report["max_abs_diff"] < 1e-4

    def test_mismatch_is_a_hard_error(self, tmp_path):
        """A silently wrong export would make the website misreport results."""
        pytest.importorskip("onnxruntime")
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2).eval()
        x = np.random.default_rng(0).normal(size=(8, 4)).astype(np.float32)
        path = export_model(model, torch.from_numpy(x[:1]), tmp_path / "lin.onnx",
                            input_name="features", dynamic_batch=True)

        from src.data.loaders import DataError

        with torch.no_grad():
            model.weight.add_(5.0)   # make the torch model disagree
        with pytest.raises(DataError, match="does not match"):
            verify_parity(model, path, x, "features")


class TestArtifactWriter:
    def test_placeholders_cover_the_whole_contract(self, cfg, tmp_path):
        overridden = cfg.with_overrides({"paths": {"web_public_artifacts": str(tmp_path)}})
        root = write_placeholders(overridden)
        present = {p.name for p in root.glob("*.json")}
        assert set(REQUIRED_FILES) <= present

    def test_placeholders_are_flagged_as_demo_mode(self, cfg, tmp_path):
        """A placeholder number must never be mistakable for a result."""
        overridden = cfg.with_overrides({"paths": {"web_public_artifacts": str(tmp_path)}})
        root = write_placeholders(overridden)
        for name in ("metrics.json", "roc_curves.json", "calibration.json"):
            payload = json.loads((root / name).read_text())
            assert payload["_meta"]["demo_mode"] is True

    def test_real_artifacts_are_not_demo_mode(self, cfg, tmp_path):
        overridden = cfg.with_overrides({"paths": {"web_artifacts": str(tmp_path)}})
        writer = ArtifactWriter(overridden)
        path = writer.write("metrics.json", {"x": 1})
        assert json.loads(path.read_text())["_meta"]["demo_mode"] is False

    def test_manifest_reports_missing_files(self, cfg, tmp_path):
        overridden = cfg.with_overrides({"paths": {"web_artifacts": str(tmp_path)}})
        writer = ArtifactWriter(overridden)
        writer.write("metrics.json", {"x": 1})
        payload = json.loads(writer.write_manifest().read_text())
        assert not payload["complete"]
        assert "roc_curves.json" in payload["missing"]

    def test_embeddings_3d_is_normalised(self, cfg, tmp_path):
        overridden = cfg.with_overrides({"paths": {"web_artifacts": str(tmp_path)}})
        writer = ArtifactWriter(overridden)
        rng = np.random.default_rng(0)
        payload = writer.build_embeddings_3d(
            rng.normal(size=(120, 32)).astype(np.float32), rng.integers(0, 4, 120),
            list(cfg.labels.stress_classes),
        )
        coordinates = np.array([[p["x"], p["y"], p["z"]] for p in payload["points"]])
        assert np.abs(coordinates).max() == pytest.approx(1.0, abs=1e-3)
        assert payload["n_points"] == 120

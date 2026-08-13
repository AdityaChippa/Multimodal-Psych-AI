"""Tests for stages 05-06 — fusion, calibration, metrics and ablation.

The properties these protect:

* modality attention weights are a genuine distribution (they are the
  explanation the website displays, so they must sum to 1 even when a modality
  is dropped or missing),
* modality dropout never removes every modality from a sample,
* temperature scaling cannot change the predicted class,
* macro-F1 and accuracy diverge under imbalance in the direction that justifies
  using macro-F1 as the headline,
* regression metrics are computed in original units, unclipped,
* bootstrap intervals are reproducible and detect overlap correctly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.config import load_config
from src.evaluation.bootstrap_ci import bootstrap_metric, format_ci, intervals_overlap
from src.evaluation.metrics import (
    calibration_payload, classification_metrics, confusion_matrix_payload,
    pr_curve_payload, regression_metrics, roc_curve_payload,
)
from src.models.fusion import (
    MODALITIES, TemperatureScaler, build_fusion_model, expected_calibration_error,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="fast")


@pytest.fixture
def embeddings(cfg):
    torch.manual_seed(0)
    dims = {k: int(v) for k, v in cfg.fusion.input_dims.to_dict().items()}
    return {name: torch.randn(8, dims[name]) for name in MODALITIES}


class TestFusionModel:
    def test_output_shapes(self, cfg, embeddings):
        model = build_fusion_model(cfg).eval()
        logits, scores, alpha = model(**embeddings, return_alpha=True)
        assert logits.shape == (8, len(cfg.labels.stress_classes))
        assert scores.shape == (8, len(cfg.labels.regression_targets))
        assert alpha.shape == (8, 3)

    def test_alpha_sums_to_one(self, cfg, embeddings):
        """These weights ARE the explanation — they must be a distribution."""
        model = build_fusion_model(cfg).eval()
        _, _, alpha = model(**embeddings, return_alpha=True)
        assert torch.allclose(alpha.sum(dim=1), torch.ones(8), atol=1e-5)
        assert (alpha >= 0).all()

    def test_alpha_sums_to_one_with_a_missing_modality(self, cfg, embeddings):
        """Masking must redistribute, not shrink the fused vector."""
        model = build_fusion_model(cfg).eval()
        _, _, alpha = model(**embeddings, available={"speech": False}, return_alpha=True)
        assert torch.allclose(alpha.sum(dim=1), torch.ones(8), atol=1e-5)
        assert torch.allclose(alpha[:, 1], torch.zeros(8), atol=1e-6)

    def test_alpha_sums_to_one_during_training_dropout(self, cfg, embeddings):
        model = build_fusion_model(cfg).train()
        torch.manual_seed(3)
        _, _, alpha = model(**embeddings, return_alpha=True)
        assert torch.allclose(alpha.sum(dim=1), torch.ones(8), atol=1e-5)

    def test_modality_dropout_never_drops_everything(self, cfg):
        """An all-masked sample carries no signal and only adds gradient noise."""
        model = build_fusion_model(cfg, modality_dropout=0.9).train()
        torch.manual_seed(0)
        for _ in range(20):
            mask = model._build_mask(64, torch.device("cpu"), None)
            assert mask.any(dim=1).all(), "a sample lost every modality"

    def test_dropout_is_inactive_in_eval(self, cfg, embeddings):
        model = build_fusion_model(cfg, modality_dropout=0.9).eval()
        mask = model._build_mask(32, torch.device("cpu"), None)
        assert mask.all()

    def test_single_modality_variant_runs(self, cfg, embeddings):
        model = build_fusion_model(cfg, modalities=("numeric",)).eval()
        logits, scores, alpha = model(numeric=embeddings["numeric"], return_alpha=True)
        assert logits.shape[0] == 8
        assert torch.allclose(alpha.sum(dim=1), torch.ones(8), atol=1e-5)

    def test_concat_variant_reports_uniform_alpha(self, cfg, embeddings):
        model = build_fusion_model(cfg, fusion_type="concat").eval()
        _, _, alpha = model(**embeddings, return_alpha=True)
        assert torch.allclose(alpha, torch.full((8, 3), 1 / 3), atol=1e-5)

    def test_missing_tensor_raises_clearly(self, cfg, embeddings):
        model = build_fusion_model(cfg)
        with pytest.raises(ValueError, match="received no tensor"):
            model(numeric=embeddings["numeric"], speech=embeddings["speech"])

    def test_unknown_fusion_type_rejected(self, cfg):
        with pytest.raises(ValueError, match="Unknown fusion_type"):
            build_fusion_model(cfg, fusion_type="magic")

    def test_predict_returns_everything_the_site_needs(self, cfg, embeddings):
        model = build_fusion_model(cfg).eval()
        out = model.predict(embeddings)
        for key in ("probabilities", "predicted_class", "confidence",
                    "scores_standardised", "modality_weights"):
            assert key in out
        assert np.allclose(out["probabilities"].sum(axis=1), 1.0, atol=1e-5)
        assert np.allclose(out["modality_weights"].sum(axis=1), 1.0, atol=1e-4)


class TestTemperatureScaling:
    def test_cannot_change_the_predicted_class(self):
        """Temperature scaling is monotone — accuracy must be identical."""
        rng = np.random.default_rng(0)
        logits = rng.normal(size=(400, 4)) * 3
        labels = logits.argmax(axis=1)
        labels[:80] = rng.integers(0, 4, 80)
        scaler = TemperatureScaler(max_iter=50).fit(logits, labels)
        before = logits.argmax(axis=1)
        after = (logits / scaler.temperature_).argmax(axis=1)
        assert np.array_equal(before, after)

    def test_reduces_calibration_error_on_overconfident_logits(self):
        rng = np.random.default_rng(1)
        logits = rng.normal(size=(600, 4)) * 6  # deliberately overconfident
        labels = rng.integers(0, 4, 600)
        scaler = TemperatureScaler(max_iter=80).fit(logits, labels)
        assert scaler.temperature_ > 1.0, "an overconfident model needs T > 1"
        assert scaler.ece_after_ <= scaler.ece_before_ + 1e-6

    def test_applies_to_model_buffer(self, cfg):
        model = build_fusion_model(cfg)
        scaler = TemperatureScaler()
        scaler.temperature_ = 2.5
        scaler.apply_to(model)
        assert float(model.temperature) == pytest.approx(2.5)

    def test_ece_is_zero_for_perfect_calibration(self):
        probabilities = np.full((100, 2), 0.5)
        labels = np.array([0, 1] * 50)
        assert expected_calibration_error(probabilities, labels) == pytest.approx(0.0, abs=1e-6)


class TestMetrics:
    @pytest.fixture
    def sample(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 4, 500)
        p = rng.dirichlet([1, 1, 1, 1], 500)
        p[np.arange(500), y] += 1.2
        return y, p / p.sum(axis=1, keepdims=True)

    def test_all_required_classification_metrics_present(self, sample):
        y, p = sample
        m = classification_metrics(y, p, ["a", "b", "c", "d"])
        for key in ("accuracy", "macro_f1", "weighted_f1", "precision_macro",
                    "recall_macro", "roc_auc_ovr_macro", "per_class", "confusion_matrix"):
            assert key in m
        for entry in m["per_class"].values():
            assert {"precision", "recall", "f1", "support"} <= set(entry)

    def test_macro_f1_punishes_ignoring_a_rare_class(self):
        """The reason macro-F1 is the headline metric everywhere."""
        y = np.array([0] * 950 + [1] * 50)
        always_majority = np.zeros((1000, 2))
        always_majority[:, 0] = 1.0
        m = classification_metrics(y, always_majority, ["common", "rare"])
        assert m["accuracy"] > 0.94
        assert m["macro_f1"] < 0.5, "macro-F1 failed to penalise the ignored class"

    def test_all_required_regression_metrics_present(self):
        rng = np.random.default_rng(0)
        actual = rng.uniform(0, 34, (200, 3))
        predicted = actual + rng.normal(0, 3, (200, 3))
        r = regression_metrics(actual, predicted, ["D", "A", "S"])
        for key in ("mae", "mse", "rmse", "r2", "explained_variance"):
            assert key in r["averaged"]
            for target in r["per_target"].values():
                assert key in target

    def test_regression_metrics_are_unclipped(self):
        """Clipping before scoring would hide exactly the errors MAE measures."""
        actual = np.array([[0.0, 0.0, 0.0]])
        predicted = np.array([[-10.0, 0.0, 0.0]])
        r = regression_metrics(actual, predicted, ["D", "A", "S"])
        assert r["per_target"]["D"]["mae"] == pytest.approx(10.0)

    def test_rmse_is_the_root_of_mse(self):
        rng = np.random.default_rng(2)
        actual, predicted = rng.normal(size=(100, 2)), rng.normal(size=(100, 2))
        r = regression_metrics(actual, predicted, ["x", "y"])
        for target in r["per_target"].values():
            assert target["rmse"] == pytest.approx(np.sqrt(target["mse"]), rel=1e-6)

    def test_confusion_matrix_rows_normalise(self, sample):
        y, p = sample
        payload = confusion_matrix_payload(y, p.argmax(axis=1), ["a", "b", "c", "d"])
        for row in payload["normalised"]:
            assert sum(row) == pytest.approx(1.0, abs=1e-6) or sum(row) == 0

    def test_curves_cover_every_present_class(self, sample):
        y, p = sample
        names = ["a", "b", "c", "d"]
        assert len(roc_curve_payload(y, p, names)["per_class"]) == 4
        assert len(pr_curve_payload(y, p, names)["per_class"]) == 4

    def test_curves_are_thinned_for_transport(self):
        rng = np.random.default_rng(3)
        y = rng.integers(0, 2, 5000)
        p = rng.dirichlet([1, 1], 5000)
        curve = roc_curve_payload(y, p, ["a", "b"])["per_class"]["a"]
        assert len(curve["fpr"]) <= 200

    def test_calibration_bins_sum_to_the_sample(self, sample):
        y, p = sample
        payload = calibration_payload(y, p, n_bins=10)
        assert sum(b["count"] for b in payload["bins"]) == len(y)
        assert 0.0 <= payload["ece"] <= 1.0


class TestBootstrap:
    def test_interval_brackets_the_point_estimate(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 400)
        pred = y.copy()
        pred[:60] = 1 - pred[:60]
        result = bootstrap_metric(lambda t, p: (t == p).mean(), y, pred, n_resamples=200)
        assert result["lower"] <= result["point"] <= result["upper"]
        assert result["n_resamples"] > 0

    def test_reproducible_under_the_same_seed(self):
        rng = np.random.default_rng(1)
        y, pred = rng.integers(0, 3, 300), rng.integers(0, 3, 300)
        fn = lambda t, p: (t == p).mean()  # noqa: E731
        a = bootstrap_metric(fn, y, pred, n_resamples=100, seed=7)
        b = bootstrap_metric(fn, y, pred, n_resamples=100, seed=7)
        assert a["lower"] == b["lower"] and a["upper"] == b["upper"]

    def test_stratification_preserves_class_presence(self):
        """Unstratified resampling can drop a rare class and break macro-F1."""
        from sklearn.metrics import f1_score

        y = np.array([0] * 480 + [1] * 20)
        pred = y.copy()
        result = bootstrap_metric(
            lambda t, p: f1_score(t, p, average="macro", zero_division=0),
            y, pred, n_resamples=200, stratify=True,
        )
        assert result["n_skipped"] == 0

    def test_overlap_detection(self):
        a = {"point": 0.7, "lower": 0.65, "upper": 0.75}
        b = {"point": 0.72, "lower": 0.68, "upper": 0.78}
        c = {"point": 0.4, "lower": 0.35, "upper": 0.45}
        assert intervals_overlap(a, b)
        assert not intervals_overlap(a, c)

    def test_format_handles_missing_values(self):
        assert format_ci({"point": float("nan")}) == "n/a"

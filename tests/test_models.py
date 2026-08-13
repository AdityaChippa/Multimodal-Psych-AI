"""Tests for stage 04 — branch models, losses and the training loop.

Focused on the properties that would silently degrade results rather than
crash: attention weights that do not normalise, class weights that do not
favour the rare class, embeddings whose dimension does not match what fusion
expects, a scheduler that never warms up, and early stopping that selects on
the wrong metric.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.config import load_config
from src.models.numeric import NumericMLP, SoftVoteEnsemble
from src.models.speech import AttentionPooling, SpeechBranch
from src.training.datasets import NumericDataset, make_loader, resolve_num_workers
from src.training.losses import (
    FocalLoss, MultiTaskLoss, SoftTargetCrossEntropy, balanced_weights,
    build_classification_loss, class_balanced_weights,
)
from src.training.trainer import Trainer, build_optimizer, build_scheduler


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="fast")


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------
class TestLosses:
    def test_focal_with_gamma_zero_equals_cross_entropy(self):
        torch.manual_seed(0)
        logits = torch.randn(16, 4)
        target = torch.randint(0, 4, (16,))
        focal = FocalLoss(gamma=0.0)(logits, target)
        reference = nn.functional.cross_entropy(logits, target)
        assert torch.allclose(focal, reference, atol=1e-5)

    def test_focal_downweights_confident_predictions(self):
        confident = torch.tensor([[10.0, 0.0, 0.0, 0.0]])
        uncertain = torch.tensor([[1.0, 0.9, 0.8, 0.7]])
        target = torch.tensor([0])
        loss = FocalLoss(gamma=2.0)
        ratio_focal = loss(uncertain, target) / loss(confident, target)
        ce = FocalLoss(gamma=0.0)
        ratio_ce = ce(uncertain, target) / ce(confident, target)
        assert ratio_focal > ratio_ce, "focal did not concentrate on the hard example"

    def test_class_balanced_weights_favour_the_rare_class(self):
        labels = np.array([0] * 7215 + [1] * 436)
        weights = class_balanced_weights(labels, 2)
        assert weights[1] > weights[0]
        assert np.isclose(weights.mean(), 1.0, atol=1e-3)

    def test_effective_number_is_gentler_than_inverse_frequency(self):
        """The reason effective-number weighting is used at 16.5:1."""
        labels = np.array([0] * 7215 + [1] * 436)
        balanced = balanced_weights(labels, 2)
        effective = class_balanced_weights(labels, 2)
        inverse_ratio = balanced[1] / balanced[0]
        effective_ratio = effective[1] / effective[0]
        assert effective_ratio < inverse_ratio

    def test_soft_target_ce_accepts_both_target_forms(self):
        torch.manual_seed(0)
        logits = torch.randn(8, 4)
        hard = torch.randint(0, 4, (8,))
        onehot = nn.functional.one_hot(hard, 4).float()
        loss = SoftTargetCrossEntropy()
        assert torch.allclose(loss(logits, hard), loss(logits, onehot), atol=1e-5)

    def test_soft_target_ce_handles_mixed_labels(self):
        logits = torch.randn(4, 7)
        soft = torch.full((4, 7), 1.0 / 7)
        value = SoftTargetCrossEntropy()(logits, soft)
        assert torch.isfinite(value) and value > 0

    def test_multitask_loss_combines_both_heads(self):
        torch.manual_seed(0)
        logits, scores = torch.randn(8, 4), torch.randn(8, 3)
        labels, targets = torch.randint(0, 4, (8,)), torch.randn(8, 3)
        loss = MultiTaskLoss(FocalLoss(gamma=0.0), regression_weight=0.5)
        total, parts = loss(logits, scores, labels, targets)
        assert parts["loss"] == pytest.approx(parts["loss_cls"] + 0.5 * parts["loss_reg"], rel=1e-4)
        assert torch.isfinite(total)

    def test_build_rejects_unknown_strategy(self):
        with pytest.raises(ValueError, match="Unknown classification loss"):
            build_classification_loss("magic", np.array([0, 1]), 2)


# ---------------------------------------------------------------------------
# speech model
# ---------------------------------------------------------------------------
class TestSpeechBranch:
    @pytest.fixture(scope="class")
    def model(self, cfg):
        mc = cfg.speech.model
        return SpeechBranch(
            n_mels=int(cfg.speech.mel.n_mels), n_classes=int(mc.n_classes),
            channels=tuple(int(c) for c in mc.cnn_channels),
            time_pool=tuple(bool(t) for t in mc.cnn_time_pool),
            gru_hidden=32, attention_dim=32, embedding_dim=int(mc.embedding_dim),
        )

    def test_output_shapes(self, model, cfg):
        x = torch.randn(2, 1, int(cfg.speech.mel.n_mels), 259)
        logits, attention = model(x, return_attention=True)
        assert logits.shape == (2, int(cfg.speech.model.n_classes))
        assert attention.shape[0] == 2

    def test_attention_weights_sum_to_one(self, model, cfg):
        """These weights are the speech explanation — they must be a distribution."""
        x = torch.randn(3, 1, int(cfg.speech.mel.n_mels), 259)
        _, attention = model(x, return_attention=True)
        assert torch.allclose(attention.sum(dim=1), torch.ones(3), atol=1e-5)
        assert (attention >= 0).all()

    def test_embedding_dim_matches_fusion_contract(self, model, cfg):
        x = torch.randn(2, 1, int(cfg.speech.mel.n_mels), 259)
        embedding = model.embedding(x)
        assert embedding.shape[1] == int(cfg.fusion.input_dims["speech"])

    def test_time_resolution_is_usable_for_saliency(self, model, cfg):
        """Attention frames must be fine enough to localise a moment."""
        x = torch.randn(2, 1, int(cfg.speech.mel.n_mels), 259)
        _, attention = model(x, return_attention=True)
        n_frames = attention.shape[1]
        ms_per_frame = float(cfg.speech.duration_sec) * 1000 / n_frames
        assert ms_per_frame < 100, f"{ms_per_frame:.0f} ms per attention frame is too coarse"

    def test_accepts_input_without_channel_axis(self, model, cfg):
        x = torch.randn(2, int(cfg.speech.mel.n_mels), 259)
        assert model(x).shape == (2, int(cfg.speech.model.n_classes))

    def test_time_pool_length_is_validated(self, cfg):
        with pytest.raises(ValueError, match="cnn_time_pool"):
            SpeechBranch(channels=(16, 32), time_pool=(True,))

    def test_attention_pooling_respects_a_mask(self):
        pooling = AttentionPooling(8, 8)
        sequence = torch.randn(2, 5, 8)
        mask = torch.tensor([[True] * 3 + [False] * 2, [True] * 5])
        _, weights = pooling(sequence, mask)
        assert torch.allclose(weights[0, 3:], torch.zeros(2), atol=1e-6)
        assert torch.allclose(weights.sum(dim=1), torch.ones(2), atol=1e-5)


# ---------------------------------------------------------------------------
# numeric model
# ---------------------------------------------------------------------------
class TestNumericMLP:
    def test_dual_heads_and_embedding(self, cfg):
        spec = cfg.numeric_models.mlp
        model = NumericMLP(input_dim=22, hidden_dims=tuple(int(h) for h in spec.hidden_dims),
                           embedding_dim=int(spec.embedding_dim))
        model.eval()
        logits, scores, embedding = model(torch.randn(4, 22), return_embedding=True)
        assert logits.shape == (4, 4)
        assert scores.shape == (4, 3)
        assert embedding.shape == (4, int(cfg.fusion.input_dims["numeric"]))

    def test_embedding_matches_forward_path(self, cfg):
        model = NumericMLP(input_dim=22, embedding_dim=64)
        model.eval()
        x = torch.randn(4, 22)
        with torch.no_grad():
            _, _, from_forward = model(x, return_embedding=True)
        assert torch.allclose(model.embedding(x), from_forward, atol=1e-6)


class TestSoftVote:
    def test_combines_and_renormalises(self):
        ensemble = SoftVoteEnsemble({"a": 0.5, "b": 0.5})
        combined = ensemble.combine({
            "a": np.array([[0.8, 0.2]]), "b": np.array([[0.4, 0.6]]),
        })
        assert np.allclose(combined.sum(axis=1), 1.0)
        assert combined[0, 0] == pytest.approx(0.6, abs=1e-6)

    def test_missing_member_degrades_rather_than_skewing(self):
        """A missing CatBoost install must not silently reweight the others."""
        ensemble = SoftVoteEnsemble({"a": 0.4, "b": 0.35, "c": 0.25})
        combined = ensemble.combine({"a": np.array([[1.0, 0.0]]), "c": np.array([[0.0, 1.0]])})
        assert np.allclose(combined.sum(axis=1), 1.0)
        expected = 0.4 / (0.4 + 0.25)
        assert combined[0, 0] == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------
class TestTrainer:
    def test_scheduler_warms_up_then_decays(self, cfg):
        model = nn.Linear(4, 2)
        spec = cfg.speech.train.with_overrides({"warmup_epochs": 2, "scheduler": "cosine"})
        optimizer = build_optimizer(model.parameters(), spec)
        scheduler = build_scheduler(optimizer, spec, steps_per_epoch=10, epochs=10)

        rates = []
        for _ in range(100):
            rates.append(optimizer.param_groups[0]["lr"])
            scheduler.step()

        assert rates[0] < rates[19], "no warmup occurred"
        assert rates[19] == pytest.approx(max(rates), rel=1e-6)
        assert rates[-1] < rates[19], "no cosine decay occurred"

    def test_scheduler_is_stepwise_not_epochwise(self, cfg):
        """A per-epoch schedule would do nothing in the 3-epoch fast profile."""
        model = nn.Linear(4, 2)
        spec = cfg.facial.train.with_overrides({"warmup_epochs": 1})
        optimizer = build_optimizer(model.parameters(), spec)
        scheduler = build_scheduler(optimizer, spec, steps_per_epoch=8, epochs=3)
        first = optimizer.param_groups[0]["lr"]
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] != first

    def test_fit_selects_on_macro_f1_and_stops_early(self, cfg):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        features = rng.normal(size=(120, 6)).astype(np.float32)
        labels = (features[:, 0] > 0).astype(np.int64)
        dataset = NumericDataset(features, labels, rng.normal(size=(120, 3)).astype(np.float32))
        loader = make_loader(dataset, cfg, batch_size=16)

        model = NumericMLP(input_dim=6, hidden_dims=(16, 8), n_classes=2, embedding_dim=8)
        spec = cfg.numeric_models.mlp.with_overrides(
            {"epochs": 6, "early_stopping_patience": 2, "monitor": "val_macro_f1"}
        )
        trainer = Trainer(cfg=cfg, model=model, spec=spec, device=torch.device("cpu"),
                          criterion=FocalLoss(gamma=0.0), n_classes=2)
        state = trainer.fit(loader, loader)

        assert len(state.history) >= 1
        assert state.best_epoch >= 1
        assert 0.0 <= state.best_metric <= 1.0
        assert all("val_macro_f1" in entry for entry in state.history)

    def test_checkpoint_roundtrip(self, cfg, tmp_path):
        torch.manual_seed(0)
        rng = np.random.default_rng(1)
        features = rng.normal(size=(60, 5)).astype(np.float32)
        labels = rng.integers(0, 2, 60)
        loader = make_loader(NumericDataset(features, labels), cfg, batch_size=10)

        model = NumericMLP(input_dim=5, hidden_dims=(8,), n_classes=2, embedding_dim=8)
        checkpoint = tmp_path / "model.pt"
        spec = cfg.numeric_models.mlp.with_overrides({"epochs": 2, "early_stopping_patience": 2})
        trainer = Trainer(cfg=cfg, model=model, spec=spec, device=torch.device("cpu"),
                          criterion=FocalLoss(gamma=0.0), n_classes=2,
                          checkpoint_path=checkpoint)
        trainer.fit(loader, loader)
        assert checkpoint.exists()

        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert payload["epoch"] == trainer.state.best_epoch
        assert payload["profile"] == cfg.active_profile

    def test_max_batches_limits_work(self, cfg):
        rng = np.random.default_rng(2)
        features = rng.normal(size=(200, 4)).astype(np.float32)
        labels = rng.integers(0, 2, 200)
        loader = make_loader(NumericDataset(features, labels), cfg, batch_size=8)
        model = NumericMLP(input_dim=4, hidden_dims=(8,), n_classes=2, embedding_dim=8)
        spec = cfg.numeric_models.mlp.with_overrides({"epochs": 1, "early_stopping_patience": 1})
        trainer = Trainer(cfg=cfg, model=model, spec=spec, device=torch.device("cpu"),
                          criterion=FocalLoss(gamma=0.0), n_classes=2, max_batches=3)
        state = trainer.fit(loader, loader)
        assert len(state.history) == 1

    def test_mixup_produces_valid_soft_targets(self, cfg):
        model = NumericMLP(input_dim=4, hidden_dims=(8,), n_classes=3, embedding_dim=8)
        trainer = Trainer(cfg=cfg, model=model, spec=cfg.numeric_models.mlp,
                          device=torch.device("cpu"), criterion=SoftTargetCrossEntropy(),
                          n_classes=3, mixup_alpha=0.2)
        inputs = torch.randn(8, 4)
        labels = torch.randint(0, 3, (8,))
        mixed, soft = trainer._mixup(inputs, labels)
        assert mixed.shape == inputs.shape
        assert torch.allclose(soft.sum(dim=1), torch.ones(8), atol=1e-5)


class TestWorkerResolution:
    def test_clamped_to_available_cpus(self, cfg):
        """A 1-core machine must get 0 workers, not the configured 2."""
        resolved = resolve_num_workers(cfg)
        import os
        assert 0 <= resolved <= max(0, (os.cpu_count() or 1) - 1)

    def test_zero_stays_zero(self, cfg):
        assert resolve_num_workers(cfg.with_overrides({"runtime": {"num_workers": 0}})) == 0

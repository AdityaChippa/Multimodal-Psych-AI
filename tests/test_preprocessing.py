"""Tests for stage 02 — preprocessing.

These test the properties that make the downstream numbers trustworthy, not
just that the functions run:

* the numeric preprocessor fits on train only and is exactly reproducible from
  saved state (so live inference on the website matches training),
* the three severity scores can never appear as classifier inputs,
* every speech augmentation preserves length and leaves the signal changed,
* SpecAugment masks with the spectrogram minimum, not zero,
* facial augmentation is deterministic under a fixed seed,
* cache keys change when the config or the inputs change.

Run with ``pytest -q`` from the repository root.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.cache import build_cache_key, cache_is_valid, get_or_build_array
from src.data.loaders import (
    DataError, normalize_stress_label, parse_ravdess_filename,
)
from src.preprocessing.facial import (
    FacialPreprocessor, cutout, horizontal_flip, mixup_batch,
    random_resized_crop, random_rotation,
)
from src.preprocessing.numeric import ENGINEERED_FEATURES, NumericPreprocessor
from src.preprocessing.speech import (
    SpeechPreprocessor, add_gaussian_noise, augment_waveform, classical_feature_names,
    classical_feature_vector, fix_length, log_mel_spectrogram, spec_augment,
    speed_perturb, time_shift,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="fast")


@pytest.fixture(scope="module")
def numeric_frame(cfg):
    """A synthetic table with the exact declared schema."""
    rng = np.random.default_rng(0)
    n = 400
    data = {c: rng.normal(50, 10, n) for c in cfg.numeric.base_features}
    data["Sleep_Quality"] = rng.integers(1, 6, n).astype(float)
    data["Social_Engagement"] = rng.integers(1, 6, n).astype(float)
    data["Heart_Rate_BPM"] = rng.normal(75, 12, n)
    data["Depression_Score"] = rng.integers(0, 35, n).astype(float)
    data["Anxiety_Score"] = rng.integers(0, 25, n).astype(float)
    data["Stress_Score"] = rng.integers(0, 40, n).astype(float)
    data["Mental_Health_Status"] = rng.choice(list(cfg.labels.stress_classes), n)
    frame = pd.DataFrame(data)
    frame.loc[[3, 17, 91], "Typing_Speed_WPM"] = np.nan  # exercise imputation
    return frame


# ---------------------------------------------------------------------------
# loaders
# ---------------------------------------------------------------------------
class TestLoaders:
    def test_normalize_stress_label_accepts_spellings(self):
        for raw in ("Mild_Stress", "Mild Stress", "mild-stress", "  MILD STRESS "):
            assert normalize_stress_label(raw) == "Mild_Stress"

    def test_normalize_stress_label_rejects_unknown(self):
        with pytest.raises(DataError, match="Unrecognised"):
            normalize_stress_label("Extreme_Stress")

    def test_parse_ravdess_filename(self):
        fields = parse_ravdess_filename("03-01-06-01-02-01-12.wav")
        assert fields == {
            "modality": 3, "vocal_channel": 1, "emotion_code": 6, "intensity": 1,
            "statement": 2, "repetition": 1, "actor": 12, "sex": "female",
        }

    def test_parse_ravdess_actor_sex_parity(self):
        assert parse_ravdess_filename("03-01-01-01-01-01-11.wav")["sex"] == "male"
        assert parse_ravdess_filename("03-01-01-01-01-01-24.wav")["sex"] == "female"

    def test_parse_ravdess_rejects_malformed(self):
        for bad in ("notafile.wav", "03-01-06-01-02-01.wav", "03-01-99-01-02-01-12.wav"):
            with pytest.raises(DataError):
                parse_ravdess_filename(bad)

    def test_mapping_tables_disagree_as_specified(self, cfg):
        """The contradiction in issue 3.4 must survive into the config."""
        assert cfg.mappings.speech_to_stress["angry"] == "Moderate_Stress"
        assert cfg.mappings.facial_to_stress["Angry"] == "Severe_Stress"
        assert cfg.mappings.speech_to_stress["disgust"] == "Severe_Stress"
        assert cfg.mappings.facial_to_stress["Disgust"] == "Moderate_Stress"

    def test_every_emotion_is_mapped(self, cfg):
        assert set(cfg.mappings.speech_to_stress) == set(cfg.labels.speech_emotions)
        assert set(cfg.mappings.facial_to_stress) == set(cfg.labels.facial_emotions)


# ---------------------------------------------------------------------------
# numeric
# ---------------------------------------------------------------------------
class TestNumericPreprocessor:
    def test_transform_shapes_and_finiteness(self, cfg, numeric_frame):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        x_tree, x_scaled = pre.transform(numeric_frame)
        expected_cols = len(cfg.numeric.base_features) + len(ENGINEERED_FEATURES)
        assert x_tree.shape == (len(numeric_frame), expected_cols)
        assert x_scaled.shape == x_tree.shape
        assert x_tree.dtype == np.float32
        assert np.isfinite(x_tree).all(), "imputation/engineering left non-finite values"
        assert np.isfinite(x_scaled).all()

    def test_engineered_features_present(self, cfg, numeric_frame):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        for name in ENGINEERED_FEATURES:
            assert name in pre.feature_names

    def test_scaled_features_are_standardised_on_train(self, cfg, numeric_frame):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        _, x_scaled = pre.transform(numeric_frame)
        assert np.allclose(x_scaled.mean(axis=0), 0, atol=1e-4)
        assert np.allclose(x_scaled.std(axis=0), 1, atol=1e-3)

    def test_statistics_come_from_train_only(self, cfg, numeric_frame):
        """Test-split values must not move the fitted statistics."""
        train = numeric_frame.iloc[:200]
        test_a = numeric_frame.iloc[200:]
        test_b = test_a.copy()
        test_b["Heart_Rate_BPM"] = test_b["Heart_Rate_BPM"] + 1000.0

        pre = NumericPreprocessor(cfg).fit(train)
        mean_before = dict(pre.scale_mean_)
        pre.transform(test_b)
        assert pre.scale_mean_ == mean_before, "transform() mutated fitted state"

        # Fitting on train only means the shifted test rows land far from 0.
        _, scaled = pre.transform(test_b)
        column = pre.feature_names.index("Heart_Rate_BPM")
        assert abs(scaled[:, column].mean()) > 10

    def test_severity_scores_excluded_from_classifier_features(self, cfg, numeric_frame):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        for score in cfg.labels.regression_targets:
            assert score not in pre.classifier_features

    def test_severity_scores_excluded_even_if_injected(self, cfg, numeric_frame):
        """Adding a score to the feature list must not defeat the exclusion."""
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        pre.feature_names = pre.feature_names + ["Depression_Score"]
        assert "Depression_Score" not in pre.classifier_features

    def test_label_encoding_roundtrip(self, cfg, numeric_frame):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        encoded = pre.encode_labels(numeric_frame)
        assert encoded.dtype == np.int64
        assert set(np.unique(encoded)) <= set(range(4))
        decoded = pre.decode_labels(encoded)
        assert list(decoded) == list(numeric_frame["Mental_Health_Status"])

    def test_target_standardisation_roundtrip(self, cfg, numeric_frame):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        y = pre.regression_targets(numeric_frame)
        restored = pre.inverse_standardize_targets(pre.standardize_targets(y))
        assert np.allclose(y, restored, atol=1e-3)

    def test_clip_to_declared_range(self, cfg, numeric_frame):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        clipped = pre.clip_to_declared_range(np.array([[-5.0, 100.0, 20.0]], dtype=np.float32))
        assert clipped[0, 0] == 0.0      # Depression floor
        assert clipped[0, 1] == 24.0     # Anxiety ceiling
        assert clipped[0, 2] == 20.0     # unchanged

    def test_save_load_reproduces_transform(self, cfg, numeric_frame, tmp_path):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        expected, expected_scaled = pre.transform(numeric_frame)
        path = pre.save(tmp_path / "preprocessor.json")

        restored = NumericPreprocessor.load(cfg, path)
        actual, actual_scaled = restored.transform(numeric_frame)
        assert np.allclose(expected, actual)
        assert np.allclose(expected_scaled, actual_scaled)

    def test_transform_single_matches_batch(self, cfg, numeric_frame):
        """The website's slider path must equal the training path exactly."""
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        batch, batch_scaled = pre.transform(numeric_frame.iloc[[5]])
        row = {c: float(numeric_frame.iloc[5][c]) for c in cfg.numeric.base_features}
        single, single_scaled = pre.transform_single(row)
        assert np.allclose(batch, single, atol=1e-5)
        assert np.allclose(batch_scaled, single_scaled, atol=1e-5)

    def test_unfitted_transform_raises(self, cfg, numeric_frame):
        with pytest.raises(DataError, match="not fitted"):
            NumericPreprocessor(cfg).transform(numeric_frame)

    def test_class_weights_favour_rare_classes(self, cfg, numeric_frame):
        pre = NumericPreprocessor(cfg).fit(numeric_frame)
        y = np.array([0] * 90 + [1] * 6 + [2] * 3 + [3] * 1)
        weights = pre.class_weights(y)
        assert weights[3] > weights[2] > weights[1] > weights[0]

    def test_constant_column_does_not_produce_nan(self, cfg, numeric_frame):
        frame = numeric_frame.copy()
        frame["GSR_Level"] = 7.0
        pre = NumericPreprocessor(cfg).fit(frame)
        _, scaled = pre.transform(frame)
        assert np.isfinite(scaled).all()


# ---------------------------------------------------------------------------
# speech
# ---------------------------------------------------------------------------
@pytest.fixture
def waveform(cfg):
    sr = int(cfg.speech.sample_rate)
    n = int(sr * float(cfg.speech.duration_sec))
    t = np.linspace(0, float(cfg.speech.duration_sec), n, endpoint=False)
    return (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class TestSpeechPreprocessing:
    def test_fix_length_pads_and_crops(self):
        assert fix_length(np.ones(100, dtype=np.float32), 200).shape == (200,)
        assert fix_length(np.ones(300, dtype=np.float32), 200).shape == (200,)
        padded = fix_length(np.ones(100, dtype=np.float32), 200)
        assert padded[0] == 0.0 and padded[100] == 1.0  # centre-padded

    def test_mel_shape_matches_declared(self, cfg, waveform):
        pre = SpeechPreprocessor(cfg)
        spec = log_mel_spectrogram(waveform, cfg)
        assert spec.shape == pre.mel_shape
        assert spec.dtype == np.float32

    def test_classical_vector_matches_names(self, cfg, waveform):
        vector = classical_feature_vector(waveform, cfg)
        assert vector.shape == (len(classical_feature_names(cfg)),)
        assert np.isfinite(vector).all()

    @pytest.mark.parametrize("fn,kwargs", [
        (add_gaussian_noise, {"snr_db_range": (15, 30)}),
        (time_shift, {"max_fraction": 0.2}),
        (speed_perturb, {"speed_range": (0.9, 0.95)}),
    ])
    def test_augmentations_preserve_length_and_change_signal(self, waveform, fn, kwargs):
        rng = np.random.default_rng(0)
        out = fn(waveform, rng, **kwargs)
        assert out.shape == waveform.shape
        assert out.dtype == np.float32
        assert not np.allclose(out, waveform), f"{fn.__name__} was a no-op"

    def test_augment_waveform_is_seed_reproducible(self, cfg, waveform):
        a = augment_waveform(waveform, np.random.default_rng(7), cfg)
        b = augment_waveform(waveform, np.random.default_rng(7), cfg)
        assert np.allclose(a, b)
        assert a.shape == waveform.shape

    def test_spec_augment_masks_with_minimum_not_zero(self, cfg, waveform):
        """Zero is the LOUDEST value in a dB spectrogram; masking must not brighten."""
        spec = log_mel_spectrogram(waveform, cfg)
        forced = cfg.with_overrides({"speech": {"augment": {"specaugment": {
            "enabled": True, "n_freq_masks": 2, "freq_mask_param": 16,
            "n_time_masks": 2, "time_mask_param": 24}}}})
        masked = spec_augment(spec, np.random.default_rng(0), forced)
        assert masked.shape == spec.shape
        assert masked.max() <= spec.max() + 1e-5
        assert masked.min() >= spec.min() - 1e-5
        assert not np.allclose(masked, spec)

    def test_spec_augment_disabled_is_identity(self, cfg, waveform):
        spec = log_mel_spectrogram(waveform, cfg)
        off = cfg.with_overrides({"speech": {"augment": {"specaugment": {"enabled": False}}}})
        assert np.allclose(spec_augment(spec, np.random.default_rng(0), off), spec)

    def test_eval_path_is_deterministic(self, cfg, waveform):
        pre = SpeechPreprocessor(cfg)
        pre.mel_mean_, pre.mel_std_, pre.fitted_ = -50.0, 8.0, True
        a = pre.to_model_input(waveform, train=False)
        b = pre.to_model_input(waveform, train=False)
        assert np.allclose(a, b), "inference transform must not be stochastic"
        assert a.shape == (1, *pre.mel_shape)

    def test_train_path_differs_from_eval(self, cfg, waveform):
        forced = cfg.with_overrides({"speech": {"augment": {"enabled": True, "prob": 1.0}}})
        pre = SpeechPreprocessor(forced)
        pre.mel_mean_, pre.mel_std_, pre.fitted_ = -50.0, 8.0, True
        train = pre.to_model_input(waveform, train=True, rng=np.random.default_rng(1))
        evaluation = pre.to_model_input(waveform, train=False)
        assert train.shape == evaluation.shape
        assert not np.allclose(train, evaluation)

    def test_silent_clip_does_not_produce_nan(self, cfg):
        pre = SpeechPreprocessor(cfg)
        pre.mel_mean_, pre.mel_std_, pre.fitted_ = -50.0, 8.0, True
        silence = np.zeros(pre.target_length, dtype=np.float32)
        assert np.isfinite(pre.to_model_input(silence, train=False)).all()

    def test_actor_split_is_speaker_independent(self, cfg):
        train = set(cfg.speech.split.train_actors)
        val = set(cfg.speech.split.val_actors)
        test = set(cfg.speech.split.test_actors)
        assert not (train & val) and not (train & test) and not (val & test)
        assert train | val | test == set(range(1, 25))


# ---------------------------------------------------------------------------
# facial
# ---------------------------------------------------------------------------
@pytest.fixture
def image_u8():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (48, 48), dtype=np.uint8)


class TestFacialPreprocessing:
    def test_model_input_shape_and_normalisation(self, cfg, image_u8):
        pre = FacialPreprocessor(cfg)
        out = pre.to_model_input(image_u8, train=False)
        assert out.shape == pre.input_shape
        assert out.dtype == np.float32
        assert np.isfinite(out).all()

    def test_channels_are_replicated_identically(self, cfg, image_u8):
        """Grayscale replicated to 3 channels differs only by ImageNet stats."""
        pre = FacialPreprocessor(cfg)
        out = pre.to_model_input(image_u8, train=False)
        mean = np.asarray(cfg.facial.normalize_mean, dtype=np.float32)
        std = np.asarray(cfg.facial.normalize_std, dtype=np.float32)
        restored = [out[c] * std[c] + mean[c] for c in range(3)]
        assert np.allclose(restored[0], restored[1], atol=1e-5)
        assert np.allclose(restored[1], restored[2], atol=1e-5)

    def test_augmentation_is_seed_reproducible(self, cfg, image_u8):
        pre = FacialPreprocessor(cfg)
        a = pre.to_model_input(image_u8, train=True, rng=np.random.default_rng(3))
        b = pre.to_model_input(image_u8, train=True, rng=np.random.default_rng(3))
        assert np.allclose(a, b)

    def test_augmentation_actually_augments(self, cfg, image_u8):
        pre = FacialPreprocessor(cfg)
        train = pre.to_model_input(image_u8, train=True, rng=np.random.default_rng(5))
        evaluation = pre.to_model_input(image_u8, train=False)
        assert not np.allclose(train, evaluation)

    def test_eval_path_is_deterministic(self, cfg, image_u8):
        pre = FacialPreprocessor(cfg)
        assert np.allclose(
            pre.to_model_input(image_u8, train=False),
            pre.to_model_input(image_u8, train=False),
        )

    def test_random_resized_crop_output_size(self, cfg, image_u8):
        image = image_u8.astype(np.float32) / 255.0
        out = random_resized_crop(image, np.random.default_rng(0), 112, scale=(0.8, 1.0))
        assert out.shape == (112, 112)

    def test_rotation_preserves_shape_and_avoids_black_corners(self, image_u8):
        image = image_u8.astype(np.float32) / 255.0
        out = random_rotation(image, np.random.default_rng(1), 15.0)
        assert out.shape == image.shape
        corners = [out[0, 0], out[0, -1], out[-1, 0], out[-1, -1]]
        assert not all(c == 0.0 for c in corners), "border reflection failed"

    def test_cutout_fills_with_mean_not_zero(self, image_u8):
        image = np.full((48, 48), 0.6, dtype=np.float32)
        out = cutout(image, np.random.default_rng(0), n_holes=1, length=24)
        assert np.allclose(out, 0.6), "constant image must survive a mean-filled hole"

    def test_horizontal_flip_is_an_involution(self, image_u8):
        assert np.array_equal(horizontal_flip(horizontal_flip(image_u8)), image_u8)

    def test_mixup_produces_convex_combination(self):
        rng = np.random.default_rng(0)
        images = rng.random((8, 3, 16, 16)).astype(np.float32)
        labels = np.eye(7, dtype=np.float32)[rng.integers(0, 7, 8)]
        mixed_x, mixed_y, lam = mixup_batch(images, labels, rng, alpha=0.2)
        assert mixed_x.shape == images.shape
        assert 0.5 <= lam <= 1.0
        assert np.allclose(mixed_y.sum(axis=1), 1.0, atol=1e-5)

    def test_mixup_alpha_zero_is_identity(self):
        rng = np.random.default_rng(0)
        images = rng.random((4, 3, 8, 8)).astype(np.float32)
        labels = np.eye(7, dtype=np.float32)[:4]
        mixed_x, mixed_y, lam = mixup_batch(images, labels, rng, alpha=0.0)
        assert lam == 1.0 and np.allclose(mixed_x, images) and np.allclose(mixed_y, labels)

    def test_tta_returns_flip_variant(self, cfg, image_u8):
        variants = FacialPreprocessor(cfg).tta_variants(image_u8)
        assert len(variants) == 2
        assert not np.allclose(variants[0], variants[1])

    def test_sampler_weights_equalise_classes(self, cfg):
        pre = FacialPreprocessor(cfg)
        labels = np.array([0] * 7215 + [1] * 436)
        weights = pre.sampler_weights(labels, n_classes=2)
        assert np.isclose(weights[labels == 0].sum(), weights[labels == 1].sum())

    def test_effective_number_weights_favour_rare_class(self, cfg):
        pre = FacialPreprocessor(cfg)
        labels = np.array([0] * 7215 + [1] * 436)
        weights = pre.effective_number_weights(labels, n_classes=2)
        assert weights[1] > weights[0]
        assert np.isclose(weights.mean(), 1.0, atol=1e-3)

    def test_denormalize_returns_displayable_image(self, cfg, image_u8):
        pre = FacialPreprocessor(cfg)
        tensor = pre.to_model_input(image_u8, train=False)
        shown = pre.denormalize(tensor)
        assert shown.ndim == 2
        assert 0.0 <= shown.min() and shown.max() <= 1.0


# ---------------------------------------------------------------------------
# cache
# ---------------------------------------------------------------------------
class TestCache:
    def test_key_changes_with_config(self, cfg):
        other = cfg.with_overrides({"speech": {"mel": {"n_mels": 64}}})
        assert build_cache_key(cfg, ("speech",)) != build_cache_key(other, ("speech",))

    def test_key_stable_for_unrelated_change(self, cfg):
        other = cfg.with_overrides({"facial": {"train": {"epochs": 99}}})
        assert build_cache_key(cfg, ("speech",)) == build_cache_key(other, ("speech",))

    def test_key_changes_with_inputs(self, cfg, tmp_path):
        a = tmp_path / "a.txt"; a.write_text("x")
        b = tmp_path / "b.txt"; b.write_text("much longer content here")
        assert build_cache_key(cfg, ("speech",), [a]) != build_cache_key(cfg, ("speech",), [a, b])

    def test_roundtrip_and_invalidation(self, cfg, tmp_path):
        target = tmp_path / "array.npy"
        calls = {"n": 0}

        def build():
            calls["n"] += 1
            return np.arange(12, dtype=np.float32).reshape(3, 4)

        first = get_or_build_array(target, "key-1", build, mmap=False)
        second = get_or_build_array(target, "key-1", build, mmap=False)
        assert calls["n"] == 1, "second call should have hit the cache"
        assert np.array_equal(np.asarray(first), np.asarray(second))
        assert cache_is_valid(target, "key-1")

        get_or_build_array(target, "key-2", build, mmap=False)
        assert calls["n"] == 2, "changed key should have forced a rebuild"

    def test_force_bypasses_cache(self, cfg, tmp_path):
        target = tmp_path / "forced.npy"
        calls = {"n": 0}

        def build():
            calls["n"] += 1
            return np.zeros(3, dtype=np.float32)

        get_or_build_array(target, "k", build, mmap=False)
        get_or_build_array(target, "k", build, force=True, mmap=False)
        assert calls["n"] == 2

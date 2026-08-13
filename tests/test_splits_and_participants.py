"""Tests for stage 03 — splits and data integrity.

These target the failure modes that would silently inflate every reported
metric rather than crash:

* a speaker appearing in both the train and test speech splits,
* a modality sample crossing a split boundary inside a virtual participant,
* the control set accidentally being label-conditioned after all,
* the leakage probe missing a diagonal banding rule,
* split assignment changing between runs.

Run with ``pytest -q`` from the repository root.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.leakage import run_leakage_analysis
from src.data.loaders import DataError
from src.data.mapping_sensitivity import compare_mappings
from src.data.splits import (
    ModalitySplits, SplitSet, assert_disjoint, assert_speaker_independence,
    build_splits, split_facial, split_numeric, split_speech,
)
from src.data.virtual_participants import (
    VirtualParticipantBuilder, assert_no_cross_split_contamination,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="fast")


@pytest.fixture(scope="module")
def manifests(cfg):
    """Synthetic manifests with the exact schema the real loaders produce."""
    rng = np.random.default_rng(0)
    classes = list(cfg.labels.stress_classes)

    # numeric: 800 rows, all four classes present
    n = 800
    numeric = pd.DataFrame({
        "row_id": np.arange(n),
        cfg.numeric.target_categorical: rng.choice(classes, n, p=[0.25, 0.3, 0.3, 0.15]),
    })
    for column in cfg.numeric.base_features:
        numeric[column] = rng.normal(50, 10, n)
    # A label that IS a banding of a weighted SUM — the diagonal case a shallow
    # axis-aligned tree cannot recover.
    depression = rng.uniform(0, 34, n)
    anxiety = rng.uniform(0, 24, n)
    stress = rng.uniform(0, 39, n)
    composite = depression / 34 + anxiety / 24 + stress / 39
    numeric["Depression_Score"] = depression
    numeric["Anxiety_Score"] = anxiety
    numeric["Stress_Score"] = stress
    numeric[cfg.numeric.target_categorical] = pd.cut(
        composite, [-1, 0.9, 1.35, 1.85, 9], labels=classes
    ).astype(str)

    # speech: all 24 actors x 8 emotions x 5 clips
    speech_emotions = list(cfg.labels.speech_emotions)
    speech_map = dict(cfg.mappings.speech_to_stress.to_dict())
    rows = []
    for actor in range(1, 25):
        for emotion in speech_emotions:
            for _ in range(5):
                rows.append({
                    "actor": actor, "emotion": emotion,
                    "stress_label": speech_map[emotion],
                    "sex": "male" if actor % 2 else "female",
                })
    speech = pd.DataFrame(rows)
    speech.insert(0, "index", np.arange(len(speech)))

    # facial: 7 emotions with a deliberate imbalance
    facial_emotions = list(cfg.labels.facial_emotions)
    facial_map = dict(cfg.mappings.facial_to_stress.to_dict())
    counts = {"Angry": 120, "Disgust": 20, "Fear": 130, "Happy": 220,
              "Sad": 150, "Surprise": 100, "Neutral": 160}
    rows = []
    for emotion in facial_emotions:
        for _ in range(counts[emotion]):
            rows.append({
                "emotion": emotion, "emotion_index": facial_emotions.index(emotion),
                "stress_label": facial_map[emotion],
            })
    facial = pd.DataFrame(rows)
    facial.insert(0, "index", np.arange(len(facial)))

    return {"numeric": numeric, "speech": speech, "facial": facial}


@pytest.fixture(scope="module")
def splits(cfg, manifests):
    return build_splits(cfg, manifests)


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------
class TestSplits:
    def test_all_modalities_are_disjoint(self, splits):
        for modality in ("numeric", "speech", "facial"):
            assert_disjoint(splits[modality], modality)

    def test_splits_cover_every_sample(self, splits, manifests):
        for modality in ("numeric", "speech"):
            assert splits[modality].total == len(manifests[modality])

    def test_numeric_proportions(self, cfg, splits, manifests):
        sizes = splits["numeric"].sizes
        total = len(manifests["numeric"])
        assert abs(sizes["train"] / total - float(cfg.numeric.split.train)) < 0.02
        assert abs(sizes["val"] / total - float(cfg.numeric.split.val)) < 0.02
        assert abs(sizes["test"] / total - float(cfg.numeric.split.test)) < 0.02

    def test_numeric_stratification_preserves_class_shares(self, cfg, splits, manifests):
        target = cfg.numeric.target_categorical
        overall = manifests["numeric"][target].value_counts(normalize=True)
        for name in ("train", "val", "test"):
            part = manifests["numeric"].iloc[splits["numeric"][name]][target]
            share = part.value_counts(normalize=True)
            for cls in overall.index:
                assert abs(share.get(cls, 0) - overall[cls]) < 0.05

    def test_speech_split_is_speaker_independent(self, splits, manifests):
        """The single most important assertion in the project."""
        actors = assert_speaker_independence(manifests["speech"], splits["speech"])
        assert set(actors["train"]) == set(range(1, 19))
        assert set(actors["val"]) == {19, 20, 21}
        assert set(actors["test"]) == {22, 23, 24}

    def test_speech_split_rejects_a_random_strategy(self, cfg, manifests):
        rigged = cfg.with_overrides({"speech": {"split": {"strategy": "random"}}})
        with pytest.raises(DataError, match="group_by_actor"):
            split_speech(rigged, manifests["speech"])

    def test_speaker_leakage_is_detected(self, manifests):
        """A deliberately leaky split must be caught, not tolerated."""
        speech = manifests["speech"]
        leaky = SplitSet(
            train=speech.index[speech["actor"] <= 20].to_numpy(),
            val=speech.index[speech["actor"] == 20].to_numpy(),   # actor 20 in both
            test=speech.index[speech["actor"] >= 22].to_numpy(),
        )
        with pytest.raises(DataError, match="Speaker leakage"):
            assert_speaker_independence(speech, leaky)

    def test_facial_stratifies_on_emotion_not_stress(self, cfg, splits, manifests):
        """Every one of the 7 emotions must reach every split, including Disgust."""
        for name in ("train", "val", "test"):
            present = set(manifests["facial"].iloc[splits["facial"][name]]["emotion"])
            assert present == set(cfg.labels.facial_emotions)

    def test_facial_subsample_applies_to_train_only(self, cfg, manifests):
        """--fast and --full must be scored on the identical held-out data."""
        fast = split_facial(cfg, manifests["facial"])
        full = split_facial(load_config(profile="full"), manifests["facial"])
        assert np.array_equal(fast.val, full.val)
        assert np.array_equal(fast.test, full.test)
        assert len(fast.train) <= len(full.train)

    def test_splits_are_deterministic(self, cfg, manifests):
        a = build_splits(cfg, manifests)
        b = build_splits(cfg, manifests)
        for modality in ("numeric", "speech", "facial"):
            for name in ("train", "val", "test"):
                assert np.array_equal(a[modality][name], b[modality][name])

    def test_overlapping_split_is_rejected(self):
        overlapping = SplitSet(train=[1, 2, 3], val=[3, 4], test=[5])
        with pytest.raises(DataError, match="appear in both"):
            assert_disjoint(overlapping, "numeric")

    def test_roundtrip_serialisation(self, splits):
        restored = ModalitySplits.from_dict(splits.to_dict())
        for modality in ("numeric", "speech", "facial"):
            assert np.array_equal(restored[modality].train, splits[modality].train)


# ---------------------------------------------------------------------------
# virtual participants
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def builder(cfg, manifests, splits):
    return VirtualParticipantBuilder(cfg, manifests, splits)


class TestVirtualParticipants:
    def test_build_produces_requested_size(self, builder):
        frame = builder.build("test", n_participants=200)
        assert len(frame) == 200

    def test_class_balanced(self, builder, cfg):
        frame = builder.build("train", n_participants=400)
        counts = frame["stress_label"].value_counts()
        assert set(counts.index) == set(cfg.labels.stress_classes)
        assert counts.max() - counts.min() <= 1

    def test_no_cross_split_contamination(self, builder, splits):
        for split in ("train", "val", "test"):
            frame = builder.build(split, n_participants=150)
            assert_no_cross_split_contamination(frame, splits, split)

    def test_contamination_is_actually_detected(self, builder, splits):
        """The guarantee is only worth having if violating it raises."""
        frame = builder.build("test", n_participants=100)
        poisoned = frame.copy()
        train_index = int(splits["facial"]["train"][0])
        poisoned.loc[poisoned.index[0], "facial_row"] = train_index
        with pytest.raises(DataError, match="Cross-split contamination"):
            assert_no_cross_split_contamination(poisoned, splits, "test")

    def test_modalities_agree_by_construction(self, builder):
        frame = builder.build("test", n_participants=300)
        agreement = builder.pairing_agreement(frame)
        assert agreement["all_three_agree"] == pytest.approx(1.0)

    def test_regression_targets_come_from_the_numeric_row(self, builder, manifests, cfg):
        frame = builder.build("test", n_participants=100)
        numeric = manifests["numeric"]
        for _, row in frame.head(20).iterrows():
            source = numeric.iloc[int(row["numeric_row"])]
            for score in cfg.labels.regression_targets:
                assert row[score] == pytest.approx(float(source[score]))

    def test_labels_match_every_component(self, builder, cfg):
        """Each drawn sample must genuinely carry the participant's label."""
        frame = builder.build("val", n_participants=200)
        speech_map = dict(cfg.mappings.speech_to_stress.to_dict())
        facial_map = dict(cfg.mappings.facial_to_stress.to_dict())
        assert (frame["speech_emotion"].map(speech_map) == frame["stress_label"]).all()
        assert (frame["facial_emotion"].map(facial_map) == frame["stress_label"]).all()

    def test_build_is_deterministic(self, builder):
        a = builder.build("test", n_participants=120)
        b = builder.build("test", n_participants=120)
        pd.testing.assert_frame_equal(a, b)

    def test_split_seeds_are_independent(self, cfg, manifests, splits):
        """Changing n_train must not change the test table."""
        big = cfg.with_overrides({"virtual_participants": {"n_train": 5000}})
        small = cfg.with_overrides({"virtual_participants": {"n_train": 100}})
        a = VirtualParticipantBuilder(big, manifests, splits).build("test", 100)
        b = VirtualParticipantBuilder(small, manifests, splits).build("test", 100)
        pd.testing.assert_frame_equal(a, b)

    def test_rows_are_shuffled(self, builder):
        """Unshuffled rows would give single-class batches."""
        frame = builder.build("train", n_participants=400)
        first_quarter = frame["stress_label"].head(100).nunique()
        assert first_quarter > 1


class TestShuffledControl:
    def test_control_breaks_the_label_conditioning(self, builder):
        control = builder.build_shuffled_control(n_participants=400)
        conditioned = builder.build("test", n_participants=400)
        a_control = builder.pairing_agreement(control)
        a_conditioned = builder.pairing_agreement(conditioned)
        assert a_conditioned["all_three_agree"] == pytest.approx(1.0)
        assert a_control["all_three_agree"] < 0.5, (
            "the control set is still label-conditioned — it would measure nothing"
        )

    def test_control_uses_only_test_split_samples(self, builder, splits):
        control = builder.build_shuffled_control(n_participants=300)
        assert_no_cross_split_contamination(control, splits, "test")

    def test_control_is_marked_and_schema_compatible(self, builder):
        control = builder.build_shuffled_control(n_participants=100)
        conditioned = builder.build("test", n_participants=100)
        assert (control["pairing"] == "label_shuffled").all()
        assert (conditioned["pairing"] == "label_conditioned").all()
        assert list(control.columns) == list(conditioned.columns)

    def test_control_targets_still_come_from_numeric(self, builder, manifests, cfg):
        control = builder.build_shuffled_control(n_participants=100)
        numeric = manifests["numeric"]
        for _, row in control.head(20).iterrows():
            source = numeric.iloc[int(row["numeric_row"])]
            assert row["stress_label"] == str(source[cfg.numeric.target_categorical])
            for score in cfg.labels.regression_targets:
                assert row[score] == pytest.approx(float(source[score]))

    def test_control_is_deterministic(self, builder):
        a = builder.build_shuffled_control(n_participants=150)
        b = builder.build_shuffled_control(n_participants=150)
        pd.testing.assert_frame_equal(a, b)

    def test_control_cannot_be_silently_disabled(self, cfg, manifests, splits):
        disabled = cfg.with_overrides(
            {"virtual_participants": {"shuffled_control": {"enabled": False}}}
        )
        with pytest.raises(DataError, match="mandatory"):
            VirtualParticipantBuilder(disabled, manifests, splits).build_shuffled_control(50)


# ---------------------------------------------------------------------------
# leakage
# ---------------------------------------------------------------------------
class TestLeakage:
    def test_detects_a_diagonal_banding_rule(self, cfg, manifests, splits):
        """The case a shallow axis-aligned tree alone would miss."""
        train = manifests["numeric"].iloc[splits["numeric"]["train"]]
        result = run_leakage_analysis(cfg, train)
        assert result.is_derived, (
            f"a label banded from a weighted sum was not detected "
            f"(best {result.best_probe} @ {result.best_accuracy:.4f})"
        )
        shallow = result.tree_scores.get(6, 1.0)
        assert shallow < result.best_accuracy, (
            "the depth sweep and linear probes added nothing — the diagonal case "
            "would have been missed by the shallow tree alone"
        )

    def test_reports_an_independent_label_as_not_derived(self, cfg, manifests, splits):
        train = manifests["numeric"].iloc[splits["numeric"]["train"]].copy()
        rng = np.random.default_rng(1)
        train[cfg.numeric.target_categorical] = rng.choice(
            list(cfg.labels.stress_classes), len(train)
        )
        result = run_leakage_analysis(cfg, train)
        assert not result.is_derived
        assert result.best_accuracy < 0.6

    def test_excluded_features_are_the_three_scores(self, cfg, manifests, splits):
        train = manifests["numeric"].iloc[splits["numeric"]["train"]]
        result = run_leakage_analysis(cfg, train)
        assert set(result.excluded_features) == set(cfg.labels.regression_targets)

    def test_ordinal_weights_cover_every_score(self, cfg, manifests, splits):
        train = manifests["numeric"].iloc[splits["numeric"]["train"]]
        result = run_leakage_analysis(cfg, train)
        assert set(result.ordinal_weights) == set(cfg.labels.regression_targets)
        assert len(result.ordinal_cutpoints) == len(cfg.labels.stress_classes) - 1


# ---------------------------------------------------------------------------
# mapping sensitivity
# ---------------------------------------------------------------------------
class TestMappingSensitivity:
    def test_finds_both_conflicts(self, cfg, manifests):
        comparison = compare_mappings(cfg, manifests["speech"], manifests["facial"])
        conflicted = {c["emotion"].lower() for c in comparison.conflicts}
        assert conflicted == {"angry", "disgust"}

    def test_reports_affected_sample_counts(self, cfg, manifests):
        comparison = compare_mappings(cfg, manifests["speech"], manifests["facial"])
        assert comparison.speech_changes["n_changed"] > 0
        assert comparison.speech_changes["n_total"] == len(manifests["speech"])

    def test_harmonized_mapping_removes_the_disagreement(self, cfg):
        speech = dict(cfg.mappings.harmonized_to_stress["speech"].to_dict())
        facial = dict(cfg.mappings.harmonized_to_stress["facial"].to_dict())
        for emotion in ("angry", "disgust"):
            facial_key = next(k for k in facial if k.lower() == emotion)
            assert speech[emotion] == facial[facial_key]

    def test_supplied_tables_are_untouched(self, cfg):
        """The sensitivity analysis must not mutate the primary mapping."""
        assert cfg.mappings.speech_to_stress["angry"] == "Moderate_Stress"
        assert cfg.mappings.facial_to_stress["Angry"] == "Severe_Stress"

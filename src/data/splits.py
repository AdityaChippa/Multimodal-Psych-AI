"""Split construction — the foundation every downstream number rests on.

Each modality is split **independently and first**, before any cross-modal
pairing happens. That ordering is what makes the virtual participants in
:mod:`src.data.virtual_participants` honest: a sample assigned to train can
only ever appear in a train-side participant.

===========  =============================================================
numeric      stratified 70/15/15 on ``Mental_Health_Status``, fixed seed
speech       **grouped by actor** — actors 1-18 train, 19-21 val, 22-24 test
facial       stratified 80/10/10 on the 7-way emotion label
===========  =============================================================

Why speech is not split randomly
--------------------------------
RAVDESS is scripted: all 24 actors speak the same two sentences, in each
emotion, at two intensities, twice. A random split therefore puts *the same
speaker saying the same words* on both sides of the boundary. A model can then
match on voice timbre rather than on emotion, and reported accuracy climbs for
a reason that will not transfer to a new speaker. Most published RAVDESS
results above 90% are obtained this way.

Splitting by actor makes the evaluation speaker-independent. The resulting
accuracy is lower and means something. :func:`assert_speaker_independence`
enforces it, and the config loader independently validates that the three actor
lists partition 1-24 exactly once.

Fast-profile subsampling
------------------------
``profiles.fast.facial.subsample_per_class`` caps the facial set so the whole
pipeline finishes on CPU in ~20 minutes. It is applied to the **train split
only**, never to val or test. That way ``--fast`` and ``--full`` are scored on
exactly the same held-out data and their numbers are directly comparable —
subsampling the test set instead would make the fast profile's metrics both
noisier and quietly incomparable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import Config, config_hash, get_logger
from src.data.cache import save_json
from src.data.loaders import DataError

__all__ = [
    "SplitSet",
    "ModalitySplits",
    "split_numeric",
    "split_speech",
    "split_facial",
    "build_splits",
    "get_splits",
    "assert_speaker_independence",
    "assert_disjoint",
]

logger = get_logger(__name__)

SPLIT_NAMES = ("train", "val", "test")


@dataclass
class SplitSet:
    """Row indices for one modality, keyed by split name."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def __post_init__(self) -> None:
        for name in SPLIT_NAMES:
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int64))

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in SPLIT_NAMES:
            raise KeyError(f"Unknown split {name!r}; expected one of {SPLIT_NAMES}")
        return getattr(self, name)

    def items(self):
        return ((name, self[name]) for name in SPLIT_NAMES)

    @property
    def sizes(self) -> dict[str, int]:
        return {name: int(len(self[name])) for name in SPLIT_NAMES}

    @property
    def total(self) -> int:
        return sum(self.sizes.values())

    def to_dict(self) -> dict:
        return {name: self[name].tolist() for name in SPLIT_NAMES}

    @classmethod
    def from_dict(cls, payload: dict) -> "SplitSet":
        return cls(**{name: np.asarray(payload[name], dtype=np.int64) for name in SPLIT_NAMES})


@dataclass
class ModalitySplits:
    """The three modalities' splits plus the provenance needed to trust them."""

    numeric: SplitSet
    speech: SplitSet
    facial: SplitSet
    meta: dict = field(default_factory=dict)

    def __getitem__(self, modality: str) -> SplitSet:
        if modality not in ("numeric", "speech", "facial"):
            raise KeyError(f"Unknown modality {modality!r}")
        return getattr(self, modality)

    def to_dict(self) -> dict:
        return {
            "numeric": self.numeric.to_dict(),
            "speech": self.speech.to_dict(),
            "facial": self.facial.to_dict(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ModalitySplits":
        return cls(
            numeric=SplitSet.from_dict(payload["numeric"]),
            speech=SplitSet.from_dict(payload["speech"]),
            facial=SplitSet.from_dict(payload["facial"]),
            meta=payload.get("meta", {}),
        )

    def render(self) -> str:
        lines = [f"{'modality':<10s}{'train':>9s}{'val':>9s}{'test':>9s}{'total':>9s}"]
        for name in ("numeric", "speech", "facial"):
            s = self[name].sizes
            lines.append(
                f"{name:<10s}{s['train']:>9,d}{s['val']:>9,d}{s['test']:>9,d}{self[name].total:>9,d}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Assertions — cheap, and they catch the mistakes that silently inflate metrics
# ---------------------------------------------------------------------------
def assert_disjoint(splits: SplitSet, modality: str) -> None:
    """Every index appears in at most one split."""
    train, val, test = set(splits.train.tolist()), set(splits.val.tolist()), set(splits.test.tolist())
    for a, b, name_a, name_b in (
        (train, val, "train", "val"),
        (train, test, "train", "test"),
        (val, test, "val", "test"),
    ):
        overlap = a & b
        if overlap:
            raise DataError(
                f"{modality}: {len(overlap)} index/indices appear in both {name_a} and "
                f"{name_b} (e.g. {sorted(overlap)[:5]}). This would leak training data "
                "into evaluation."
            )


def assert_speaker_independence(manifest: pd.DataFrame, splits: SplitSet) -> dict:
    """No actor may appear in more than one split. Returns the actor assignment.

    This is the single most important assertion in the project: without it, the
    speech numbers measure speaker recognition rather than emotion recognition.
    """
    if "actor" not in manifest.columns:
        raise DataError("Speech manifest has no 'actor' column; cannot verify independence.")

    actors = {
        name: set(manifest.iloc[indices]["actor"].unique().tolist())
        for name, indices in splits.items()
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = actors[a] & actors[b]
        if shared:
            raise DataError(
                f"Speaker leakage: actor(s) {sorted(shared)} appear in both the {a} and "
                f"{b} speech splits. RAVDESS actors repeat identical sentences, so this "
                "would inflate accuracy by letting the model match on voice identity. "
                "Check speech.split in config.yaml."
            )
    return {name: sorted(int(a) for a in group) for name, group in actors.items()}


# ---------------------------------------------------------------------------
# Per-modality splitters
# ---------------------------------------------------------------------------
def split_numeric(cfg: Config, manifest: pd.DataFrame) -> SplitSet:
    """Stratified 70/15/15 on ``Mental_Health_Status``.

    Performed as two successive stratified splits (train vs rest, then val vs
    test) so that all three parts preserve the class proportions.
    """
    spec = cfg.numeric.split
    target = cfg.numeric.target_categorical
    seed = int(cfg.seed.split_numeric)

    if target not in manifest.columns:
        raise DataError(f"Numeric manifest lacks the target column {target!r}.")

    labels = manifest[target].to_numpy()
    indices = np.arange(len(manifest), dtype=np.int64)

    counts = pd.Series(labels).value_counts()
    too_small = counts[counts < 3]
    if len(too_small):
        raise DataError(
            f"Class(es) {list(too_small.index)} have fewer than 3 numeric rows "
            "and cannot be stratified across three splits."
        )

    train_idx, rest_idx = train_test_split(
        indices, train_size=float(spec.train), random_state=seed, stratify=labels, shuffle=True,
    )
    # Within the held-out remainder, val and test are equal by default (0.15 / 0.15).
    rest_val_fraction = float(spec.val) / (float(spec.val) + float(spec.test))
    val_idx, test_idx = train_test_split(
        rest_idx, train_size=rest_val_fraction, random_state=seed,
        stratify=labels[rest_idx], shuffle=True,
    )

    splits = SplitSet(np.sort(train_idx), np.sort(val_idx), np.sort(test_idx))
    assert_disjoint(splits, "numeric")
    return splits


def split_speech(cfg: Config, manifest: pd.DataFrame) -> SplitSet:
    """Group split by actor ID. Never random — see the module docstring."""
    spec = cfg.speech.split
    if spec.strategy != "group_by_actor":
        raise DataError(
            f"speech.split.strategy is {spec.strategy!r}. Only 'group_by_actor' is "
            "permitted: a random split leaks speaker identity across the boundary."
        )

    actor_to_split: dict[int, str] = {}
    for name, key in (("train", "train_actors"), ("val", "val_actors"), ("test", "test_actors")):
        for actor in spec[key]:
            actor_to_split[int(actor)] = name

    actors = manifest["actor"].astype(int).to_numpy()
    unassigned = sorted(set(actors.tolist()) - set(actor_to_split))
    if unassigned:
        raise DataError(
            f"Actor(s) {unassigned} are present in the data but not listed in any "
            "speech.split actor list."
        )

    assignment = np.array([actor_to_split[int(a)] for a in actors])
    splits = SplitSet(
        np.flatnonzero(assignment == "train"),
        np.flatnonzero(assignment == "val"),
        np.flatnonzero(assignment == "test"),
    )
    assert_disjoint(splits, "speech")
    assert_speaker_independence(manifest, splits)
    return splits


def split_facial(cfg: Config, manifest: pd.DataFrame) -> SplitSet:
    """Stratified 80/10/10 on the 7-way emotion label.

    Stratification is on ``emotion``, not on the mapped stress label: the branch
    is trained as a 7-class problem, and stratifying on the coarser 4-class
    mapping would let the 436-image Disgust class land unevenly.

    The fast profile's per-class cap is applied to TRAIN only.
    """
    spec = cfg.facial.split
    seed = int(cfg.seed.split_facial)

    labels = manifest["emotion"].to_numpy()
    indices = np.arange(len(manifest), dtype=np.int64)

    counts = pd.Series(labels).value_counts()
    too_small = counts[counts < 3]
    if len(too_small):
        raise DataError(
            f"Emotion(s) {list(too_small.index)} have fewer than 3 images and cannot "
            "be stratified across three splits."
        )

    train_idx, rest_idx = train_test_split(
        indices, train_size=float(spec.train), random_state=seed, stratify=labels, shuffle=True,
    )
    rest_val_fraction = float(spec.val) / (float(spec.val) + float(spec.test))
    val_idx, test_idx = train_test_split(
        rest_idx, train_size=rest_val_fraction, random_state=seed,
        stratify=labels[rest_idx], shuffle=True,
    )

    subsample = cfg.facial.get("subsample_per_class", None)
    if subsample is not None:
        train_idx = _subsample_per_class(train_idx, labels, int(subsample), seed)
        logger.info(
            "Profile '%s': facial train capped at %d images/class -> %d train images "
            "(val and test are untouched, so profiles remain comparable).",
            cfg.active_profile, int(subsample), len(train_idx),
        )

    splits = SplitSet(np.sort(train_idx), np.sort(val_idx), np.sort(test_idx))
    assert_disjoint(splits, "facial")
    return splits


def _subsample_per_class(indices: np.ndarray, labels: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Keep at most ``cap`` indices per class, sampled without replacement."""
    rng = np.random.default_rng(seed)
    kept: list[np.ndarray] = []
    for label in np.unique(labels[indices]):
        pool = indices[labels[indices] == label]
        if len(pool) > cap:
            pool = rng.choice(pool, size=cap, replace=False)
        kept.append(pool)
    return np.sort(np.concatenate(kept))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build_splits(cfg: Config, manifests: dict[str, pd.DataFrame]) -> ModalitySplits:
    """Build all three splits and record the provenance metadata."""
    numeric = split_numeric(cfg, manifests["numeric"])
    speech = split_speech(cfg, manifests["speech"])
    facial = split_facial(cfg, manifests["facial"])

    actor_assignment = assert_speaker_independence(manifests["speech"], speech)

    def _label_counts(frame: pd.DataFrame, splits: SplitSet, column: str) -> dict:
        return {
            name: {
                str(k): int(v)
                for k, v in frame.iloc[indices][column].value_counts().sort_index().items()
            }
            for name, indices in splits.items()
        }

    meta = {
        "profile": cfg.active_profile,
        "config_hash": config_hash(cfg, ("numeric", "speech", "facial", "labels", "seed")),
        "seeds": {
            "numeric": int(cfg.seed.split_numeric),
            "speech": int(cfg.seed.split_speech),
            "facial": int(cfg.seed.split_facial),
        },
        "strategies": {
            "numeric": f"stratified {cfg.numeric.split.train}/{cfg.numeric.split.val}/{cfg.numeric.split.test} on {cfg.numeric.target_categorical}",
            "speech": "grouped by actor ID (speaker-independent)",
            "facial": f"stratified {cfg.facial.split.train}/{cfg.facial.split.val}/{cfg.facial.split.test} on emotion",
        },
        "sizes": {
            "numeric": numeric.sizes, "speech": speech.sizes, "facial": facial.sizes,
        },
        "speech_actors": actor_assignment,
        "facial_subsample_per_class": cfg.facial.get("subsample_per_class", None),
        "class_counts": {
            "numeric": _label_counts(manifests["numeric"], numeric, cfg.numeric.target_categorical),
            "speech": _label_counts(manifests["speech"], speech, "stress_label"),
            "facial": _label_counts(manifests["facial"], facial, "stress_label"),
        },
        "emotion_counts_facial": _label_counts(manifests["facial"], facial, "emotion"),
        "emotion_counts_speech": _label_counts(manifests["speech"], speech, "emotion"),
    }

    return ModalitySplits(numeric=numeric, speech=speech, facial=facial, meta=meta)


def splits_path(cfg: Config) -> Path:
    return Path(cfg.paths.data_processed) / "splits.json"


def get_splits(
    cfg: Config,
    manifests: dict[str, pd.DataFrame] | None = None,
    force: bool = False,
) -> ModalitySplits:
    """Load cached splits, or build and cache them.

    Splits are deterministic given the config, so any script may call this
    without worrying about ordering. The cached file is invalidated whenever the
    split-relevant config hash changes.
    """
    target = splits_path(cfg)
    expected_hash = config_hash(cfg, ("numeric", "speech", "facial", "labels", "seed"))

    if not force and target.exists():
        with open(target, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if payload.get("meta", {}).get("config_hash") == expected_hash:
            logger.info("cache hit  splits.json")
            return ModalitySplits.from_dict(payload)
        logger.info("splits.json is stale (config changed) — rebuilding")

    if manifests is None:
        manifests = _load_manifests(cfg)

    splits = build_splits(cfg, manifests)
    save_json(target, splits.to_dict())
    logger.info("splits written to %s", target)
    return splits


def _load_manifests(cfg: Config) -> dict[str, pd.DataFrame]:
    root = Path(cfg.paths.data_processed) / "manifests"
    manifests = {}
    for name in ("numeric", "speech", "facial"):
        path = root / f"{name}.parquet"
        if not path.exists():
            raise DataError(
                f"Manifest {path} not found. Run `python scripts/01_preprocess.py` first."
            )
        manifests[name] = pd.read_parquet(path)
    return manifests

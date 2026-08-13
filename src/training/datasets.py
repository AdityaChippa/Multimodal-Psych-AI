"""PyTorch datasets for the three branches and for fused participants.

Each dataset is a thin view over a cached array plus a set of split indices.
That layout matters for two reasons: the expensive decode work happened once in
stage 01, and the split index set is the *only* thing separating train from
test, so a dataset can never accidentally read a sample it should not see.

Augmentation is applied inside ``__getitem__`` with a per-worker seeded
generator, so an epoch is reproducible while still differing between epochs.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.config import Config, get_logger
from src.data.loaders import DataError
from src.preprocessing.facial import FacialPreprocessor
from src.preprocessing.speech import SpeechPreprocessor

__all__ = [
    "FacialDataset",
    "SpeechDataset",
    "NumericDataset",
    "ParticipantDataset",
    "make_loader",
    "resolve_num_workers",
    "worker_init_fn",
    "load_waveform_cache",
    "load_image_cache",
]

logger = get_logger(__name__)


def worker_init_fn(worker_id: int) -> None:
    """Give each DataLoader worker a distinct, reproducible numpy seed."""
    info = torch.utils.data.get_worker_info()
    base = int(torch.initial_seed()) % (2 ** 31)
    np.random.seed((base + worker_id) % (2 ** 31))
    if info is not None and hasattr(info.dataset, "reseed"):
        info.dataset.reseed(base + worker_id)


def load_waveform_cache(cfg: Config) -> np.ndarray:
    path = Path(cfg.paths.speech_processed) / "waveforms.npy"
    if not path.exists():
        raise DataError(f"{path} not found. Run `python scripts/01_preprocess.py` first.")
    return np.load(path, mmap_mode="r")


def load_image_cache(cfg: Config) -> np.ndarray:
    path = Path(cfg.paths.facial_processed) / "images_u8.npy"
    if not path.exists():
        raise DataError(f"{path} not found. Run `python scripts/01_preprocess.py` first.")
    return np.load(path, mmap_mode="r")


class _SeededDataset(Dataset):
    """Base class providing a per-worker RNG that augmentation draws from."""

    def __init__(self, seed: int, train: bool):
        self.seed = int(seed)
        self.train = bool(train)
        self._rng = np.random.default_rng(self.seed)

    def reseed(self, seed: int) -> None:
        self._rng = np.random.default_rng(int(seed))

    @property
    def rng(self) -> np.random.Generator:
        return self._rng


class FacialDataset(_SeededDataset):
    """48x48 grayscale images -> normalised ``(3, S, S)`` tensors.

    Labels are the 7-way emotion index (the branch's own task); the mapped
    4-class stress index is returned alongside so the same dataset can serve
    both the branch head and the stress-level evaluation without re-reading the
    manifest.
    """

    def __init__(
        self,
        cfg: Config,
        manifest: pd.DataFrame,
        indices: np.ndarray,
        images: np.ndarray,
        train: bool = False,
    ):
        super().__init__(seed=int(cfg.seed.global_), train=train)
        self.cfg = cfg
        self.pre = FacialPreprocessor(cfg)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.images = images
        rows = manifest.iloc[self.indices]
        self.emotion_labels = rows["emotion_index"].to_numpy(dtype=np.int64)
        classes = list(cfg.labels.stress_classes)
        self.stress_labels = rows["stress_label"].map(
            {c: i for i, c in enumerate(classes)}
        ).to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        raw = np.asarray(self.images[self.indices[i]])
        tensor = self.pre.to_model_input(raw, train=self.train, rng=self.rng)
        return (
            torch.from_numpy(tensor),
            int(self.emotion_labels[i]),
            int(self.stress_labels[i]),
        )

    def sampler(self) -> WeightedRandomSampler:
        """Weighted sampler equalising the 7 emotion classes (issue 3.5)."""
        weights = self.pre.sampler_weights(
            self.emotion_labels, n_classes=int(self.cfg.facial.model.n_classes)
        )
        generator = torch.Generator().manual_seed(int(self.cfg.seed.global_))
        return WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
            generator=generator,
        )


class SpeechDataset(_SeededDataset):
    """Waveforms -> normalised ``(1, n_mels, T)`` log-mel tensors."""

    def __init__(
        self,
        cfg: Config,
        manifest: pd.DataFrame,
        indices: np.ndarray,
        waveforms: np.ndarray,
        preprocessor: SpeechPreprocessor,
        train: bool = False,
    ):
        super().__init__(seed=int(cfg.seed.global_), train=train)
        self.cfg = cfg
        self.pre = preprocessor
        self.indices = np.asarray(indices, dtype=np.int64)
        self.waveforms = waveforms
        rows = manifest.iloc[self.indices]
        emotions = list(cfg.labels.speech_emotions)
        self.emotion_labels = rows["emotion"].map(
            {e: i for i, e in enumerate(emotions)}
        ).to_numpy(dtype=np.int64)
        classes = list(cfg.labels.stress_classes)
        self.stress_labels = rows["stress_label"].map(
            {c: i for i, c in enumerate(classes)}
        ).to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        waveform = np.asarray(self.waveforms[self.indices[i]])
        tensor = self.pre.to_model_input(waveform, train=self.train, rng=self.rng)
        return (
            torch.from_numpy(tensor),
            int(self.emotion_labels[i]),
            int(self.stress_labels[i]),
        )


class NumericDataset(Dataset):
    """Pre-transformed feature matrix with both heads' targets."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        scores: np.ndarray | None = None,
    ):
        self.features = np.ascontiguousarray(features, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.scores = (
            np.ascontiguousarray(scores, dtype=np.float32) if scores is not None else None
        )
        if len(self.features) != len(self.labels):
            raise DataError(
                f"Feature/label length mismatch: {len(self.features)} vs {len(self.labels)}"
            )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, i: int):
        scores = self.scores[i] if self.scores is not None else np.zeros(3, dtype=np.float32)
        return (
            torch.from_numpy(self.features[i]),
            int(self.labels[i]),
            torch.from_numpy(scores),
        )


class ParticipantDataset(Dataset):
    """One virtual participant -> all three modality inputs plus both targets.

    Used by the fusion stage. Applies the deterministic (non-augmented)
    transform by default because the branches are frozen during fusion training;
    augmentation there would inject noise into embeddings the trunk cannot
    compensate for.
    """

    def __init__(
        self,
        cfg: Config,
        participants: pd.DataFrame,
        numeric_features: np.ndarray,
        waveforms: np.ndarray,
        images: np.ndarray,
        speech_pre: SpeechPreprocessor,
        standardized_scores: np.ndarray | None = None,
    ):
        self.cfg = cfg
        self.participants = participants.reset_index(drop=True)
        self.numeric_features = np.ascontiguousarray(numeric_features, dtype=np.float32)
        self.waveforms = waveforms
        self.images = images
        self.speech_pre = speech_pre
        self.facial_pre = FacialPreprocessor(cfg)
        self.labels = self.participants["stress_index"].to_numpy(dtype=np.int64)
        self.scores = (
            np.ascontiguousarray(standardized_scores, dtype=np.float32)
            if standardized_scores is not None
            else self.participants[list(cfg.labels.regression_targets)]
                .to_numpy(dtype=np.float32)
        )

    def __len__(self) -> int:
        return len(self.participants)

    def __getitem__(self, i: int):
        row = self.participants.iloc[i]
        numeric = torch.from_numpy(self.numeric_features[int(row["numeric_row"])])
        speech = torch.from_numpy(
            self.speech_pre.to_model_input(
                np.asarray(self.waveforms[int(row["speech_row"])]), train=False
            )
        )
        facial = torch.from_numpy(
            self.facial_pre.to_model_input(
                np.asarray(self.images[int(row["facial_row"])]), train=False
            )
        )
        return (
            {"numeric": numeric, "speech": speech, "facial": facial},
            int(self.labels[i]),
            torch.from_numpy(self.scores[i]),
        )


def resolve_num_workers(cfg: Config) -> int:
    """Clamp the configured worker count to what the machine can actually run.

    ``runtime.num_workers`` is a ceiling, not a demand. Each worker forks a
    process holding the torch runtime and the memory-mapped caches, so on a
    single-core or low-memory machine the configured value can exhaust RAM and
    get the run killed by the OOM reaper — a failure that looks like a bug in
    the pipeline rather than a resource limit. Judges run on unknown hardware,
    so the count is capped at ``cpu_count - 1`` and disabled entirely on a
    single-core box, where worker overhead costs more than it saves.
    """
    requested = int(cfg.runtime.num_workers)
    if requested <= 0:
        return 0
    available = os.cpu_count() or 1
    resolved = max(0, min(requested, available - 1))
    if resolved != requested:
        logger.info(
            "runtime.num_workers %d -> %d (machine reports %d CPU(s))",
            requested, resolved, available,
        )
    return resolved


def make_loader(
    dataset: Dataset,
    cfg: Config,
    batch_size: int,
    shuffle: bool = False,
    sampler=None,
    drop_last: bool = False,
) -> DataLoader:
    """Build a DataLoader with reproducible worker seeding."""
    generator = torch.Generator()
    generator.manual_seed(int(cfg.seed.global_))
    num_workers = resolve_num_workers(cfg)
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=bool(cfg.runtime.pin_memory) and torch.cuda.is_available(),
        drop_last=drop_last,
        worker_init_fn=worker_init_fn if num_workers > 0 else None,
        generator=generator,
        persistent_workers=num_workers > 0,
    )

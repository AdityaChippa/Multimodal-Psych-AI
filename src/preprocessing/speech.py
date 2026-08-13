"""Speech-branch preprocessing.

Pipeline for one wav file::

    load @ 22050 Hz -> trim leading/trailing silence -> pad or centre-crop to
    3.0 s -> peak-normalise -> [augment, train only] -> 128-bin log-mel

Waveforms are cached once as a single ``.npy`` array of shape
``(n_files, 66150)`` float32 and opened as a memory map, so decoding and
trimming happen exactly once across the whole project while costing almost no
RAM. Augmentation deliberately runs on the *waveform* at ``__getitem__`` time
rather than being baked into the cache: every epoch then sees different noise,
shifts and pitch, which is the point of augmenting at all.

Two feature representations are produced:

``log-mel``
    128 mel bins, dB-scaled — the primary input to the CNN+BiGRU+attention
    model, and the surface the website draws speech attention weights on.

classical set
    40 MFCC + delta + delta-delta, chroma, spectral contrast, ZCR, RMS,
    summarised by mean and standard deviation over time. This feeds the
    gradient-boosted baseline that the deep model has to beat, so "the CNN
    helps" is a measured claim rather than an assumption.

Normalisation statistics for the log-mel are computed on the **train split
only** and reused everywhere, including live inference from the backend.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.config import Config, get_logger
from src.data.cache import build_cache_key, get_or_build_array, progress, save_json
from src.data.loaders import DataError

__all__ = [
    "SpeechPreprocessor",
    "load_waveform",
    "log_mel_spectrogram",
    "classical_feature_vector",
    "classical_feature_names",
    "add_gaussian_noise",
    "time_shift",
    "pitch_shift",
    "speed_perturb",
    "spec_augment",
    "augment_waveform",
]

logger = get_logger(__name__)


def _librosa():
    """Import librosa lazily with its noisy warnings suppressed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import librosa  # noqa: PLC0415
    return librosa


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_waveform(
    path: str | Path,
    sample_rate: int,
    duration_sec: float,
    trim_top_db: int = 30,
    normalize: bool = True,
) -> np.ndarray:
    """Load one file as a fixed-length mono float32 waveform.

    Silence is trimmed first, then the signal is centre-cropped or
    symmetrically zero-padded to exactly ``duration_sec``. Centre cropping (as
    opposed to taking the head) keeps the emotionally salient middle of a short
    utterance; RAVDESS clips are 3-4 s, so the crop is rarely aggressive.

    A fully silent file would make peak normalisation divide by zero; it is
    returned as silence with a warning instead.
    """
    librosa = _librosa()
    target_length = int(round(sample_rate * duration_sec))

    try:
        y, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    except Exception as exc:  # noqa: BLE001 - surface the offending file
        raise DataError(
            f"Could not decode audio file {path}: {exc}\n"
            "On Linux install libsndfile1 and ffmpeg; see SETUP.md section 11."
        ) from exc

    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        logger.warning("%s decoded to zero samples; returning silence.", Path(path).name)
        return np.zeros(target_length, dtype=np.float32)

    if trim_top_db is not None:
        trimmed, _ = librosa.effects.trim(y, top_db=int(trim_top_db))
        if trimmed.size > 0:
            y = trimmed

    y = fix_length(y, target_length)

    if normalize:
        peak = float(np.max(np.abs(y)))
        if peak > 1e-8:
            y = y / peak
        else:
            logger.warning("%s is silent after trimming.", Path(path).name)

    return y.astype(np.float32)


def fix_length(y: np.ndarray, target_length: int) -> np.ndarray:
    """Centre-crop or symmetrically zero-pad ``y`` to ``target_length``."""
    n = y.shape[0]
    if n == target_length:
        return y
    if n > target_length:
        start = (n - target_length) // 2
        return y[start:start + target_length]
    total_pad = target_length - n
    left = total_pad // 2
    return np.pad(y, (left, total_pad - left), mode="constant")


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def log_mel_spectrogram(y: np.ndarray, cfg: Config) -> np.ndarray:
    """Return a ``(n_mels, n_frames)`` float32 log-mel spectrogram in dB."""
    librosa = _librosa()
    mel_cfg = cfg.speech.mel
    spec = librosa.feature.melspectrogram(
        y=np.asarray(y, dtype=np.float32),
        sr=int(cfg.speech.sample_rate),
        n_fft=int(mel_cfg.n_fft),
        hop_length=int(mel_cfg.hop_length),
        win_length=int(mel_cfg.win_length),
        n_mels=int(mel_cfg.n_mels),
        fmin=float(mel_cfg.fmin),
        fmax=float(mel_cfg.fmax),
        power=float(mel_cfg.power),
    )
    if mel_cfg.to_db:
        spec = librosa.power_to_db(spec, ref=np.max, top_db=float(mel_cfg.top_db))
    return np.asarray(spec, dtype=np.float32)


def classical_feature_names(cfg: Config) -> list[str]:
    """Names for :func:`classical_feature_vector`, in the same order.

    Kept alongside the extractor so SHAP plots for the speech baseline are
    labelled with real feature names rather than ``f0 ... f215``.
    """
    c = cfg.speech.classical_features
    names: list[str] = []
    n_mfcc = int(c.n_mfcc)

    blocks = [("mfcc", n_mfcc)]
    if c.include_delta:
        blocks.append(("mfcc_delta", n_mfcc))
    if c.include_delta2:
        blocks.append(("mfcc_delta2", n_mfcc))
    if c.include_chroma:
        blocks.append(("chroma", 12))
    if c.include_spectral_contrast:
        blocks.append(("spectral_contrast", 7))
    if c.include_zcr:
        blocks.append(("zcr", 1))
    if c.include_rms:
        blocks.append(("rms", 1))

    for prefix, count in blocks:
        for stat in ("mean", "std"):
            names.extend(f"{prefix}_{i}_{stat}" for i in range(count))
    return names


def classical_feature_vector(y: np.ndarray, cfg: Config) -> np.ndarray:
    """Extract the classical descriptor set, summarised over time.

    Each time-varying feature block contributes its per-coefficient mean and
    standard deviation, giving a fixed-length vector regardless of clip length.
    """
    librosa = _librosa()
    c = cfg.speech.classical_features
    sr = int(cfg.speech.sample_rate)
    hop = int(cfg.speech.mel.hop_length)
    n_fft = int(cfg.speech.mel.n_fft)
    y = np.asarray(y, dtype=np.float32)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=int(c.n_mfcc), n_fft=n_fft, hop_length=hop)
    blocks = [mfcc]
    if c.include_delta:
        blocks.append(librosa.feature.delta(mfcc, order=1))
    if c.include_delta2:
        blocks.append(librosa.feature.delta(mfcc, order=2))
    if c.include_chroma:
        blocks.append(librosa.feature.chroma_stft(y=y, sr=sr, n_fft=n_fft, hop_length=hop))
    if c.include_spectral_contrast:
        blocks.append(librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=n_fft, hop_length=hop))
    if c.include_zcr:
        blocks.append(librosa.feature.zero_crossing_rate(y, frame_length=n_fft, hop_length=hop))
    if c.include_rms:
        blocks.append(librosa.feature.rms(y=y, frame_length=n_fft, hop_length=hop))

    parts = []
    for block in blocks:
        block = np.atleast_2d(np.asarray(block, dtype=np.float32))
        parts.append(block.mean(axis=1))
        parts.append(block.std(axis=1))

    vector = np.concatenate(parts).astype(np.float32)
    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Augmentation — waveform domain
# ---------------------------------------------------------------------------
def add_gaussian_noise(y: np.ndarray, rng: np.random.Generator, snr_db_range: Sequence[float]) -> np.ndarray:
    """Add white noise at a random SNR drawn from ``snr_db_range``."""
    snr_db = float(rng.uniform(*snr_db_range))
    signal_power = float(np.mean(y ** 2))
    if signal_power <= 1e-12:
        return y
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=y.shape).astype(np.float32)
    return (y + noise).astype(np.float32)


def time_shift(y: np.ndarray, rng: np.random.Generator, max_fraction: float) -> np.ndarray:
    """Circularly shift the waveform by up to ``max_fraction`` of its length."""
    max_shift = int(len(y) * float(max_fraction))
    if max_shift <= 0:
        return y
    shift = int(rng.integers(-max_shift, max_shift + 1))
    return np.roll(y, shift).astype(np.float32)


def pitch_shift(y: np.ndarray, rng: np.random.Generator, semitone_range: Sequence[float], sample_rate: int) -> np.ndarray:
    """Shift pitch by a random number of semitones, preserving duration."""
    steps = float(rng.uniform(*semitone_range))
    if abs(steps) < 1e-3:
        return y
    librosa = _librosa()
    try:
        shifted = librosa.effects.pitch_shift(y=y, sr=int(sample_rate), n_steps=steps)
    except Exception as exc:  # noqa: BLE001 - augmentation must never kill a run
        logger.debug("pitch_shift failed (%s); returning the original clip.", exc)
        return y
    return fix_length(np.asarray(shifted, dtype=np.float32), len(y))


def speed_perturb(y: np.ndarray, rng: np.random.Generator, speed_range: Sequence[float]) -> np.ndarray:
    """Resample to change speed and pitch together, then re-fix the length."""
    rate = float(rng.uniform(*speed_range))
    if abs(rate - 1.0) < 1e-3:
        return y
    librosa = _librosa()
    try:
        stretched = librosa.effects.time_stretch(y=y, rate=rate)
    except Exception as exc:  # noqa: BLE001
        logger.debug("speed_perturb failed (%s); returning the original clip.", exc)
        return y
    return fix_length(np.asarray(stretched, dtype=np.float32), len(y))


def augment_waveform(y: np.ndarray, rng: np.random.Generator, cfg: Config) -> np.ndarray:
    """Apply the configured waveform augmentations, each independently sampled.

    ``speech.augment.prob`` is the per-transform probability, so a clip may
    receive none, one, or several transforms in a single pass.
    """
    aug = cfg.speech.augment
    if not aug.enabled:
        return y
    p = float(aug.prob)
    out = np.asarray(y, dtype=np.float32)

    if rng.random() < p:
        out = add_gaussian_noise(out, rng, aug.gaussian_noise_snr_db)
    if rng.random() < p:
        out = time_shift(out, rng, aug.time_shift_max_frac)
    if rng.random() < p:
        out = pitch_shift(out, rng, aug.pitch_shift_semitones, int(cfg.speech.sample_rate))
    if rng.random() < p:
        out = speed_perturb(out, rng, aug.speed_range)

    peak = float(np.max(np.abs(out)))
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Augmentation — spectrogram domain
# ---------------------------------------------------------------------------
def spec_augment(spec: np.ndarray, rng: np.random.Generator, cfg: Config) -> np.ndarray:
    """Apply SpecAugment frequency and time masking to a ``(n_mels, T)`` array.

    Masks are filled with the spectrogram's own minimum rather than zero: after
    dB conversion, 0 dB is the *loudest* value, so zero-filling would paint
    bright bands and teach the model to look for them.
    """
    sa = cfg.speech.augment.specaugment
    if not sa.enabled:
        return spec

    out = np.array(spec, dtype=np.float32, copy=True)
    n_mels, n_frames = out.shape
    fill = float(out.min())

    for _ in range(int(sa.n_freq_masks)):
        width = int(rng.integers(0, int(sa.freq_mask_param) + 1))
        if width > 0 and width < n_mels:
            start = int(rng.integers(0, n_mels - width))
            out[start:start + width, :] = fill

    for _ in range(int(sa.n_time_masks)):
        width = int(rng.integers(0, int(sa.time_mask_param) + 1))
        if width > 0 and width < n_frames:
            start = int(rng.integers(0, n_frames - width))
            out[:, start:start + width] = fill

    return out


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
@dataclass
class SpeechPreprocessor:
    """Builds and serves the cached speech representations.

    ``build_waveform_cache`` is the expensive step (decode + trim + resample for
    1440 files) and runs once. Everything else reads from that memory-mapped
    array.
    """

    cfg: Config
    mel_mean_: float = 0.0
    mel_std_: float = 1.0
    fitted_: bool = False

    @property
    def target_length(self) -> int:
        return int(round(float(self.cfg.speech.sample_rate) * float(self.cfg.speech.duration_sec)))

    @property
    def n_frames(self) -> int:
        """Number of mel frames for a fixed-length clip (librosa centre-pads)."""
        return self.target_length // int(self.cfg.speech.mel.hop_length) + 1

    @property
    def mel_shape(self) -> tuple[int, int]:
        return int(self.cfg.speech.mel.n_mels), self.n_frames

    # -- waveform cache -----------------------------------------------------
    def build_waveform_cache(self, manifest: pd.DataFrame, force: bool = False) -> np.ndarray:
        """Return an ``(n_files, target_length)`` float32 memory-mapped array.

        Row ``i`` corresponds to ``manifest.iloc[i]``, so the manifest's
        ``index`` column is the row index into this array everywhere else.
        """
        target = Path(self.cfg.paths.speech_processed) / "waveforms.npy"
        key = build_cache_key(
            self.cfg,
            sections=("speech", "paths"),
            input_paths=manifest["path"].tolist(),
            extra={"n": len(manifest), "length": self.target_length},
        )

        def _build() -> np.ndarray:
            n = len(manifest)
            out = np.zeros((n, self.target_length), dtype=np.float32)
            iterator = progress(
                enumerate(manifest["path"].tolist()), self.cfg,
                total=n, desc="decoding speech", unit="clip",
            )
            for i, path in iterator:
                out[i] = load_waveform(
                    path,
                    sample_rate=int(self.cfg.speech.sample_rate),
                    duration_sec=float(self.cfg.speech.duration_sec),
                    trim_top_db=int(self.cfg.speech.trim_top_db),
                )
            return out

        return get_or_build_array(target, key, _build, force=force, mmap=True)

    def build_classical_cache(self, manifest: pd.DataFrame, waveforms: np.ndarray, force: bool = False) -> np.ndarray:
        """Return the ``(n_files, n_classical)`` baseline feature matrix."""
        target = Path(self.cfg.paths.speech_processed) / "classical_features.npy"
        key = build_cache_key(
            self.cfg,
            sections=("speech",),
            input_paths=manifest["path"].tolist(),
            extra={"names": classical_feature_names(self.cfg)},
        )

        def _build() -> np.ndarray:
            rows = []
            iterator = progress(
                range(len(manifest)), self.cfg,
                desc="speech classical features", unit="clip",
            )
            for i in iterator:
                rows.append(classical_feature_vector(np.asarray(waveforms[i]), self.cfg))
            return np.stack(rows).astype(np.float32)

        array = get_or_build_array(target, key, _build, force=force, mmap=False)
        save_json(
            Path(self.cfg.paths.speech_processed) / "classical_feature_names.json",
            classical_feature_names(self.cfg),
        )
        return np.asarray(array)

    # -- mel normalisation --------------------------------------------------
    def fit_mel_stats(self, waveforms: np.ndarray, train_indices: Sequence[int], max_samples: int = 400) -> "SpeechPreprocessor":
        """Estimate global log-mel mean/std from TRAIN clips only.

        A capped random subset is enough: the estimate of a global mean over
        ~50k values per clip is already stable at a few hundred clips, and this
        keeps the fast profile fast.
        """
        indices = np.asarray(list(train_indices), dtype=int)
        if indices.size == 0:
            raise DataError("fit_mel_stats received an empty train index set.")
        rng = np.random.default_rng(int(self.cfg.seed.split_speech))
        if indices.size > max_samples:
            indices = rng.choice(indices, size=max_samples, replace=False)

        total = 0.0
        total_sq = 0.0
        count = 0
        for i in indices:
            spec = log_mel_spectrogram(np.asarray(waveforms[int(i)]), self.cfg)
            total += float(spec.sum())
            total_sq += float((spec.astype(np.float64) ** 2).sum())
            count += spec.size

        mean = total / count
        variance = max(total_sq / count - mean ** 2, 1e-8)
        self.mel_mean_ = float(mean)
        self.mel_std_ = float(np.sqrt(variance))
        self.fitted_ = True
        logger.info(
            "log-mel stats from %d train clips: mean=%.3f std=%.3f",
            len(indices), self.mel_mean_, self.mel_std_,
        )
        return self

    def normalize_mel(self, spec: np.ndarray) -> np.ndarray:
        return ((np.asarray(spec, dtype=np.float32) - self.mel_mean_) / self.mel_std_).astype(np.float32)

    def to_model_input(
        self,
        waveform: np.ndarray,
        train: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Waveform -> normalised ``(1, n_mels, T)`` array ready for the CNN.

        With ``train=True`` the waveform augmentations and SpecAugment are
        applied; with ``train=False`` neither is, so validation, test, offline
        explainability and live inference all see the identical deterministic
        transform.
        """
        rng = rng if rng is not None else np.random.default_rng()
        y = np.asarray(waveform, dtype=np.float32)
        if train:
            y = augment_waveform(y, rng, self.cfg)
        spec = log_mel_spectrogram(y, self.cfg)
        if train:
            spec = spec_augment(spec, rng, self.cfg)
        spec = self.normalize_mel(spec)
        return spec[np.newaxis, ...]

    # -- persistence --------------------------------------------------------
    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "mel_mean": self.mel_mean_,
                    "mel_std": self.mel_std_,
                    "sample_rate": int(self.cfg.speech.sample_rate),
                    "duration_sec": float(self.cfg.speech.duration_sec),
                    "target_length": self.target_length,
                    "mel_shape": list(self.mel_shape),
                    "n_mels": int(self.cfg.speech.mel.n_mels),
                    "hop_length": int(self.cfg.speech.mel.hop_length),
                    "n_fft": int(self.cfg.speech.mel.n_fft),
                    "trim_top_db": int(self.cfg.speech.trim_top_db),
                    "fitted_on": "train actors only",
                },
                fh, indent=2,
            )
        return path

    @classmethod
    def load(cls, cfg: Config, path: Path | str) -> "SpeechPreprocessor":
        path = Path(path)
        if not path.exists():
            raise DataError(
                f"Speech preprocessor state not found at {path}. Run "
                "`python scripts/01_preprocess.py` first."
            )
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        obj = cls(cfg)
        obj.mel_mean_ = float(payload["mel_mean"])
        obj.mel_std_ = float(payload["mel_std"])
        obj.fitted_ = True
        return obj

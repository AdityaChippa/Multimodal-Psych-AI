"""Raw dataset discovery, validation and manifest construction.

This module is the only place that touches ``data/raw/``. It turns the three
loosely-specified dataset folders into three strict, validated manifests:

===========  ==============================================================
numeric      ``pandas.DataFrame`` of 4000 rows, columns validated by name
speech       ``pandas.DataFrame`` of 1440 rows — one per wav, with the seven
             RAVDESS filename fields parsed out and the stress label attached
facial       ``pandas.DataFrame`` of 28,709 rows — one per image, with the
             emotion index and the stress label attached
===========  ==============================================================

Every manifest carries a ``stress_label`` column produced by the organisers'
mapping tables (``mappings.speech_to_stress`` / ``mappings.facial_to_stress``),
applied exactly as specified. The two tables contradict each other on ``Angry``
and ``Disgust``; that is deliberate and is quantified in
``reports/mapping_sensitivity.md``.

Failure policy
--------------
Structural problems (a missing folder, an unparseable filename, a missing
required column) raise :class:`DataError` with a message that names the file
and says what to do. Count deviations from the specification (e.g. a copy of
FER2013 with 28,708 images) are recorded as warnings and reported, but do not
stop the run — the deviation is written into the dataset summary so it appears
in the report rather than silently changing the results.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.config import Config, get_logger

__all__ = [
    "DataError",
    "ValidationReport",
    "ModalityReport",
    "normalize_stress_label",
    "parse_ravdess_filename",
    "load_numeric_raw",
    "scan_speech",
    "scan_facial",
    "validate_raw",
    "dataset_summary",
]

logger = get_logger(__name__)

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")
AUDIO_EXTENSIONS = (".wav",)

# Canonical class spelling keyed by a normalised form, so "Mild Stress",
# "mild_stress" and "MILD-STRESS" all resolve to "Mild_Stress".
_CANONICAL_STRESS = {
    "healthy": "Healthy",
    "mildstress": "Mild_Stress",
    "moderatestress": "Moderate_Stress",
    "severestress": "Severe_Stress",
}

# FER2013 folders are named either by index or by emotion name, in any casing.
_FACIAL_FOLDER_ALIASES = {
    "0": "Angry", "angry": "Angry", "anger": "Angry",
    "1": "Disgust", "disgust": "Disgust", "disgusted": "Disgust",
    "2": "Fear", "fear": "Fear", "fearful": "Fear",
    "3": "Happy", "happy": "Happy", "happiness": "Happy",
    "4": "Sad", "sad": "Sad", "sadness": "Sad",
    "5": "Surprise", "surprise": "Surprise", "surprised": "Surprise",
    "6": "Neutral", "neutral": "Neutral",
}

_RAVDESS_RE = re.compile(r"^(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})$")


class DataError(RuntimeError):
    """Raised when ``data/raw/`` is missing, misshapen or unreadable."""


@dataclass
class ModalityReport:
    """Validation outcome for one modality."""

    name: str
    ok: bool
    n_found: int
    n_expected: int
    root: Path | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def render(self) -> str:
        mark = "OK  " if self.ok else "FAIL"
        head = (
            f"[{mark}] {self.name:<8s} found {self.n_found:>6,d} / "
            f"expected {self.n_expected:>6,d}   {self.root or '<missing>'}"
        )
        lines = [head]
        for w in self.warnings:
            lines.append(f"         warning: {w}")
        for e in self.errors:
            lines.append(f"         error:   {e}")
        return "\n".join(lines)


@dataclass
class ValidationReport:
    """Aggregate validation outcome across all three modalities."""

    modalities: list[ModalityReport]

    @property
    def ok(self) -> bool:
        return all(m.ok for m in self.modalities)

    def render(self) -> str:
        width = 78
        lines = ["=" * width, "RAW DATA VALIDATION".center(width), "=" * width]
        lines += [m.render() for m in self.modalities]
        lines.append("-" * width)
        if self.ok:
            n_warn = sum(len(m.warnings) for m in self.modalities)
            suffix = f" ({n_warn} warning(s) — see above)" if n_warn else ""
            lines.append(f"RESULT: all three modalities usable{suffix}")
        else:
            failed = ", ".join(m.name for m in self.modalities if not m.ok)
            lines.append(f"RESULT: FAILED for {failed}")
            lines.append("See data/raw/README.md for the expected layout.")
        lines.append("=" * width)
        return "\n".join(lines)

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise DataError("\n" + self.render())


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def normalize_stress_label(value: str) -> str:
    """Map any reasonable spelling of a class name onto the canonical form."""
    key = re.sub(r"[^a-z]", "", str(value).strip().lower())
    try:
        return _CANONICAL_STRESS[key]
    except KeyError as exc:
        raise DataError(
            f"Unrecognised Mental_Health_Status value {value!r}. Expected one of "
            "Healthy / Mild_Stress / Moderate_Stress / Severe_Stress "
            "(spaces or hyphens instead of underscores are accepted)."
        ) from exc


def _iter_files(root: Path, extensions: Sequence[str]) -> Iterable[Path]:
    """Yield files under ``root`` (recursively) whose suffix matches, sorted.

    Sorting makes discovery order deterministic across operating systems, which
    matters because file order feeds the split RNG.
    """
    exts = {e.lower() for e in extensions}
    return sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts),
        key=lambda p: p.relative_to(root).as_posix(),
    )


def parse_ravdess_filename(path: Path | str) -> dict:
    """Parse a 7-part RAVDESS identifier into its fields.

    ``03-01-06-01-02-01-12.wav`` ->
    ``{modality: 3, vocal_channel: 1, emotion_code: 6, intensity: 1,
    statement: 2, repetition: 1, actor: 12, sex: 'female'}``

    Raises :class:`DataError` on anything that does not match the 7-part form,
    because a silently skipped file would quietly change the class counts.
    """
    stem = Path(path).stem
    match = _RAVDESS_RE.match(stem)
    if match is None:
        raise DataError(
            f"Speech filename {stem!r} is not a 7-part RAVDESS identifier "
            "(e.g. 03-01-06-01-02-01-12.wav). Remove non-RAVDESS files from "
            "data/raw/speech/ — see data/raw/README.md."
        )
    modality, channel, emotion, intensity, statement, repetition, actor = (
        int(g) for g in match.groups()
    )
    if not 1 <= emotion <= 8:
        raise DataError(f"{stem}: emotion code {emotion} outside 01-08.")
    if not 1 <= actor <= 24:
        raise DataError(f"{stem}: actor id {actor} outside 01-24.")
    return {
        "modality": modality,
        "vocal_channel": channel,
        "emotion_code": emotion,
        "intensity": intensity,
        "statement": statement,
        "repetition": repetition,
        "actor": actor,
        "sex": "male" if actor % 2 == 1 else "female",
    }


# ---------------------------------------------------------------------------
# Numeric
# ---------------------------------------------------------------------------
def load_numeric_raw(cfg: Config, validate: bool = True) -> pd.DataFrame:
    """Load and validate the numeric table.

    Returns a DataFrame with the 18 features, the canonicalised
    ``Mental_Health_Status`` and the three severity scores. Row order is the
    file's own order; a ``row_id`` column is added so that a virtual
    participant can always be traced back to its source row.
    """
    csv_path = Path(cfg.paths.numeric_csv)
    if not csv_path.exists():
        # Tolerate a differently-named single CSV inside data/raw/numeric/.
        parent = csv_path.parent
        candidates = sorted(parent.glob("*.csv")) if parent.is_dir() else []
        if len(candidates) == 1:
            logger.warning(
                "Expected %s but found %s instead — using it. Set paths.numeric_csv "
                "in config.yaml to silence this.", csv_path.name, candidates[0].name,
            )
            csv_path = candidates[0]
        else:
            raise DataError(
                f"Numeric CSV not found at {csv_path}.\n"
                f"Place the 4000-row CSV there (or point paths.numeric_csv at it). "
                f"{'Found several CSVs: ' + ', '.join(c.name for c in candidates) if candidates else ''}\n"
                "See data/raw/README.md."
            )

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    features = list(cfg.numeric.base_features)
    target_cat = cfg.numeric.target_categorical
    targets_num = list(cfg.labels.regression_targets)
    required = features + [target_cat] + targets_num

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataError(
            f"{csv_path.name} is missing required column(s): {missing}.\n"
            f"Found columns: {list(df.columns)}\n"
            "Column names must match data/raw/README.md exactly (do not rename them; "
            "if your file differs, edit numeric.base_features in config.yaml)."
        )

    df = df[required].copy()
    df[target_cat] = df[target_cat].map(normalize_stress_label)

    if validate:
        _validate_numeric_frame(cfg, df, csv_path)

    df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))
    return df


def _validate_numeric_frame(cfg: Config, df: pd.DataFrame, source: Path) -> None:
    features = list(cfg.numeric.base_features)
    n_expected = int(cfg.numeric.n_rows_expected)
    if len(df) != n_expected:
        logger.warning(
            "%s has %d rows, specification says %d. Continuing with what is present.",
            source.name, len(df), n_expected,
        )

    non_numeric = [
        c for c in features + list(cfg.labels.regression_targets)
        if not pd.api.types.is_numeric_dtype(df[c])
    ]
    if non_numeric:
        raise DataError(
            f"Column(s) {non_numeric} in {source.name} are not numeric. Check for "
            "stray text, thousands separators or a duplicated header row."
        )

    n_null = int(df.isna().sum().sum())
    if n_null:
        logger.warning(
            "%d missing value(s) in the numeric table; they are median-imputed "
            "using TRAIN-split statistics only.", n_null,
        )

    for target, (lo, hi) in cfg.labels.regression_ranges.items():
        series = df[target].dropna()
        if len(series) and (series.min() < lo or series.max() > hi):
            logger.warning(
                "%s ranges [%.2f, %.2f], specification says [%d, %d]. Values are "
                "used as-is; the range is only used for website gauge scaling.",
                target, series.min(), series.max(), lo, hi,
            )

    present = set(df[cfg.numeric.target_categorical].unique())
    expected = set(cfg.labels.stress_classes)
    if not present <= expected:
        raise DataError(f"Unexpected class labels: {sorted(present - expected)}")
    if present != expected:
        logger.warning("Class(es) absent from the numeric table: %s", sorted(expected - present))


# ---------------------------------------------------------------------------
# Speech
# ---------------------------------------------------------------------------
def scan_speech(cfg: Config, mapping: str = "speech_to_stress") -> pd.DataFrame:
    """Build the speech manifest by parsing every wav filename.

    ``mapping`` selects which emotion->stress table to apply; the sensitivity
    analysis passes the harmonized table instead of the default one.
    """
    root = Path(cfg.paths.speech_dir)
    if not root.is_dir():
        raise DataError(
            f"Speech folder not found at {root}. Place the 1440 RAVDESS wav files "
            "there (Actor_01/ ... Actor_24/ subfolders, or flat). "
            "See data/raw/README.md."
        )

    files = list(_iter_files(root, AUDIO_EXTENSIONS))
    if not files:
        raise DataError(
            f"No .wav files found under {root}. If the archive is still zipped, "
            "extract it first."
        )

    emotions = list(cfg.labels.speech_emotions)  # index 0 == code 01
    table = _resolve_mapping(cfg, mapping, "speech")

    records = []
    for path in files:
        fields = parse_ravdess_filename(path)
        emotion = emotions[fields["emotion_code"] - 1]
        records.append(
            {
                "sample_id": path.stem,
                "path": str(path),
                "emotion": emotion,
                "stress_label": table[emotion],
                **fields,
            }
        )

    df = pd.DataFrame.from_records(records)
    df.insert(0, "index", np.arange(len(df), dtype=np.int64))

    # Song recordings (vocal_channel 02) are not part of the 1440-file speech
    # set; drop them loudly rather than mixing two elicitation styles.
    n_song = int((df["vocal_channel"] == 2).sum())
    if n_song:
        logger.warning("Dropping %d song recording(s) (vocal_channel=02).", n_song)
        df = df[df["vocal_channel"] == 1].reset_index(drop=True)
        df["index"] = np.arange(len(df), dtype=np.int64)

    return df


# ---------------------------------------------------------------------------
# Facial
# ---------------------------------------------------------------------------
def _resolve_facial_folder(name: str) -> str | None:
    return _FACIAL_FOLDER_ALIASES.get(re.sub(r"[^a-z0-9]", "", name.strip().lower()))


def scan_facial(cfg: Config, mapping: str = "facial_to_stress") -> pd.DataFrame:
    """Build the facial manifest by walking the seven emotion folders."""
    root = Path(cfg.paths.facial_dir)
    if not root.is_dir():
        raise DataError(
            f"Facial folder not found at {root}. Place the seven FER2013 emotion "
            "folders there. See data/raw/README.md."
        )

    emotions = list(cfg.labels.facial_emotions)  # canonical index order 0..6
    emotion_to_index = {e: i for i, e in enumerate(emotions)}
    table = _resolve_mapping(cfg, mapping, "facial")

    subdirs = sorted(p for p in root.iterdir() if p.is_dir())
    if not subdirs:
        raise DataError(
            f"{root} contains no subfolders. Expected seven emotion folders named "
            "0-6 or by emotion name."
        )

    resolved: dict[str, Path] = {}
    unknown: list[str] = []
    for sub in subdirs:
        emotion = _resolve_facial_folder(sub.name)
        if emotion is None:
            unknown.append(sub.name)
            continue
        if emotion in resolved:
            raise DataError(
                f"Two folders map to emotion {emotion!r}: {resolved[emotion].name} "
                f"and {sub.name}. Keep only one."
            )
        resolved[emotion] = sub

    if unknown:
        logger.warning("Ignoring unrecognised folder(s) under %s: %s", root, unknown)
    missing = [e for e in emotions if e not in resolved]
    if missing:
        raise DataError(
            f"No folder found for emotion(s) {missing} under {root}. Folders may be "
            f"named 0-6 or by name. Present: {[p.name for p in subdirs]}"
        )

    records = []
    for emotion in emotions:
        for path in _iter_files(resolved[emotion], IMAGE_EXTENSIONS):
            records.append(
                {
                    "sample_id": f"{emotion}/{path.name}",
                    "path": str(path),
                    "emotion": emotion,
                    "emotion_index": emotion_to_index[emotion],
                    "stress_label": table[emotion],
                }
            )

    if not records:
        raise DataError(f"No images found under {root} — the folders are empty.")

    df = pd.DataFrame.from_records(records)
    df.insert(0, "index", np.arange(len(df), dtype=np.int64))
    return df


def _resolve_mapping(cfg: Config, mapping: str, modality: str) -> dict:
    """Return an emotion->stress dict for ``modality``.

    ``mapping`` is either a key under ``mappings`` (``speech_to_stress``,
    ``facial_to_stress``) or ``"harmonized"``, which selects
    ``mappings.harmonized_to_stress.<modality>`` — used only by the sensitivity
    analysis in ``reports/mapping_sensitivity.md``.
    """
    if mapping == "harmonized":
        return dict(cfg.mappings.harmonized_to_stress[modality].to_dict())
    if mapping not in cfg.mappings:
        raise DataError(
            f"Unknown mapping {mapping!r}. Available: "
            f"{[k for k in cfg.mappings]} or 'harmonized'."
        )
    return dict(cfg.mappings[mapping].to_dict())


# ---------------------------------------------------------------------------
# Validation entry point (used by scripts/01_preprocess.py --validate-only)
# ---------------------------------------------------------------------------
def validate_raw(cfg: Config) -> ValidationReport:
    """Check all three raw datasets and return a printable report.

    Never raises for a *countable* deviation — only for structural problems
    that make the data unusable. Call :meth:`ValidationReport.raise_if_failed`
    to convert failures into a :class:`DataError`.
    """
    reports: list[ModalityReport] = []

    # --- numeric ---
    rep = ModalityReport("numeric", True, 0, int(cfg.numeric.n_rows_expected))
    try:
        df = load_numeric_raw(cfg, validate=True)
        rep.n_found = len(df)
        rep.root = Path(cfg.paths.numeric_csv).parent
        counts = df[cfg.numeric.target_categorical].value_counts().to_dict()
        rep.details["class_counts"] = {k: int(v) for k, v in counts.items()}
        rep.details["n_missing"] = int(df.isna().sum().sum())
        if rep.n_found != rep.n_expected:
            rep.warnings.append(f"{rep.n_found} rows, specification says {rep.n_expected}")
        if rep.details["n_missing"]:
            rep.warnings.append(f"{rep.details['n_missing']} missing cell(s), median-imputed from train")
    except DataError as exc:
        rep.ok = False
        rep.errors.append(str(exc).replace("\n", "\n                  "))
    reports.append(rep)

    # --- speech ---
    rep = ModalityReport("speech", True, 0, int(cfg.speech.n_files_expected))
    try:
        df = scan_speech(cfg)
        rep.n_found = len(df)
        rep.root = Path(cfg.paths.speech_dir)
        counts = df["emotion"].value_counts().to_dict()
        rep.details["emotion_counts"] = {k: int(v) for k, v in counts.items()}
        rep.details["actors"] = sorted(int(a) for a in df["actor"].unique())
        rep.details["stress_counts"] = {
            k: int(v) for k, v in df["stress_label"].value_counts().to_dict().items()
        }
        if rep.n_found != rep.n_expected:
            rep.warnings.append(f"{rep.n_found} files, specification says {rep.n_expected}")
        expected_actors = set(
            list(cfg.speech.split.train_actors)
            + list(cfg.speech.split.val_actors)
            + list(cfg.speech.split.test_actors)
        )
        absent = sorted(expected_actors - set(rep.details["actors"]))
        if absent:
            rep.warnings.append(f"no files for actor(s) {absent} — their split will be smaller")
        for emotion, expected in (("neutral", 96),):
            got = rep.details["emotion_counts"].get(emotion, 0)
            if got != expected:
                rep.warnings.append(f"{emotion}: {got} files, specification says {expected}")
    except DataError as exc:
        rep.ok = False
        rep.errors.append(str(exc).replace("\n", "\n                  "))
    reports.append(rep)

    # --- facial ---
    rep = ModalityReport("facial", True, 0, int(cfg.facial.n_images_expected))
    try:
        df = scan_facial(cfg)
        rep.n_found = len(df)
        rep.root = Path(cfg.paths.facial_dir)
        counts = {k: int(v) for k, v in df["emotion"].value_counts().to_dict().items()}
        rep.details["emotion_counts"] = counts
        rep.details["stress_counts"] = {
            k: int(v) for k, v in df["stress_label"].value_counts().to_dict().items()
        }
        for emotion, expected in cfg.facial.expected_counts.to_dict().items():
            got = counts.get(emotion, 0)
            if got != int(expected):
                rep.warnings.append(f"{emotion}: {got} images, specification says {expected}")
        if rep.n_found != rep.n_expected:
            rep.warnings.append(f"{rep.n_found} images total, specification says {rep.n_expected}")
        imbalance = max(counts.values()) / max(min(counts.values()), 1)
        rep.details["imbalance_ratio"] = round(float(imbalance), 2)
    except DataError as exc:
        rep.ok = False
        rep.errors.append(str(exc).replace("\n", "\n                  "))
    reports.append(rep)

    return ValidationReport(reports)


def dataset_summary(cfg: Config) -> dict:
    """Structured dataset statistics, written to artifacts/metrics/ by script 01.

    Consumed by the EDA notebook and by the website's /about page, so that even
    the dataset description on the site comes from a JSON artifact rather than
    being typed in by hand.
    """
    report = validate_raw(cfg)
    report.raise_if_failed()

    numeric = load_numeric_raw(cfg)
    speech = scan_speech(cfg)
    facial = scan_facial(cfg)

    feature_stats = {}
    for col in cfg.numeric.base_features:
        s = numeric[col]
        feature_stats[col] = {
            "mean": float(s.mean()), "std": float(s.std()),
            "min": float(s.min()), "max": float(s.max()),
            "median": float(s.median()), "n_missing": int(s.isna().sum()),
        }

    target_stats = {}
    for col in cfg.labels.regression_targets:
        s = numeric[col]
        target_stats[col] = {
            "mean": float(s.mean()), "std": float(s.std()),
            "min": float(s.min()), "max": float(s.max()),
            "declared_range": list(cfg.labels.regression_ranges[col]),
        }

    def _counts(frame: pd.DataFrame, col: str) -> dict:
        return {k: int(v) for k, v in frame[col].value_counts().to_dict().items()}

    facial_counts = _counts(facial, "emotion")
    return {
        "numeric": {
            "n_rows": int(len(numeric)),
            "n_features": len(cfg.numeric.base_features),
            "class_counts": _counts(numeric, cfg.numeric.target_categorical),
            "feature_stats": feature_stats,
            "target_stats": target_stats,
        },
        "speech": {
            "n_files": int(len(speech)),
            "emotion_counts": _counts(speech, "emotion"),
            "stress_counts": _counts(speech, "stress_label"),
            "actor_counts": {str(k): int(v) for k, v in speech["actor"].value_counts().items()},
            "sex_counts": _counts(speech, "sex"),
            "intensity_counts": {str(k): int(v) for k, v in speech["intensity"].value_counts().items()},
        },
        "facial": {
            "n_images": int(len(facial)),
            "emotion_counts": facial_counts,
            "stress_counts": _counts(facial, "stress_label"),
            "imbalance_ratio": round(max(facial_counts.values()) / max(min(facial_counts.values()), 1), 2),
        },
        "mapping_note": (
            "The organisers' speech and facial tables disagree on Angry and Disgust. "
            "Each table is applied to its own modality exactly as specified; the "
            "effect of harmonising them is quantified in reports/mapping_sensitivity.md."
        ),
    }

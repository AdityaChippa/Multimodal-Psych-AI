"""Hash-keyed caching for intermediate artifacts.

Every preprocessing and training script is idempotent: run it twice and the
second run reuses what the first produced. That is only safe if the cache knows
*what the artifact was built from*, so each cached file gets a sidecar
``<name>.meta.json`` holding a key derived from:

* the relevant sections of ``config.yaml`` (via :func:`src.config.config_hash`), and
* a fingerprint of the input files (count, total size, newest mtime).

Change a hyperparameter, swap the dataset, or add a wav file, and the key
changes, so the artifact is rebuilt. Change nothing and it is loaded from disk.
``--force`` bypasses the check entirely.

Large numeric caches (waveforms, image tensors) are stored as ``.npy`` and can
be opened as a memory map, so a 380 MB waveform cache costs almost no RAM.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from src.config import Config, config_hash, get_logger

__all__ = [
    "fingerprint_files",
    "build_cache_key",
    "cache_is_valid",
    "write_cache_meta",
    "read_cache_meta",
    "get_or_build_array",
    "get_or_build_frame",
    "save_json",
    "load_json",
    "sanitize_for_json",
    "progress",
]

logger = get_logger(__name__)

META_SUFFIX = ".meta.json"
CACHE_FORMAT_VERSION = 1


def progress(iterable: Iterable, cfg: Config | None = None, **kwargs) -> Iterable:
    """Wrap ``iterable`` in a tqdm bar when enabled and available.

    Progress bars are cosmetic, so a missing tqdm must never stop a run: the
    import is attempted only when ``runtime.progress_bars`` is on, and falls
    back to the bare iterable otherwise. This keeps the pipeline runnable on a
    minimal install and inside notebooks that capture stderr.
    """
    enabled = True if cfg is None else bool(cfg.runtime.progress_bars)
    if not enabled:
        return iterable
    try:
        from tqdm.auto import tqdm  # noqa: PLC0415 - optional dependency
    except ImportError:
        logger.debug("tqdm not installed; continuing without progress bars.")
        return iterable
    kwargs.setdefault("leave", False)
    return tqdm(iterable, **kwargs)


def fingerprint_files(paths: Iterable[str | Path]) -> str:
    """Cheap, order-independent fingerprint of a set of input files.

    Uses (count, total bytes, newest mtime) rather than hashing contents —
    hashing 28,709 images on every run would cost more than the preprocessing
    it protects. Editing a file in place without changing its size still bumps
    the mtime, so the common failure modes are covered.
    """
    count = 0
    total_size = 0
    newest = 0.0
    for p in paths:
        try:
            st = Path(p).stat()
        except OSError:
            continue
        count += 1
        total_size += st.st_size
        newest = max(newest, st.st_mtime)
    payload = f"{count}:{total_size}:{newest:.0f}"
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def build_cache_key(
    cfg: Config,
    sections: Sequence[str],
    input_paths: Iterable[str | Path] | None = None,
    extra: dict | None = None,
) -> str:
    """Compose a cache key from config sections, input files and extra fields."""
    parts = [
        f"v{CACHE_FORMAT_VERSION}",
        config_hash(cfg, tuple(sections)),
    ]
    if input_paths is not None:
        parts.append(fingerprint_files(input_paths))
    if extra:
        blob = json.dumps(extra, sort_keys=True, default=str).encode()
        parts.append(hashlib.sha256(blob).hexdigest()[:12])
    return "-".join(parts)


def _meta_path(target: Path) -> Path:
    return target.with_name(target.name + META_SUFFIX)


def read_cache_meta(target: Path) -> dict | None:
    meta = _meta_path(Path(target))
    if not meta.exists():
        return None
    try:
        with open(meta, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


def write_cache_meta(target: Path, key: str, extra: dict | None = None) -> None:
    target = Path(target)
    payload = {
        "key": key,
        "target": target.name,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "format_version": CACHE_FORMAT_VERSION,
    }
    if extra:
        payload.update(extra)
    _meta_path(target).parent.mkdir(parents=True, exist_ok=True)
    with open(_meta_path(target), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def cache_is_valid(target: Path, key: str) -> bool:
    """True when ``target`` exists and its sidecar records the same key."""
    target = Path(target)
    if not target.exists():
        return False
    meta = read_cache_meta(target)
    return bool(meta) and meta.get("key") == key


def get_or_build_array(
    target: Path | str,
    key: str,
    build: Callable[[], np.ndarray],
    force: bool = False,
    mmap: bool = True,
    meta_extra: dict | None = None,
) -> np.ndarray:
    """Return a cached ``.npy`` array, building and saving it on a miss.

    ``mmap`` opens the cached file read-only as a memory map, which is what
    keeps the 1440x66150 waveform cache out of RAM.
    """
    target = Path(target)
    if not force and cache_is_valid(target, key):
        logger.info("cache hit  %s", target.name)
        return np.load(target, mmap_mode="r" if mmap else None)

    logger.info("cache miss %s — building", target.name)
    array = build()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    # Write through an open handle: np.save(path) silently appends ".npy" when
    # the filename does not already end in it, which would leave the temp file
    # under a different name than the one we are about to rename.
    with open(tmp, "wb") as fh:
        np.save(fh, array, allow_pickle=False)
    tmp.replace(target)  # atomic: a killed run never leaves a half-written cache
    write_cache_meta(
        target, key,
        {"shape": list(array.shape), "dtype": str(array.dtype),
         "size_mb": round(array.nbytes / 1e6, 1), **(meta_extra or {})},
    )
    return np.load(target, mmap_mode="r" if mmap else None) if mmap else array


def get_or_build_frame(
    target: Path | str,
    key: str,
    build: Callable[[], pd.DataFrame],
    force: bool = False,
    meta_extra: dict | None = None,
) -> pd.DataFrame:
    """Return a cached parquet DataFrame, building and saving it on a miss."""
    target = Path(target)
    if not force and cache_is_valid(target, key):
        logger.info("cache hit  %s", target.name)
        return pd.read_parquet(target)

    logger.info("cache miss %s — building", target.name)
    frame = build()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(target)
    write_cache_meta(
        target, key,
        {"n_rows": int(len(frame)), "columns": list(frame.columns), **(meta_extra or {})},
    )
    return frame


def sanitize_for_json(value: Any) -> Any:
    """Replace every non-finite float with None, recursively.

    Python's ``json`` writes bare ``NaN`` / ``Infinity`` tokens, which are **not
    valid JSON**: the browser's ``JSON.parse`` throws on them. A single NaN
    anywhere — an undefined ROC-AUC, an R^2 on a constant target, a diverged
    loss in a training history — silently makes the whole artifact unreadable to
    the website, which then falls back to its placeholder state and shows dashes
    everywhere. Converting to ``null`` keeps the file parseable and lets the UI
    render "—" for that one field instead of losing the entire document.
    """
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (np.floating,)):
        as_float = float(value)
        return as_float if math.isfinite(as_float) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return sanitize_for_json(value.tolist())
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    return value


def save_json(target: Path | str, payload: Any, indent: int = 2) -> Path:
    """Write JSON atomically, as strictly valid JSON the browser can parse."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        # allow_nan=False turns any missed non-finite value into a loud error at
        # write time rather than a silently broken website.
        json.dump(sanitize_for_json(payload), fh, indent=indent,
                  default=_json_default, allow_nan=False)
    tmp.replace(target)
    return target


def load_json(target: Path | str) -> Any:
    with open(Path(target), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if np.isfinite(value) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")
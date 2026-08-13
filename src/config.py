"""Central configuration access for multimodal-psych-ai.

Everything in the pipeline reads its settings through this module. There are no
hardcoded hyperparameters anywhere else in ``src/`` or ``scripts/``.

Typical use::

    from src.config import load_config, set_all_seeds, get_device

    cfg = load_config(profile="fast")
    set_all_seeds(cfg.seed.global_)
    device = get_device(cfg)
    df = pd.read_csv(cfg.paths.numeric_csv)      # already an absolute Path

The returned object is a :class:`Config` — a recursive attribute-access wrapper
around the parsed YAML. Dotted access (``cfg.fusion.train.epochs``) and mapping
access (``cfg["fusion"]["train"]["epochs"]``) both work, and every key under
``paths`` is resolved to an absolute :class:`pathlib.Path` against the
repository root.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
import warnings
from pathlib import Path
from typing import Any, Iterator, Mapping, MutableMapping

import numpy as np
import yaml

__all__ = [
    "Config",
    "REPO_ROOT",
    "DEFAULT_CONFIG_PATH",
    "load_config",
    "set_all_seeds",
    "get_device",
    "ensure_directories",
    "config_hash",
    "get_logger",
]

# Repository root = parent of the directory holding this file (src/ -> repo/).
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "config.yaml"

# Keys under `paths:` are resolved relative to REPO_ROOT.
_PATH_SECTION = "paths"

# `global` is a Python keyword, so it is exposed as `global_` on attribute
# access. Mapping access with the original key still works.
_KEYWORD_ALIASES = {"global": "global_", "lambda": "lambda_", "class": "class_"}

_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s"
_LOG_DATEFMT = "%H:%M:%S"


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing, malformed or incomplete."""


class Config(Mapping):
    """Immutable, recursive attribute-access view over a nested mapping."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]):
        object.__setattr__(self, "_data", dict(data))

    # -- mapping protocol ---------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        try:
            value = self._data[key]
        except KeyError as exc:  # pragma: no cover - trivial
            raise KeyError(
                f"Config key {key!r} not found. Available keys: "
                f"{sorted(self._data)}"
            ) from exc
        return _wrap(value)

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    # -- pickling -----------------------------------------------------------
    def __reduce__(self):
        # DataLoader workers on Windows and macOS use `spawn`, which pickles the
        # dataset and therefore this config. Without an explicit reducer, pickle
        # recreates the object without calling __init__, leaving the `_data`
        # slot unset — and __getattr__ below then recurses on `_data` until the
        # stack is exhausted. Reconstructing through __init__ avoids that.
        return (Config, (self._data,))

    # -- attribute access ---------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        # `_data` and dunder lookups must never reach the body below: if `_data`
        # is not yet set, looking it up would call this method again.
        if name == "_data" or name.startswith("__"):
            raise AttributeError(name)
        if name in self._data:
            return _wrap(self._data[name])
        for original, alias in _KEYWORD_ALIASES.items():
            if name == alias and original in self._data:
                return _wrap(self._data[original])
        raise AttributeError(
            f"Config has no entry {name!r}. Available: {sorted(self._data)}"
        )

    def __setattr__(self, name: str, value: Any) -> None:  # pragma: no cover
        raise AttributeError(
            "Config is immutable. Change config.yaml or use cfg.with_overrides()."
        )

    # -- conveniences -------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        return _wrap(self._data[key]) if key in self._data else default

    def to_dict(self) -> dict:
        """Return a plain, JSON-serialisable deep copy (Paths become strings)."""
        return _to_plain(self._data)

    def with_overrides(self, overrides: Mapping[str, Any]) -> "Config":
        """Return a new Config with ``overrides`` deep-merged on top."""
        return Config(_deep_merge(copy.deepcopy(self._data), overrides))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Config({sorted(self._data)})"


def _wrap(value: Any) -> Any:
    if isinstance(value, Config):
        return value
    if isinstance(value, Mapping):
        return Config(value)
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _to_plain(value: Any) -> Any:
    if isinstance(value, Config):
        return _to_plain(value._data)
    if isinstance(value, Mapping):
        return {k: _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _deep_merge(base: MutableMapping[str, Any], override: Mapping[str, Any]) -> dict:
    """Recursively merge ``override`` into ``base`` and return ``base``.

    Dict values merge key-by-key; every other type (including lists) replaces
    wholesale. ``None`` in the override is a meaningful value and replaces the
    base entry — this is how ``profiles.full.facial.subsample_per_class: null``
    switches subsampling off.
    """
    for key, value in override.items():
        if (
            key in base
            and isinstance(base[key], MutableMapping)
            and isinstance(value, Mapping)
        ):
            _deep_merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return dict(base)


def _resolve_paths(data: MutableMapping[str, Any], root: Path) -> None:
    """Convert every entry under ``paths:`` into an absolute Path, in place."""
    paths = data.get(_PATH_SECTION)
    if not isinstance(paths, MutableMapping):
        raise ConfigError("config.yaml must contain a top-level `paths:` section.")
    for key, value in paths.items():
        if isinstance(value, str):
            paths[key] = (root / value).resolve()


# Sections that must be present for any script to run. Checked at load time so
# a truncated or hand-edited config fails immediately with a clear message
# rather than deep inside a training loop.
_REQUIRED_SECTIONS = (
    "project", "seed", "determinism", "paths", "labels", "mappings",
    "numeric", "speech", "facial", "numeric_models", "virtual_participants",
    "fusion", "ablation", "evaluation", "explainability", "embeddings_3d",
    "onnx", "web_artifacts", "backend", "runtime", "profiles",
)


def _validate(data: Mapping[str, Any]) -> None:
    missing = [s for s in _REQUIRED_SECTIONS if s not in data]
    if missing:
        raise ConfigError(
            "config.yaml is missing required section(s): "
            + ", ".join(missing)
            + ". Restore the file from the repository — it is the single source "
              "of truth for every hyperparameter."
        )

    classes = data["labels"]["stress_classes"]
    if len(classes) != 4 or len(set(classes)) != 4:
        raise ConfigError(
            f"labels.stress_classes must contain exactly 4 unique classes, got {classes!r}"
        )

    # Every emotion in both mapping tables must resolve to a declared class.
    for table_name in ("speech_to_stress", "facial_to_stress"):
        for emotion, stress in data["mappings"][table_name].items():
            if stress not in classes:
                raise ConfigError(
                    f"mappings.{table_name}[{emotion!r}] = {stress!r}, which is not "
                    f"one of labels.stress_classes ({classes})."
                )

    # The three regression scores must never reach a classifier.
    excluded = set(data["numeric"]["leakage_test"]["excluded_from_classifier"])
    targets = set(data["labels"]["regression_targets"])
    if excluded != targets:
        raise ConfigError(
            "numeric.leakage_test.excluded_from_classifier must exactly match "
            f"labels.regression_targets. Got {sorted(excluded)} vs {sorted(targets)}."
        )

    # Speech actors must partition 1..24 with no overlap (speaker independence).
    split = data["speech"]["split"]
    actor_sets = {k: set(split[k]) for k in ("train_actors", "val_actors", "test_actors")}
    union = set().union(*actor_sets.values())
    total = sum(len(v) for v in actor_sets.values())
    if union != set(range(1, 25)) or total != 24:
        raise ConfigError(
            "speech.split actor lists must partition actors 1-24 exactly once "
            "(speaker-independent split). Overlapping or missing actors would "
            f"leak speaker identity. Got: { {k: sorted(v) for k, v in actor_sets.items()} }"
        )

    for name, section in (("numeric", data["numeric"]["split"]),
                          ("facial", data["facial"]["split"])):
        total_frac = section["train"] + section["val"] + section["test"]
        if abs(total_frac - 1.0) > 1e-9:
            raise ConfigError(
                f"{name}.split fractions must sum to 1.0, got {total_frac}."
            )

    if data["evaluation"]["headline_metric"] != "macro_f1":
        raise ConfigError(
            "evaluation.headline_metric must be 'macro_f1' — the class imbalance "
            "(Disgust 436 vs Happy 7215) makes accuracy misleading."
        )


def load_config(
    profile: str | None = None,
    path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load ``config.yaml``, apply a profile, resolve paths and validate.

    Parameters
    ----------
    profile:
        ``"fast"`` or ``"full"``. Values under ``profiles.<name>`` are
        deep-merged over the base config. ``None`` uses the base values as-is.
    path:
        Alternate config file. Defaults to ``<repo>/config.yaml``.
    overrides:
        Extra nested mapping merged last, after the profile. Intended for
        command-line flags (e.g. ``{"speech": {"wav2vec2": {"enabled": True}}}``).
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise ConfigError(
            f"Configuration file not found at {config_path}. Run every command "
            "from the repository root (the folder containing config.yaml)."
        )

    with open(config_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    if not isinstance(data, dict):
        raise ConfigError(f"{config_path} did not parse into a mapping.")

    profiles = data.get("profiles", {}) or {}
    if profile is not None:
        if profile not in profiles:
            raise ConfigError(
                f"Unknown profile {profile!r}. Available profiles: {sorted(profiles)}"
            )
        data = _deep_merge(data, profiles[profile])
    data["active_profile"] = profile or "base"

    if overrides:
        data = _deep_merge(data, overrides)

    _validate(data)
    _resolve_paths(data, REPO_ROOT)
    return Config(data)


def set_all_seeds(seed: int, deterministic: bool = True) -> None:
    """Seed ``random``, ``numpy``, ``torch`` and CUDA, and pin cuDNN behaviour.

    ``torch`` is imported lazily so that lightweight scripts (artifact copying,
    documentation checks) do not pay the import cost.
    """
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # torch genuinely optional for a few utility scripts
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, RuntimeError):  # older torch, or unsupported op
            warnings.warn(
                "torch.use_deterministic_algorithms is unavailable; results may "
                "vary slightly between runs on this build of PyTorch.",
                RuntimeWarning,
                stacklevel=2,
            )


def get_device(cfg: Config | None = None, prefer: str | None = None) -> "Any":
    """Return the torch device implied by ``runtime.device`` (or ``prefer``).

    ``"auto"`` selects CUDA when available, then Apple MPS, then CPU.
    """
    import torch

    requested = (prefer or (cfg.runtime.device if cfg is not None else "auto")).lower()

    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ConfigError(
                "runtime.device is 'cuda' but no CUDA device is visible. Set it to "
                "'auto' in config.yaml, or run with --fast for the CPU profile."
            )
        return torch.device("cuda")
    if requested == "mps":
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_directories(cfg: Config) -> None:
    """Create every output directory named in ``paths``. Safe to call repeatedly.

    Input directories (``data_raw`` and its children) are deliberately not
    created here — a missing raw data folder must fail loudly rather than be
    silently conjured into existence as an empty directory.
    """
    output_keys = (
        "data_processed", "cache_dir", "numeric_processed", "speech_processed",
        "facial_processed", "virtual_participants", "artifacts", "models",
        "metrics", "figures", "web_artifacts", "reports", "logs",
        "web_public_artifacts",
    )
    for key in output_keys:
        target = cfg.paths[key]
        Path(target).mkdir(parents=True, exist_ok=True)


def config_hash(cfg: Config, sections: tuple[str, ...] | None = None) -> str:
    """Stable 12-character hash of the config, used to key intermediate caches.

    A cached artifact is reused only when the hash of the sections it depends on
    is unchanged, which is what makes every script idempotent yet still correct
    after a hyperparameter edit.
    """
    import hashlib

    payload = cfg.to_dict()
    payload.pop("profiles", None)  # inactive profiles must not affect the hash
    if sections is not None:
        payload = {k: payload[k] for k in sections if k in payload}
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def get_logger(name: str, cfg: Config | None = None) -> logging.Logger:
    """Return a configured logger writing to stderr at the configured level."""
    level = getattr(logging, (cfg.runtime.log_level if cfg else "INFO").upper(), logging.INFO)
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


if __name__ == "__main__":  # quick self-check: `python -m src.config`
    import argparse

    parser = argparse.ArgumentParser(description="Inspect the resolved configuration.")
    parser.add_argument("--profile", default=None, choices=[None, "fast", "full"])
    parser.add_argument("--section", default=None, help="Print only this top-level section.")
    args = parser.parse_args()

    conf = load_config(profile=args.profile)
    blob = conf.to_dict()
    if args.section:
        blob = blob.get(args.section, f"<no section named {args.section!r}>")
    print(json.dumps(blob, indent=2, sort_keys=True, default=str))
    print(f"\nprofile={conf.active_profile}  hash={config_hash(conf)}  root={REPO_ROOT}")

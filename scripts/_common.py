"""Shared helpers for the numbered training scripts.

Keeps argument parsing, manifest loading and the printed summary block in one
place so the nine scripts stay short and behave identically.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import Config, ensure_directories, load_config, set_all_seeds  # noqa: E402
from src.data.loaders import DataError  # noqa: E402

BANNER = "=" * 78


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--profile", default="fast", choices=["fast", "full"],
                        help="execution profile from config.yaml")
    parser.add_argument("--force", action="store_true",
                        help="retrain even if a checkpoint already exists")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"],
                        help="override automatic device selection")
    parser.add_argument("--smoke", action="store_true",
                        help="run 2 epochs over a handful of batches to verify the "
                             "pipeline end to end; produces meaningless metrics but "
                             "confirms the run will not fail 15 minutes in")
    return parser


def setup(args) -> Config:
    """Load the config, seed everything and create output directories."""
    overrides: dict = {}
    if getattr(args, "device", None):
        overrides["runtime"] = {"device": args.device}
    if getattr(args, "smoke", False):
        # A smoke run trains for 2 epochs over 4 batches. Those checkpoints must
        # never be reused by a real run: the training scripts skip training when
        # a checkpoint already exists, so a --smoke run followed by --fast would
        # silently evaluate the 2-epoch weights and report them as the result.
        # Redirecting the model directory keeps the two completely separate.
        overrides.setdefault("paths", {})["models"] = "artifacts/models_smoke"
        # Two short epochs everywhere, so a smoke run exercises early stopping,
        # checkpointing and evaluation without training anything useful.
        for section in ("speech", "facial"):
            overrides.setdefault(section, {})["train"] = {
                "epochs": 2, "early_stopping_patience": 2,
            }
        overrides.setdefault("numeric_models", {})["mlp"] = {
            "epochs": 2, "early_stopping_patience": 2,
        }
        overrides.setdefault("fusion", {})["train"] = {
            "epochs": 2, "early_stopping_patience": 2,
        }
    overrides = overrides or None
    cfg = load_config(profile=args.profile, overrides=overrides)
    set_all_seeds(int(cfg.seed.global_),
                  deterministic=bool(cfg.determinism.torch_deterministic_algorithms))
    ensure_directories(cfg)
    return cfg


def load_manifest(cfg: Config, name: str) -> pd.DataFrame:
    path = Path(cfg.paths.data_processed) / "manifests" / f"{name}.parquet"
    if not path.exists():
        raise DataError(
            f"Manifest {path} not found. Run `python scripts/01_preprocess.py` first."
        )
    return pd.read_parquet(path)


def header(stage: str, cfg: Config, device=None) -> None:
    print(BANNER)
    suffix = f"   device={device}" if device is not None else ""
    print(f"{stage}   profile={cfg.active_profile}{suffix}")
    print(BANNER)


def footer(stage: str, elapsed: float, next_command: str) -> None:
    print("\n" + BANNER)
    print(f"{stage} COMPLETE in {elapsed:.1f}s")
    print(f"Next: {next_command}")
    print(BANNER)


def print_metrics(title: str, metrics: dict, keys: list[str] | None = None) -> None:
    print(f"\n{title}")
    for key in (keys or sorted(metrics)):
        value = metrics.get(key)
        if isinstance(value, (int, float, np.floating)):
            print(f"  {key:<28s} {float(value):.4f}")
        elif value is not None:
            print(f"  {key:<28s} {value}")
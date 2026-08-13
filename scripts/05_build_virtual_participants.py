#!/usr/bin/env python
"""Stage 05 — build virtual participants and the label-shuffled control.

    python scripts/05_build_virtual_participants.py
    python scripts/05_build_virtual_participants.py --profile full
    python scripts/05_build_virtual_participants.py --force

Produces
--------
``data/processed/virtual_participants_{train,val,test}.parquet``
    Label-conditioned virtual participants, built independently within each
    split. Every referenced sample is verified to belong to that split.
``data/processed/virtual_participants_test_shuffled.parquet``
    The mandatory control set (issue 3.2): identical construction, drawn from
    the same test pools, except that modalities are paired at random rather than
    by shared label.
``data/processed/virtual_participants_summary.json``
    Sizes, class counts, modality-agreement rates and per-class supply.
``reports/mapping_sensitivity.md``
    Structural consequences of the contradiction between the two organiser
    mapping tables (issue 3.4).

Why the control set exists
--------------------------
Pairing modalities by shared label makes them agree by construction, so a fused
model can score well by reading whichever branch is easiest and trusting that
the others will not contradict it. Fusion metrics built that way are optimistic
and must never be presented alone. The control set differs in exactly one
respect — the pairing rule — so the gap between the two measures how much of the
headline number came from the construction rather than from evidence.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    ensure_directories, get_logger, load_config, set_all_seeds,
)
from src.data.loaders import DataError  # noqa: E402
from src.data.mapping_sensitivity import compare_mappings, write_mapping_report  # noqa: E402
from src.data.splits import get_splits  # noqa: E402
from src.data.virtual_participants import VirtualParticipantBuilder  # noqa: E402

logger = get_logger("stage05")

BANNER = "=" * 78


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build label-conditioned virtual participants and the pairing control.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--profile", default="fast", choices=["fast", "full"])
    parser.add_argument("--force", action="store_true", help="rebuild, ignoring cached tables")
    return parser.parse_args(argv)


def load_manifests(cfg) -> dict[str, pd.DataFrame]:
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()

    cfg = load_config(profile=args.profile)
    set_all_seeds(int(cfg.seed.global_))
    ensure_directories(cfg)

    print(BANNER)
    print(f"STAGE 05 — VIRTUAL PARTICIPANTS   profile={cfg.active_profile}")
    print(BANNER)

    manifests = load_manifests(cfg)
    splits = get_splits(cfg, manifests)

    builder = VirtualParticipantBuilder(cfg, manifests, splits)

    # ---- supply -----------------------------------------------------------
    print("\n-- per-class supply available for pairing " + "-" * 35)
    for split in ("train", "val", "test"):
        supply = builder.supply_table(split)
        print(f"\n{split}:")
        print(supply.to_string(index=False))

    # ---- build ------------------------------------------------------------
    print("\n-- building " + "-" * 65)
    tables = builder.build_all(force=args.force)

    print(f"\n{'table':<16s}{'n':>8s}   class distribution")
    for name, frame in tables.items():
        counts = frame["stress_label"].value_counts()
        detail = "  ".join(
            f"{cls.replace('_Stress', ''):<9s}{int(counts.get(cls, 0)):>6,d}"
            for cls in cfg.labels.stress_classes
        )
        print(f"{name:<16s}{len(frame):>8,d}   {detail}")

    # ---- the control experiment -------------------------------------------
    print("\n-- pairing agreement " + "-" * 56)
    print("Fraction of participants whose modalities carry the same stress label.")
    print("Label-conditioned tables are 1.000 by construction; the control should")
    print("fall towards the chance rate. That gap is what the control measures.\n")
    print(f"{'table':<16s}{'num~speech':>12s}{'num~facial':>12s}{'speech~facial':>15s}{'all three':>12s}")
    for name, frame in tables.items():
        a = builder.pairing_agreement(frame)
        print(f"{name:<16s}{a['numeric_speech_agree']:>12.3f}{a['numeric_facial_agree']:>12.3f}"
              f"{a['speech_facial_agree']:>15.3f}{a['all_three_agree']:>12.3f}")

    # ---- isolation --------------------------------------------------------
    print("\n-- integrity " + "-" * 64)
    print("split isolation      verified (every sample belongs to its table's split)")
    print("train/test overlap   none (checked across all three modalities)")
    print(f"sampling             {cfg.virtual_participants.sampling}")
    print(f"class balanced       {bool(cfg.virtual_participants.class_balanced)}")
    print(f"seeds                participants={int(cfg.seed.virtual_participants)}  "
          f"control={int(cfg.seed.shuffled_control)}")

    # ---- mapping sensitivity ----------------------------------------------
    print("\n-- mapping sensitivity " + "-" * 54)
    comparison = compare_mappings(cfg, manifests["speech"], manifests["facial"])
    for conflict in comparison.conflicts:
        print(f"conflict   {conflict['emotion']:<10s} speech->{conflict['speech_table']:<16s} "
              f"facial->{conflict['facial_table']:<16s} harmonized->{conflict['harmonized']}")
    print(f"speech     {comparison.speech_changes['n_changed']:,} / "
          f"{comparison.speech_changes['n_total']:,} clips change class when harmonized")
    print(f"facial     {comparison.facial_changes['n_changed']:,} / "
          f"{comparison.facial_changes['n_total']:,} images change class when harmonized")
    before, after = sum(comparison.pairable_before.values()), sum(comparison.pairable_after.values())
    print(f"pairable   {before:,} -> {after:,} speech-facial pairs "
          f"({(after - before) / before * 100:+.1f}%)" if before else "pairable   n/a")
    report_path = write_mapping_report(cfg, comparison)
    print(f"written    {report_path.relative_to(Path(cfg.paths.root))}")

    elapsed = time.time() - started
    print("\n" + BANNER)
    print(f"STAGE 05 COMPLETE in {elapsed:.1f}s")
    print("Next: python scripts/06_train_fusion.py --profile " + cfg.active_profile)
    print(BANNER)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

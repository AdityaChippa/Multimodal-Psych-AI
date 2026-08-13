#!/usr/bin/env python
"""Stage 01 — validate ``data/raw/`` and build every preprocessing cache.

    python scripts/01_preprocess.py                  # fast profile (default)
    python scripts/01_preprocess.py --profile full   # full profile
    python scripts/01_preprocess.py --validate-only  # check the data, then exit
    python scripts/01_preprocess.py --force          # ignore caches, rebuild

Produces
--------
``data/processed/manifests/{numeric,speech,facial}.parquet``
    Validated per-modality manifests with the stress label attached.
``data/processed/speech/waveforms.npy``
    ``(n_clips, 66150)`` float32 — trimmed, length-fixed, peak-normalised.
``data/processed/speech/classical_features.npy``
    ``(n_clips, n_features)`` float32 baseline descriptors.
``data/processed/facial/images_u8.npy``
    ``(n_images, 48, 48)`` uint8.
``data/processed/splits.json``
    Per-modality train/val/test index sets, with the actor assignment recorded.
``data/processed/numeric/preprocessor.json``
    Numeric preprocessor state, fitted on the TRAIN split only.
``artifacts/metrics/dataset_summary.json``
    Dataset statistics consumed by the EDA notebook and the website's /about page.
``reports/leakage_analysis.md``
    Target-leakage verdict, probed on the train split only.

Splits are built here rather than in a later script because everything
downstream depends on them: the numeric preprocessor must be fitted on train
only, and the leakage probes must not see val or test. Splits are deterministic
given the config, so any script may call ``src.data.splits.get_splits()``
independently and receive the identical result.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow `python scripts/01_preprocess.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    Config, ensure_directories, get_logger, load_config, set_all_seeds,
)
from src.data.cache import build_cache_key, get_or_build_frame, save_json  # noqa: E402
from src.data.loaders import (  # noqa: E402
    DataError, dataset_summary, load_numeric_raw, scan_facial, scan_speech, validate_raw,
)
from src.data.leakage import run_leakage_analysis, write_leakage_report  # noqa: E402
from src.data.splits import get_splits  # noqa: E402
from src.preprocessing.facial import FacialPreprocessor  # noqa: E402
from src.preprocessing.numeric import NumericPreprocessor  # noqa: E402
from src.preprocessing.speech import SpeechPreprocessor  # noqa: E402

logger = get_logger("stage01")

BANNER = "=" * 78


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate raw data and build preprocessing caches.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--profile", default="fast", choices=["fast", "full"],
                        help="execution profile from config.yaml")
    parser.add_argument("--validate-only", action="store_true",
                        help="check data/raw/ layout and counts, then exit")
    parser.add_argument("--force", action="store_true",
                        help="rebuild every cache, ignoring existing artifacts")
    parser.add_argument("--skip-speech", action="store_true",
                        help="skip the speech cache (useful when iterating on facial)")
    parser.add_argument("--skip-facial", action="store_true",
                        help="skip the facial cache")
    return parser.parse_args(argv)


def build_manifests(cfg: Config, force: bool) -> dict[str, pd.DataFrame]:
    """Build and cache the three validated manifests."""
    root = Path(cfg.paths.data_processed) / "manifests"
    root.mkdir(parents=True, exist_ok=True)
    manifests: dict[str, pd.DataFrame] = {}

    numeric_key = build_cache_key(cfg, ("numeric", "labels", "paths"),
                                  input_paths=[cfg.paths.numeric_csv])
    manifests["numeric"] = get_or_build_frame(
        root / "numeric.parquet", numeric_key,
        lambda: load_numeric_raw(cfg), force=force,
    )

    speech_files = sorted(Path(cfg.paths.speech_dir).rglob("*.wav"))
    speech_key = build_cache_key(cfg, ("speech", "labels", "mappings", "paths"),
                                 input_paths=speech_files)
    manifests["speech"] = get_or_build_frame(
        root / "speech.parquet", speech_key,
        lambda: scan_speech(cfg), force=force,
    )

    facial_key = build_cache_key(cfg, ("facial", "labels", "mappings", "paths"),
                                 input_paths=[cfg.paths.facial_dir])
    manifests["facial"] = get_or_build_frame(
        root / "facial.parquet", facial_key,
        lambda: scan_facial(cfg), force=force,
    )

    return manifests


def summarise(name: str, frame: pd.DataFrame, label_column: str = "stress_label") -> str:
    if label_column not in frame.columns:
        return f"{name:<8s} {len(frame):>6,d} rows"
    counts = frame[label_column].value_counts().to_dict()
    detail = "  ".join(f"{k}={v:,d}" for k, v in sorted(counts.items()))
    return f"{name:<8s} {len(frame):>6,d} rows   {detail}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started = time.time()

    cfg = load_config(profile=args.profile)
    set_all_seeds(int(cfg.seed.global_), deterministic=bool(cfg.determinism.torch_deterministic_algorithms))
    ensure_directories(cfg)

    print(BANNER)
    print(f"STAGE 01 — PREPROCESSING   profile={cfg.active_profile}")
    print(BANNER)

    # ---- validation --------------------------------------------------------
    report = validate_raw(cfg)
    print(report.render())
    if not report.ok:
        print(
            "\nFix the problems above, then re-run. The expected layout is "
            "documented in data/raw/README.md.",
            file=sys.stderr,
        )
        return 1

    if args.validate_only:
        print("\n--validate-only: data layout is usable. Exiting without building caches.")
        return 0

    # ---- manifests ---------------------------------------------------------
    print("\n-- manifests " + "-" * 64)
    manifests = build_manifests(cfg, force=args.force)
    print(summarise("numeric", manifests["numeric"], cfg.numeric.target_categorical))
    print(summarise("speech", manifests["speech"]))
    print(summarise("facial", manifests["facial"]))

    # ---- speech cache ------------------------------------------------------
    speech_pre = SpeechPreprocessor(cfg)
    if args.skip_speech:
        print("\n-- speech: skipped (--skip-speech)")
    else:
        print("\n-- speech cache " + "-" * 61)
        waveforms = speech_pre.build_waveform_cache(manifests["speech"], force=args.force)
        print(f"waveforms      {waveforms.shape}  {waveforms.dtype}  "
              f"{waveforms.nbytes / 1e6:.0f} MB on disk (memory-mapped)")

        classical = speech_pre.build_classical_cache(manifests["speech"], waveforms, force=args.force)
        print(f"classical      {classical.shape}  {classical.dtype}")

        # Mel statistics are fitted on TRAIN ACTORS ONLY. The actor lists are
        # fixed in config.yaml, so this does not depend on stage 03's splits and
        # still cannot see val or test.
        train_actors = set(int(a) for a in cfg.speech.split.train_actors)
        train_rows = manifests["speech"].index[
            manifests["speech"]["actor"].isin(train_actors)
        ].to_numpy()
        if train_rows.size == 0:
            raise DataError(
                "No speech clips belong to the configured train actors "
                f"{sorted(train_actors)} — check data/raw/speech/."
            )
        speech_pre.fit_mel_stats(waveforms, train_rows)
        state = speech_pre.save(Path(cfg.paths.speech_processed) / "speech_preprocessor.json")
        print(f"mel stats      mean={speech_pre.mel_mean_:.3f} std={speech_pre.mel_std_:.3f} "
              f"(from {len(train_rows)} train-actor clips) -> {state.name}")

        example = speech_pre.to_model_input(np.asarray(waveforms[0]), train=False)
        print(f"model input    {example.shape}  {example.dtype}")

    # ---- facial cache ------------------------------------------------------
    facial_pre = FacialPreprocessor(cfg)
    if args.skip_facial:
        print("\n-- facial: skipped (--skip-facial)")
    else:
        print("\n-- facial cache " + "-" * 61)
        images = facial_pre.build_image_cache(manifests["facial"], force=args.force)
        print(f"images         {images.shape}  {images.dtype}  {images.nbytes / 1e6:.0f} MB")

        state = facial_pre.save(Path(cfg.paths.facial_processed) / "facial_preprocessor.json")
        rng = np.random.default_rng(int(cfg.seed.global_))
        train_example = facial_pre.to_model_input(images[0], train=True, rng=rng)
        eval_example = facial_pre.to_model_input(images[0], train=False)
        print(f"model input    {eval_example.shape}  {eval_example.dtype}  -> {state.name}")
        print(f"augmented      {train_example.shape}  "
              f"range [{train_example.min():.2f}, {train_example.max():.2f}]")

        subsample = cfg.facial.get("subsample_per_class", None)
        if subsample is not None:
            print(f"note           profile '{cfg.active_profile}' caps training at "
                  f"{int(subsample)} images/class (applied at split time in stage 03)")

    # ---- splits ------------------------------------------------------------
    print("\n-- splits " + "-" * 67)
    splits = get_splits(cfg, manifests, force=args.force)
    print(splits.render())
    actors = splits.meta["speech_actors"]
    print(f"speech actors  train={actors['train']}")
    print(f"               val={actors['val']}  test={actors['test']}  (disjoint: verified)")
    if splits.meta.get("facial_subsample_per_class") is not None:
        print(f"facial train capped at {splits.meta['facial_subsample_per_class']} images/class "
              "(val and test untouched, so profiles stay comparable)")

    # ---- leakage analysis --------------------------------------------------
    print("\n-- leakage analysis " + "-" * 57)
    train_numeric = manifests["numeric"].iloc[splits["numeric"]["train"]]
    leakage = run_leakage_analysis(cfg, train_numeric)
    for depth, accuracy in sorted(leakage.tree_scores.items()):
        print(f"tree depth {depth:<3d}  accuracy {accuracy:.4f}")
    if leakage.linear_accuracy is not None:
        print(f"logistic       accuracy {leakage.linear_accuracy:.4f}")
    print(f"ordinal        accuracy {leakage.ordinal_accuracy:.4f}")
    print(f"BEST           {leakage.best_probe} @ {leakage.best_accuracy:.4f} "
          f"(threshold {leakage.threshold})")
    print("VERDICT        " + ("label IS derived from the three scores"
                               if leakage.is_derived else
                               "label is NOT fully determined by the scores"))
    print(f"               {', '.join(leakage.excluded_features)} excluded from all "
          "classifier inputs either way")
    report_path = write_leakage_report(cfg, leakage)
    print(f"written        {report_path.relative_to(Path(cfg.paths.root))}")

    # ---- numeric preprocessor (fitted on TRAIN only) -----------------------
    print("\n-- numeric preprocessor " + "-" * 53)
    numeric_pre = NumericPreprocessor(cfg).fit(train_numeric)
    x_tree, x_scaled = numeric_pre.transform(manifests["numeric"])
    state = numeric_pre.save(Path(cfg.paths.numeric_processed) / "preprocessor.json")
    print(f"fitted on      {numeric_pre.n_fit_rows_:,} train rows (val/test never seen)")
    print(f"features       {len(numeric_pre.feature_names)} "
          f"({len(cfg.numeric.base_features)} raw + "
          f"{len(numeric_pre.feature_names) - len(cfg.numeric.base_features)} engineered)")
    print(f"classifier in  {len(numeric_pre.classifier_features)} features "
          f"(3 severity scores excluded)")
    print(f"matrices       X_tree {x_tree.shape}  X_scaled {x_scaled.shape}")
    print(f"written        {state.relative_to(Path(cfg.paths.root))}")

    # ---- dataset summary ---------------------------------------------------
    print("\n-- dataset summary " + "-" * 58)
    summary = dataset_summary(cfg)
    summary["profile"] = cfg.active_profile
    summary_path = save_json(Path(cfg.paths.metrics) / "dataset_summary.json", summary)
    print(f"written        {summary_path.relative_to(Path(cfg.paths.root))}")
    print(f"facial imbalance ratio  {summary['facial']['imbalance_ratio']}x "
          "(headline metric is macro-F1, never accuracy)")

    elapsed = time.time() - started
    print("\n" + BANNER)
    print(f"STAGE 01 COMPLETE in {elapsed:.1f}s")
    print("Next: python scripts/02_train_numeric.py --profile " + cfg.active_profile)
    print(BANNER)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

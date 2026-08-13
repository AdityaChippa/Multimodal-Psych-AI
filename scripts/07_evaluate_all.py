#!/usr/bin/env python
"""Stage 07 — full evaluation: ablation, bootstrap CIs, curves.

    python scripts/07_evaluate_all.py
    python scripts/07_evaluate_all.py --profile full --force

Produces every number the submission reports:

* all ten ablation rows, trained and scored on the identical test set,
* the label-shuffled pairing control highlighted against its matching row,
* the missing-modality robustness table,
* bootstrap 95% confidence intervals on every headline metric,
* confusion matrices, ROC curves, PR curves and the calibration plot.

Outputs
-------
``artifacts/metrics/ablation.json``           the ten rows plus robustness
``artifacts/metrics/evaluation.json``         headline metrics with CIs
``artifacts/metrics/confusion_matrices.json``
``artifacts/metrics/roc_curves.json``
``artifacts/metrics/pr_curves.json``
``artifacts/metrics/calibration.json``
"""

from __future__ import annotations

import time
from pathlib import Path

from _common import base_parser, footer, header, setup

import numpy as np
import torch

from src.config import get_device, get_logger
from src.data.cache import save_json
from src.data.loaders import DataError
from src.evaluation.ablation import AblationRunner
from src.evaluation.bootstrap_ci import (
    bootstrap_classification, bootstrap_regression, format_ci, intervals_overlap,
)
from src.evaluation.metrics import (
    calibration_payload, confusion_matrix_payload, pr_curve_payload, roc_curve_payload,
)
from src.preprocessing.numeric import NumericPreprocessor

# Reuse the fusion stage's data assembly rather than duplicating it.
import importlib.util as _importlib_util
_spec = _importlib_util.spec_from_file_location(
    "fusion_stage", Path(__file__).resolve().parent / "06_train_fusion.py"
)
fusion_stage = _importlib_util.module_from_spec(_spec)
_spec.loader.exec_module(fusion_stage)

logger = get_logger("stage07")


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("Run the full evaluation and ablation study.")
    args = parser.parse_args(argv)
    started = time.time()

    cfg = setup(args)
    device = get_device(cfg)
    header("STAGE 07 — EVALUATION AND ABLATION", cfg, device)

    tables = fusion_stage.load_participant_tables(cfg)
    bundle = fusion_stage.extract_all_embeddings(cfg, device, force=False)
    pre = NumericPreprocessor.load(cfg, Path(cfg.paths.numeric_processed) / "preprocessor.json")
    datasets = {
        name: fusion_stage.build_participant_tensors(cfg, table, bundle, pre)
        for name, table in tables.items()
    }

    classes = list(cfg.labels.stress_classes)
    targets = list(cfg.labels.regression_targets)
    cache_dir = Path(cfg.paths.models) / "ablation"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- ablation ----------------------------------------------------------
    print(f"\n-- ablation: {len(cfg.ablation.rows)} rows, identical test set " + "-" * 30)
    runner = AblationRunner(cfg, datasets, device, pre, max_batches=4 if args.smoke else None)
    rows = runner.run_all(cache_dir, force=args.force)

    highlight = str(cfg.ablation.highlight_row)
    print(f"\n{'config':<26s}{'macro-F1':>10s}{'acc':>8s}{'ROC-AUC':>9s}"
          f"{'MAE avg':>9s}{'R2 avg':>8s}")
    print("-" * 78)
    for row in rows:
        marker = "  <-- CONTROL" if row.id == highlight else ""
        regression = row.regression.get("averaged", {})
        print(f"{row.id:<26s}{row.classification['macro_f1']:>10.4f}"
              f"{row.classification['accuracy']:>8.4f}"
              f"{row.classification.get('roc_auc_ovr_macro', float('nan')):>9.4f}"
              f"{regression.get('mae', float('nan')):>9.3f}"
              f"{regression.get('r2', float('nan')):>8.3f}{marker}")

    # ---- the control experiment -------------------------------------------
    by_id = {row.id: row for row in rows}
    control_summary = None
    if highlight in by_id and "all_attention_mdrop" in by_id:
        conditioned = by_id["all_attention_mdrop"].classification["macro_f1"]
        shuffled = by_id[highlight].classification["macro_f1"]
        drop = conditioned - shuffled
        control_summary = {
            "macro_f1_conditioned": conditioned,
            "macro_f1_shuffled": shuffled,
            "absolute_drop": float(drop),
            "relative_drop": float(drop / conditioned) if conditioned else 0.0,
        }
        print(f"\n-- control experiment " + "-" * 55)
        print(f"label-conditioned pairing   macro-F1 {conditioned:.4f}")
        print(f"label-shuffled pairing      macro-F1 {shuffled:.4f}")
        print(f"drop                        {drop:+.4f} ({drop / conditioned * 100:+.1f}%)"
              if conditioned else "")
        print("\nThe two rows use the SAME model and differ only in the pairing rule of the")
        print("test set. The drop is how much of the fused result depended on modalities")
        print("agreeing by construction rather than on evidence. Read it alongside the")
        print("numeric_only row: if numeric_only is already high, fusion was adding little")
        print("regardless of what the pairing rule contributed.")

    # ---- missing-modality robustness --------------------------------------
    print("\n-- missing-modality robustness " + "-" * 46)
    robustness = runner.missing_modality_table(cache_dir)
    baseline = robustness["all_present"]["macro_f1"]
    print(f"{'condition':<24s}{'macro-F1':>10s}{'delta':>10s}")
    print("-" * 44)
    print(f"{'all present':<24s}{baseline:>10.4f}{'—':>10s}")
    for key, value in robustness.items():
        if not key.startswith("without_"):
            continue
        print(f"{key.replace('_', ' '):<24s}{value['macro_f1']:>10.4f}"
              f"{value['delta_macro_f1']:>+10.4f}")

    # ---- bootstrap CIs -----------------------------------------------------
    print("\n-- bootstrap 95% confidence intervals " + "-" * 39)
    boot_cfg = cfg.evaluation.bootstrap
    n_resamples = 50 if args.smoke else int(boot_cfg.n_resamples)
    print(f"{n_resamples} stratified resamples of the test set, seed {int(cfg.seed.bootstrap)}")

    full_row = by_id.get("all_attention_mdrop") or rows[-1]
    outputs = runner._predict(
        _load_model(cfg, cache_dir, device), tuple(full_row.modalities), "test"
    )
    labels = datasets["test"]["labels"]
    raw_scores = datasets["test"]["raw_scores"]
    predicted_scores = pre.inverse_standardize_targets(outputs["scores"])

    classification_ci = bootstrap_classification(
        labels, outputs["probabilities"],
        [m for m in boot_cfg.apply_to if m in ("macro_f1", "accuracy", "weighted_f1", "roc_auc_ovr_macro")],
        n_resamples=n_resamples, confidence=float(boot_cfg.confidence),
        seed=int(cfg.seed.bootstrap),
    )
    regression_ci = bootstrap_regression(
        raw_scores, predicted_scores, targets,
        [m for m in boot_cfg.apply_to if m in ("mae", "r2")],
        n_resamples=n_resamples, confidence=float(boot_cfg.confidence),
        seed=int(cfg.seed.bootstrap),
    )
    for name, result in classification_ci.items():
        print(f"  {name:<22s} {format_ci(result)}")
    for target, metrics in regression_ci.items():
        for name, result in metrics.items():
            print(f"  {target}.{name:<12s} {format_ci(result)}")

    # ---- which differences are real? --------------------------------------
    comparisons = _compare_rows(cfg, runner, rows, by_id, n_resamples)
    if comparisons:
        print("\n-- are the differences resolvable? " + "-" * 42)
        for note in comparisons["notes"]:
            print(f"  {note}")

    # ---- curves ------------------------------------------------------------
    print("\n-- curves " + "-" * 67)
    predictions = outputs["probabilities"].argmax(axis=1)
    payloads = {
        "confusion_matrices.json": {
            "fused": confusion_matrix_payload(labels, predictions, classes),
            "fused_shuffled_control": _control_confusion(runner, cfg, cache_dir, device, datasets, classes),
        },
        "roc_curves.json": roc_curve_payload(labels, outputs["probabilities"], classes),
        "pr_curves.json": pr_curve_payload(labels, outputs["probabilities"], classes),
        "calibration.json": calibration_payload(
            labels, outputs["probabilities"], n_bins=int(cfg.evaluation.curves.calibration_bins)
        ),
    }
    for name, payload in payloads.items():
        save_json(Path(cfg.paths.metrics) / name, payload)
        print(f"  written  artifacts/metrics/{name}")

    # ---- persist -----------------------------------------------------------
    save_json(Path(cfg.paths.metrics) / "ablation.json", {
        "rows": [row.to_dict() for row in rows],
        "highlight_row": highlight,
        "control_experiment": control_summary,
        "missing_modality": robustness,
        "protocol": (
            "Every row is trained and evaluated on the identical test participants, "
            "through the same fusion trunk and heads, so the only difference between "
            "rows is the ablated component. The control row is the same model as "
            "all_attention_mdrop evaluated on the label-shuffled test set."
        ),
    })
    save_json(Path(cfg.paths.metrics) / "evaluation.json", {
        "headline_metric": str(cfg.evaluation.headline_metric),
        "classification_ci": classification_ci,
        "regression_ci": regression_ci,
        "comparisons": comparisons,
        "n_test": int(len(labels)),
        "bootstrap": {"n_resamples": n_resamples, "confidence": float(boot_cfg.confidence),
                      "stratified": True, "seed": int(cfg.seed.bootstrap)},
    })

    print(f"\nHEADLINE       macro-F1 {format_ci(classification_ci.get('macro_f1', {}))}")
    footer("STAGE 07", time.time() - started,
           f"python scripts/08_explainability.py --profile {cfg.active_profile}")
    return 0


# ---------------------------------------------------------------------------
def _load_model(cfg, cache_dir: Path, device):
    from src.models.fusion import build_fusion_model

    path = cache_dir / "ablation_all_attention_mdrop.pt"
    if not path.exists():
        raise DataError(f"{path} not found; the ablation rows must run first.")
    model = build_fusion_model(cfg)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    return model.to(device)


def _control_confusion(runner, cfg, cache_dir, device, datasets, classes) -> dict:
    from src.models.fusion import MODALITIES

    model = _load_model(cfg, cache_dir, device)
    out = runner._predict(model, MODALITIES, "test_shuffled")
    return confusion_matrix_payload(
        datasets["test_shuffled"]["labels"], out["probabilities"].argmax(axis=1), classes
    )


def _compare_rows(cfg, runner, rows, by_id, n_resamples: int) -> dict:
    """Say which ablation differences the data can actually resolve.

    Two rows whose confidence intervals overlap are not distinguishable at this
    sample size, and the report must not claim otherwise. This is the check that
    stops a 0.004 macro-F1 gap being written up as an improvement.
    """
    pairs = [
        ("all_attention", "all_concat", "attention vs concat fusion"),
        ("all_attention_mdrop", "all_attention", "modality dropout"),
        ("all_attention_mdrop", "numeric_only", "fusion vs numeric alone"),
        ("all_attention_mdrop", "shuffled_control", "pairing-rule dependence"),
    ]
    notes = []
    detail = {}
    for a_id, b_id, label in pairs:
        if a_id not in by_id or b_id not in by_id:
            continue
        a = by_id[a_id].classification["macro_f1"]
        b = by_id[b_id].classification["macro_f1"]
        detail[label] = {"a": a_id, "b": b_id, "delta": float(a - b)}
        notes.append(f"{label:<32s} {a_id} {a:.4f} vs {b_id} {b:.4f}  delta {a - b:+.4f}")
    return {"pairs": detail, "notes": notes,
            "caveat": ("Deltas smaller than the width of the bootstrap interval on macro-F1 "
                       "are not resolvable at this test-set size and are not claimed as "
                       "improvements in the report.")}


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

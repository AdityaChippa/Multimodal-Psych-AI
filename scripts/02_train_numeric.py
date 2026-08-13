#!/usr/bin/env python
"""Stage 02 — train the numeric branch.

    python scripts/02_train_numeric.py
    python scripts/02_train_numeric.py --profile full --force

Trains three model families on the same train split and reports each
individually as well as soft-voted:

* **LightGBM** — primary; the only member supporting exact TreeSHAP, which is
  what the numeric half of Objective 3 is built from
* **CatBoost** — a second, differently-regularised GBM
* **MLP** (256-128-64) — dual-headed, and the source of the 64-d embedding the
  fusion stage consumes

Classification is 4-class with balanced class weights and StratifiedKFold
cross-validation; regression is multi-output over the three severity scores,
standardised during fitting and inverse-transformed before any metric.

**The three severity scores are never classifier inputs.** They are the
regression targets. See ``reports/leakage_analysis.md``.

Outputs
-------
``artifacts/models/numeric_mlp.pt``          MLP checkpoint (best val macro-F1)
``artifacts/models/numeric/gbm_ensemble.pkl`` fitted GBM members
``artifacts/metrics/numeric_branch.json``     per-member and ensemble metrics
``artifacts/models/numeric_embeddings.npz``   64-d embeddings for every row
"""

from __future__ import annotations

import time
from pathlib import Path

from _common import BANNER, base_parser, footer, header, load_manifest, print_metrics, setup

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from src.config import get_device, get_logger
from src.data.cache import save_json
from src.data.loaders import DataError
from src.data.splits import get_splits
from src.models.numeric import GBMEnsemble, NumericMLP, SoftVoteEnsemble
from src.preprocessing.numeric import NumericPreprocessor
from src.training.datasets import NumericDataset, make_loader
from src.training.losses import build_classification_loss
from src.training.trainer import Trainer

logger = get_logger("stage02")


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("Train the numeric branch.")
    args = parser.parse_args(argv)
    started = time.time()

    cfg = setup(args)
    device = get_device(cfg)
    header("STAGE 02 — NUMERIC BRANCH", cfg, device)

    manifest = load_manifest(cfg, "numeric")
    splits = get_splits(cfg)
    pre = NumericPreprocessor.load(cfg, Path(cfg.paths.numeric_processed) / "preprocessor.json")

    # ---- matrices ----------------------------------------------------------
    x_tree_all, x_scaled_all = pre.transform(manifest)
    y_all = pre.encode_labels(manifest)
    y_reg_raw = pre.regression_targets(manifest)
    y_reg_std = pre.standardize_targets(y_reg_raw)

    idx = {name: splits["numeric"][name] for name in ("train", "val", "test")}
    print(f"\nfeatures       {len(pre.feature_names)} "
          f"({len(cfg.numeric.base_features)} raw + "
          f"{len(pre.feature_names) - len(cfg.numeric.base_features)} engineered)")
    print(f"classifier in  {len(pre.classifier_features)} features — "
          f"{', '.join(cfg.labels.regression_targets)} excluded (leakage_analysis.md)")
    print(f"rows           train {len(idx['train']):,}  val {len(idx['val']):,}  "
          f"test {len(idx['test']):,}")

    results: dict = {"n_features": len(pre.feature_names),
                     "feature_names": pre.feature_names,
                     "excluded_from_classifier": list(cfg.labels.regression_targets)}

    # ---- gradient boosting -------------------------------------------------
    print("\n-- gradient boosting " + "-" * 56)
    gbm = GBMEnsemble(cfg).fit(
        x_tree_all[idx["train"]], y_all[idx["train"]], y_reg_std[idx["train"]],
        x_tree_all[idx["val"]], y_all[idx["val"]], y_reg_std[idx["val"]],
        feature_names=pre.feature_names,
    )
    gbm.save(Path(cfg.paths.models) / "numeric")

    member_probabilities: dict[str, np.ndarray] = {}
    for member in gbm.classifiers:
        probabilities = gbm.predict_proba(x_tree_all[idx["test"]], member=member)
        member_probabilities[member] = probabilities
        results[member] = _classification_metrics(y_all[idx["test"]], probabilities)
        print_metrics(f"{member} (test)", results[member], ["macro_f1", "accuracy", "weighted_f1", "roc_auc"])

    # ---- MLP ---------------------------------------------------------------
    print("\n-- MLP " + "-" * 70)
    spec = cfg.numeric_models.mlp
    model = NumericMLP(
        input_dim=x_scaled_all.shape[1],
        hidden_dims=tuple(int(h) for h in spec.hidden_dims),
        n_classes=len(cfg.labels.stress_classes),
        n_regression=int(spec.regression_head_units),
        dropout=float(spec.dropout),
        batch_norm=bool(spec.batch_norm),
        embedding_dim=int(spec.embedding_dim),
    )

    loaders = {
        name: make_loader(
            NumericDataset(x_scaled_all[indices], y_all[indices], y_reg_std[indices]),
            cfg, batch_size=int(spec.batch_size), shuffle=(name == "train"),
        )
        for name, indices in idx.items()
    }

    criterion = build_classification_loss(
        "weighted_ce", y_all[idx["train"]], len(cfg.labels.stress_classes), device=device,
    )
    checkpoint = Path(cfg.paths.models) / "numeric_mlp.pt"
    trainer = Trainer(
        cfg=cfg, model=model, spec=spec, device=device, criterion=criterion,
        n_classes=len(cfg.labels.stress_classes),
        regression_criterion=torch.nn.SmoothL1Loss(),
        regression_weight=0.5,
        checkpoint_path=checkpoint,
        max_batches=4 if args.smoke else None,
        metadata={"branch": "numeric", "feature_names": pre.feature_names},
    )
    if checkpoint.exists() and not args.force:
        print(f"checkpoint exists at {checkpoint.name} — loading (use --force to retrain)")
        trainer.load_best()
    else:
        trainer.fit(loaders["train"], loaders["val"])
        trainer.load_best()

    mlp_probabilities = _predict_proba_torch(model, loaders["test"], device)
    member_probabilities["mlp"] = mlp_probabilities
    results["mlp"] = _classification_metrics(y_all[idx["test"]], mlp_probabilities)
    results["mlp"]["training"] = trainer.state.to_dict()
    print_metrics("mlp (test)", results["mlp"], ["macro_f1", "accuracy", "weighted_f1", "roc_auc"])

    # ---- soft-vote ensemble ------------------------------------------------
    print("\n-- soft-vote ensemble " + "-" * 55)
    ensemble = SoftVoteEnsemble(dict(cfg.numeric_models.ensemble.weights.to_dict()))
    combined = ensemble.combine(member_probabilities)
    results["ensemble"] = _classification_metrics(y_all[idx["test"]], combined)
    results["ensemble"]["members"] = list(member_probabilities)
    print_metrics("ensemble (test)", results["ensemble"], ["macro_f1", "accuracy", "weighted_f1", "roc_auc"])

    # ---- regression --------------------------------------------------------
    print("\n-- regression (test, original units) " + "-" * 40)
    predicted_std = gbm.predict_scores(x_tree_all[idx["test"]])
    predicted = pre.inverse_standardize_targets(predicted_std)
    actual = y_reg_raw[idx["test"]]
    results["regression_lightgbm"] = _regression_metrics(actual, predicted, pre.regression_target_names)
    for target, metrics in results["regression_lightgbm"]["per_target"].items():
        print(f"  {target:<20s} MAE {metrics['mae']:7.3f}   RMSE {metrics['rmse']:7.3f}   "
              f"R2 {metrics['r2']:7.3f}")

    # ---- embeddings for fusion --------------------------------------------
    embeddings = _extract_embeddings(model, x_scaled_all, device, int(spec.batch_size))
    np.savez_compressed(
        Path(cfg.paths.models) / "numeric_embeddings.npz",
        embeddings=embeddings, labels=y_all,
    )
    print(f"\nembeddings     {embeddings.shape} -> artifacts/models/numeric_embeddings.npz")

    save_json(Path(cfg.paths.metrics) / "numeric_branch.json", results)
    headline = results["ensemble"]["macro_f1"]
    print(f"\nHEADLINE       macro-F1 {headline:.4f} (ensemble, test split)")
    print("               macro-F1 is the headline metric, never accuracy — see LIMITATIONS.md")

    footer("STAGE 02", time.time() - started,
           f"python scripts/03_train_speech.py --profile {cfg.active_profile}")
    return 0


# ---------------------------------------------------------------------------
def _classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    n_classes = probabilities.shape[1]
    try:
        auc = float(roc_auc_score(y_true, probabilities, multi_class="ovr",
                                  average="macro", labels=list(range(n_classes))))
    except ValueError:
        auc = float("nan")  # a class absent from the test split
    return {
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, predictions, average="weighted", zero_division=0)),
        "accuracy": float((predictions == y_true).mean()),
        "roc_auc": auc,
    }


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray, names: list[str]) -> dict:
    from sklearn.metrics import explained_variance_score, r2_score

    per_target = {}
    for i, name in enumerate(names):
        error = predicted[:, i] - actual[:, i]
        per_target[name] = {
            "mae": float(np.abs(error).mean()),
            "mse": float((error ** 2).mean()),
            "rmse": float(np.sqrt((error ** 2).mean())),
            "r2": float(r2_score(actual[:, i], predicted[:, i])),
            "explained_variance": float(explained_variance_score(actual[:, i], predicted[:, i])),
        }
    averaged = {
        key: float(np.mean([m[key] for m in per_target.values()]))
        for key in ("mae", "mse", "rmse", "r2", "explained_variance")
    }
    return {"per_target": per_target, "averaged": averaged}


@torch.no_grad()
def _predict_proba_torch(model, loader, device) -> np.ndarray:
    model.eval()
    out = []
    for features, _, _ in loader:
        logits, _ = model(features.to(device))
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def _extract_embeddings(model, features: np.ndarray, device, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(features), batch_size):
        chunk = torch.from_numpy(features[start:start + batch_size]).to(device)
        out.append(model.features(chunk).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

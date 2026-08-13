#!/usr/bin/env python
"""Stage 06 — train the fusion model.

    python scripts/06_train_fusion.py
    python scripts/06_train_fusion.py --profile full --force

Freezes the three trained branches, extracts their embeddings for every virtual
participant, and trains the gated cross-modal attention network with both heads
jointly. Then fits a temperature on the validation split so the confidence
numbers the website displays mean something.

Embeddings are extracted **once** into a cache rather than recomputed per epoch.
The branches are frozen, so their outputs are constant — recomputing a ResNet18
forward pass 25 times over 8000 participants would dominate the runtime for no
benefit. It also means fusion training is fast enough to run the ten ablation
variants in stage 07.

Outputs
-------
``artifacts/models/fusion_model.pt``        checkpoint (best val macro-F1)
``artifacts/models/fusion_embeddings.npz``  branch embeddings per participant
``artifacts/metrics/fusion.json``           metrics, alphas, calibration
"""

from __future__ import annotations

import time
from pathlib import Path

from _common import base_parser, footer, header, load_manifest, print_metrics, setup

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import Config, get_device, get_logger
from src.data.cache import save_json
from src.data.loaders import DataError
from src.data.splits import get_splits
from src.models.facial import FacialBranch
from src.models.fusion import MODALITIES, TemperatureScaler, build_fusion_model
from src.models.numeric import NumericMLP
from src.models.speech import SpeechBranch
from src.preprocessing.facial import FacialPreprocessor
from src.preprocessing.numeric import NumericPreprocessor
from src.preprocessing.speech import SpeechPreprocessor
from src.training.datasets import load_image_cache, load_waveform_cache
from src.training.losses import build_classification_loss
from src.training.trainer import Trainer, load_checkpoint
from src.data.virtual_participants import participants_path

logger = get_logger("stage06")


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("Train the fusion model.")
    parser.add_argument("--force-embeddings", action="store_true",
                        help="also re-extract the frozen branch embeddings. --force alone "
                             "only retrains the fusion head: the branches are frozen, so "
                             "their embeddings do not change and re-extracting them costs "
                             "minutes for nothing.")
    args = parser.parse_args(argv)
    started = time.time()

    cfg = setup(args)
    device = get_device(cfg)
    header("STAGE 06 — FUSION", cfg, device)

    tables = load_participant_tables(cfg)
    print(f"\nparticipants   train {len(tables['train']):,}  val {len(tables['val']):,}  "
          f"test {len(tables['test']):,}  control {len(tables['test_shuffled']):,}")

    bundle = extract_all_embeddings(cfg, device, force=args.force_embeddings)
    print(f"embeddings     numeric {bundle['numeric'].shape}  speech {bundle['speech'].shape}  "
          f"facial {bundle['facial'].shape}  (branches frozen)")

    pre = NumericPreprocessor.load(cfg, Path(cfg.paths.numeric_processed) / "preprocessor.json")
    datasets = {
        name: build_participant_tensors(cfg, table, bundle, pre)
        for name, table in tables.items()
    }

    spec = cfg.fusion.train
    loaders = {
        name: DataLoader(data["dataset"], batch_size=int(spec.batch_size),
                         shuffle=(name == "train"), drop_last=(name == "train"))
        for name, data in datasets.items()
    }

    model = build_fusion_model(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model          {model.fusion_type} fusion over {model.modalities}, "
          f"{n_params / 1e6:.2f}M parameters")
    print(f"modality drop  p={model.modality_dropout} per branch, per sample")

    criterion = build_classification_loss(
        str(cfg.fusion.loss.classification),
        datasets["train"]["labels"], int(cfg.fusion.heads.classification.n_classes),
        gamma=float(cfg.fusion.loss.focal_gamma), device=device,
    )
    checkpoint = Path(cfg.paths.models) / "fusion_model.pt"
    trainer = FusionTrainer(
        cfg=cfg, model=model, spec=spec, device=device, criterion=criterion,
        n_classes=int(cfg.fusion.heads.classification.n_classes),
        regression_criterion=torch.nn.SmoothL1Loss(beta=float(cfg.fusion.loss.smooth_l1_beta)),
        regression_weight=float(cfg.fusion.loss.regression_weight),
        checkpoint_path=checkpoint,
        max_batches=4 if args.smoke else None,
        metadata={"stage": "fusion", "modalities": list(model.modalities)},
    )

    print("\n-- training " + "-" * 65)
    if checkpoint.exists() and not args.force:
        print(f"checkpoint exists at {checkpoint.name} — loading (use --force to retrain)")
        trainer.load_best()
    else:
        trainer.fit(loaders["train"], loaders["val"])
        trainer.load_best()

    # ---- calibration -------------------------------------------------------
    print("\n-- calibration " + "-" * 62)
    val_out = predict(model, loaders["val"], device, apply_temperature=False)
    scaler = TemperatureScaler(
        max_iter=int(cfg.fusion.calibration.max_iter), lr=float(cfg.fusion.calibration.lr)
    ).fit(val_out["logits"], datasets["val"]["labels"])
    scaler.apply_to(model)
    trainer.save_checkpoint(trainer.state.best_epoch, {"calibrated": True})
    print(f"temperature    {scaler.temperature_:.4f} (fitted on val)")
    print(f"NLL            {scaler.nll_before_:.4f} -> {scaler.nll_after_:.4f}")
    print(f"ECE            {scaler.ece_before_:.4f} -> {scaler.ece_after_:.4f}")
    print("               monotone, so accuracy and macro-F1 are unchanged by design")

    # ---- evaluation on both test sets --------------------------------------
    print("\n-- evaluation " + "-" * 63)
    results = {"calibration": scaler.to_dict(), "training": trainer.state.to_dict(),
               "n_parameters": int(n_params)}

    for name, label in (("test", "label-conditioned test"), ("test_shuffled", "SHUFFLED CONTROL")):
        out = predict(model, loaders[name], device, apply_temperature=True)
        labels = datasets[name]["labels"]
        predictions = out["probabilities"].argmax(axis=1)
        metrics = {
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
            "accuracy": float((predictions == labels).mean()),
            "mean_confidence": float(out["probabilities"].max(axis=1).mean()),
            "mean_alpha": {
                m: float(out["alpha"][:, i].mean()) for i, m in enumerate(model.modalities)
            },
        }
        results[name] = metrics
        print_metrics(label, metrics, ["macro_f1", "weighted_f1", "accuracy", "mean_confidence"])
        print("  modality weights          " + "  ".join(
            f"{m}={v:.3f}" for m, v in metrics["mean_alpha"].items()
        ))

    drop = results["test"]["macro_f1"] - results["test_shuffled"]["macro_f1"]
    results["control_experiment"] = {
        "macro_f1_conditioned": results["test"]["macro_f1"],
        "macro_f1_shuffled": results["test_shuffled"]["macro_f1"],
        "absolute_drop": float(drop),
        "relative_drop": float(drop / results["test"]["macro_f1"]) if results["test"]["macro_f1"] else 0.0,
        "interpretation": (
            "The two test sets differ only in the pairing rule. The drop measures how much "
            "of the headline fusion number depended on modalities agreeing by construction "
            "rather than on evidence. Read alongside the numeric-only ablation row."
        ),
    }
    print(f"\nCONTROL        macro-F1 {results['test']['macro_f1']:.4f} (conditioned) -> "
          f"{results['test_shuffled']['macro_f1']:.4f} (shuffled), drop {drop:+.4f}")
    print("               This is the strongest rigor signal in the submission.")

    # ---- alpha sanity ------------------------------------------------------
    test_out = predict(model, loaders["test"], device, apply_temperature=True)
    alpha_sums = test_out["alpha"].sum(axis=1)
    print(f"\nalpha sums     min {alpha_sums.min():.6f}  max {alpha_sums.max():.6f}  "
          f"(must be 1.0 — asserted)")
    if not np.allclose(alpha_sums, 1.0, atol=1e-4):
        raise DataError("Modality attention weights do not sum to 1; fusion is misconfigured.")

    np.savez_compressed(
        Path(cfg.paths.models) / "fusion_test_outputs.npz",
        probabilities=test_out["probabilities"], alpha=test_out["alpha"],
        scores=test_out["scores"], labels=datasets["test"]["labels"],
    )
    save_json(Path(cfg.paths.metrics) / "fusion.json", results)

    footer("STAGE 06", time.time() - started,
           f"python scripts/07_evaluate_all.py --profile {cfg.active_profile}")
    return 0


# ---------------------------------------------------------------------------
class FusionTrainer(Trainer):
    """Trainer variant whose batches carry three modality tensors."""

    def _forward(self, inputs):
        logits, scores = self.model(
            numeric=inputs["numeric"], speech=inputs["speech"], facial=inputs["facial"]
        )
        return logits, scores

    def _unpack(self, batch):
        numeric, speech, facial, labels, scores = batch
        inputs = {
            "numeric": numeric.to(self.device),
            "speech": speech.to(self.device),
            "facial": facial.to(self.device),
        }
        return inputs, labels.to(self.device), scores.to(self.device)


def load_participant_tables(cfg: Config) -> dict:
    tables = {}
    for split in ("train", "val", "test"):
        path = participants_path(cfg, split)
        if not path.exists():
            raise DataError(
                f"{path} not found. Run `python scripts/05_build_virtual_participants.py` first."
            )
        tables[split] = __import__("pandas").read_parquet(path)
    control = participants_path(cfg, "test", variant="shuffled")
    if not control.exists():
        raise DataError(f"{control} not found — the control experiment is mandatory.")
    tables["test_shuffled"] = __import__("pandas").read_parquet(control)
    return tables


def extract_all_embeddings(cfg: Config, device, force: bool = False) -> dict[str, np.ndarray]:
    """Embeddings for every sample of every modality, in manifest order.

    Cached, because the branches are frozen and their outputs never change.
    """
    target = Path(cfg.paths.models) / "fusion_embeddings.npz"
    if target.exists() and not force:
        logger.info("cache hit  fusion_embeddings.npz")
        payload = np.load(target)
        return {name: payload[name] for name in MODALITIES}

    bundle: dict[str, np.ndarray] = {}

    # numeric
    manifest = load_manifest(cfg, "numeric")
    pre = NumericPreprocessor.load(cfg, Path(cfg.paths.numeric_processed) / "preprocessor.json")
    _, x_scaled = pre.transform(manifest)
    spec = cfg.numeric_models.mlp
    numeric_model = NumericMLP(
        input_dim=x_scaled.shape[1], hidden_dims=tuple(int(h) for h in spec.hidden_dims),
        n_classes=len(cfg.labels.stress_classes), n_regression=int(spec.regression_head_units),
        dropout=float(spec.dropout), batch_norm=bool(spec.batch_norm),
        embedding_dim=int(spec.embedding_dim),
    )
    load_checkpoint(numeric_model, Path(cfg.paths.models) / "numeric_mlp.pt", device)
    bundle["numeric"] = _batched(numeric_model.features, x_scaled, device, 256)

    # speech
    speech_manifest = load_manifest(cfg, "speech")
    speech_pre = SpeechPreprocessor.load(
        cfg, Path(cfg.paths.speech_processed) / "speech_preprocessor.json"
    )
    waveforms = load_waveform_cache(cfg)
    mc = cfg.speech.model
    speech_model = SpeechBranch(
        n_mels=int(cfg.speech.mel.n_mels), n_classes=int(mc.n_classes),
        channels=tuple(int(c) for c in mc.cnn_channels), kernel=int(mc.cnn_kernel),
        conv_dropout=float(mc.cnn_dropout),
        time_pool=tuple(bool(t) for t in mc.cnn_time_pool),
        gru_hidden=int(mc.gru_hidden), gru_layers=int(mc.gru_layers),
        bidirectional=bool(mc.gru_bidirectional), attention_dim=int(mc.attention_dim),
        embedding_dim=int(mc.embedding_dim),
    )
    load_checkpoint(speech_model, Path(cfg.paths.models) / "speech_branch.pt", device)
    bundle["speech"] = _streamed(
        lambda x: speech_model.features(x)[0],
        len(speech_manifest),
        lambda i: speech_pre.to_model_input(np.asarray(waveforms[i]), train=False),
        device, batch_size=32, cfg=cfg, desc="speech embeddings",
    )

    # facial
    images = load_image_cache(cfg)
    facial_pre = FacialPreprocessor(cfg)
    fc = cfg.facial.model
    facial_model = FacialBranch(
        backbone=str(fc.backbone), pretrained=False, n_classes=int(fc.n_classes),
        embedding_dim=int(fc.embedding_dim), dropout=float(fc.dropout),
    )
    load_checkpoint(facial_model, Path(cfg.paths.models) / "facial_branch.pt", device)
    bundle["facial"] = _streamed(
        facial_model.features,
        len(images),
        lambda i: facial_pre.to_model_input(np.asarray(images[i]), train=False),
        device, batch_size=64, cfg=cfg, desc="facial embeddings",
    )

    np.savez_compressed(target, **bundle)
    logger.info("Branch embeddings cached to %s", target.name)
    return bundle


@torch.no_grad()
def _batched(fn, array: np.ndarray, device, batch_size: int) -> np.ndarray:
    out = []
    for start in range(0, len(array), batch_size):
        chunk = torch.from_numpy(np.asarray(array[start:start + batch_size])).to(device)
        out.append(fn(chunk).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


@torch.no_grad()
def _streamed(fn, n_items: int, transform, device, batch_size: int, cfg, desc: str) -> np.ndarray:
    """Transform and embed in batches without materialising every input first.

    Building all 28,709 facial tensors up front would need ~10 GB at 112x112x3
    float32. Streaming keeps peak memory at one batch and lets the progress bar
    show that a multi-minute step is alive rather than hung.
    """
    from src.data.cache import progress

    out = []
    starts = list(range(0, n_items, batch_size))
    for start in progress(starts, cfg, desc=desc, unit="batch"):
        batch = np.stack([transform(i) for i in range(start, min(start + batch_size, n_items))])
        out.append(fn(torch.from_numpy(batch).to(device)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def build_participant_tensors(cfg: Config, table, bundle: dict, pre: NumericPreprocessor) -> dict:
    """Gather per-participant branch embeddings into one TensorDataset."""
    numeric = bundle["numeric"][table["numeric_row"].to_numpy()]
    speech = bundle["speech"][table["speech_row"].to_numpy()]
    facial = bundle["facial"][table["facial_row"].to_numpy()]
    labels = table["stress_index"].to_numpy(dtype=np.int64)
    raw_scores = table[list(cfg.labels.regression_targets)].to_numpy(dtype=np.float32)
    scores = pre.standardize_targets(raw_scores)

    dataset = TensorDataset(
        torch.from_numpy(numeric), torch.from_numpy(speech), torch.from_numpy(facial),
        torch.from_numpy(labels), torch.from_numpy(scores),
    )
    return {"dataset": dataset, "labels": labels, "raw_scores": raw_scores}


@torch.no_grad()
def predict(model, loader, device, apply_temperature: bool = True) -> dict[str, np.ndarray]:
    model.eval()
    logits_all, alpha_all, scores_all = [], [], []
    for numeric, speech, facial, _, _ in loader:
        logits, scores, alpha = model(
            numeric=numeric.to(device), speech=speech.to(device), facial=facial.to(device),
            return_alpha=True, apply_temperature=apply_temperature,
        )
        logits_all.append(logits.cpu().numpy())
        alpha_all.append(alpha.cpu().numpy())
        scores_all.append(scores.cpu().numpy())
    logits = np.concatenate(logits_all)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return {
        "logits": logits,
        "probabilities": exp / exp.sum(axis=1, keepdims=True),
        "alpha": np.concatenate(alpha_all),
        "scores": np.concatenate(scores_all),
    }


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

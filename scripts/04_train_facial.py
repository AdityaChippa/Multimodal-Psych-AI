#!/usr/bin/env python
"""Stage 04 — train the facial branch.

    python scripts/04_train_facial.py
    python scripts/04_train_facial.py --profile full --force

Fine-tunes an ImageNet-pretrained backbone (ResNet18 by default) on the 7-way
FER2013 emotion task, with the class-imbalance machinery the data demands:
a ``WeightedRandomSampler`` equalising sampling frequency, class-balanced focal
loss, MixUp, and horizontal-flip test-time augmentation.

Why the imbalance handling is not optional
------------------------------------------
`Disgust` has 436 images against `Happy`'s 7215 — a 16.5:1 ratio. A model that
never predicts `Disgust` loses about 1.5 points of accuracy and can look
perfectly respectable. It loses far more macro-F1, which is why macro-F1 is the
selection metric here and everywhere else in the project.

Realistic expectation
---------------------
Single-network state of the art on FER2013 is roughly 73-76% on the 7-class
task; human agreement is around 65%. A result in the low seventies is good. The
mapped 4-class stress accuracy is meaningfully higher because several emotions
collapse into one stress level. Neither number should be described as
state of the art.

Outputs
-------
``artifacts/models/facial_branch.pt``       checkpoint (best val macro-F1)
``artifacts/metrics/facial_branch.json``    metrics, per-class recall included
``artifacts/models/facial_embeddings.npz``  128-d embeddings for every image
"""

from __future__ import annotations

import time
from pathlib import Path

from _common import base_parser, footer, header, load_manifest, print_metrics, setup

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score

from src.config import get_device, get_logger
from src.data.cache import save_json
from src.data.loaders import DataError
from src.data.splits import get_splits
from src.models.facial import FacialBranch
from src.preprocessing.facial import FacialPreprocessor
from src.training.datasets import FacialDataset, load_image_cache, make_loader
from src.training.losses import SoftTargetCrossEntropy, class_balanced_weights
from src.training.trainer import Trainer, build_optimizer

logger = get_logger("stage04")


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("Train the facial branch.")
    args = parser.parse_args(argv)
    started = time.time()

    cfg = setup(args)
    device = get_device(cfg)
    header("STAGE 04 — FACIAL BRANCH", cfg, device)

    manifest = load_manifest(cfg, "facial")
    splits = get_splits(cfg)
    images = load_image_cache(cfg)
    facial_pre = FacialPreprocessor(cfg)

    datasets = {
        name: FacialDataset(cfg, manifest, splits["facial"][name], images,
                            train=(name == "train"))
        for name in ("train", "val", "test")
    }

    counts = np.bincount(datasets["train"].emotion_labels,
                         minlength=int(cfg.facial.model.n_classes))
    imbalance = counts.max() / max(counts.min(), 1)
    print(f"\nimages         train {len(datasets['train']):,}  val {len(datasets['val']):,}  "
          f"test {len(datasets['test']):,}")
    print(f"input          {facial_pre.input_shape} (3-channel, ImageNet-normalised)")
    print(f"imbalance      {imbalance:.1f}x in train "
          f"(rarest {counts.min():,}, most common {counts.max():,})")
    print("               handled by WeightedRandomSampler + class-balanced focal loss;")
    print("               model selection is on macro-F1, never accuracy")

    spec = cfg.facial.train
    loaders = {
        "train": make_loader(datasets["train"], cfg, batch_size=int(spec.batch_size),
                             sampler=datasets["train"].sampler(), drop_last=True),
        "val": make_loader(datasets["val"], cfg, batch_size=int(spec.batch_size)),
        "test": make_loader(datasets["test"], cfg, batch_size=int(spec.batch_size)),
    }

    model_cfg = cfg.facial.model
    model = FacialBranch(
        backbone=str(model_cfg.backbone),
        pretrained=bool(model_cfg.pretrained),
        n_classes=int(model_cfg.n_classes),
        embedding_dim=int(model_cfg.embedding_dim),
        dropout=float(model_cfg.dropout),
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nbackbone       {model.backbone_name}, {n_params / 1e6:.2f}M trainable parameters")
    print(f"pretrained     {'ImageNet weights loaded' if model.pretrained_loaded else 'RANDOM INIT (weights unavailable — metrics will be lower)'}")
    print(f"gradcam layer  {model.target_layer_name}")

    # Class-balanced weights combined with soft-target CE, because MixUp
    # produces genuinely soft labels that hard-index cross-entropy cannot express.
    weights = torch.tensor(
        class_balanced_weights(datasets["train"].emotion_labels,
                               int(model_cfg.n_classes),
                               beta=float(spec.focal_loss.class_balanced_beta)),
        device=device,
    )
    criterion = SoftTargetCrossEntropy(weight=weights)
    optimizer = build_optimizer(
        model.parameter_groups(float(spec.lr), float(spec.backbone_lr_mult)), spec
    )

    checkpoint = Path(cfg.paths.models) / "facial_branch.pt"
    trainer = Trainer(
        cfg=cfg, model=model, spec=spec, device=device, criterion=criterion,
        n_classes=int(model_cfg.n_classes), optimizer=optimizer,
        mixup_alpha=float(spec.get("mixup_alpha", cfg.facial.augment.mixup.alpha))
        if cfg.facial.augment.mixup.enabled else 0.0,
        checkpoint_path=checkpoint,
        max_batches=4 if args.smoke else None,
        metadata={"branch": "facial", "backbone": model.backbone_name,
                  "pretrained_loaded": model.pretrained_loaded,
                  "target_layer": model.target_layer_name,
                  "input_shape": list(facial_pre.input_shape)},
    )

    print("\n-- training " + "-" * 65)
    if checkpoint.exists() and not args.force:
        print(f"checkpoint exists at {checkpoint.name} — loading (use --force to retrain)")
        trainer.load_best()
    else:
        trainer.fit(loaders["train"], loaders["val"])
        trainer.load_best()

    # ---- evaluation, with flip TTA ----------------------------------------
    print("\n-- evaluation " + "-" * 63)
    probabilities, labels, stress_labels = _predict_with_tta(
        cfg, model, manifest, splits["facial"]["test"], images, facial_pre, device,
    )
    predictions = probabilities.argmax(axis=1)
    stress_map = _emotion_to_stress_indices(cfg)
    predicted_stress = stress_map[predictions]

    emotions = list(cfg.labels.facial_emotions)
    per_class_recall = recall_score(labels, predictions, average=None,
                                    labels=list(range(len(emotions))), zero_division=0)

    results = {
        "backbone": model.backbone_name,
        "pretrained_loaded": bool(model.pretrained_loaded),
        "tta": "horizontal_flip" if cfg.facial.tta.horizontal_flip else "none",
        "emotion_7class": {
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
            "accuracy": float((predictions == labels).mean()),
        },
        "stress_4class": {
            "macro_f1": float(f1_score(stress_labels, predicted_stress, average="macro", zero_division=0)),
            "accuracy": float((predicted_stress == stress_labels).mean()),
        },
        "per_class_recall": {e: float(r) for e, r in zip(emotions, per_class_recall)},
        "train_class_counts": {e: int(c) for e, c in zip(emotions, counts)},
        "imbalance_ratio": float(imbalance),
        "training": trainer.state.to_dict(),
        "n_parameters": int(n_params),
    }
    print_metrics("7-way emotion (test, flip TTA)", results["emotion_7class"])
    print_metrics("4-way mapped stress (test)", results["stress_4class"])

    print("\nper-class recall (the number the imbalance handling exists to protect):")
    for emotion, recall in results["per_class_recall"].items():
        bar = "#" * int(recall * 30)
        print(f"  {emotion:<10s} n={counts[emotions.index(emotion)]:>6,d}  {recall:.3f}  {bar}")

    if not model.pretrained_loaded:
        print("\nNOTE: ImageNet weights could not be downloaded, so this run started from")
        print("      random initialisation. Expect several points less than a normal run.")
        print("      Re-run once with internet access to cache the weights.")

    # ---- embeddings --------------------------------------------------------
    all_embeddings = _extract_all_embeddings(cfg, model, images, facial_pre, device)
    np.savez_compressed(
        Path(cfg.paths.models) / "facial_embeddings.npz",
        embeddings=all_embeddings,
        labels=manifest["emotion_index"].to_numpy(),
    )
    print(f"\nembeddings     {all_embeddings.shape} -> artifacts/models/facial_embeddings.npz")

    save_json(Path(cfg.paths.metrics) / "facial_branch.json", results)
    print(f"\nHEADLINE       macro-F1 {results['emotion_7class']['macro_f1']:.4f} (7-way emotion)")
    print("               Single-network SOTA on FER2013 is ~73-76% accuracy, human ~65%.")
    print("               This is not claimed to be state of the art.")

    footer("STAGE 04", time.time() - started,
           f"python scripts/05_build_virtual_participants.py --profile {cfg.active_profile}")
    return 0


# ---------------------------------------------------------------------------
def _emotion_to_stress_indices(cfg) -> np.ndarray:
    classes = list(cfg.labels.stress_classes)
    mapping = dict(cfg.mappings.facial_to_stress.to_dict())
    return np.array(
        [classes.index(mapping[e]) for e in cfg.labels.facial_emotions], dtype=np.int64
    )


@torch.no_grad()
def _predict_with_tta(cfg, model, manifest, indices, images, facial_pre, device):
    """Average softmax probabilities over the TTA variants.

    Averaging probabilities rather than logits is the right choice: logits are
    not on a comparable scale between a mirrored and unmirrored input, and
    averaging them can move the argmax in ways probability averaging does not.
    """
    model.eval()
    batch_size = int(cfg.facial.train.batch_size)
    classes = list(cfg.labels.stress_classes)
    stress_lookup = {c: i for i, c in enumerate(classes)}

    rows = manifest.iloc[indices]
    labels = rows["emotion_index"].to_numpy(dtype=np.int64)
    stress_labels = rows["stress_label"].map(stress_lookup).to_numpy(dtype=np.int64)

    accumulated = []
    for start in range(0, len(indices), batch_size):
        chunk = indices[start:start + batch_size]
        variant_probabilities = []
        n_variants = len(facial_pre.tta_variants(np.asarray(images[chunk[0]])))
        for variant in range(n_variants):
            batch = np.stack([
                facial_pre.tta_variants(np.asarray(images[i]))[variant] for i in chunk
            ])
            logits = model(torch.from_numpy(batch).to(device))
            variant_probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
        accumulated.append(np.mean(variant_probabilities, axis=0))

    return np.concatenate(accumulated), labels, stress_labels


@torch.no_grad()
def _extract_all_embeddings(cfg, model, images, facial_pre, device) -> np.ndarray:
    model.eval()
    batch_size = int(cfg.facial.train.batch_size)
    out = []
    for start in range(0, len(images), batch_size):
        batch = np.stack([
            facial_pre.to_model_input(np.asarray(images[i]), train=False)
            for i in range(start, min(start + batch_size, len(images)))
        ])
        out.append(model.features(torch.from_numpy(batch).to(device)).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

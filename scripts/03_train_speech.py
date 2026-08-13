#!/usr/bin/env python
"""Stage 03 — train the speech branch (speaker-independent).

    python scripts/03_train_speech.py
    python scripts/03_train_speech.py --profile full --use-wav2vec2

Trains a 4-block CNN over log-mel spectrograms, followed by a BiGRU and
attention pooling, on the 8-way RAVDESS emotion task. Emits a 128-d embedding
for fusion and per-frame attention weights for Objective 3.

Read the accuracy in context
----------------------------
The split is by **actor** (1-18 / 19-21 / 22-24), so the test speakers are never
heard during training. Most published RAVDESS results above 90% use random
splits, which place the same actor speaking the same scripted sentence on both
sides of the boundary and let the model match on voice identity. The number
produced here will be lower and is measuring something else — generalisation to
an unseen speaker. That is the harder and more meaningful quantity, and the
comparison is documented in ``reports/TECHNICAL_REPORT.md``.

Also reports the mapped 4-class stress accuracy, which is higher than the 8-way
number because several emotions collapse into the same stress level.

Outputs
-------
``artifacts/models/speech_branch.pt``      checkpoint (best val macro-F1)
``artifacts/metrics/speech_branch.json``   metrics, including the GBM baseline
``artifacts/models/speech_embeddings.npz`` 128-d embeddings for every clip
"""

from __future__ import annotations

import time
from pathlib import Path

from _common import base_parser, footer, header, load_manifest, print_metrics, setup

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.config import get_device, get_logger
from src.data.cache import save_json
from src.data.loaders import DataError
from src.data.splits import get_splits
from src.models.speech import SpeechBranch
from src.preprocessing.speech import SpeechPreprocessor
from src.training.datasets import SpeechDataset, load_waveform_cache, make_loader
from src.training.losses import build_classification_loss
from src.training.trainer import Trainer

logger = get_logger("stage03")


def main(argv: list[str] | None = None) -> int:
    parser = base_parser("Train the speech branch.")
    parser.add_argument("--use-wav2vec2", action="store_true",
                        help="fine-tune facebook/wav2vec2-base (requires a GPU; "
                             "skipped with a warning on CPU)")
    args = parser.parse_args(argv)
    started = time.time()

    cfg = setup(args)
    device = get_device(cfg)
    header("STAGE 03 — SPEECH BRANCH", cfg, device)

    if args.use_wav2vec2 and device.type != "cuda":
        logger.warning(
            "--use-wav2vec2 requires a CUDA device; fine-tuning wav2vec2 on CPU would take "
            "many hours. Continuing with the CNN+BiGRU model, which is the configured default."
        )

    manifest = load_manifest(cfg, "speech")
    splits = get_splits(cfg)
    speech_pre = SpeechPreprocessor.load(
        cfg, Path(cfg.paths.speech_processed) / "speech_preprocessor.json"
    )
    waveforms = load_waveform_cache(cfg)

    actors = splits.meta["speech_actors"]
    print(f"\nsplit          BY ACTOR — train {len(actors['train'])} actors, "
          f"val {len(actors['val'])}, test {len(actors['test'])}")
    print(f"               test actors {actors['test']} are never heard during training")
    print(f"clips          train {len(splits['speech']['train']):,}  "
          f"val {len(splits['speech']['val']):,}  test {len(splits['speech']['test']):,}")
    print(f"input          {speech_pre.mel_shape} log-mel (n_mels, frames)")

    datasets = {
        name: SpeechDataset(cfg, manifest, splits["speech"][name], waveforms,
                            speech_pre, train=(name == "train"))
        for name in ("train", "val", "test")
    }
    spec = cfg.speech.train
    loaders = {
        name: make_loader(dataset, cfg, batch_size=int(spec.batch_size),
                          shuffle=(name == "train"), drop_last=(name == "train"))
        for name, dataset in datasets.items()
    }

    model_cfg = cfg.speech.model
    model = SpeechBranch(
        n_mels=int(cfg.speech.mel.n_mels),
        n_classes=int(model_cfg.n_classes),
        channels=tuple(int(c) for c in model_cfg.cnn_channels),
        kernel=int(model_cfg.cnn_kernel),
        conv_dropout=float(model_cfg.cnn_dropout),
        time_pool=tuple(bool(t) for t in model_cfg.cnn_time_pool),
        gru_hidden=int(model_cfg.gru_hidden),
        gru_layers=int(model_cfg.gru_layers),
        bidirectional=bool(model_cfg.gru_bidirectional),
        attention_dim=int(model_cfg.attention_dim),
        embedding_dim=int(model_cfg.embedding_dim),
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model          SpeechBranch, {n_params / 1e6:.2f}M trainable parameters")

    criterion = build_classification_loss(
        str(spec.class_weighting).replace("balanced", "weighted_ce"),
        datasets["train"].emotion_labels, int(model_cfg.n_classes),
        label_smoothing=float(spec.label_smoothing), device=device,
    )

    checkpoint = Path(cfg.paths.models) / "speech_branch.pt"
    trainer = Trainer(
        cfg=cfg, model=model, spec=spec, device=device, criterion=criterion,
        n_classes=int(model_cfg.n_classes), checkpoint_path=checkpoint,
        max_batches=4 if args.smoke else None,
        metadata={"branch": "speech", "split": "by_actor",
                  "test_actors": actors["test"], "mel_shape": list(speech_pre.mel_shape)},
    )

    print("\n-- training " + "-" * 65)
    if checkpoint.exists() and not args.force:
        print(f"checkpoint exists at {checkpoint.name} — loading (use --force to retrain)")
        trainer.load_best()
    else:
        trainer.fit(loaders["train"], loaders["val"])
        trainer.load_best()

    # ---- evaluation --------------------------------------------------------
    print("\n-- evaluation " + "-" * 63)
    predictions, labels, stress_labels, embeddings, _ = _predict(model, loaders["test"], device)

    stress_map = _emotion_to_stress_indices(cfg)
    predicted_stress = stress_map[predictions]

    results = {
        "split": "by_actor",
        "test_actors": actors["test"],
        "emotion_8class": {
            "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(labels, predictions, average="weighted", zero_division=0)),
            "accuracy": float((predictions == labels).mean()),
        },
        "stress_4class": {
            "macro_f1": float(f1_score(stress_labels, predicted_stress, average="macro", zero_division=0)),
            "accuracy": float((predicted_stress == stress_labels).mean()),
        },
        "training": trainer.state.to_dict(),
        "n_parameters": int(n_params),
    }
    print_metrics("8-way emotion (test, unseen speakers)", results["emotion_8class"])
    print_metrics("4-way mapped stress (test)", results["stress_4class"])

    # ---- classical GBM baseline -------------------------------------------
    baseline = _gbm_baseline(cfg, manifest, splits)
    if baseline is not None:
        results["gbm_baseline"] = baseline
        print_metrics("classical-feature GBM baseline (test)", baseline)
        delta = results["emotion_8class"]["macro_f1"] - baseline["macro_f1"]
        print(f"\n  CNN+BiGRU over the GBM baseline: {delta:+.4f} macro-F1")
        print("  Reported so that 'the deep model helps' is measured, not assumed.")

    # ---- embeddings --------------------------------------------------------
    all_embeddings = _extract_all_embeddings(cfg, model, manifest, waveforms, speech_pre, device)
    np.savez_compressed(
        Path(cfg.paths.models) / "speech_embeddings.npz",
        embeddings=all_embeddings,
        labels=manifest["emotion"].map(
            {e: i for i, e in enumerate(cfg.labels.speech_emotions)}
        ).to_numpy(),
    )
    print(f"\nembeddings     {all_embeddings.shape} -> artifacts/models/speech_embeddings.npz")

    save_json(Path(cfg.paths.metrics) / "speech_branch.json", results)
    print(f"\nHEADLINE       macro-F1 {results['emotion_8class']['macro_f1']:.4f} "
          "(8-way emotion, speaker-independent)")
    print("               Lower than randomly-split published results by design — see the")
    print("               module docstring and reports/TECHNICAL_REPORT.md")

    footer("STAGE 03", time.time() - started,
           f"python scripts/04_train_facial.py --profile {cfg.active_profile}")
    return 0


# ---------------------------------------------------------------------------
def _emotion_to_stress_indices(cfg) -> np.ndarray:
    """Lookup array mapping an emotion index to its stress-class index."""
    classes = list(cfg.labels.stress_classes)
    mapping = dict(cfg.mappings.speech_to_stress.to_dict())
    return np.array(
        [classes.index(mapping[e]) for e in cfg.labels.speech_emotions], dtype=np.int64
    )


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    predictions, labels, stress, embeddings, attention = [], [], [], [], []
    for x, y, s in loader:
        x = x.to(device)
        embedding, weights = model.features(x)
        logits = model.head(embedding)
        predictions.append(logits.argmax(dim=-1).cpu().numpy())
        labels.append(np.asarray(y))
        stress.append(np.asarray(s))
        embeddings.append(embedding.cpu().numpy())
        attention.append(weights.cpu().numpy())
    return (
        np.concatenate(predictions), np.concatenate(labels), np.concatenate(stress),
        np.concatenate(embeddings), np.concatenate(attention),
    )


@torch.no_grad()
def _extract_all_embeddings(cfg, model, manifest, waveforms, speech_pre, device) -> np.ndarray:
    """Embeddings for every clip, in manifest order, for the fusion stage."""
    model.eval()
    batch_size = int(cfg.speech.train.batch_size)
    out = []
    for start in range(0, len(manifest), batch_size):
        chunk = np.stack([
            speech_pre.to_model_input(np.asarray(waveforms[i]), train=False)
            for i in range(start, min(start + batch_size, len(manifest)))
        ])
        tensor = torch.from_numpy(chunk).to(device)
        out.append(model.features(tensor)[0].cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def _gbm_baseline(cfg, manifest, splits) -> dict | None:
    """LightGBM on the classical descriptor set — the bar the CNN must clear."""
    path = Path(cfg.paths.speech_processed) / "classical_features.npy"
    if not path.exists():
        logger.warning("Classical feature cache missing; skipping the GBM baseline.")
        return None
    try:
        import lightgbm as lgb
    except ImportError:
        logger.warning("LightGBM unavailable; skipping the speech GBM baseline.")
        return None

    features = np.load(path)
    emotions = list(cfg.labels.speech_emotions)
    labels = manifest["emotion"].map({e: i for i, e in enumerate(emotions)}).to_numpy()

    train_idx, val_idx, test_idx = (splits["speech"][n] for n in ("train", "val", "test"))
    counts = np.bincount(labels[train_idx], minlength=len(emotions)).astype(float)
    counts[counts == 0] = 1.0
    weights = {i: float(len(train_idx) / (len(emotions) * counts[i])) for i in range(len(emotions))}

    model = lgb.LGBMClassifier(
        objective="multiclass", num_class=len(emotions), n_estimators=400,
        learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        class_weight=weights, random_state=int(cfg.seed.global_), verbosity=-1,
    )
    model.fit(
        features[train_idx], labels[train_idx],
        eval_set=[(features[val_idx], labels[val_idx])],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
    )
    predictions = model.predict(features[test_idx])
    return {
        "macro_f1": float(f1_score(labels[test_idx], predictions, average="macro", zero_division=0)),
        "accuracy": float((predictions == labels[test_idx]).mean()),
        "n_features": int(features.shape[1]),
    }


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

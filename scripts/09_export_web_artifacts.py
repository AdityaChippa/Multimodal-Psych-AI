#!/usr/bin/env python
"""Stage 09 — assemble the JSON bundle the website consumes.

    python scripts/09_export_web_artifacts.py
    python scripts/09_export_web_artifacts.py --placeholders   # before training

Emits every file in the section 10 contract into ``artifacts/web/`` and copies
the bundle to ``web/public/artifacts/``. After this runs, refreshing the browser
shows the new numbers — the frontend contains no hardcoded metrics, so nothing
in ``web/`` needs editing when a model is retrained.

``--placeholders`` writes correctly-shaped fake artifacts instead, so ``npm run
dev`` works on a fresh clone before any dataset has been placed. Those payloads
carry ``demo_mode: true`` and the site displays an honest badge.
"""

from __future__ import annotations

import time
from pathlib import Path

from _common import base_parser, footer, header, load_manifest, setup

import numpy as np
import torch

from src.config import get_device, get_logger
from src.data.cache import load_json
from src.data.loaders import DataError
from src.data.splits import get_splits
from src.export.artifact_writer import ArtifactWriter, REQUIRED_FILES, write_placeholders
from src.export.onnx_export import export_all
from src.models.facial import FacialBranch
from src.models.fusion import MODALITIES, build_fusion_model
from src.models.numeric import NumericMLP
from src.preprocessing.numeric import NumericPreprocessor
from src.training.datasets import load_image_cache
from src.training.trainer import load_checkpoint

logger = get_logger("stage09")


def main(argv=None) -> int:
    parser = base_parser("Export the website artifact bundle.")
    parser.add_argument("--placeholders", action="store_true",
                        help="write correctly-shaped placeholder artifacts and exit, so the "
                             "site runs before any training has happened")
    args = parser.parse_args(argv)
    started = time.time()

    cfg = setup(args)
    header("STAGE 09 — WEB ARTIFACTS", cfg)

    if args.placeholders:
        root = write_placeholders(cfg)
        print(f"\nplaceholder bundle written to {root}")
        print("The site will run and every chart will render, with a demo-mode badge.")
        footer("STAGE 09", time.time() - started, "cd web && npm install && npm run dev")
        return 0

    device = get_device(cfg)
    writer = ArtifactWriter(cfg)
    classes = list(cfg.labels.stress_classes)

    # ---- metrics and curves ------------------------------------------------
    print("\n-- metrics " + "-" * 66)
    writer.write("metrics.json", writer.build_metrics())
    for source, target in (
        ("confusion_matrices.json", "confusion_matrices.json"),
        ("roc_curves.json", "roc_curves.json"),
        ("pr_curves.json", "pr_curves.json"),
        ("calibration.json", "calibration.json"),
    ):
        writer.copy_metric(source, target)
    writer.write("training_curves.json", writer.build_training_curves())
    for name in writer.written:
        print(f"  written  {name}")

    # ---- 3-D embedding scatter ---------------------------------------------
    print("\n-- 3-D embedding projection " + "-" * 49)
    coordinates = _build_embeddings_3d(cfg, device, writer, classes)
    print(f"  method {coordinates['method']}, {coordinates['n_points']} points")

    # ---- sample gallery ----------------------------------------------------
    print("\n-- sample gallery " + "-" * 59)
    gallery = _build_gallery(cfg, writer)
    print(f"  facial {gallery['counts']['facial']}  speech {gallery['counts']['speech']}  "
          f"numeric {gallery['counts']['numeric']}  (all from the test split)")

    # ---- ONNX --------------------------------------------------------------
    print("\n-- ONNX export " + "-" * 62)
    report = _export_onnx(cfg, device, writer)
    for name, entry in report["models"].items():
        status = "verified" if entry.get("verified") else f"NOT verified ({entry.get('reason', '?')})"
        difference = entry.get("max_abs_diff")
        suffix = f", max diff {difference:.2e}" if difference is not None else ""
        print(f"  {name:<22s} {status}{suffix}")

    # ---- manifest and copy -------------------------------------------------
    writer.write_manifest({"onnx": report})
    manifest = load_json(Path(cfg.paths.web_artifacts) / "manifest.json")

    print("\n-- bundle " + "-" * 67)
    print(f"  files       {len(manifest['files'])}")
    for name, count in manifest["directories"].items():
        print(f"  {name:<24s} {count} file(s)")
    if manifest["missing"]:
        raise DataError(
            f"Web artifact bundle is incomplete — missing {manifest['missing']}. "
            "Run scripts 07 and 08 before 09."
        )
    print("  complete    yes (every file in the section 10 contract is present)")

    target = writer.copy_to_web()
    print(f"  copied to   {target.relative_to(Path(cfg.paths.root))}")

    footer("STAGE 09", time.time() - started, "cd web && npm run dev   (then see DEPLOY.md)")
    return 0


def _build_embeddings_3d(cfg, device, writer: ArtifactWriter, classes: list[str]) -> dict:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "fusion_stage", Path(__file__).resolve().parent / "06_train_fusion.py"
    )
    fusion_stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fusion_stage)

    from torch.utils.data import DataLoader, TensorDataset

    tables = fusion_stage.load_participant_tables(cfg)
    bundle = fusion_stage.extract_all_embeddings(cfg, device, force=False)
    pre = NumericPreprocessor.load(cfg, Path(cfg.paths.numeric_processed) / "preprocessor.json")

    checkpoint = Path(cfg.paths.models) / "ablation" / "ablation_all_attention_mdrop.pt"
    if not checkpoint.exists():
        checkpoint = Path(cfg.paths.models) / "fusion_model.pt"
    model = build_fusion_model(cfg)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()

    table = tables[str(cfg.embeddings_3d.source_split)]
    arrays = [
        bundle["numeric"][table["numeric_row"].to_numpy()],
        bundle["speech"][table["speech_row"].to_numpy()],
        bundle["facial"][table["facial_row"].to_numpy()],
    ]
    loader = DataLoader(
        TensorDataset(*[torch.from_numpy(a) for a in arrays]),
        batch_size=int(cfg.fusion.train.batch_size),
    )

    trunk, predictions, confidences = [], [], []
    with torch.no_grad():
        for batch in loader:
            kwargs = {m: batch[i].to(device) for i, m in enumerate(MODALITIES)}
            trunk.append(model.trunk_embedding(**kwargs).cpu().numpy())
            logits, _, _ = model(**kwargs, return_alpha=True, apply_temperature=True)
            probabilities = torch.softmax(logits, dim=-1).cpu().numpy()
            predictions.append(probabilities.argmax(axis=1))
            confidences.append(probabilities.max(axis=1))

    payload = writer.build_embeddings_3d(
        np.concatenate(trunk), np.concatenate(predictions), classes, np.concatenate(confidences)
    )
    writer.write("embeddings_3d.json", payload)
    return payload


def _build_gallery(cfg, writer: ArtifactWriter) -> dict:
    """Copy gallery samples out of the test split, with their metadata."""
    import shutil

    spec = cfg.web_artifacts.sample_gallery
    splits = get_splits(cfg)
    root = Path(cfg.paths.web_artifacts)
    rng = np.random.default_rng(int(cfg.seed.global_))

    # --- facial: copy the actual PNGs so the gallery works offline ---
    facial_manifest = load_manifest(cfg, "facial")
    images = load_image_cache(cfg)
    gallery_dir = root / "gallery" / "facial"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    pool = splits["facial"]["test"]
    chosen = rng.choice(pool, size=min(int(spec.n_facial), len(pool)), replace=False)

    import cv2

    facial_entries = []
    for index in chosen:
        row = facial_manifest.iloc[int(index)]
        name = f"facial_{int(index)}.png"
        cv2.imwrite(str(gallery_dir / name), np.asarray(images[int(index)]))
        facial_entries.append({
            "index": int(index), "file": f"gallery/facial/{name}",
            "emotion": str(row["emotion"]), "stress_label": str(row["stress_label"]),
        })

    # --- speech: copy the wav files ---
    speech_manifest = load_manifest(cfg, "speech")
    speech_dir = root / "gallery" / "speech"
    speech_dir.mkdir(parents=True, exist_ok=True)
    pool = splits["speech"]["test"]
    chosen = rng.choice(pool, size=min(int(spec.n_speech), len(pool)), replace=False)

    speech_entries = []
    for index in chosen:
        row = speech_manifest.iloc[int(index)]
        source = Path(str(row["path"]))
        name = f"{source.stem}.wav"
        try:
            shutil.copy2(source, speech_dir / name)
        except OSError as error:
            logger.warning("Could not copy %s: %s", source, error)
            continue
        speech_entries.append({
            "index": int(index), "file": f"gallery/speech/{name}",
            "emotion": str(row["emotion"]), "stress_label": str(row["stress_label"]),
            "actor": int(row["actor"]), "sex": str(row["sex"]),
        })

    # --- numeric: the raw 18 values, so the sliders can be prefilled ---
    numeric_manifest = load_manifest(cfg, "numeric")
    pool = splits["numeric"]["test"]
    chosen = rng.choice(pool, size=min(int(spec.n_numeric), len(pool)), replace=False)
    features = list(cfg.numeric.base_features)

    numeric_entries = []
    for index in chosen:
        row = numeric_manifest.iloc[int(index)]
        numeric_entries.append({
            "index": int(index),
            "features": {f: float(row[f]) for f in features},
            "true_class": str(row[cfg.numeric.target_categorical]),
            "true_scores": {t: float(row[t]) for t in cfg.labels.regression_targets},
        })

    payload = writer.build_sample_gallery(facial_entries, speech_entries, numeric_entries)
    writer.write("sample_gallery.json", payload)
    return payload


def _export_onnx(cfg, device, writer: ArtifactWriter) -> dict:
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

    fc = cfg.facial.model
    facial_model = FacialBranch(
        backbone=str(fc.backbone), pretrained=False, n_classes=int(fc.n_classes),
        embedding_dim=int(fc.embedding_dim), dropout=float(fc.dropout),
    )
    load_checkpoint(facial_model, Path(cfg.paths.models) / "facial_branch.pt", device)

    from src.preprocessing.facial import FacialPreprocessor

    images = load_image_cache(cfg)
    facial_pre = FacialPreprocessor(cfg)
    n = int(cfg.onnx.verification.n_samples)
    facial_sample = np.stack([
        facial_pre.to_model_input(np.asarray(images[i]), train=False)
        for i in range(min(n, len(images)))
    ])

    return export_all(
        cfg, facial_model.cpu(), numeric_model.cpu(), pre,
        x_scaled[:n], facial_sample, Path(cfg.paths.web_artifacts) / "models",
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

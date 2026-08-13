#!/usr/bin/env python
"""Stage 08 — explainability for all three objectives.

    python scripts/08_explainability.py
    python scripts/08_explainability.py --profile full --force

Produces every artifact Objective 3 requires, each in **both** forms: an image
for immediate reading and structured JSON so the website re-renders the chart
client-side rather than displaying a fixed PNG.

* **Numeric** — exact TreeSHAP (via LightGBM's own `pred_contrib`): global bar,
  per-class importance, dependence for the top 6 features, 50 per-sample
  waterfalls, and aggregation into the four indicator groups the problem
  statement names.
* **Facial** — Grad-CAM++ overlays for correctly *and* incorrectly classified
  samples of every class. The failures matter more than the successes: a heatmap
  on a misclassified Disgust image says something a heatmap on an easy Happy
  image does not.
* **Speech** — attention weights over time plus gradient saliency, with their
  agreement reported, overlaid on the mel-spectrogram.
* **Modality** — per-sample attention weights, and permutation importance on the
  fused model as an independent check on them.

Outputs land in ``artifacts/web/`` and are copied to the site by script 09.
"""

from __future__ import annotations

import time
from pathlib import Path

from _common import base_parser, footer, header, load_manifest, setup

import numpy as np
import torch

from src.config import get_device, get_logger
from src.data.cache import progress, save_json
from src.data.loaders import DataError
from src.data.splits import get_splits
from src.explainability.audio_saliency import (
    attention_weights, gradient_saliency, mel_to_png, saliency_payload,
)
from src.explainability.gradcam import GradCAMPlusPlus, cam_payload, overlay_heatmap
from src.explainability.shap_analysis import SHAPExplainer
from src.models.facial import FacialBranch
from src.models.fusion import MODALITIES, build_fusion_model
from src.models.numeric import GBMEnsemble
from src.models.speech import SpeechBranch
from src.preprocessing.facial import FacialPreprocessor
from src.preprocessing.numeric import NumericPreprocessor
from src.preprocessing.speech import SpeechPreprocessor
from src.training.datasets import load_image_cache, load_waveform_cache
from src.training.trainer import load_checkpoint

logger = get_logger("stage08")


def main(argv=None) -> int:
    parser = base_parser("Generate all explainability artifacts.")
    args = parser.parse_args(argv)
    started = time.time()

    cfg = setup(args)
    device = get_device(cfg)
    header("STAGE 08 — EXPLAINABILITY", cfg, device)

    out = Path(cfg.paths.web_artifacts)
    out.mkdir(parents=True, exist_ok=True)
    spec = cfg.explainability
    splits = get_splits(cfg)

    # ---- numeric: SHAP -----------------------------------------------------
    print("\n-- numeric: TreeSHAP " + "-" * 56)
    manifest = load_manifest(cfg, "numeric")
    pre = NumericPreprocessor.load(cfg, Path(cfg.paths.numeric_processed) / "preprocessor.json")
    x_tree, _ = pre.transform(manifest)
    gbm = GBMEnsemble.load(cfg, Path(cfg.paths.models) / "numeric")
    if "lightgbm" not in gbm.classifiers:
        raise DataError("LightGBM classifier missing; TreeSHAP requires it. Re-run script 02.")

    explainer = SHAPExplainer(cfg, gbm.classifiers["lightgbm"], pre.feature_names)
    test_x = x_tree[splits["numeric"]["test"]]
    shap_global = explainer.global_payload(test_x, max_samples=int(spec.shap.n_test_samples_global))
    save_json(out / "shap_global.json", shap_global)

    top = shap_global["global"]
    print(f"method         {shap_global['method']}")
    print(f"samples        {shap_global['n_samples']:,}")
    print("top features   " + ", ".join(
        f"{n} ({v:.3f})" for n, v in zip(top["feature_names"][:5], top["mean_abs_shap"][:5])
    ))
    print("group shares   " + "  ".join(
        f"{k}={v:.1%}" for k, v in shap_global["groups"]["share"].items()
    ))

    samples = explainer.sample_payloads(test_x, int(spec.shap.n_waterfall_samples))
    save_json(out / "shap_samples.json", {"samples": samples, "n": len(samples),
                                          "feature_names": pre.feature_names})
    print(f"waterfalls     {len(samples)} exported to shap_samples.json")

    # A waterfall must reconcile, or the website would show a chart whose bars
    # do not sum to the prediction it sits next to.
    first = samples[0]["waterfall"]
    reconciles = abs(first["base_value"] + first["sum_contributions"] - first["output"]) < 1e-6
    print(f"reconciles     {reconciles} (base + contributions == model output)")
    if not reconciles:
        raise DataError("SHAP waterfall does not reconcile with the model output.")

    # ---- facial: Grad-CAM++ ------------------------------------------------
    print("\n-- facial: Grad-CAM++ " + "-" * 55)
    facial_manifest = load_manifest(cfg, "facial")
    images = load_image_cache(cfg)
    facial_pre = FacialPreprocessor(cfg)
    fc = cfg.facial.model
    facial_model = FacialBranch(backbone=str(fc.backbone), pretrained=False,
                                n_classes=int(fc.n_classes), embedding_dim=int(fc.embedding_dim),
                                dropout=float(fc.dropout))
    load_checkpoint(facial_model, Path(cfg.paths.models) / "facial_branch.pt", device)

    gradcam_dir = out / "gradcam_samples"
    gradcam_dir.mkdir(parents=True, exist_ok=True)
    emotions = list(cfg.labels.facial_emotions)
    per_class = int(spec.gradcam.samples_per_class)

    entries = []
    with GradCAMPlusPlus(facial_model, facial_model.target_layer()) as cam:
        test_indices = splits["facial"]["test"]
        rows = facial_manifest.iloc[test_indices]
        for emotion in progress(emotions, cfg, desc="grad-cam", unit="class"):
            pool = test_indices[(rows["emotion"] == emotion).to_numpy()]
            if len(pool) == 0:
                continue
            chosen = pool[:per_class * 4]
            batch = np.stack([facial_pre.to_model_input(np.asarray(images[i]), train=False)
                              for i in chosen])
            maps, probabilities = cam(torch.from_numpy(batch).to(device))

            correct_kept = incorrect_kept = 0
            for j, index in enumerate(chosen):
                predicted = emotions[int(probabilities[j].argmax())]
                is_correct = predicted == emotion
                if is_correct and correct_kept >= per_class:
                    continue
                if not is_correct and incorrect_kept >= per_class:
                    continue
                correct_kept += int(is_correct)
                incorrect_kept += int(not is_correct)

                name = f"{emotion}_{'correct' if is_correct else 'incorrect'}_{index}"
                overlay = overlay_heatmap(
                    facial_pre.denormalize(batch[j]), maps[j],
                    alpha=float(spec.gradcam.alpha), colormap=str(spec.gradcam.colormap),
                )
                _save_png(overlay, gradcam_dir / f"{name}.png")
                payload = cam_payload(maps[j], probabilities[j], emotions, true_label=emotion)
                payload["sample_index"] = int(index)
                payload["image"] = f"{name}.png"
                payload["stress_label"] = str(facial_manifest.iloc[index]["stress_label"])
                entries.append(payload)

    save_json(gradcam_dir / "index.json", {
        "samples": entries, "n": len(entries), "method": "Grad-CAM++",
        "target_layer": facial_model.target_layer_name,
        "note": ("Correct and incorrect classifications are both included. The failures "
                 "are the more informative half: they show what the model attended to "
                 "when it was wrong."),
    })
    n_correct = sum(1 for e in entries if e["correct"])
    print(f"overlays       {len(entries)} ({n_correct} correct, {len(entries) - n_correct} incorrect)")
    print(f"target layer   {facial_model.target_layer_name}")

    # ---- speech: attention + gradient saliency -----------------------------
    print("\n-- speech: attention and gradient saliency " + "-" * 34)
    speech_manifest = load_manifest(cfg, "speech")
    waveforms = load_waveform_cache(cfg)
    speech_pre = SpeechPreprocessor.load(
        cfg, Path(cfg.paths.speech_processed) / "speech_preprocessor.json"
    )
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

    saliency_dir = out / "speech_saliency_samples"
    saliency_dir.mkdir(parents=True, exist_ok=True)
    speech_emotions = list(cfg.labels.speech_emotions)
    per_emotion = int(spec.audio_saliency.samples_per_class)

    speech_entries = []
    test_indices = splits["speech"]["test"]
    rows = speech_manifest.iloc[test_indices]
    for emotion in progress(speech_emotions, cfg, desc="speech saliency", unit="class"):
        pool = test_indices[(rows["emotion"] == emotion).to_numpy()][:per_emotion]
        for index in pool:
            mel = speech_pre.to_model_input(np.asarray(waveforms[index]), train=False)
            tensor = torch.from_numpy(mel[np.newaxis]).to(device)
            attention, probabilities = attention_weights(speech_model, tensor)
            _, per_frame = gradient_saliency(speech_model, tensor)

            name = f"{emotion}_{index}"
            mel_to_png(mel[0], saliency_dir / f"{name}.png")
            payload = saliency_payload(
                attention[0], per_frame[0], probabilities[0], speech_emotions,
                duration_sec=float(cfg.speech.duration_sec), true_label=emotion,
                mel_shape=speech_pre.mel_shape,
            )
            payload["sample_index"] = int(index)
            payload["image"] = f"{name}.png"
            payload["actor"] = int(speech_manifest.iloc[index]["actor"])
            payload["stress_label"] = str(speech_manifest.iloc[index]["stress_label"])
            speech_entries.append(payload)

    agreements = [e["attention_saliency_agreement"] for e in speech_entries]
    save_json(saliency_dir / "index.json", {
        "samples": speech_entries, "n": len(speech_entries),
        "mean_attention_saliency_agreement": float(np.mean(agreements)) if agreements else None,
        "note": ("Attention is what the model pooled; gradient saliency is an independent "
                 "causal check. Their correlation is reported per sample because a high "
                 "attention weight alone does not establish causal use."),
    })
    print(f"samples        {len(speech_entries)} across {len(speech_emotions)} emotions")
    if agreements:
        print(f"attention/saliency agreement   mean {np.mean(agreements):+.3f} "
              f"(range {min(agreements):+.3f} to {max(agreements):+.3f})")

    # ---- modality-level ----------------------------------------------------
    print("\n-- modality attribution " + "-" * 53)
    modality = _modality_attribution(cfg, device, args)
    save_json(out / "modality_attribution.json", modality)
    print("mean alpha     " + "  ".join(f"{k}={v:.3f}" for k, v in modality["mean_alpha"].items()))
    print("permutation    " + "  ".join(
        f"{k}={v['delta_macro_f1']:+.4f}" for k, v in modality["permutation_importance"].items()
    ))
    print("               (drop in macro-F1 when that modality's embeddings are shuffled)")

    footer("STAGE 08", time.time() - started,
           f"python scripts/09_export_web_artifacts.py --profile {cfg.active_profile}")
    return 0


def _save_png(array: np.ndarray, path: Path) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))


def _modality_attribution(cfg, device, args) -> dict:
    """Per-sample alphas plus permutation importance on the fused model.

    Permutation importance is the independent check on the attention weights: if
    a modality carries a high alpha but shuffling it costs nothing, the alpha is
    not tracking usefulness and the report should say so.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "fusion_stage", Path(__file__).resolve().parent / "06_train_fusion.py"
    )
    fusion_stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fusion_stage)

    from sklearn.metrics import f1_score
    from torch.utils.data import DataLoader, TensorDataset

    tables = fusion_stage.load_participant_tables(cfg)
    bundle = fusion_stage.extract_all_embeddings(cfg, device, force=False)
    pre = NumericPreprocessor.load(cfg, Path(cfg.paths.numeric_processed) / "preprocessor.json")
    data = fusion_stage.build_participant_tensors(cfg, tables["test"], bundle, pre)

    checkpoint = Path(cfg.paths.models) / "ablation" / "ablation_all_attention_mdrop.pt"
    if not checkpoint.exists():
        checkpoint = Path(cfg.paths.models) / "fusion_model.pt"
    model = build_fusion_model(cfg)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()

    table = tables["test"]
    numeric = bundle["numeric"][table["numeric_row"].to_numpy()]
    speech = bundle["speech"][table["speech_row"].to_numpy()]
    facial = bundle["facial"][table["facial_row"].to_numpy()]
    labels = data["labels"]
    tensors = {"numeric": numeric, "speech": speech, "facial": facial}

    def _score(arrays: dict) -> tuple[float, np.ndarray]:
        loader = DataLoader(
            TensorDataset(*[torch.from_numpy(arrays[m]) for m in MODALITIES]),
            batch_size=int(cfg.fusion.train.batch_size),
        )
        logits_all, alpha_all = [], []
        with torch.no_grad():
            for batch in loader:
                kwargs = {m: batch[i].to(device) for i, m in enumerate(MODALITIES)}
                logits, _, alpha = model(**kwargs, return_alpha=True, apply_temperature=True)
                logits_all.append(logits.cpu().numpy())
                alpha_all.append(alpha.cpu().numpy())
        logits = np.concatenate(logits_all)
        return (
            float(f1_score(labels, logits.argmax(axis=1), average="macro", zero_division=0)),
            np.concatenate(alpha_all),
        )

    baseline, alpha = _score(tensors)
    n_repeats = 2 if args.smoke else int(cfg.explainability.modality.permutation_importance.n_repeats)
    rng = np.random.default_rng(int(cfg.seed.global_))

    importance = {}
    for name in MODALITIES:
        deltas = []
        for _ in range(n_repeats):
            shuffled = dict(tensors)
            shuffled[name] = tensors[name][rng.permutation(len(labels))]
            deltas.append(_score(shuffled)[0] - baseline)
        importance[name] = {
            "delta_macro_f1": float(np.mean(deltas)),
            "std": float(np.std(deltas)),
            "n_repeats": int(n_repeats),
        }

    return {
        "baseline_macro_f1": baseline,
        "mean_alpha": {m: float(alpha[:, i].mean()) for i, m in enumerate(MODALITIES)},
        "alpha_std": {m: float(alpha[:, i].std()) for i, m in enumerate(MODALITIES)},
        "per_sample_alpha": np.round(alpha, 4).tolist(),
        "permutation_importance": importance,
        "note": (
            "Attention weights and permutation importance answer different questions. "
            "Alpha is what the model weighted; permutation importance is what actually "
            "cost performance when removed. Where they disagree, the alpha is not "
            "tracking usefulness and should not be read as if it were."
        ),
    }


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataError as error:
        logger.error("%s", error)
        raise SystemExit(1) from error

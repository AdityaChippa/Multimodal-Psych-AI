"""Writes the JSON bundle the website consumes (section 10 contract).

One rule governs this module: **the website contains no hardcoded metric
numbers.** Every figure the site displays comes from a file written here, so
retraining and re-running script 09 updates the site without touching a line of
frontend code.

A second rule follows from the first: the site must run *before* training. So
:func:`write_placeholders` emits the same files with the same shapes and
obviously-fake values, plus a ``demo_mode`` flag the UI reads to show an honest
badge. A judge who runs ``npm run dev`` before placing the datasets sees a
working site that says it is showing placeholder data — not a stack of undefined
errors.

Every payload carries a ``generated_at`` and the profile it came from, because a
screenshot of the site is otherwise indistinguishable between a ``--fast``
smoke run and a full training run.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np

from src.config import Config, get_logger
from src.data.cache import load_json, save_json

__all__ = ["ArtifactWriter", "REQUIRED_FILES", "write_placeholders"]

logger = get_logger(__name__)

REQUIRED_FILES = (
    "metrics.json", "confusion_matrices.json", "roc_curves.json", "pr_curves.json",
    "calibration.json", "training_curves.json", "shap_global.json", "shap_samples.json",
    "embeddings_3d.json", "sample_gallery.json", "manifest.json",
)

REQUIRED_DIRECTORIES = ("gradcam_samples", "speech_saliency_samples", "models")


class ArtifactWriter:
    """Assembles ``artifacts/web/`` and copies it into ``web/public/artifacts/``."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.root = Path(cfg.paths.web_artifacts)
        self.root.mkdir(parents=True, exist_ok=True)
        for name in REQUIRED_DIRECTORIES:
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.written: list[str] = []

    # -- helpers ------------------------------------------------------------
    def _stamp(self, payload: dict) -> dict:
        payload = dict(payload)
        payload["_meta"] = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "profile": self.cfg.active_profile,
            "demo_mode": False,
            "headline_metric": str(self.cfg.evaluation.headline_metric),
        }
        return payload

    def write(self, name: str, payload: dict) -> Path:
        path = save_json(self.root / name, self._stamp(payload))
        self.written.append(name)
        return path

    def copy_metric(self, source_name: str, target_name: str, default: dict | None = None) -> Path:
        """Copy a metrics file produced by an earlier stage into the web bundle."""
        source = Path(self.cfg.paths.metrics) / source_name
        if source.exists():
            return self.write(target_name, load_json(source))
        if default is None:
            raise FileNotFoundError(
                f"{source} not found. Run scripts 07 and 08 before 09."
            )
        logger.warning("%s missing; writing the supplied default for %s", source_name, target_name)
        return self.write(target_name, default)

    # -- composite payloads -------------------------------------------------
    def build_metrics(self) -> dict:
        """The single file the /results dashboard reads for every headline number."""
        metrics_dir = Path(self.cfg.paths.metrics)

        def _maybe(name: str) -> dict:
            path = metrics_dir / name
            return load_json(path) if path.exists() else {}

        ablation = _maybe("ablation.json")
        evaluation = _maybe("evaluation.json")

        return {
            "headline_metric": str(self.cfg.evaluation.headline_metric),
            "headline_rationale": (
                "Macro-F1 gives equal weight to all four classes. With the facial set "
                "imbalanced 16.5:1, accuracy rewards a model for ignoring the rare "
                "classes, so it is never used as a headline figure here."
            ),
            "classes": list(self.cfg.labels.stress_classes),
            "regression_targets": list(self.cfg.labels.regression_targets),
            "regression_ranges": {
                k: list(v) for k, v in self.cfg.labels.regression_ranges.to_dict().items()
            },
            "branches": {
                "numeric": _maybe("numeric_branch.json"),
                "speech": _maybe("speech_branch.json"),
                "facial": _maybe("facial_branch.json"),
            },
            "fusion": _maybe("fusion.json"),
            "ablation": ablation,
            "confidence_intervals": evaluation.get("classification_ci", {}),
            "regression_confidence_intervals": evaluation.get("regression_ci", {}),
            "comparisons": evaluation.get("comparisons", {}),
            "control_experiment": ablation.get("control_experiment"),
            "missing_modality": ablation.get("missing_modality", {}),
            "dataset": _maybe("dataset_summary.json"),
            "leakage": _maybe("leakage_analysis.json"),
            "mapping_sensitivity": _maybe("mapping_sensitivity.json"),
        }

    def build_training_curves(self) -> dict:
        """Per-epoch history for every model that was trained."""
        metrics_dir = Path(self.cfg.paths.metrics)
        curves = {}
        sources = {
            "numeric_mlp": ("numeric_branch.json", ("mlp", "training")),
            "speech": ("speech_branch.json", ("training",)),
            "facial": ("facial_branch.json", ("training",)),
            "fusion": ("fusion.json", ("training",)),
        }
        for name, (filename, keys) in sources.items():
            path = metrics_dir / filename
            if not path.exists():
                continue
            payload = load_json(path)
            for key in keys:
                payload = payload.get(key, {}) if isinstance(payload, dict) else {}
            if payload:
                curves[name] = payload
        return {"models": curves}

    def build_embeddings_3d(self, embeddings: np.ndarray, labels: np.ndarray,
                            class_names: list[str], confidences: np.ndarray | None = None) -> dict:
        """UMAP (or t-SNE) projection of the fused embeddings for the 3-D scatter."""
        spec = self.cfg.embeddings_3d
        embeddings = np.asarray(embeddings, dtype=np.float32)
        labels = np.asarray(labels).ravel()

        max_points = int(spec.max_points)
        if len(embeddings) > max_points:
            rng = np.random.default_rng(int(self.cfg.seed.global_))
            keep = rng.choice(len(embeddings), max_points, replace=False)
            embeddings, labels = embeddings[keep], labels[keep]
            confidences = confidences[keep] if confidences is not None else None

        coordinates, method = self._project(embeddings)
        # Centre and scale to roughly [-1, 1] so the Three.js camera framing is
        # stable regardless of which projection method ran.
        coordinates = coordinates - coordinates.mean(axis=0)
        scale = float(np.abs(coordinates).max()) or 1.0
        coordinates = coordinates / scale

        return {
            "method": method,
            "n_points": int(len(coordinates)),
            "class_names": list(class_names),
            "points": [
                {
                    "x": round(float(p[0]), 4), "y": round(float(p[1]), 4),
                    "z": round(float(p[2]), 4), "c": int(labels[i]),
                    **({"conf": round(float(confidences[i]), 4)} if confidences is not None else {}),
                }
                for i, p in enumerate(coordinates)
            ],
            "note": "Fused trunk embeddings of the test participants, coloured by predicted class.",
        }

    def _project(self, embeddings: np.ndarray) -> tuple[np.ndarray, str]:
        spec = self.cfg.embeddings_3d
        if str(spec.method).lower() == "umap":
            try:
                import umap

                reducer = umap.UMAP(
                    n_components=int(spec.n_components), n_neighbors=int(spec.n_neighbors),
                    min_dist=float(spec.min_dist), metric=str(spec.metric),
                    random_state=int(self.cfg.seed.global_),
                )
                return np.asarray(reducer.fit_transform(embeddings)), "umap"
            except ImportError:
                logger.info("umap-learn unavailable; falling back to t-SNE.")

        from sklearn.manifold import TSNE

        perplexity = min(float(spec.tsne_perplexity), max(5.0, (len(embeddings) - 1) / 3))
        reducer = TSNE(
            n_components=int(spec.n_components), perplexity=perplexity,
            random_state=int(self.cfg.seed.global_), init="pca",
        )
        return np.asarray(reducer.fit_transform(embeddings)), "tsne"

    def build_sample_gallery(self, facial: list, speech: list, numeric: list) -> dict:
        spec = self.cfg.web_artifacts.sample_gallery
        return {
            "source_split": str(spec.source_split),
            "facial": facial,
            "speech": speech,
            "numeric": numeric,
            "counts": {"facial": len(facial), "speech": len(speech), "numeric": len(numeric)},
            "note": (
                "Drawn from the test split only, so a judge clicking through the gallery "
                "is exercising data the models never trained on."
            ),
        }

    # -- finalisation -------------------------------------------------------
    def write_manifest(self, extra: dict | None = None) -> Path:
        files = sorted(p.name for p in self.root.glob("*.json"))
        missing = [f for f in REQUIRED_FILES if f not in files and f != "manifest.json"]
        payload = {
            "files": files,
            "directories": {
                name: len(list((self.root / name).glob("*")))
                for name in REQUIRED_DIRECTORIES
            },
            "required": list(REQUIRED_FILES),
            "missing": missing,
            "complete": not missing,
            **(extra or {}),
        }
        if missing:
            logger.warning("Web artifact bundle is missing: %s", missing)
        return self.write("manifest.json", payload)

    def copy_to_web(self) -> Path:
        """Mirror ``artifacts/web/`` into ``web/public/artifacts/``.

        Copies rather than symlinks: Vercel's build uploads the contents of
        ``public/``, and a symlink would deploy a broken link.
        """
        target = Path(self.cfg.paths.web_public_artifacts)
        target.mkdir(parents=True, exist_ok=True)
        for item in self.root.iterdir():
            destination = target / item.name
            if item.is_dir():
                if destination.exists():
                    shutil.rmtree(destination)
                shutil.copytree(item, destination)
            else:
                shutil.copy2(item, destination)
        logger.info("Web artifacts copied to %s", target)
        return target


def write_placeholders(cfg: Config) -> Path:
    """Emit correctly-shaped placeholder artifacts so the site runs before training.

    Values are deliberately implausible round numbers and every payload carries
    ``demo_mode: true``, so a placeholder figure can never be mistaken for a
    result. The shapes match the real contract exactly, which is what lets the
    frontend be written and reviewed before any model exists.
    """
    classes = list(cfg.labels.stress_classes)
    targets = list(cfg.labels.regression_targets)
    n = len(classes)
    root = Path(cfg.paths.web_public_artifacts)
    root.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_DIRECTORIES:
        (root / name).mkdir(parents=True, exist_ok=True)

    meta = {"generated_at": "placeholder", "profile": "none", "demo_mode": True,
            "headline_metric": str(cfg.evaluation.headline_metric)}
    rng = np.random.default_rng(0)

    def _write(name, payload):
        save_json(root / name, {**payload, "_meta": meta})

    _write("metrics.json", {
        "headline_metric": str(cfg.evaluation.headline_metric),
        "classes": classes, "regression_targets": targets,
        "branches": {b: {} for b in ("numeric", "speech", "facial")},
        "fusion": {}, "ablation": {"rows": []}, "confidence_intervals": {},
        "control_experiment": None, "missing_modality": {},
    })
    _write("confusion_matrices.json", {
        "fused": {"class_names": classes, "counts": np.eye(n, dtype=int).tolist(),
                  "normalised": np.eye(n).tolist(), "n_samples": 0}
    })
    grid = np.linspace(0, 1, 20)
    _write("roc_curves.json", {
        "per_class": {c: {"fpr": grid.tolist(), "tpr": grid.tolist(), "auc": 0.5} for c in classes},
        "macro_auc": 0.5,
    })
    _write("pr_curves.json", {
        "per_class": {c: {"precision": grid.tolist(), "recall": grid[::-1].tolist(),
                          "baseline": 0.25} for c in classes}
    })
    _write("calibration.json", {
        "bins": [{"lower": float(a), "upper": float(b), "count": 0,
                  "confidence": None, "accuracy": None}
                 for a, b in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:])],
        "ece": 0.0, "n_bins": 15, "mean_confidence": 0.0, "accuracy": 0.0,
    })
    _write("training_curves.json", {"models": {}})
    _write("shap_global.json", {
        "global": {"feature_names": list(cfg.numeric.base_features),
                   "mean_abs_shap": [0.0] * len(cfg.numeric.base_features),
                   "per_class": {c: [0.0] * len(cfg.numeric.base_features) for c in classes},
                   "class_names": classes, "n_samples": 0},
        "groups": {"absolute": {}, "share": {}}, "dependence": {"features": {}},
    })
    _write("shap_samples.json", {"samples": []})
    _write("embeddings_3d.json", {
        "method": "placeholder", "n_points": 0, "class_names": classes, "points": [],
    })
    _write("sample_gallery.json", {
        "source_split": "test", "facial": [], "speech": [], "numeric": [],
        "counts": {"facial": 0, "speech": 0, "numeric": 0},
    })
    _write("manifest.json", {
        "files": list(REQUIRED_FILES), "required": list(REQUIRED_FILES),
        "missing": [], "complete": False, "placeholder": True,
        "note": ("Placeholder artifacts of the correct shape. The site runs and every "
                 "chart renders, but no model has been trained. Run "
                 "`python run_all.py --fast` then `python scripts/09_export_web_artifacts.py`."),
    })
    logger.info("Placeholder web artifacts written to %s", root)
    return root

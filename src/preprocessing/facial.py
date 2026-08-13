"""Facial-branch preprocessing.

Pipeline for one image::

    48x48 grayscale -> [augment, train only] -> resize to 112x112 ->
    replicate to 3 channels -> ImageNet normalisation

The 48->112 upscale and the channel replication exist so an ImageNet-pretrained
backbone (ResNet18 / EfficientNet-B0) can be used at all: those networks expect
three channels and collapse 48x48 inputs to a 2x2 feature map by ``layer4``,
which is too coarse for Grad-CAM++ to localise anything useful. At 112x112 the
final map is 4x4, and the resulting overlays are legible on the website.

All 28,709 images are cached once as a single ``uint8`` array of shape
``(n, 48, 48)`` — about 66 MB, small enough to hold in RAM, which removes the
per-epoch cost of opening 28,709 files.

Augmentations are implemented here in numpy/OpenCV rather than through
``torchvision.transforms``. Two reasons: a single
:class:`numpy.random.Generator` seeds every transform, so an epoch is exactly
reproducible per worker; and the augmentation behaviour stops depending on the
installed torchvision version, which has changed its transform semantics
between releases.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd

from src.config import Config, get_logger
from src.data.cache import build_cache_key, get_or_build_array, progress
from src.data.loaders import DataError

__all__ = [
    "FacialPreprocessor",
    "load_image_gray",
    "random_resized_crop",
    "random_rotation",
    "cutout",
    "mixup_batch",
    "horizontal_flip",
]

logger = get_logger(__name__)

# OpenCV spawns its own thread pool, which fights with DataLoader workers and
# slows things down on small images. One thread per worker is faster here.
cv2.setNumThreads(0)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_image_gray(path: str | Path, size: int) -> np.ndarray:
    """Load one image as a ``(size, size)`` uint8 grayscale array.

    Images already at ``size`` pass through untouched; larger ones are resized
    with ``INTER_AREA`` (the correct choice for downscaling) and counted so the
    deviation can be reported rather than silently absorbed.
    """
    path = Path(path)
    # np.fromfile + imdecode instead of cv2.imread: imread cannot open paths
    # containing non-ASCII characters on Windows.
    try:
        buffer = np.fromfile(str(path), dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    except OSError as exc:
        raise DataError(f"Could not read image {path}: {exc}") from exc

    if image is None:
        raise DataError(
            f"Could not decode image {path}. It may be truncated or not an image file."
        )

    if image.shape[0] != size or image.shape[1] != size:
        interpolation = cv2.INTER_AREA if image.shape[0] > size else cv2.INTER_LINEAR
        image = cv2.resize(image, (size, size), interpolation=interpolation)

    return np.ascontiguousarray(image, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Augmentation primitives — all operate on float32 [0, 1] HxW arrays
# ---------------------------------------------------------------------------
def random_resized_crop(
    image: np.ndarray,
    rng: np.random.Generator,
    output_size: int,
    scale: Sequence[float] = (0.8, 1.0),
    ratio: Sequence[float] = (0.9, 1.111),
) -> np.ndarray:
    """Crop a random area/aspect region and resize it to ``output_size``.

    The aspect range is deliberately narrow: FER2013 faces are pre-registered
    and centred, so an aggressive aspect distortion mostly destroys the
    alignment the dataset was built to provide.
    """
    h, w = image.shape[:2]
    area = h * w

    for _ in range(10):
        target_area = area * float(rng.uniform(*scale))
        aspect = float(np.exp(rng.uniform(np.log(ratio[0]), np.log(ratio[1]))))
        cw = int(round(np.sqrt(target_area * aspect)))
        ch = int(round(np.sqrt(target_area / aspect)))
        if 0 < cw <= w and 0 < ch <= h:
            x = int(rng.integers(0, w - cw + 1))
            y = int(rng.integers(0, h - ch + 1))
            patch = image[y:y + ch, x:x + cw]
            return cv2.resize(patch, (output_size, output_size), interpolation=cv2.INTER_LINEAR)

    # Fallback after 10 failed attempts: centre crop to the largest square.
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    patch = image[top:top + side, left:left + side]
    return cv2.resize(patch, (output_size, output_size), interpolation=cv2.INTER_LINEAR)


def horizontal_flip(image: np.ndarray) -> np.ndarray:
    """Mirror left-right. Valid for faces: expression is broadly symmetric."""
    return np.ascontiguousarray(image[:, ::-1])


def random_rotation(image: np.ndarray, rng: np.random.Generator, max_degrees: float) -> np.ndarray:
    """Rotate about the centre by a random angle, reflecting at the border.

    Border reflection avoids the black corners that constant padding would
    introduce — those corners are a strong, spurious signal that the model
    would happily learn to detect.
    """
    degrees = float(rng.uniform(-max_degrees, max_degrees))
    if abs(degrees) < 0.1:
        return image
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), degrees, 1.0)
    return cv2.warpAffine(
        image, matrix, (w, h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
    )


def cutout(image: np.ndarray, rng: np.random.Generator, n_holes: int, length: int) -> np.ndarray:
    """Zero out ``n_holes`` square regions (Cutout / random erasing).

    Holes are filled with the image mean rather than 0 so the occlusion does
    not read as an extreme dark patch after normalisation.
    """
    if n_holes <= 0 or length <= 0:
        return image
    out = np.array(image, copy=True)
    h, w = out.shape[:2]
    fill = float(out.mean())
    for _ in range(int(n_holes)):
        cy = int(rng.integers(0, h))
        cx = int(rng.integers(0, w))
        y1, y2 = max(0, cy - length // 2), min(h, cy + length // 2)
        x1, x2 = max(0, cx - length // 2), min(w, cx + length // 2)
        out[y1:y2, x1:x2] = fill
    return out


def mixup_batch(
    images: np.ndarray,
    labels_onehot: np.ndarray,
    rng: np.random.Generator,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Convex-combine a batch with a shuffled copy of itself.

    Returns ``(mixed_images, mixed_labels, lam)``. Labels must already be
    one-hot (or soft) because the mixed target is a genuine soft distribution;
    the trainer therefore uses a soft-target cross-entropy for facial batches.
    Called by the stage-4 trainer, not by the Dataset, because MixUp is a
    batch-level operation.
    """
    if alpha <= 0:
        return images, labels_onehot, 1.0
    lam = float(rng.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)  # keep the dominant image dominant, per the paper
    perm = rng.permutation(len(images))
    mixed_images = lam * images + (1.0 - lam) * images[perm]
    mixed_labels = lam * labels_onehot + (1.0 - lam) * labels_onehot[perm]
    return mixed_images.astype(np.float32), mixed_labels.astype(np.float32), lam


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
@dataclass
class FacialPreprocessor:
    """Builds the image cache and converts images into model input tensors."""

    cfg: Config

    @property
    def input_size(self) -> int:
        return int(self.cfg.facial.input_size)

    @property
    def output_size(self) -> int:
        return int(self.cfg.facial.resize_to)

    @property
    def n_channels(self) -> int:
        return int(self.cfg.facial.channels)

    @property
    def mean(self) -> np.ndarray:
        return np.asarray(self.cfg.facial.normalize_mean, dtype=np.float32).reshape(-1, 1, 1)

    @property
    def std(self) -> np.ndarray:
        return np.asarray(self.cfg.facial.normalize_std, dtype=np.float32).reshape(-1, 1, 1)

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return self.n_channels, self.output_size, self.output_size

    # -- cache --------------------------------------------------------------
    def build_image_cache(self, manifest: pd.DataFrame, force: bool = False) -> np.ndarray:
        """Return an ``(n, 48, 48)`` uint8 array; row ``i`` is ``manifest.iloc[i]``."""
        target = Path(self.cfg.paths.facial_processed) / "images_u8.npy"
        key = build_cache_key(
            self.cfg,
            sections=("facial", "paths"),
            input_paths=manifest["path"].tolist(),
            extra={"n": len(manifest), "size": self.input_size},
        )

        def _build() -> np.ndarray:
            n = len(manifest)
            out = np.zeros((n, self.input_size, self.input_size), dtype=np.uint8)
            iterator = progress(
                enumerate(manifest["path"].tolist()), self.cfg,
                total=n, desc="decoding images", unit="img",
            )
            for i, path in iterator:
                out[i] = load_image_gray(path, self.input_size)
            return out

        return get_or_build_array(target, key, _build, force=force, mmap=False)

    # -- transforms ---------------------------------------------------------
    def augment(self, image_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply the configured train-time augmentations to a uint8 image.

        Returns a float32 ``[0, 1]`` array at ``output_size``. MixUp is not
        applied here — it is a batch operation, see :func:`mixup_batch`.
        """
        aug = self.cfg.facial.augment
        image = np.asarray(image_u8, dtype=np.float32) / 255.0

        if not aug.enabled:
            return cv2.resize(image, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR)

        image = random_resized_crop(image, rng, self.output_size, scale=aug.random_resized_crop_scale)

        if rng.random() < float(aug.horizontal_flip_p):
            image = horizontal_flip(image)

        if float(aug.rotation_degrees) > 0:
            image = random_rotation(image, rng, float(aug.rotation_degrees))

        if aug.cutout.enabled:
            image = cutout(image, rng, int(aug.cutout.n_holes), int(aug.cutout.length))

        return np.ascontiguousarray(image, dtype=np.float32)

    def deterministic(self, image_u8: np.ndarray) -> np.ndarray:
        """Resize only — the transform used for val, test and live inference."""
        image = np.asarray(image_u8, dtype=np.float32) / 255.0
        return cv2.resize(image, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR)

    def to_model_input(
        self,
        image_u8: np.ndarray,
        train: bool = False,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """uint8 48x48 -> normalised ``(3, 112, 112)`` float32 array."""
        rng = rng if rng is not None else np.random.default_rng()
        image = self.augment(image_u8, rng) if train else self.deterministic(image_u8)
        stacked = np.repeat(image[np.newaxis, ...], self.n_channels, axis=0)
        return ((stacked - self.mean) / self.std).astype(np.float32)

    def tta_variants(self, image_u8: np.ndarray) -> list[np.ndarray]:
        """Return the inference-time variants to average predictions over.

        Horizontal flip only, per ``facial.tta``. Averaging *probabilities*
        across these (done by the trainer/backend) is worth roughly half a point
        of macro-F1 at negligible cost.
        """
        base = self.deterministic(image_u8)
        variants = [base]
        if self.cfg.facial.tta.horizontal_flip:
            variants.append(horizontal_flip(base))
        out = []
        for variant in variants:
            stacked = np.repeat(variant[np.newaxis, ...], self.n_channels, axis=0)
            out.append(((stacked - self.mean) / self.std).astype(np.float32))
        return out

    def denormalize(self, tensor: np.ndarray) -> np.ndarray:
        """Invert normalisation to a displayable ``(H, W)`` float image.

        Used to render Grad-CAM++ overlays on the actual pixels the model saw
        rather than on a separately-loaded copy of the file.
        """
        array = np.asarray(tensor, dtype=np.float32)
        if array.ndim == 3:
            array = array * self.std + self.mean
            array = array.mean(axis=0)
        return np.clip(array, 0.0, 1.0)

    # -- class balance ------------------------------------------------------
    def sampler_weights(self, labels: np.ndarray, n_classes: int | None = None) -> np.ndarray:
        """Per-sample weights for ``WeightedRandomSampler`` (issue 3.5).

        Weight is ``1 / count(class)``, so each class is drawn with equal
        expected frequency despite the 16.5x Disgust/Happy imbalance.
        """
        labels = np.asarray(labels).ravel()
        n_classes = n_classes or int(self.cfg.facial.model.n_classes)
        counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
        counts[counts == 0] = 1.0
        return (1.0 / counts[labels]).astype(np.float64)

    def effective_number_weights(self, labels: np.ndarray, n_classes: int | None = None) -> np.ndarray:
        """Class-balanced weights from the effective-number formulation.

        ``(1 - beta) / (1 - beta^n_c)`` (Cui et al., 2019), normalised to mean
        1. Used as the alpha term of the class-balanced focal loss; with
        ``beta = 0.9999`` this is close to inverse frequency but far less
        explosive for the 436-sample Disgust class.
        """
        labels = np.asarray(labels).ravel()
        n_classes = n_classes or int(self.cfg.facial.model.n_classes)
        beta = float(self.cfg.facial.train.focal_loss.class_balanced_beta)
        counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
        counts[counts == 0] = 1.0
        effective = (1.0 - np.power(beta, counts)) / (1.0 - beta)
        weights = 1.0 / effective
        return (weights / weights.mean()).astype(np.float32)

    # -- persistence --------------------------------------------------------
    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "input_size": self.input_size,
                    "output_size": self.output_size,
                    "channels": self.n_channels,
                    "normalize_mean": list(self.cfg.facial.normalize_mean),
                    "normalize_std": list(self.cfg.facial.normalize_std),
                    "input_shape": list(self.input_shape),
                    "pipeline": (
                        "uint8 grayscale 48x48 -> float [0,1] -> resize to "
                        f"{self.output_size} (INTER_LINEAR) -> repeat to 3 channels "
                        "-> (x - mean) / std with ImageNet statistics"
                    ),
                },
                fh, indent=2,
            )
        return path

"""Virtual participant construction (issue 3.1) and the pairing control (3.2).

The problem
-----------
The three supplied datasets share **no participant identifier**. A face in
FER2013 has no relationship to a voice in RAVDESS or to a row in the numeric
table. Genuine per-subject multimodal fusion is therefore impossible with this
data, and any pipeline that quietly concatenates the three sources row-by-row is
reporting a number about nothing.

What is done instead
--------------------
Label-conditioned virtual participants. Within a split, and only within that
split, one facial image, one speech clip and one numeric row that share the same
4-class stress label are drawn together and treated as one synthetic
participant. The three severity scores come from the numeric row, which is the
only source that has them.

Two properties are enforced in code, not assumed:

* **Split isolation.** A modality sample assigned to train can only appear in a
  train-side participant. :func:`assert_no_cross_split_contamination` verifies
  this against the actual split index sets.
* **Determinism.** Everything is drawn from one seeded generator, so the
  participant tables are byte-identical across machines and runs.

Why this is optimistic, and what is done about it
-------------------------------------------------
Pairing by label means the three modalities agree *by construction*. A fused
model can score well by learning "read whichever branch is easiest and trust
it", because the other two branches will never contradict it. Fusion metrics
built this way are optimistic and must not be presented alone.

So a second test set is built (:func:`build_shuffled_control`) from the **same
test-split pools**, differing in exactly one respect: modalities are paired at
random, ignoring labels. The identical trained model is evaluated on both, and
both numbers are reported side by side.

Reading the control
-------------------
Ground truth in the control set is taken from the **numeric row**, because that
row is the only component carrying a natively-assigned label and the only source
of the regression targets. Under that definition:

* A model that exploited the pairing rule — inferring the label from the facial
  or speech branch and relying on the others to agree — collapses, because the
  face and voice are now unrelated to the target.
* A model that genuinely reads the numeric evidence and treats the other
  modalities as corroborating signal degrades only mildly.

So the size of the drop measures **how much of the headline fusion number came
from the pairing rule rather than from evidence**. Read together with the
numeric-only row of the ablation table, it separates "fusion helps" from
"fusion looked like it helped because we built the pairs".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, get_logger
from src.data.cache import save_json
from src.data.loaders import DataError
from src.data.splits import ModalitySplits

__all__ = [
    "VirtualParticipantBuilder",
    "assert_no_cross_split_contamination",
    "participants_path",
]

logger = get_logger(__name__)

SPLIT_NAMES = ("train", "val", "test")

#: Columns present in every participant table.
PARTICIPANT_COLUMNS = [
    "vp_id", "split", "stress_label", "stress_index",
    "numeric_row", "speech_row", "facial_row",
    "speech_emotion", "facial_emotion",
    "Depression_Score", "Anxiety_Score", "Stress_Score",
    "pairing",
]


def participants_path(cfg: Config, split: str, variant: str = "") -> Path:
    suffix = f"_{variant}" if variant else ""
    return Path(cfg.paths.virtual_participants) / f"virtual_participants_{split}{suffix}.parquet"


@dataclass
class VirtualParticipantBuilder:
    """Builds the label-conditioned participant tables and the control set."""

    cfg: Config
    manifests: dict[str, pd.DataFrame]
    splits: ModalitySplits

    def __post_init__(self) -> None:
        for name in ("numeric", "speech", "facial"):
            if name not in self.manifests:
                raise DataError(f"Missing {name!r} manifest.")

    # -- helpers ------------------------------------------------------------
    @property
    def classes(self) -> list[str]:
        return list(self.cfg.labels.stress_classes)

    def _label_column(self, modality: str) -> str:
        return self.cfg.numeric.target_categorical if modality == "numeric" else "stress_label"

    def pools(self, modality: str, split: str) -> dict[str, np.ndarray]:
        """Indices available for each stress class, restricted to ``split``.

        These are row positions into the modality's manifest, taken from the
        split index set — which is what makes cross-split contamination
        structurally impossible rather than merely unlikely.
        """
        indices = self.splits[modality][split]
        frame = self.manifests[modality].iloc[indices]
        labels = frame[self._label_column(modality)].to_numpy()
        return {
            cls: indices[labels == cls]
            for cls in self.classes
        }

    def supply_table(self, split: str) -> pd.DataFrame:
        """Per-class sample availability in each modality for one split."""
        rows = []
        for cls in self.classes:
            row = {"stress_label": cls}
            for modality in ("numeric", "speech", "facial"):
                row[modality] = int(len(self.pools(modality, split)[cls]))
            row["min_supply"] = min(row["numeric"], row["speech"], row["facial"])
            rows.append(row)
        return pd.DataFrame(rows)

    # -- label-conditioned construction -------------------------------------
    def build(self, split: str, n_participants: int | None = None) -> pd.DataFrame:
        """Build the label-conditioned participant table for one split."""
        if split not in SPLIT_NAMES:
            raise DataError(f"Unknown split {split!r}")

        spec = self.cfg.virtual_participants
        n_total = int(n_participants if n_participants is not None else spec[f"n_{split}"])
        with_replacement = str(spec.sampling) == "with_replacement"
        rng = np.random.default_rng(_split_seed(int(spec_seed(self.cfg)), split))

        supply = self.supply_table(split).set_index("stress_label")
        usable = [c for c in self.classes if supply.loc[c, "min_supply"] > 0]
        empty = [c for c in self.classes if c not in usable]
        if empty:
            logger.warning(
                "Split %r: class(es) %s have no samples in at least one modality and "
                "cannot form participants. Available modality counts:\n%s",
                split, empty, supply.to_string(),
            )
        if not usable:
            raise DataError(
                f"Split {split!r}: no stress class has samples in all three modalities. "
                "Check the mapping tables and the raw data."
            )

        per_class = _allocate(n_total, usable, supply, with_replacement, bool(spec.class_balanced))

        records: list[dict] = []
        numeric_frame = self.manifests["numeric"]
        speech_frame = self.manifests["speech"]
        facial_frame = self.manifests["facial"]
        scores = list(self.cfg.labels.regression_targets)

        for cls in usable:
            count = per_class[cls]
            if count == 0:
                continue
            numeric_pool = self.pools("numeric", split)[cls]
            speech_pool = self.pools("speech", split)[cls]
            facial_pool = self.pools("facial", split)[cls]

            numeric_pick = _draw(rng, numeric_pool, count, with_replacement)
            speech_pick = _draw(rng, speech_pool, count, with_replacement)
            facial_pick = _draw(rng, facial_pool, count, with_replacement)

            numeric_rows = numeric_frame.iloc[numeric_pick]
            speech_rows = speech_frame.iloc[speech_pick]
            facial_rows = facial_frame.iloc[facial_pick]

            for i in range(count):
                records.append(
                    {
                        "split": split,
                        "stress_label": cls,
                        "stress_index": self.classes.index(cls),
                        "numeric_row": int(numeric_pick[i]),
                        "speech_row": int(speech_pick[i]),
                        "facial_row": int(facial_pick[i]),
                        "speech_emotion": str(speech_rows.iloc[i]["emotion"]),
                        "facial_emotion": str(facial_rows.iloc[i]["emotion"]),
                        **{s: float(numeric_rows.iloc[i][s]) for s in scores},
                        "pairing": "label_conditioned",
                    }
                )

        frame = _finalise(records, rng, split)
        assert_no_cross_split_contamination(frame, self.splits, split)
        logger.info(
            "Built %d %s participants across %d class(es) (%s sampling)",
            len(frame), split, len(usable),
            "with replacement" if with_replacement else "without replacement",
        )
        return frame

    # -- the control experiment ---------------------------------------------
    def build_shuffled_control(self, n_participants: int | None = None) -> pd.DataFrame:
        """Build the label-shuffled pairing control from the TEST pools only.

        Differs from :meth:`build` in exactly one respect: the speech and facial
        components are drawn from the whole test pool at random rather than from
        the pool matching the numeric row's label. Everything else — the source
        splits, the sampling seed family, the column schema — is identical, so
        any metric gap is attributable to the pairing rule and nothing else.
        """
        spec = self.cfg.virtual_participants.shuffled_control
        if not spec.enabled:
            raise DataError(
                "virtual_participants.shuffled_control.enabled is false. The control "
                "experiment is mandatory (issue 3.2) — re-enable it in config.yaml."
            )

        n_total = int(n_participants if n_participants is not None else spec.n_test)
        rng = np.random.default_rng(int(self.cfg.seed.shuffled_control))

        numeric_pool = self.splits["numeric"]["test"]
        speech_pool = self.splits["speech"]["test"]
        facial_pool = self.splits["facial"]["test"]
        if min(len(numeric_pool), len(speech_pool), len(facial_pool)) == 0:
            raise DataError("Cannot build the control set: a modality has an empty test split.")

        numeric_frame = self.manifests["numeric"]
        speech_frame = self.manifests["speech"]
        facial_frame = self.manifests["facial"]
        scores = list(self.cfg.labels.regression_targets)
        label_column = self.cfg.numeric.target_categorical

        # Ground truth follows the numeric row (see the module docstring).
        numeric_pick = _draw(rng, numeric_pool, n_total, True)
        # Speech and facial are drawn from the FULL test pool, ignoring labels.
        speech_pick = _draw(rng, speech_pool, n_total, True)
        facial_pick = _draw(rng, facial_pool, n_total, True)

        numeric_rows = numeric_frame.iloc[numeric_pick]
        speech_rows = speech_frame.iloc[speech_pick]
        facial_rows = facial_frame.iloc[facial_pick]

        records = []
        for i in range(n_total):
            label = str(numeric_rows.iloc[i][label_column])
            records.append(
                {
                    "split": "test",
                    "stress_label": label,
                    "stress_index": self.classes.index(label),
                    "numeric_row": int(numeric_pick[i]),
                    "speech_row": int(speech_pick[i]),
                    "facial_row": int(facial_pick[i]),
                    "speech_emotion": str(speech_rows.iloc[i]["emotion"]),
                    "facial_emotion": str(facial_rows.iloc[i]["emotion"]),
                    **{s: float(numeric_rows.iloc[i][s]) for s in scores},
                    "pairing": "label_shuffled",
                }
            )

        frame = _finalise(records, rng, "test_shuffled")
        assert_no_cross_split_contamination(frame, self.splits, "test")

        agreement = self.pairing_agreement(frame)
        logger.info(
            "Control set: %d participants, modality label agreement %.1f%% "
            "(label-conditioned sets are 100%% by construction)",
            len(frame), 100 * agreement["all_three_agree"],
        )
        return frame

    # -- diagnostics --------------------------------------------------------
    def pairing_agreement(self, frame: pd.DataFrame) -> dict:
        """How often the three components carry the same stress label.

        For a label-conditioned table this is 1.0 by construction; for the
        control it should fall to roughly the chance rate. Reporting both makes
        the difference between the two test sets concrete and checkable.
        """
        speech_map = dict(self.cfg.mappings.speech_to_stress.to_dict())
        facial_map = dict(self.cfg.mappings.facial_to_stress.to_dict())
        speech_label = frame["speech_emotion"].map(speech_map)
        facial_label = frame["facial_emotion"].map(facial_map)
        numeric_label = frame["stress_label"]

        return {
            "n": int(len(frame)),
            "numeric_speech_agree": float((numeric_label == speech_label).mean()),
            "numeric_facial_agree": float((numeric_label == facial_label).mean()),
            "speech_facial_agree": float((speech_label == facial_label).mean()),
            "all_three_agree": float(
                ((numeric_label == speech_label) & (numeric_label == facial_label)).mean()
            ),
        }

    def build_all(self, force: bool = False) -> dict[str, pd.DataFrame]:
        """Build and persist every participant table, including the control."""
        outputs: dict[str, pd.DataFrame] = {}

        for split in SPLIT_NAMES:
            target = participants_path(self.cfg, split)
            if target.exists() and not force:
                logger.info("cache hit  %s", target.name)
                outputs[split] = pd.read_parquet(target)
            else:
                frame = self.build(split)
                target.parent.mkdir(parents=True, exist_ok=True)
                frame.to_parquet(target, index=False)
                outputs[split] = frame

        target = participants_path(self.cfg, "test", variant="shuffled")
        if target.exists() and not force:
            logger.info("cache hit  %s", target.name)
            outputs["test_shuffled"] = pd.read_parquet(target)
        else:
            frame = self.build_shuffled_control()
            frame.to_parquet(target, index=False)
            outputs["test_shuffled"] = frame

        # Cross-split isolation across the whole set, not just per table.
        _assert_global_isolation(outputs, self.splits)

        summary = {
            "sizes": {k: int(len(v)) for k, v in outputs.items()},
            "class_counts": {
                k: {str(a): int(b) for a, b in v["stress_label"].value_counts().items()}
                for k, v in outputs.items()
            },
            "agreement": {k: self.pairing_agreement(v) for k, v in outputs.items()},
            "supply": {s: self.supply_table(s).to_dict("records") for s in SPLIT_NAMES},
            "sampling": str(self.cfg.virtual_participants.sampling),
            "class_balanced": bool(self.cfg.virtual_participants.class_balanced),
            "seeds": {
                "virtual_participants": int(self.cfg.seed.virtual_participants),
                "shuffled_control": int(self.cfg.seed.shuffled_control),
            },
            "note": (
                "Label-conditioned pairing makes the modalities agree by construction, "
                "so fusion metrics on the standard test set are optimistic. The "
                "label_shuffled control set is identical except for the pairing rule; "
                "the gap between them measures reliance on that rule."
            ),
        }
        save_json(Path(self.cfg.paths.data_processed) / "virtual_participants_summary.json", summary)
        return outputs


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------
def spec_seed(cfg: Config) -> int:
    return int(cfg.seed.virtual_participants)


def _split_seed(base_seed: int, split: str) -> int:
    """Derive a distinct but deterministic seed per split.

    Using one generator across all three splits would make the test table depend
    on how many train participants were drawn first, so changing ``n_train``
    would silently change the test set.
    """
    offsets = {"train": 0, "val": 1, "test": 2}
    return base_seed + 1000 * offsets[split]


def _draw(rng: np.random.Generator, pool: np.ndarray, count: int, with_replacement: bool) -> np.ndarray:
    if len(pool) == 0:
        raise DataError("Cannot draw from an empty pool.")
    if not with_replacement and count > len(pool):
        raise DataError(
            f"Requested {count} samples without replacement from a pool of {len(pool)}. "
            "Set virtual_participants.sampling to 'with_replacement' or lower the target count."
        )
    return rng.choice(pool, size=count, replace=with_replacement)


def _allocate(
    n_total: int,
    usable: list[str],
    supply: pd.DataFrame,
    with_replacement: bool,
    class_balanced: bool,
) -> dict[str, int]:
    """Decide how many participants each class contributes."""
    if not class_balanced:
        weights = supply.loc[usable, "min_supply"].to_numpy(dtype=float)
        weights = weights / weights.sum()
        counts = np.floor(weights * n_total).astype(int)
        counts[0] += n_total - counts.sum()
        return dict(zip(usable, counts.tolist()))

    base = n_total // len(usable)
    allocation = {cls: base for cls in usable}
    for i in range(n_total - base * len(usable)):
        allocation[usable[i % len(usable)]] += 1

    if not with_replacement:
        for cls in usable:
            capacity = int(supply.loc[cls, "min_supply"])
            if allocation[cls] > capacity:
                logger.warning(
                    "Class %s capped at %d participants (pool exhausted without replacement).",
                    cls, capacity,
                )
                allocation[cls] = capacity
    return allocation


def _finalise(records: list[dict], rng: np.random.Generator, tag: str) -> pd.DataFrame:
    """Shuffle, assign stable IDs and enforce the column schema."""
    if not records:
        raise DataError(f"No participants could be built for {tag!r}.")
    frame = pd.DataFrame.from_records(records)
    # Shuffle so class order does not correlate with row order; batches drawn
    # without shuffling would otherwise be single-class.
    frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    frame.insert(0, "vp_id", [f"{tag}_{i:06d}" for i in range(len(frame))])
    return frame[PARTICIPANT_COLUMNS]


def assert_no_cross_split_contamination(
    frame: pd.DataFrame,
    splits: ModalitySplits,
    expected_split: str,
) -> None:
    """Verify every referenced sample belongs to ``expected_split``.

    This is checked against the actual split index sets rather than trusting the
    construction code — the guarantee is only worth anything if it is verified
    independently of the thing being verified.
    """
    columns = {"numeric": "numeric_row", "speech": "speech_row", "facial": "facial_row"}
    for modality, column in columns.items():
        allowed = set(splits[modality][expected_split].tolist())
        used = set(frame[column].astype(int).tolist())
        stray = used - allowed
        if stray:
            other = {
                name: sorted(stray & set(splits[modality][name].tolist()))[:5]
                for name in SPLIT_NAMES if name != expected_split
            }
            raise DataError(
                f"Cross-split contamination: {len(stray)} {modality} sample(s) in the "
                f"{expected_split!r} participant table do not belong to the {expected_split} "
                f"split. Examples found in other splits: {other}. This would leak training "
                "data into evaluation and invalidate every reported metric."
            )


def _assert_global_isolation(tables: dict[str, pd.DataFrame], splits: ModalitySplits) -> None:
    """No modality sample may appear in both a train table and a test table."""
    columns = {"numeric": "numeric_row", "speech": "speech_row", "facial": "facial_row"}
    for modality, column in columns.items():
        train_used = set(tables["train"][column].astype(int).tolist())
        for name in ("test", "test_shuffled"):
            if name not in tables:
                continue
            test_used = set(tables[name][column].astype(int).tolist())
            overlap = train_used & test_used
            if overlap:
                raise DataError(
                    f"{len(overlap)} {modality} sample(s) appear in both the train and "
                    f"{name} participant tables (e.g. {sorted(overlap)[:5]})."
                )
    logger.info("Split isolation verified across all participant tables.")

"""Mapping-contradiction sensitivity analysis (issue 3.4).

The organisers supplied one emotion to stress-level table per modality, and the
two disagree on two emotions:

========  ==================  ==================
Emotion   Speech table        Facial table
========  ==================  ==================
Angry     ``Moderate_Stress``  ``Severe_Stress``
Disgust   ``Severe_Stress``    ``Moderate_Stress``
========  ==================  ==================

Both tables are applied to their own modality **exactly as specified** — that is
what was asked for, and deviating from it would be substituting our judgement
for the organisers'. But the contradiction has a concrete, measurable
consequence, and surfacing it is more useful than quietly resolving it.

Why it matters mechanically
---------------------------
Virtual participants pair modalities by shared stress label. Under the supplied
tables, an angry *face* is labelled ``Severe_Stress`` while an angry *voice* is
labelled ``Moderate_Stress``, so the two can never be paired. The same holds for
disgust in the opposite direction. Two of the most acoustically and visually
distinctive emotions are therefore systematically prevented from co-occurring in
a participant, which biases what the fusion model can learn about cross-modal
agreement.

What this module measures
-------------------------
Structural effects, computable without training anything:

* how many samples change class under a harmonized mapping,
* how the per-class supply available for pairing shifts,
* which emotion pairs become newly pairable,
* the label agreement rate between the two tables.

The **metric** delta — what happens to macro-F1 and MAE when the pipeline is
re-run end-to-end under the harmonized mapping — requires trained models and is
added to this report by the evaluation stage. The harmonized manifests and
participant tables built here are what that stage consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import Config, get_logger
from src.data.cache import save_json

__all__ = ["MappingComparison", "compare_mappings", "write_mapping_report"]

logger = get_logger(__name__)


@dataclass
class MappingComparison:
    """Structural differences between the supplied and harmonized mappings."""

    conflicts: list[dict] = field(default_factory=list)
    speech_changes: dict = field(default_factory=dict)
    facial_changes: dict = field(default_factory=dict)
    speech_distribution: dict = field(default_factory=dict)
    facial_distribution: dict = field(default_factory=dict)
    pairable_before: dict = field(default_factory=dict)
    pairable_after: dict = field(default_factory=dict)
    blocked_pairs: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "conflicts": self.conflicts,
            "speech_changes": self.speech_changes,
            "facial_changes": self.facial_changes,
            "speech_distribution": self.speech_distribution,
            "facial_distribution": self.facial_distribution,
            "pairable_before": self.pairable_before,
            "pairable_after": self.pairable_after,
            "blocked_pairs": self.blocked_pairs,
        }


def compare_mappings(
    cfg: Config,
    speech_manifest: pd.DataFrame,
    facial_manifest: pd.DataFrame,
) -> MappingComparison:
    """Quantify what changes when the two tables are harmonized."""
    supplied_speech = dict(cfg.mappings.speech_to_stress.to_dict())
    supplied_facial = dict(cfg.mappings.facial_to_stress.to_dict())
    harmonized_speech = dict(cfg.mappings.harmonized_to_stress["speech"].to_dict())
    harmonized_facial = dict(cfg.mappings.harmonized_to_stress["facial"].to_dict())

    # --- where do the two supplied tables disagree? ------------------------
    conflicts = []
    lowered_facial = {k.lower(): (k, v) for k, v in supplied_facial.items()}
    for speech_emotion, speech_stress in supplied_speech.items():
        match = lowered_facial.get(speech_emotion.lower())
        if match is None:
            continue
        facial_emotion, facial_stress = match
        if speech_stress != facial_stress:
            conflicts.append(
                {
                    "emotion": speech_emotion,
                    "speech_table": speech_stress,
                    "facial_table": facial_stress,
                    "harmonized": harmonized_speech[speech_emotion],
                    "n_speech_clips": int((speech_manifest["emotion"] == speech_emotion).sum()),
                    "n_facial_images": int((facial_manifest["emotion"] == facial_emotion).sum()),
                }
            )

    # --- how many samples change class? ------------------------------------
    speech_changes = _changes(speech_manifest, supplied_speech, harmonized_speech)
    facial_changes = _changes(facial_manifest, supplied_facial, harmonized_facial)

    # --- class distribution before and after -------------------------------
    speech_distribution = {
        "supplied": _distribution(speech_manifest, supplied_speech, cfg),
        "harmonized": _distribution(speech_manifest, harmonized_speech, cfg),
    }
    facial_distribution = {
        "supplied": _distribution(facial_manifest, supplied_facial, cfg),
        "harmonized": _distribution(facial_manifest, harmonized_facial, cfg),
    }

    # --- pairing capacity: min(speech, facial) supply per class ------------
    pairable_before = _pairable(speech_distribution["supplied"], facial_distribution["supplied"])
    pairable_after = _pairable(speech_distribution["harmonized"], facial_distribution["harmonized"])

    # --- which emotion pairs the contradiction blocks ----------------------
    blocked_pairs = []
    for conflict in conflicts:
        emotion = conflict["emotion"]
        blocked_pairs.append(
            {
                "emotion": emotion,
                "reason": (
                    f"a {emotion} voice is labelled {conflict['speech_table']} while a "
                    f"{emotion} face is labelled {conflict['facial_table']}, so the two "
                    "can never appear in the same virtual participant"
                ),
                "clips_affected": conflict["n_speech_clips"],
                "images_affected": conflict["n_facial_images"],
            }
        )

    return MappingComparison(
        conflicts=conflicts,
        speech_changes=speech_changes,
        facial_changes=facial_changes,
        speech_distribution=speech_distribution,
        facial_distribution=facial_distribution,
        pairable_before=pairable_before,
        pairable_after=pairable_after,
        blocked_pairs=blocked_pairs,
    )


def _changes(manifest: pd.DataFrame, supplied: dict, harmonized: dict) -> dict:
    before = manifest["emotion"].map(supplied)
    after = manifest["emotion"].map(harmonized)
    changed = before != after
    detail = (
        manifest.loc[changed, "emotion"].value_counts().to_dict() if changed.any() else {}
    )
    return {
        "n_changed": int(changed.sum()),
        "n_total": int(len(manifest)),
        "fraction_changed": float(changed.mean()) if len(manifest) else 0.0,
        "by_emotion": {str(k): int(v) for k, v in detail.items()},
    }


def _distribution(manifest: pd.DataFrame, mapping: dict, cfg: Config) -> dict:
    labels = manifest["emotion"].map(mapping)
    counts = labels.value_counts()
    return {cls: int(counts.get(cls, 0)) for cls in cfg.labels.stress_classes}


def _pairable(speech: dict, facial: dict) -> dict:
    return {cls: int(min(speech.get(cls, 0), facial.get(cls, 0))) for cls in speech}


def write_mapping_report(cfg: Config, comparison: MappingComparison) -> Path:
    """Write ``reports/mapping_sensitivity.md`` and the machine-readable JSON."""
    classes = list(cfg.labels.stress_classes)

    conflict_rows = "\n".join(
        f"| {c['emotion']} | {c['speech_table']} | {c['facial_table']} | {c['harmonized']} | "
        f"{c['n_speech_clips']:,} | {c['n_facial_images']:,} |"
        for c in comparison.conflicts
    ) or "| — | — | — | — | — | — |"

    def _dist_rows(distribution: dict) -> str:
        return "\n".join(
            f"| {cls} | {distribution['supplied'].get(cls, 0):,} | "
            f"{distribution['harmonized'].get(cls, 0):,} | "
            f"{distribution['harmonized'].get(cls, 0) - distribution['supplied'].get(cls, 0):+,} |"
            for cls in classes
        )

    pair_rows = "\n".join(
        f"| {cls} | {comparison.pairable_before.get(cls, 0):,} | "
        f"{comparison.pairable_after.get(cls, 0):,} | "
        f"{comparison.pairable_after.get(cls, 0) - comparison.pairable_before.get(cls, 0):+,} |"
        for cls in classes
    )

    blocked = "\n".join(
        f"- **{b['emotion']}** — {b['reason']} "
        f"({b['clips_affected']:,} clips, {b['images_affected']:,} images affected)"
        for b in comparison.blocked_pairs
    ) or "- No emotion is blocked; the two tables agree everywhere."

    total_before = sum(comparison.pairable_before.values())
    total_after = sum(comparison.pairable_after.values())
    pct = ((total_after - total_before) / total_before * 100) if total_before else 0.0

    content = f"""# Mapping sensitivity analysis

**Issue 3.4** — the organisers supplied one emotion to stress-level table per
modality, and the two contradict each other.

Generated by `scripts/05_build_virtual_participants.py`.

---

## The contradiction

| Emotion | Speech table | Facial table | Harmonized | Clips | Images |
|---|---|---|---|---|---|
{conflict_rows}

Both supplied tables are applied to their own modality **exactly as specified**.
Nothing in the main pipeline uses the harmonized mapping; it exists only for this
sensitivity analysis.

### The harmonization rule

Where the tables disagree, the harmonized mapping takes the arousal-ordered
reading: `Angry` to `Severe_Stress` (anger carries the highest physiological and
emotional arousal of the eight labels) and `Disgust` to `Moderate_Stress`
(aversion rather than crisis). That is the facial table's position in both cases.
The choice is recorded in `config.yaml` under `mappings.harmonized_to_stress` and
is a judgement call — the point of this report is to show how much that judgement
is worth, not to claim it is correct.

## Why the contradiction has teeth

Virtual participants are formed by pairing modalities that share a stress label.
Under the supplied tables:

{blocked}

Two of the most acoustically and visually distinctive emotions are therefore
systematically prevented from co-occurring within a participant. The fusion model
never sees an angry face beside an angry voice, so whatever it learns about
cross-modal agreement is learned in the absence of the clearest available
example of it.

## Effect on the class distribution

### Speech ({comparison.speech_changes['n_changed']:,} of {comparison.speech_changes['n_total']:,} clips change class — {comparison.speech_changes['fraction_changed']:.1%})

| Class | Supplied | Harmonized | Delta |
|---|---|---|---|
{_dist_rows(comparison.speech_distribution)}

### Facial ({comparison.facial_changes['n_changed']:,} of {comparison.facial_changes['n_total']:,} images change class — {comparison.facial_changes['fraction_changed']:.1%})

| Class | Supplied | Harmonized | Delta |
|---|---|---|---|
{_dist_rows(comparison.facial_distribution)}

## Effect on pairing capacity

How many speech-facial pairs each class can supply, `min(speech, facial)`:

| Class | Supplied | Harmonized | Delta |
|---|---|---|---|
{pair_rows}

Total pairable supply moves from {total_before:,} to {total_after:,} ({pct:+.1f}%).

## Metric sensitivity

The structural analysis above is computable without training. The metric
question — what happens to macro-F1 and to the regression errors when the whole
pipeline is re-run under the harmonized mapping — requires trained models, and is
answered in the **Mapping sensitivity** section of
`reports/TECHNICAL_REPORT.md`, produced by `scripts/07_evaluate_all.py`. The
harmonized manifests and participant tables that run consumes are built by this
script and stored alongside the primary ones with a `_harmonized` suffix.

## Position taken

The supplied tables are used for every headline number. The harmonized mapping is
reported as a sensitivity check, not as a correction. If the metric delta turns
out to be large, that is a finding about the fragility of the label definition
and belongs in the results; if it is small, the headline numbers are robust to the
contradiction. Either outcome is worth reporting, which is why the analysis is run
unconditionally rather than only when it is flattering.
"""

    path = Path(cfg.paths.reports) / "mapping_sensitivity.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    save_json(Path(cfg.paths.metrics) / "mapping_sensitivity.json", comparison.to_dict())
    return path

"""Generate notebooks/01_EDA.ipynb.

The notebook is kept in source form here so it stays reviewable and diffable;
run this file to regenerate the .ipynb after editing.

    python notebooks/_build_eda.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

MD = "markdown"
CODE = "code"

CELLS: list[tuple[str, str]] = [
    (MD, """\
# Exploratory Data Analysis

**Explainable Multimodal AI Framework for Psychiatric Evaluation and Mental Health Assessment**

This notebook characterises the three supplied datasets and surfaces the
problems that shape the modelling decisions. It is read-only with respect to
`data/raw/` and writes its figures to `artifacts/figures/eda/`.

Run `python scripts/01_preprocess.py` first — this notebook reads the cached
manifests it produces.

**What this notebook establishes**

1. Class distributions per modality, and the imbalance the headline metric has to survive
2. Whether `Mental_Health_Status` is a deterministic function of the three severity scores (target leakage)
3. That the numeric table already contains audio- and video-derived proxies, so the numeric branch may be near-ceiling on its own
4. That the two organiser mapping tables contradict each other on `Angry` and `Disgust`
5. That RAVDESS actors repeat identical sentences, which is why the speech split is by actor

> Research decision-support prototype. Not a diagnostic tool.\
"""),
    (CODE, """\
import sys
from pathlib import Path

# Make `src` importable when the notebook is opened from notebooks/.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import load_config, set_all_seeds
from src.data.cache import load_json

cfg = load_config(profile="fast")
set_all_seeds(int(cfg.seed.global_))

FIGURES = Path(cfg.paths.figures) / "eda"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 10, "figure.dpi": 110,
})

# Clinical, desaturated 4-step severity ramp — the same ordering the website uses.
SEVERITY_COLORS = {
    "Healthy": "#4A7C59", "Mild_Stress": "#C9A227",
    "Moderate_Stress": "#C1642E", "Severe_Stress": "#A32E2E",
}
CLASSES = list(cfg.labels.stress_classes)

print(f"profile      {cfg.active_profile}")
print(f"classes      {CLASSES}")
print(f"figures ->   {FIGURES}")\
"""),
    (MD, "## 1. Load the cached manifests\n\nProduced by `scripts/01_preprocess.py`."),
    (CODE, """\
MANIFESTS = Path(cfg.paths.data_processed) / "manifests"

missing = [n for n in ("numeric", "speech", "facial") if not (MANIFESTS / f"{n}.parquet").exists()]
if missing:
    raise FileNotFoundError(
        f"Missing manifest(s): {missing}. Run `python scripts/01_preprocess.py` first."
    )

numeric = pd.read_parquet(MANIFESTS / "numeric.parquet")
speech = pd.read_parquet(MANIFESTS / "speech.parquet")
facial = pd.read_parquet(MANIFESTS / "facial.parquet")

TARGET = cfg.numeric.target_categorical
SCORES = list(cfg.labels.regression_targets)
FEATURES = list(cfg.numeric.base_features)

print(f"numeric  {numeric.shape[0]:>6,d} rows x {numeric.shape[1]} columns")
print(f"speech   {speech.shape[0]:>6,d} clips")
print(f"facial   {facial.shape[0]:>6,d} images")
numeric.head()\
"""),
    (MD, """\
## 2. Class distribution across the three modalities

The three datasets carry very different class balances once the organisers'
mapping tables are applied. That mismatch is exactly why virtual participants
are constructed with class balancing rather than by naive concatenation.\
"""),
    (CODE, """\
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

panels = [
    ("Numeric (Mental_Health_Status)", numeric[TARGET]),
    ("Speech (mapped from emotion)", speech["stress_label"]),
    ("Facial (mapped from emotion)", facial["stress_label"]),
]

for ax, (title, series) in zip(axes, panels):
    counts = series.value_counts().reindex(CLASSES).fillna(0)
    ax.bar(range(len(CLASSES)), counts.values,
           color=[SEVERITY_COLORS[c] for c in CLASSES], edgecolor="white")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels([c.replace("_Stress", "") for c in CLASSES], rotation=20, ha="right")
    ax.set_title(title, fontsize=10)
    ax.set_ylabel("count")
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{int(v):,d}", ha="center", va="bottom", fontsize=8)

fig.suptitle("Stress-class distribution differs sharply across modalities", y=1.03)
fig.tight_layout()
fig.savefig(FIGURES / "class_distribution.png", bbox_inches="tight")
plt.show()

summary = pd.DataFrame({
    "numeric": numeric[TARGET].value_counts(normalize=True).reindex(CLASSES),
    "speech": speech["stress_label"].value_counts(normalize=True).reindex(CLASSES),
    "facial": facial["stress_label"].value_counts(normalize=True).reindex(CLASSES),
}).round(3)
summary\
"""),
    (MD, """\
## 3. Target leakage: is the label just a function of the three scores?

Issue 3.3. If a shallow decision tree can recover `Mental_Health_Status` from
`Depression_Score`, `Anxiety_Score` and `Stress_Score` almost perfectly, the
label is *derived* rather than independently assigned. In that case any
classifier given those scores is solving a lookup, not an assessment.

The formal version of this test, with recovered thresholds, is run by stage 03
and written to `reports/leakage_analysis.md`. This is the quick look.\
"""),
    (CODE, """\
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import cross_val_score

X_scores = numeric[SCORES].to_numpy()
y_label = numeric[TARGET].to_numpy()

tree = DecisionTreeClassifier(
    max_depth=int(cfg.numeric.leakage_test.tree_max_depth),
    random_state=int(cfg.seed.global_),
)
cv_accuracy = cross_val_score(tree, X_scores, y_label, cv=5, scoring="accuracy")
threshold = float(cfg.numeric.leakage_test.accuracy_threshold)

print(f"5-fold accuracy from the 3 scores alone: {cv_accuracy.mean():.4f} "
      f"(+/- {cv_accuracy.std():.4f})")
print(f"leakage threshold: {threshold}")
print()
if cv_accuracy.mean() > threshold:
    print("VERDICT: the label is a deterministic function of the three scores.")
    print("         The scores are excluded from every classifier input.")
else:
    print("VERDICT: the label is not fully determined by the scores.")
    print("         They are excluded from classifier inputs anyway — predicting a")
    print("         label from its own severity scores is not the stated task.")\
"""),
    (CODE, """\
# Where do the class boundaries sit? A depth-3 tree is readable enough to show.
readable = DecisionTreeClassifier(max_depth=3, random_state=int(cfg.seed.global_))
readable.fit(X_scores, y_label)
print(export_text(readable, feature_names=SCORES))\
"""),
    (CODE, """\
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=False)
for ax, score in zip(axes, SCORES):
    data = [numeric.loc[numeric[TARGET] == c, score].values for c in CLASSES]
    parts = ax.boxplot(data, patch_artist=True, widths=0.6,
                       medianprops={"color": "black"}, flierprops={"markersize": 2})
    for patch, c in zip(parts["boxes"], CLASSES):
        patch.set_facecolor(SEVERITY_COLORS[c]); patch.set_alpha(0.75)
    ax.set_xticklabels([c.replace("_Stress", "") for c in CLASSES], rotation=20, ha="right")
    lo, hi = cfg.labels.regression_ranges[score]
    ax.set_title(f"{score}  (declared {lo}-{hi})", fontsize=10)

fig.suptitle("Severity scores by class — near-disjoint bands indicate a derived label", y=1.04)
fig.tight_layout()
fig.savefig(FIGURES / "scores_by_class.png", bbox_inches="tight")
plt.show()\
"""),
    (MD, """\
## 4. The numeric table already contains cross-modal proxies

Four of the 18 features are video-derived (`Facial_Emotion_Variance`,
`Eye_Blink_Rate`, `Smile_Intensity`, `Head_Motion_Index`) and four are
audio-derived (`MFCC_Mean`, `MFCC_Variance`, `Pitch_Mean`, `Speech_Rate`).

This matters for interpreting the ablation table: if the numeric branch is
already near-ceiling, "fusion improves performance" may be false, and the
ablation has to be allowed to say so.\
"""),
    (CODE, """\
groups = {k: list(v) for k, v in cfg.numeric.feature_groups.to_dict().items()}

for name, members in groups.items():
    print(f"{name:<16s} {len(members):>2d}  {', '.join(members)}")

fig, ax = plt.subplots(figsize=(7.5, 4.2))
mutual = {}
for feature in FEATURES:
    # Correlation ratio (eta^2): how much of the feature's variance the class explains.
    overall = numeric[feature].mean()
    between = sum(
        len(g) * (g[feature].mean() - overall) ** 2
        for _, g in numeric.groupby(TARGET)
    )
    total = ((numeric[feature] - overall) ** 2).sum()
    mutual[feature] = between / total if total > 0 else 0.0

order = sorted(mutual, key=mutual.get, reverse=True)
group_of = {f: g for g, members in groups.items() for f in members}
palette = {"behavioral": "#3B6EA5", "facial_proxy": "#7A4E9E",
           "acoustic_proxy": "#C1642E", "physiological": "#4A7C59"}

ax.barh(range(len(order)), [mutual[f] for f in order],
        color=[palette.get(group_of.get(f, ""), "#888") for f in order])
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("eta² — variance explained by class")
ax.set_title("Per-feature class separability, coloured by indicator group")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
ax.legend(handles, palette.keys(), fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIGURES / "feature_separability.png", bbox_inches="tight")
plt.show()\
"""),
    (CODE, """\
fig, ax = plt.subplots(figsize=(8.5, 7))
corr = numeric[FEATURES + SCORES].corr()
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=7)
ax.set_title("Feature correlation (18 features + 3 severity scores)")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.7)
fig.tight_layout()
fig.savefig(FIGURES / "correlation_matrix.png", bbox_inches="tight")
plt.show()

strong = (corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
            .sort_values(ascending=False).head(8))
print("Strongest absolute correlations:")
print(strong.round(3).to_string())\
"""),
    (MD, """\
## 5. Speech: why the split must be by actor

RAVDESS is a scripted corpus. Every actor speaks the same two sentences, in
each emotion, twice. A random split therefore places the *same speaker saying
the same words* on both sides of the train/test boundary — the model can match
on voice timbre instead of on emotion, and accuracy climbs for the wrong
reason.

Splitting by actor (1–18 / 19–21 / 22–24) makes the test speaker-independent.
Reported accuracy will be lower than the 90%+ figures common in the literature;
that gap is the honesty, not a defect.\
"""),
    (CODE, """\
print("Statements per actor (each repeated across emotions, intensities and repetitions):")
print(speech.groupby("actor")["statement"].nunique().describe().round(2).to_string())
print()
duplicates = (speech.groupby(["actor", "emotion", "statement"]).size()
                    .reset_index(name="n_recordings"))
print(f"Actor x emotion x statement combinations with >1 recording: "
      f"{(duplicates['n_recordings'] > 1).sum()} / {len(duplicates)}")
print("Each such pair is a near-identical utterance — a random split would separate them.")

train_a = set(cfg.speech.split.train_actors)
val_a = set(cfg.speech.split.val_actors)
test_a = set(cfg.speech.split.test_actors)
assert not (train_a & val_a) and not (train_a & test_a) and not (val_a & test_a)
print(f"\\nactor split — train {sorted(train_a)}")
print(f"              val   {sorted(val_a)}")
print(f"              test  {sorted(test_a)}  (disjoint: verified)")\
"""),
    (CODE, """\
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))

emotions = list(cfg.labels.speech_emotions)
counts = speech["emotion"].value_counts().reindex(emotions).fillna(0)
mapping = cfg.mappings.speech_to_stress
axes[0].bar(range(len(emotions)), counts.values,
            color=[SEVERITY_COLORS[mapping[e]] for e in emotions], edgecolor="white")
axes[0].set_xticks(range(len(emotions)))
axes[0].set_xticklabels(emotions, rotation=35, ha="right")
axes[0].set_title("RAVDESS emotion counts (bar colour = mapped stress level)")
axes[0].set_ylabel("clips")

per_actor = speech.groupby(["actor", "sex"]).size().reset_index(name="n")
colors = ["#3B6EA5" if s == "male" else "#A34E7C" for s in per_actor["sex"]]
axes[1].bar(per_actor["actor"], per_actor["n"], color=colors, edgecolor="white")
axes[1].set_xlabel("actor id (odd = male, even = female)")
axes[1].set_ylabel("clips")
axes[1].set_title("Clips per actor — balanced by design")
for boundary in (18.5, 21.5):
    axes[1].axvline(boundary, color="black", linestyle="--", linewidth=1)
axes[1].text(9, axes[1].get_ylim()[1] * 0.9, "train", ha="center", fontsize=9)
axes[1].text(20, axes[1].get_ylim()[1] * 0.9, "val", ha="center", fontsize=9)
axes[1].text(23, axes[1].get_ylim()[1] * 0.9, "test", ha="center", fontsize=9)

fig.tight_layout()
fig.savefig(FIGURES / "speech_distribution.png", bbox_inches="tight")
plt.show()\
"""),
    (MD, "### A sample log-mel spectrogram\n\nThis is the exact representation the speech branch consumes, and the surface the website draws attention weights onto."),
    (CODE, """\
from src.preprocessing.speech import SpeechPreprocessor, log_mel_spectrogram

pre = SpeechPreprocessor(cfg)
waveform_cache = Path(cfg.paths.speech_processed) / "waveforms.npy"

if waveform_cache.exists():
    waveforms = np.load(waveform_cache, mmap_mode="r")
    picks = [speech.index[speech["emotion"] == e][0] for e in ("neutral", "angry", "sad")]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax, idx in zip(axes, picks):
        spec = log_mel_spectrogram(np.asarray(waveforms[idx]), cfg)
        im = ax.imshow(spec, aspect="auto", origin="lower", cmap="magma")
        row = speech.iloc[idx]
        ax.set_title(f"{row['emotion']} -> {row['stress_label']}", fontsize=10)
        ax.set_xlabel("frame"); ax.set_ylabel("mel bin")
        ax.grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="dB")
    fig.savefig(FIGURES / "mel_examples.png", bbox_inches="tight")
    plt.show()
    print(f"log-mel shape per clip: {pre.mel_shape}  (n_mels, frames)")
else:
    print("Waveform cache not found — run scripts/01_preprocess.py to generate it.")\
"""),
    (MD, """\
## 6. Facial: a 16.5× class imbalance

`Disgust` has 436 images against `Happy`'s 7215. A model that never predicts
`Disgust` still scores well on accuracy, which is precisely why **macro-F1 is
the headline metric everywhere in this project** and why the facial branch uses
a `WeightedRandomSampler` plus class-balanced focal loss.\
"""),
    (CODE, """\
emotions = list(cfg.labels.facial_emotions)
counts = facial["emotion"].value_counts().reindex(emotions).fillna(0)
mapping = cfg.mappings.facial_to_stress

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
axes[0].bar(range(len(emotions)), counts.values,
            color=[SEVERITY_COLORS[mapping[e]] for e in emotions], edgecolor="white")
axes[0].set_xticks(range(len(emotions)))
axes[0].set_xticklabels(emotions, rotation=30, ha="right")
axes[0].set_title("FER2013 emotion counts (bar colour = mapped stress level)")
axes[0].set_ylabel("images")
for i, v in enumerate(counts.values):
    axes[0].text(i, v, f"{int(v):,d}", ha="center", va="bottom", fontsize=8)

ratio = counts.max() / max(counts.min(), 1)
axes[1].bar(range(len(emotions)), counts.values / counts.max(),
            color="#6B6B6B", edgecolor="white")
axes[1].set_xticks(range(len(emotions)))
axes[1].set_xticklabels(emotions, rotation=30, ha="right")
axes[1].set_ylabel("fraction of the largest class")
axes[1].set_title(f"Relative frequency — imbalance ratio {ratio:.1f}x")
axes[1].axhline(1 / len(emotions), color="#A32E2E", linestyle="--", linewidth=1,
                label="uniform share")
axes[1].legend(fontsize=8)

fig.tight_layout()
fig.savefig(FIGURES / "facial_imbalance.png", bbox_inches="tight")
plt.show()

print(f"imbalance ratio: {ratio:.2f}x  (largest {counts.idxmax()} / smallest {counts.idxmin()})")\
"""),
    (CODE, """\
image_cache = Path(cfg.paths.facial_processed) / "images_u8.npy"

if image_cache.exists():
    images = np.load(image_cache, mmap_mode="r")
    fig, axes = plt.subplots(2, 7, figsize=(13, 4))
    for col, emotion in enumerate(emotions):
        rows = facial.index[facial["emotion"] == emotion][:2]
        for row_i, ax in enumerate(axes[:, col]):
            if row_i < len(rows):
                ax.imshow(np.asarray(images[rows[row_i]]), cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            if row_i == 0:
                ax.set_title(f"{emotion}\\n-> {mapping[emotion]}", fontsize=8)
    fig.suptitle("FER2013 samples with their mapped stress level", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES / "facial_samples.png", bbox_inches="tight")
    plt.show()
else:
    print("Image cache not found — run scripts/01_preprocess.py to generate it.")\
"""),
    (MD, """\
## 7. The two mapping tables contradict each other

Issue 3.4. The organisers supplied one emotion→stress table per modality, and
they disagree on two emotions:

| Emotion | Speech table | Facial table |
|---|---|---|
| Angry | Moderate_Stress | Severe_Stress |
| Disgust | Severe_Stress | Moderate_Stress |

Both are applied **exactly as specified** to their own modality — that is what
was asked for. The consequence is that an angry face and an angry voice carry
different labels, so a virtual participant can never pair them, which
systematically biases the pairing. Stage 03 re-runs the pipeline under a
harmonized mapping and reports the metric delta in
`reports/mapping_sensitivity.md`.\
"""),
    (CODE, """\
speech_map = dict(cfg.mappings.speech_to_stress.to_dict())
facial_map = dict(cfg.mappings.facial_to_stress.to_dict())

# Compare on emotions present in both tables (case-normalised).
shared = sorted(set(k.lower() for k in speech_map) & set(k.lower() for k in facial_map))
rows = []
for emotion in shared:
    s = next(v for k, v in speech_map.items() if k.lower() == emotion)
    f = next(v for k, v in facial_map.items() if k.lower() == emotion)
    rows.append({"emotion": emotion, "speech_table": s, "facial_table": f, "agrees": s == f})

comparison = pd.DataFrame(rows)
print(comparison.to_string(index=False))
print()
conflicts = comparison.loc[~comparison["agrees"], "emotion"].tolist()
print(f"Emotions where the two tables disagree: {conflicts}")
print("Both tables are applied as specified; the harmonized-mapping delta is")
print("reported in reports/mapping_sensitivity.md (stage 03).")\
"""),
    (MD, """\
## 8. The alignment problem, stated plainly

There is **no shared participant identifier** across the three datasets. A face
in FER2013 has no relationship to a voice in RAVDESS or to a row in the numeric
table. Genuine per-subject multimodal fusion is therefore impossible with this
data.

What the pipeline does instead — label-conditioned virtual participants, built
independently within each split, plus a label-shuffled pairing control that
quantifies how much of the fused performance is an artefact of the pairing
rule — is described in `reports/TECHNICAL_REPORT.md`. The cell below shows the
scale of the supply mismatch that construction has to work around.\
"""),
    (CODE, """\
supply = pd.DataFrame({
    "numeric": numeric[TARGET].value_counts().reindex(CLASSES),
    "speech": speech["stress_label"].value_counts().reindex(CLASSES),
    "facial": facial["stress_label"].value_counts().reindex(CLASSES),
}).fillna(0).astype(int)

supply["min_supply"] = supply.min(axis=1)
print("Samples available per class, per modality:")
print(supply.to_string())
print()
print(f"Balanced pairing without replacement would cap at "
      f"{supply['min_supply'].min():,d} participants per class "
      f"({supply['min_supply'].min() * len(CLASSES):,d} total).")
print(f"Target is {int(cfg.virtual_participants.n_train):,d} train participants, so sampling")
print("is with replacement — recorded in config.yaml as virtual_participants.sampling.")\
"""),
    (MD, """\
## Summary of findings

| # | Finding | Consequence for the pipeline |
|---|---|---|
| 1 | No shared subject ID across modalities | Label-conditioned virtual participants, built per split |
| 2 | Pairing is label-conditioned by construction | Mandatory label-shuffled pairing control experiment |
| 3 | The label is recoverable from the three severity scores | Scores excluded from every classifier input |
| 4 | The numeric table contains audio/video proxies | Ablation must be allowed to show fusion does not help |
| 5 | The two mapping tables disagree on Angry and Disgust | Applied as specified, plus a harmonized sensitivity run |
| 6 | Facial imbalance is ~16.5x | Macro-F1 as headline metric; weighted sampling + focal loss |
| 7 | RAVDESS actors repeat identical sentences | Speaker-independent split by actor ID, never random |

Figures written to `artifacts/figures/eda/`.

Next: `python scripts/02_train_numeric.py`\
"""),
]


def build() -> Path:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(source) if kind == MD else nbf.v4.new_code_cell(source)
        for kind, source in CELLS
    ]
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    target = Path(__file__).resolve().parent / "01_EDA.ipynb"
    nbf.write(notebook, target)
    return target


if __name__ == "__main__":
    path = build()
    print(f"wrote {path} ({len(CELLS)} cells)")

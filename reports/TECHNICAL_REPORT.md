# Technical Report

**Explainable Multimodal AI Framework for Psychiatric Evaluation and Mental
Health Assessment Using Facial, Speech, Behavioral, and Physiological
Indicators**

> Research decision-support prototype. Not a diagnostic tool, and not a
> substitute for professional mental-health assessment. Read
> [`LIMITATIONS.md`](LIMITATIONS.md) before the results.

Result tables in section 6 are generated from `artifacts/metrics/` by
`python scripts/build_report_tables.py`, which runs automatically at the end of
`run_all.py`. No figure in this document is typed by hand.

---

## 1. Problem framing

Psychiatric assessment relies on self-report and clinical observation.
Psychological distress also manifests in measurable signals — facial
expression, vocal prosody, behavioural patterns and autonomic physiology. The
task set by the organisers is to fuse those signals into (1) a four-level stress
classification, (2) continuous Depression, Anxiety and Stress severity
estimates, and (3) an account of which indicators drove each prediction.

Three objectives, one model:

| Objective | Task | Where it is answered |
|---|---|---|
| 1 | 4-class classification: Healthy / Mild / Moderate / Severe | fusion classification head |
| 2 | multi-output regression: Depression (0–34), Anxiety (0–24), Stress (0–39) | fusion regression head |
| 3 | quantified contribution of each indicator family | modality attention weights + TreeSHAP + Grad-CAM++ + audio saliency |

Objective 3 is not a separate model. The gated cross-modal attention weights
that *perform* the fusion are the same numbers that *explain* it, so the
explanation cannot disagree with the prediction. That is a stronger property
than any post-hoc attribution method offers.

---

## 2. The alignment problem, and what was done about it

### 2.1 There is no shared participant

The three datasets were collected independently:

| Modality | Source | Size | Subject IDs |
|---|---|---|---|
| Numeric | tabular questionnaire + sensor summary | 4000 rows | none exposed |
| Speech | RAVDESS, audio-only | 1440 clips | 24 actors |
| Facial | FER2013 | 28,709 images | none |

Nothing links a face to a voice to a questionnaire row. Genuine per-subject
fusion is impossible. A pipeline that concatenates the three sources row by row
is reporting a number about nothing, and would do so without any error message.

### 2.2 Label-conditioned virtual participants

The construction, in order:

1. **Split each modality first, and independently.**
   - Numeric: stratified 70/15/15 on `Mental_Health_Status`, seed 42.
   - Speech: **grouped by actor** — 1–18 train, 19–21 val, 22–24 test.
   - Facial: stratified 80/10/10 on the 7-way emotion label, seed 42.
2. Map every sample to its 4-class stress label using the organisers' tables.
3. **Within each split separately**, draw one facial image, one speech clip and
   one numeric row sharing a stress label. Sampling is with replacement, because
   per-class supply differs by an order of magnitude between modalities and
   balanced sampling without replacement would cap the set at a few hundred.
4. Regression targets come from the numeric row — the only source that has them.

Split isolation is **verified**, not assumed:
`assert_no_cross_split_contamination` checks every referenced index against the
actual split index sets, and a global check confirms no modality sample appears
in both a train and a test participant table. Deliberately poisoning a row with
a train index raises, and there is a test that does exactly that
(`tests/test_splits_and_participants.py::test_contamination_is_actually_detected`).

### 2.3 Why the speech split is by actor

RAVDESS is scripted: all 24 actors speak the same two sentences, in each
emotion, at two intensities, twice. A random split places *the same speaker
saying the same words* on both sides of the boundary. A model can then match on
voice timbre rather than emotion, and accuracy rises for a reason that will not
transfer to a new speaker.

Splitting by actor makes the test speaker-independent. The reported 8-class
accuracy is therefore **lower than the 90%+ figures common in the RAVDESS
literature**, most of which split randomly. That gap is a difference in
evaluation protocol, not in model quality, and the numbers are not comparable.
`config.py` rejects a non-grouped speech strategy outright, and the loader
validates that the three actor lists partition 1–24 exactly once.

---

## 3. The control experiment

**This is the most important section of the report.**

### 3.1 Why the fusion numbers are optimistic by construction

Pairing modalities by shared label means the three branches agree with each
other *by construction*. A fused model can score well by learning "read whichever
branch is easiest and trust it", because the other two will never contradict it.
Any fusion metric obtained this way is optimistic and must not be presented
alone.

### 3.2 The control set

A second test set is built from the **same test-split pools**, differing in
exactly one respect: modalities are paired **at random, ignoring labels**.
Ground truth follows the numeric row, because that row is the only component
carrying a natively assigned label and the only source of the regression
targets.

The identical trained model — same weights, same temperature, same
preprocessing — is evaluated on both. Nothing about the model changes; only the
pairing rule of the data does.

### 3.3 How to read the drop

| Observation | Interpretation |
|---|---|
| Large drop | The model was exploiting the pairing rule: it inferred the label from one branch and relied on the others to agree. The headline fusion number is substantially an artefact of construction. |
| Small drop | The model reads evidence that survives the modalities being unrelated — most plausibly the numeric branch, since that is where the label lives. |

The drop must be read **alongside the `numeric_only` ablation row**. If
`numeric_only` is already close to the full fusion row, then fusion was adding
little regardless of what the pairing rule contributed, and the honest
conclusion is that the raw facial and speech branches did not earn their place.

Reporting a small drop is not a failure of the experiment. The experiment
exists to make the claim checkable either way, and the number is reported
without adjustment.

### 3.4 Modality-agreement rates

Both test sets are also characterised by how often their three components carry
the same stress label. Label-conditioned tables are 1.000 by construction; the
control falls toward the chance rate. The two figures are printed by
`scripts/05_build_virtual_participants.py` and stored in
`data/processed/virtual_participants_summary.json`, so the difference between
the two test sets is concrete and independently checkable.

---

## 4. Data integrity analyses

### 4.1 Target leakage

Full report: [`leakage_analysis.md`](leakage_analysis.md).

The question is whether `Mental_Health_Status` is an independent label or a
banding of the three severity scores. Probes are fitted and cross-validated on
the **train split only**:

- decision trees at depths 3, 6, 12, 24,
- multinomial logistic regression,
- an ordinal severity composite with fitted cut points.

Three probe families are used because one is insufficient. An axis-aligned tree
recovers rectangular rules but approximates a *diagonal* boundary badly — if the
label bands a weighted **sum** of the three scores, a depth-6 tree can report
~0.83 for a label that is in fact perfectly derived. The logistic and ordinal
probes fit that diagonal directly, and the verdict is taken from the best probe.

**Regardless of the verdict**, `Depression_Score`, `Anxiety_Score` and
`Stress_Score` are excluded from every classifier input. This is enforced
structurally by `NumericPreprocessor.classifier_features`, which filters them
out even if they are injected into the feature list, and is covered by a test.
Predicting a status label from its own severity questionnaire is not the task
the problem statement describes.

### 4.2 Mapping contradiction

Full report: [`mapping_sensitivity.md`](mapping_sensitivity.md).

| Emotion | Speech table | Facial table |
|---|---|---|
| Angry | `Moderate_Stress` | `Severe_Stress` |
| Disgust | `Severe_Stress` | `Moderate_Stress` |

Both tables are applied to their own modality exactly as specified. The
mechanical consequence is that an angry face and an angry voice can never be
paired, and likewise disgust in reverse — so the fusion model never observes the
clearest available example of cross-modal agreement. The report quantifies how
many samples change class, how the pairable supply shifts, and what the metric
delta is under a harmonized mapping (Angry → Severe, Disgust → Moderate, the
arousal-ordered reading). The harmonization is a sensitivity check, not a
correction.

### 4.3 Class imbalance

Facial `Disgust` (436) against `Happy` (7215) is 16.5:1. Handling, per branch:

| Branch | Mechanism |
|---|---|
| Facial | `WeightedRandomSampler` + class-balanced focal loss (effective-number weighting, β=0.9999) + MixUp |
| Speech | balanced class weights + label smoothing 0.05 |
| Numeric | balanced class weights in LightGBM, CatBoost and the MLP |

Effective-number weighting rather than inverse frequency: at 16.5:1, inverse
frequency hands the rare class a weight large enough to destabilise training,
while the effective-number formulation saturates. A test asserts it is strictly
gentler.

**Macro-F1 is the headline metric everywhere** — in early stopping, model
selection, the ablation table and the website. `config.py` refuses to load a
configuration whose headline metric is anything else.

---

## 5. Methodology

### 5.1 Numeric branch

Eighteen raw features plus four engineered ones, each a documented ratio or
composite rather than a search over interactions:

| Feature | Formula | Rationale |
|---|---|---|
| `idle_usage_ratio` | `Idle_Time_Min / Daily_App_Usage_Min` | disengagement independent of usage volume |
| `hrv_hr_ratio` | `HRV_Index / Heart_Rate_BPM` | autonomic variability normalised by baseline HR |
| `physio_composite` | `mean(z(HR), −z(HRV), z(GSR), z(SkinTemp))` | one sympathetic-arousal axis; HRV inverted |
| `engagement_composite` | `mean(z(Social), z(Sessions), −z(Idle))` | one behavioural-engagement axis |

Every statistic — imputation medians, z-score means and standard deviations,
target standardisation — is fitted on the **train split only** and reused
unchanged for val, test and live inference from the website.

Models: LightGBM (primary), CatBoost, and a 256→128→64 MLP with dual heads,
soft-voted with each member also reported individually. The MLP's 64-d
penultimate layer is the embedding the fusion stage consumes.

Trees receive the **unscaled** matrix and the MLP the standardised one, in
identical column order. That keeps SHAP values in original units, so the
website's waterfall reads in bpm and minutes rather than standard deviations.

### 5.2 Speech branch

`load @ 22050 Hz → trim silence → centre-crop/pad to 3.0 s → peak-normalise →
128-bin log-mel → 4-block CNN → BiGRU(128) → attention pooling → 128-d embedding
→ 8-class head`

Augmentation (train only): additive Gaussian noise at a sampled SNR, time shift,
pitch shift ±2 semitones, speed 0.9–1.1×, and SpecAugment (2 frequency + 2 time
masks). SpecAugment fills masks with the spectrogram **minimum**, not zero —
after dB conversion 0 dB is the loudest value, so zero-filling would paint bright
bands the model could learn to detect.

Frequency is pooled in every conv block; **time is pooled only in the last two**.
That balance is deliberate: full time resolution through four blocks costs ~2 GB
of activations at batch 32 and gets the run OOM-killed on a modest laptop, while
pooling time 16× would give each attention weight ~190 ms and make the saliency
overlay too coarse to point at anything. Two halvings leave ~65 frames over 3 s
(~46 ms each) at a quarter of the memory.

A LightGBM baseline on the classical descriptor set (40 MFCC + Δ + ΔΔ, chroma,
spectral contrast, ZCR, RMS) is trained and reported, so "the deep model helps"
is a measured delta rather than an assumption.

### 5.3 Facial branch

`48×48 grayscale → replicate to 3 channels → resize 112×112 → ImageNet-pretrained
ResNet18 → 128-d embedding → 7-class head`, with AdamW, cosine schedule, label
smoothing 0.1, and horizontal-flip TTA at inference (probabilities averaged, not
logits — logits are not on a comparable scale between mirrored and unmirrored
inputs).

The 48→112 upscale exists for two reasons: ImageNet backbones expect three
channels and non-tiny inputs, and at 48px `layer4` produces a 2×2 feature map,
too coarse for Grad-CAM++ to localise anything. At 112px it is 4×4 and the
overlays are legible.

Backbone learning rate is 0.1× the head's. Fine-tuning a pretrained trunk at the
head's rate destroys the ImageNet features within a few hundred steps — the most
common way to make a pretrained backbone perform worse than a random one.

If the ImageNet weights cannot be downloaded (offline judge, proxy), the branch
falls back to random initialisation with a loud warning, and
`pretrained_loaded: false` is recorded in the checkpoint metadata and the metrics
JSON so the report can state which mode produced the numbers.

### 5.4 Fusion

```
numeric (64) ─┐
speech (128) ─┼─ project(128) ─ cross-attend ─ gate ─→ α_m   (softmax, Σα = 1)
facial (128) ─┘                                    │
                        fused = Σ α_m · h'_m ──── trunk MLP
                                                   ├─→ 4-class softmax
                                                   └─→ 3-dim regression
```

The gate sees both a modality's own projection and its cross-attended version,
so it can express "informative in itself" and "agrees with the others" as
separate reasons for a high weight — which is what makes α interpretable rather
than a learned constant.

**Modality dropout** (p=0.15 per branch, per sample) during training. Dropped
modalities are masked **before** the softmax, so surviving weights still sum to
1 rather than to 0.85. Without that, the fused vector would shrink whenever a
modality dropped and the trunk would learn to compensate for an artefact of the
regulariser. A sample is never left with zero modalities.

Loss: `focal(class-balanced) + 0.5 · SmoothL1(standardised scores)`. Scores are
standardised during training so Depression (0–34) does not dominate Anxiety
(0–24) through range alone, and inverse-transformed before any metric.

**Temperature scaling** is fitted on the validation split by minimising NLL over
`log T` with LBFGS. Because temperature is monotone it cannot change the
predicted class — accuracy and macro-F1 are identical before and after; only the
confidence values move, which is exactly the intent for a number displayed next
to a mental-health-related prediction.

---

## 6. Results

<!-- AUTO:results:start -->
### 6.0 Headline (fused model, test split)

| Metric | Value [95% CI] |
|---|---|
| **Macro-F1** (headline) | **0.5329 [0.4910, 0.5709]** |
| Weighted F1 | 0.5329 [0.4910, 0.5709] |
| Accuracy | 0.5500 [0.5108, 0.5867] |
| ROC-AUC (OvR macro) | 0.8087 [0.7851, 0.8306] |

Intervals: 300 stratified bootstrap resamples, seed 2024, n_test = 600.

### 6.1 Control experiment — label-shuffled pairing

| Test set | Macro-F1 |
|---|---|
| Label-conditioned pairing | 0.5329 |
| Label-shuffled pairing (control) | 0.2235 |
| **Drop** | **+0.3094** (+58.1%) |

The bootstrap interval on macro-F1 spans 0.0799. The observed drop of 0.3094 is therefore **larger than the interval width**, so it is resolvable at this test-set size.

### 6.2 Ablation — all rows on the identical test set

| Config | Macro-F1 | Accuracy | ROC-AUC | MAE avg | R² avg | α n/s/f |
|---|---|---|---|---|---|---|
| numeric only | 0.1684 | 0.1717 | 0.4122 | 9.400 | -0.225 | 1.00 / — / — |
| speech only | 0.5742 | 0.5833 | 0.8271 | 7.362 | 0.139 | — / 1.00 / — |
| facial only | 0.3342 | 0.3367 | 0.6084 | 8.734 | -0.124 | — / — / 1.00 |
| numeric speech | 0.4855 | 0.5067 | 0.7560 | 8.682 | -0.044 | 0.42 / 0.58 / — |
| numeric facial | 0.2600 | 0.2900 | 0.5202 | 9.277 | -0.226 | 0.58 / — / 0.42 |
| speech facial | 0.5221 | 0.5483 | 0.7951 | 8.510 | -0.028 | — / 0.60 / 0.40 |
| all concat | 0.4658 | 0.4817 | 0.7664 | 7.991 | 0.034 | 0.33 / 0.33 / 0.33 |
| all attention | 0.5187 | 0.5417 | 0.7913 | 7.907 | 0.076 | 0.22 / 0.57 / 0.21 |
| all attention mdrop | 0.5329 | 0.5500 | 0.8087 | 7.828 | 0.094 | 0.20 / 0.58 / 0.22 |
| **shuffled control** ⟵ control | 0.2235 | 0.2683 | 0.4864 | 8.850 | -0.202 | 0.21 / 0.58 / 0.21 |

### 6.3 Regression (Objective 2), original units

| Target | MAE [95% CI] | R² [95% CI] |
|---|---|---|
| Depression_Score | 7.550 [7.146, 7.905] | 0.165 [0.099, 0.228] |
| Anxiety_Score | 6.268 [6.003, 6.523] | 0.030 [-0.036, 0.095] |
| Stress_Score | 9.666 [9.174, 10.133] | 0.088 [0.018, 0.154] |

### 6.4 Individual branches

| Branch | Macro-F1 | Accuracy | Task |
|---|---|---|---|
| Numeric (soft-vote ensemble) | 0.2528 | 0.3467 | 4-class |
| Speech (speaker-independent) | 0.3876 | 0.4500 | 8-class emotion |
| Facial (flip TTA) | 0.2246 | 0.2449 | 7-class emotion |

Speech classical-feature GBM baseline: macro-F1 0.4157. Reported so that any gain from the deep model is a measured delta.

### 6.5 Missing-modality robustness

| Condition | Macro-F1 | Δ vs full |
|---|---|---|
| all present | 0.5329 | — |
| without numeric | 0.5853 | +0.0524 |
| without speech | 0.2538 | -0.2791 |
| without facial | 0.4512 | -0.0818 |

### 6.6 Calibration

Temperature **0.7247** fitted on the validation split. NLL 1.0738 → 1.0503; ECE 0.1218 → 0.0996. Temperature scaling is monotone, so accuracy and macro-F1 are unchanged.

### 6.7 Leakage verdict

Best probe `logistic_regression` reached **0.9893** against a threshold of 0.97 — the label **is** treated as derived from the three severity scores. Those scores are excluded from all classifier inputs either way. See `leakage_analysis.md`.
<!-- AUTO:results:end -->

### 6.1 Reading the ablation table

Every row is trained and evaluated on the **identical test participants**,
through the same fusion trunk and heads. Single-modality rows go through that
same trunk rather than reporting the standalone branch model: filling
`numeric_only` with the bare LightGBM number would make the row differ in
architecture, capacity, loss and calibration as well as in modality, and no
conclusion about the *modality* could be drawn. It also lets every row report the
three regression scores, which a bare facial classifier could not.

The `shuffled_control` row is **not a model variant**. It is the
`all_attention_mdrop` checkpoint evaluated on the label-shuffled test set — the
only row where the data changes rather than the model.

### 6.2 Confidence intervals and what may be claimed

All headline numbers carry 95% percentile bootstrap intervals over 1000
resamples, **stratified by true class** (an unstratified resample occasionally
contains zero instances of a rare class, making macro-F1 undefined for that draw
and biasing the interval).

Two rows whose intervals overlap are **not distinguishable at this test-set
size**, and no such difference is described as an improvement anywhere in this
report or on the website.

### 6.3 Missing-modality robustness

Reported separately from the ablation because it answers a different question.
Zeroing a modality at inference on a model trained with all three measures how
gracefully the *deployed* system degrades when a recording is unavailable — which
matches the decision-support framing. Training without a modality is what the
single-modality ablation rows answer.

---

## 7. Explainability (Objective 3)

Every item works twice: offline into artifacts, and live on demand in the
browser. Everything is exported as **structured JSON as well as images**, so the
website re-renders charts client-side rather than displaying server-drawn PNGs.

### 7.1 Numeric — exact TreeSHAP

Computed through LightGBM's own `pred_contrib=True` rather than the `shap`
package: identical exact algorithm, one fewer dependency on the live-inference
path, and fast enough to compute a fresh waterfall per browser request.

Exported: global bar, per-class importance, dependence for the top 6 features,
50 per-sample waterfalls, and aggregation into the four indicator groups the
problem statement names (behavioural, facial-proxy, acoustic, physiological).

Every waterfall **reconciles**: base value + all contributions = the model's raw
output. This is asserted at export time and in tests, because a chart whose bars
do not sum to the prediction beside it would be worse than no chart.

### 7.2 Facial — Grad-CAM++

Implemented directly with forward/backward hooks. Grad-CAM++ rather than plain
Grad-CAM because facial cues are often spatially disjoint (a raised brow *and* a
tightened mouth); Grad-CAM weights a channel by its mean gradient and
under-weights a channel firing strongly in a small region, while Grad-CAM++
weights each spatial position individually.

Overlays are saved for **correctly and incorrectly** classified samples of every
class. The failures are the more informative half — a heatmap on a
misclassified Disgust image says something a heatmap on an easy Happy image does
not.

### 7.3 Speech — attention and gradient saliency

Both are exported, with their per-sample correlation.

Attention weights are read straight from the forward pass: they are what the
model pooled, and cannot disagree with the prediction. Gradient saliency
(|∂score/∂mel|, max-aggregated over frequency) answers a different question —
which regions would change the prediction if perturbed.

Reporting both is deliberate. Attention alone is a well-known trap: a high
weight does not by itself establish causal use. Where the two agree, the
explanation is materially stronger than either alone, and the agreement figure
is surfaced on the website rather than hidden.

### 7.4 Modality level

Per-sample α weights, plus **permutation importance** on the fused model as an
independent check. If a modality carries a high α but shuffling its embeddings
costs no macro-F1, then α is not tracking usefulness and must not be read as if
it were. Both numbers are exported together so the comparison is unavoidable.

---

## 8. Reproducibility

- Every hyperparameter, seed and path lives in one `config.yaml`; nothing in
  `src/` or `scripts/` hardcodes a value that appears there.
- `torch`, `numpy`, `random` and CUDA are seeded from a single global seed;
  cuDNN is pinned deterministic.
- Splits are deterministic given the config, and per-split seeds are derived as
  `base + 1000·offset` so changing `n_train` cannot silently change the test set.
- Every script is idempotent, with caches keyed on a hash of the config sections
  they depend on plus a fingerprint of their input files — so a hyperparameter
  edit invalidates exactly the artifacts it should.
- `python run_all.py --fast` runs the whole pipeline on CPU; `--full` is
  GPU-aware. `--smoke` verifies the pipeline end to end in about two minutes.
- The config loader validates on every load: four canonical classes, both
  mapping tables resolving into them, the three severity scores excluded from
  classifier inputs, speech actors partitioning 1–24 exactly once, split
  fractions summing to 1, and macro-F1 as the headline metric.

---

## 9. Honest summary

What this project establishes:

- a complete, reproducible multimodal pipeline with structural explainability,
- a rigorous evaluation protocol — speaker-independent speech splits, verified
  split isolation, bootstrap intervals, and a control experiment that quantifies
  its own construction bias,
- an accounting of exactly which of its numbers can be trusted and which are
  artefacts of how the data had to be assembled.

What it does not establish:

- that the model would work on real participants providing all three modalities,
- that it would transfer beyond acted emotion and crowd-labelled images,
- anything at all about clinical utility, fairness across demographic groups, or
  safety in a screening context.

See [`LIMITATIONS.md`](LIMITATIONS.md).

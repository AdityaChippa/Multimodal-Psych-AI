# Limitations

Read this before reading the results.

This is a **research decision-support prototype**. It has not been clinically
validated, it is not a diagnostic tool, and it must not be used to diagnose,
screen, triage or treat any person. The limitations below are not caveats added
at the end — several of them shaped the design of the whole pipeline, and the
results cannot be interpreted without them.

---

## 1. The participants are synthetic

The three supplied datasets were collected independently and share **no
participant identifier**. A face in FER2013 has no relationship to a voice in
RAVDESS or to a row in the questionnaire table.

Genuine per-subject multimodal fusion is therefore impossible with this data.
What is built instead are *label-conditioned virtual participants*: within a
split, one facial image, one speech clip and one numeric row that share the same
4-class stress label are drawn together and treated as one synthetic person.

**Consequence.** Every fusion number in this project describes how well a model
combines evidence from three unrelated people who happen to carry the same
label. It says nothing directly about combining three signals from one person,
which is what a deployed system would face.

**What is done about it.** A second test set is built from the same test pools
with modalities paired *at random*, and the identical model is evaluated on
both. The gap between them measures how much of the fused result depended on the
pairing rule rather than on evidence. That control row is highlighted in the
ablation table and is the single most important number for judging this
submission. See `reports/TECHNICAL_REPORT.md`.

## 2. Acted emotion is not felt emotion

RAVDESS actors perform eight emotions on cue, twice, at two intensities, using
two fixed sentences. Acted anger is a performance of anger. A model that
separates acted emotions well may not transfer to spontaneous affect at all, and
there is nothing in this dataset that can test whether it does.

The two fixed sentences also mean lexical content carries no information, which
is convenient for isolating prosody but unrepresentative of real speech.

## 3. FER2013 labels are noisy

FER2013 is crowd-annotated and its labels are known to be inconsistent. Human
agreement on the 7-way task is roughly 65%, and single-network state of the art
is about 73–76%. A facial result in the low seventies is therefore near the
practical ceiling of the data, **not** evidence of a strong expression
recogniser. Any result meaningfully above that range should be treated as a bug
in the evaluation protocol before it is treated as a breakthrough.

The images are also 48×48 grayscale, pre-cropped and pre-registered. Real
webcam input is none of those things, so the `/facial` page's live camera
capture is a demonstration of the interface, not of deployable accuracy.

## 4. The categorical label is derived from the questionnaire scores

The leakage analysis (`reports/leakage_analysis.md`) probes whether
`Mental_Health_Status` is recoverable from `Depression_Score`, `Anxiety_Score`
and `Stress_Score`. Where it is, the label is a **banding of a self-report
questionnaire**, not an independent clinical judgement.

Two consequences follow. The three scores are excluded from every classifier
input, structurally and by test, so the classification task is genuinely about
the behavioural, acoustic, facial and physiological indicators. And the
"ground truth" this system is measured against is itself a questionnaire
threshold — so even a perfect score would mean the model reproduces a banding
rule, not that it assesses mental health.

## 5. The numeric table already contains cross-modal proxies

Eight of the eighteen features are derived from video or audio
(`Facial_Emotion_Variance`, `Eye_Blink_Rate`, `Smile_Intensity`,
`Head_Motion_Index`, `MFCC_Mean`, `MFCC_Variance`, `Pitch_Mean`,
`Speech_Rate`). The numeric branch may therefore already encode much of what the
facial and speech branches contribute.

This is why the ablation study is allowed to conclude that fusion does not help.
If the `numeric_only` row is close to the full fusion row, the honest reading is
that the raw modalities added little on top of their own summary statistics —
and that reading is reported rather than buried.

## 6. The two organiser mapping tables contradict each other

The supplied speech table maps `Angry → Moderate_Stress` and
`Disgust → Severe_Stress`; the facial table maps `Angry → Severe_Stress` and
`Disgust → Moderate_Stress`.

Both are applied to their own modality **exactly as specified**. The
consequence is structural: an angry face and an angry voice carry different
labels, so they can never be paired into the same virtual participant. Two of
the most distinctive emotions in both modalities are systematically prevented
from co-occurring, which means the fusion model never sees the clearest
available example of cross-modal agreement.

`reports/mapping_sensitivity.md` quantifies this and reports what changes under
a harmonized mapping. The harmonization is reported as a sensitivity check, not
as a correction.

## 7. Class imbalance and what accuracy hides

Facial `Disgust` has 436 images against `Happy`'s 7215 — a 16.5:1 ratio. A model
that never predicts `Disgust` loses about 1.5 points of accuracy and can look
entirely respectable.

Macro-F1 is therefore the headline metric everywhere in this project: in model
selection, in early stopping, in the ablation table, and on the website. Accuracy
is reported because the organisers asked for it, never used to choose anything.

## 8. Confidence is calibrated, but calibration is not correctness

Temperature scaling on a held-out split makes the displayed confidence numbers
meaningful in aggregate — among predictions made at 70% confidence, roughly 70%
are correct. It does not make any individual prediction reliable, and it cannot
detect inputs unlike anything in training. A confidently wrong prediction on
out-of-distribution input remains entirely possible and would look identical to
a confident correct one.

## 9. No clinical validation, and no clinical population

Nothing here has been evaluated against clinical outcomes, on a clinical
population, or by clinicians. There is no evidence about:

- how the model behaves across age, ethnicity, gender or accent — the datasets
  do not carry the metadata to test it, so **fairness is unmeasured, not
  established**,
- whether the indicators generalise beyond the collection conditions of these
  three corpora,
- what a false negative would cost a real person.

That last point matters most. In a screening context a missed severe case is
not symmetric with a false alarm, and this system has no mechanism for
respecting that asymmetry.

## 10. Reported numbers are protocol-dependent

The speech split is speaker-independent (actors 22–24 are never heard in
training). Most published RAVDESS results above 90% use random splits, which
place the same actor speaking the same scripted sentence on both sides of the
boundary. Our speech accuracy will be lower than those and is **not** comparable
to them.

Similarly, `--fast` and `--full` are scored on the identical held-out data (the
fast profile subsamples the facial *train* split only), so those two are
comparable to each other — but neither is comparable to a result from a
different split protocol.

---

## In one sentence

This project measures how well a model can combine three unrelated data sources
that were artificially paired by a label derived from a self-report
questionnaire — and it reports, via the shuffled-pairing control, how much of
that measurement is an artefact of the pairing itself.

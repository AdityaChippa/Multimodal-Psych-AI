# `data/raw/` — expected layout

This folder ships **empty** (apart from this file). Place the three organiser
datasets here exactly as described below before running the pipeline.

`scripts/01_preprocess.py` validates this layout on startup and fails with a
specific, actionable message if anything is missing or miscounted — it will
never train on a partial dataset.

```
data/raw/
├── numeric/
│   └── mental_health_numeric.csv
├── speech/
│   ├── Actor_01/
│   │   ├── 03-01-01-01-01-01-01.wav
│   │   └── ...
│   ├── Actor_02/
│   └── ...  (Actor_01 through Actor_24)
└── facial/
    ├── 0/            (or "angry"/"Angry")
    ├── 1/            (or "disgust")
    ├── 2/            (or "fear")
    ├── 3/            (or "happy")
    ├── 4/            (or "sad")
    ├── 5/            (or "surprise")
    └── 6/            (or "neutral")
```

---

## 1. Numeric — `data/raw/numeric/mental_health_numeric.csv`

A single CSV, **4000 rows**, header row required.

**18 feature columns** (exact spelling, order does not matter):

| # | Column | Meaning |
|---|---|---|
| 1 | `Sleep_Quality` | self-reported sleep quality (1–5) |
| 2 | `Social_Engagement` | self-reported social activity (1–5) |
| 3 | `Daily_App_Usage_Min` | daily digital app usage, minutes |
| 4 | `Typing_Speed_WPM` | typing speed, words per minute |
| 5 | `Session_Frequency` | digital sessions per day |
| 6 | `Idle_Time_Min` | daily idle time, minutes |
| 7 | `Facial_Emotion_Variance` | variance of facial expression from video |
| 8 | `Eye_Blink_Rate` | blinks per minute from video |
| 9 | `Smile_Intensity` | mean smile intensity from video |
| 10 | `Head_Motion_Index` | head movement index from video frames |
| 11 | `MFCC_Mean` | mean mel-frequency cepstral coefficient (audio) |
| 12 | `MFCC_Variance` | variance of MFCC features (audio) |
| 13 | `Pitch_Mean` | average pitch, Hz (audio) |
| 14 | `Speech_Rate` | words per second (audio) |
| 15 | `Heart_Rate_BPM` | average heart rate (physiological) |
| 16 | `HRV_Index` | heart-rate variability index (physiological) |
| 17 | `Skin_Temperature` | skin temperature, °C (physiological) |
| 18 | `GSR_Level` | galvanic skin response (physiological) |

**4 target columns:**

| Column | Type | Range |
|---|---|---|
| `Mental_Health_Status` | categorical | `Healthy`, `Mild_Stress`, `Moderate_Stress`, `Severe_Stress` |
| `Depression_Score` | numeric | 0–34 |
| `Anxiety_Score` | numeric | 0–24 |
| `Stress_Score` | numeric | 0–39 |

The loader accepts the class labels with spaces instead of underscores
(`Mild Stress`) and normalises them; anything else is rejected.

If your file has a different name, point `paths.numeric_csv` in `config.yaml`
at it — do not rename columns.

---

## 2. Speech — `data/raw/speech/`

**1440 audio-only `.wav` files** in RAVDESS naming, either inside `Actor_NN/`
subfolders (the standard archive layout) or flat in `data/raw/speech/`. Both
are detected automatically; the actor ID is parsed from the **filename**, never
from the folder name.

Filename is a 7-part identifier, e.g. `03-01-06-01-02-01-12.wav`:

| Part | Field | Codes |
|---|---|---|
| 1 | modality | `01` full-AV · `02` video-only · `03` audio-only |
| 2 | vocal channel | `01` speech · `02` song |
| 3 | emotion | `01` neutral · `02` calm · `03` happy · `04` sad · `05` angry · `06` fearful · `07` disgust · `08` surprised |
| 4 | intensity | `01` normal · `02` strong (no strong intensity exists for neutral) |
| 5 | statement | `01` "Kids are talking by the door" · `02` "Dogs are sitting by the door" |
| 6 | repetition | `01` 1st · `02` 2nd |
| 7 | actor | `01`–`24` (odd = male, even = female) |

Expected per-emotion counts: neutral **96**, every other emotion **192**
(total 1440).

> **Why the actor ID matters.** Actors repeat identical sentences, so a random
> train/test split puts the same speaker saying the same words on both sides and
> inflates accuracy. This project splits by actor — 1–18 train, 19–21 val,
> 22–24 test — and the split is asserted in code. See
> `reports/TECHNICAL_REPORT.md`.

---

## 3. Facial — `data/raw/facial/`

**28,709 images**, 48×48 grayscale, in **7 folders** — one per emotion. Folders
may be named by index (`0`–`6`) or by emotion name in any casing; both are
resolved to the canonical index below.

| Index | Emotion | Expected count |
|---|---|---|
| 0 | Angry | 3995 |
| 1 | Disgust | 436 |
| 2 | Fear | 4097 |
| 3 | Happy | 7215 |
| 4 | Sad | 4830 |
| 5 | Surprise | 3171 |
| 6 | Neutral | 4965 |

Accepted image extensions: `.png`, `.jpg`, `.jpeg`. Images larger than 48×48
are accepted and resized, with a warning.

If your copy is the FER2013 `train/` + `test/` split, use **`train/` only** as
`data/raw/facial/` — this project makes its own stratified 80/10/10 split so
that every reported number comes from one consistent protocol.

Counts are checked against `facial.expected_counts` in `config.yaml`. A
mismatch is a **warning**, not a fatal error, so a slightly different copy of
the dataset still runs — but the deviation is printed and recorded in
`artifacts/metrics/dataset_summary.json`.

---

## Nothing here is committed

`.gitignore` excludes every data file in this folder. Only this `README.md` is
tracked, so the repository stays small and the datasets stay with their
original licences.

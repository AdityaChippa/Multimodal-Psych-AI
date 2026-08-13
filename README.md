# Explainable Multimodal AI for Psychiatric Evaluation and Mental Health Assessment

Facial expression, speech emotion and behavioural / acoustic / physiological
signals are fused by a **gated cross-modal attention** network that predicts a
four-level stress classification (`Healthy` / `Mild_Stress` / `Moderate_Stress` /
`Severe_Stress`) **and** continuous Depression, Anxiety and Stress severity
scores — while reporting, per prediction, how much each modality contributed.
The attention weights that perform the fusion are the same numbers that explain
it, so the interpretability is structural rather than bolted on. Everything runs
from one command, and a website recomputes predictions and explanations live for
every test.

> **Research decision-support prototype. Not a diagnostic tool**, and not a
> substitute for professional mental-health assessment. It has had no clinical
> validation. See [`reports/LIMITATIONS.md`](reports/LIMITATIONS.md).

---

## Results

<!-- AUTO:results:start -->
| Metric | Value [95% CI] |
|---|---|
| **Macro-F1** (fused, headline) | **0.5329 [0.4910, 0.5709]** |
| Accuracy | 0.5500 [0.5108, 0.5867] |
| ROC-AUC (OvR macro) | 0.8087 [0.7851, 0.8306] |
| Control-set drop (label-shuffled pairing) | +0.3094 |

Full tables: [`reports/TECHNICAL_REPORT.md`](reports/TECHNICAL_REPORT.md).
<!-- AUTO:results:end -->

Every figure in this file, in the reports and on the website is read from
`artifacts/metrics/`. No metric is typed by hand anywhere.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# place the three datasets in data/raw/ — layout in data/raw/README.md
python scripts/01_preprocess.py --validate-only     # check the layout (2 seconds)

python run_all.py --smoke                           # verify the pipeline (~2 min)
python run_all.py --fast                            # full pipeline on CPU (~20 min)

cd web && npm install && npm run dev                # http://localhost:3000
```

The website also runs **before** any training, on placeholder artifacts of the
correct shape, with an honest demo-mode badge.

Full setup for a machine with nothing installed, on Windows, macOS and Linux:
[`SETUP.md`](SETUP.md). Deployment: [`DEPLOY.md`](DEPLOY.md).

---

## Architecture

```mermaid
flowchart TB
    subgraph RAW["data/raw/ — organiser datasets"]
        N0["Numeric<br/>4000 rows · 18 features"]
        S0["Speech · RAVDESS<br/>1440 clips · 24 actors"]
        F0["Facial · FER2013<br/>28,709 images"]
    end

    subgraph SPLIT["Stage 03 — split FIRST, independently"]
        N1["stratified 70/15/15"]
        S1["GROUPED BY ACTOR<br/>1-18 / 19-21 / 22-24"]
        F1["stratified 80/10/10"]
    end

    subgraph BRANCH["Stages 02-04 — branch models"]
        N2["LightGBM + CatBoost + MLP<br/>→ 64-d embedding"]
        S2["CNN → BiGRU → attention<br/>→ 128-d embedding"]
        F2["ResNet18 pretrained<br/>→ 128-d embedding"]
    end

    subgraph VP["Stage 05 — virtual participants"]
        V1["label-conditioned pairing<br/>within each split only"]
        V2["label-SHUFFLED control<br/>same pools, random pairing"]
    end

    subgraph FUSE["Stage 06 — fusion"]
        G["gated cross-modal attention<br/>α_num + α_speech + α_facial = 1"]
        T["trunk MLP · modality dropout p=0.15"]
        H1["4-class softmax<br/>Objective 1"]
        H2["3-dim regression<br/>Objective 2"]
    end

    subgraph OUT["Stages 07-09 — evaluation, explainability, export"]
        E1["10 ablation rows<br/>+ bootstrap 95% CIs"]
        E2["TreeSHAP · Grad-CAM++<br/>audio saliency · α weights<br/>Objective 3"]
        E3["ONNX + JSON bundle"]
    end

    N0 --> N1 --> N2 --> V1
    S0 --> S1 --> S2 --> V1
    F0 --> F1 --> F2 --> V1
    V1 --> G
    V2 -.evaluate only.-> G
    G --> T --> H1 & H2
    H1 & H2 --> E1 & E2 --> E3
    E3 --> WEB["Next.js on Vercel"]
    T -.PyTorch inference.-> API["FastAPI on HF Spaces"]
    API --> WEB
```

---

## What makes this rigorous

The three datasets share **no participant identity** — there is no subject ID
linking a face to a voice to a questionnaire row. Pretending otherwise is the
easiest way to produce impressive but meaningless fusion numbers. This project
handles that openly:

| Issue | How it is handled |
|---|---|
| **No shared participant** | Label-conditioned virtual participants, built *within* each split. Split isolation is verified against the actual index sets, and a test proves the check fires when violated. |
| **Pairing makes modalities agree by construction** | A label-shuffled control test set, evaluated with the identical model. The gap measures how much of the result came from the pairing rule. Highlighted in the ablation table. |
| **RAVDESS actors repeat identical sentences** | Speaker-independent split by actor ID. A non-grouped strategy is rejected by the config loader. Our accuracy is lower than randomly-split published results, and not comparable to them. |
| **The label may be derived from the scores** | Six probes across three families (trees at four depths, logistic, ordinal composite) — because a shallow axis-aligned tree misses a diagonal banding rule. The three scores are excluded from every classifier input regardless. |
| **The two mapping tables contradict each other** | Both applied exactly as specified; the effect of harmonising them is quantified separately. |
| **16.5:1 facial imbalance** | Weighted sampling + class-balanced focal loss + MixUp. **Macro-F1 is the headline metric everywhere** — the config loader refuses anything else. |
| **Point estimates over-read** | 95% stratified bootstrap intervals on every headline number. Differences smaller than the interval width are never claimed as improvements. |

---

## Repository map

```
multimodal-psych-ai/
├── config.yaml              every hyperparameter, seed and path — single source of truth
├── run_all.py               one command runs the whole pipeline (--fast | --full | --smoke)
├── SETUP.md                 zero-to-running on a fresh Windows / macOS / Linux machine
├── DEPLOY.md                Vercel + Hugging Face Spaces walkthrough
├── CHECKLIST.md             the final delivery checklist, ticked
├── data/raw/                you place the datasets here (layout in its README)
├── src/
│   ├── config.py            config loading, profile merging, seeding, validation
│   ├── data/                loaders, splits, virtual participants, leakage, mapping
│   ├── preprocessing/       numeric.py, speech.py, facial.py
│   ├── models/              numeric.py, speech.py, facial.py, fusion.py
│   ├── training/            trainer, losses, datasets
│   ├── evaluation/          metrics.py, ablation.py, bootstrap_ci.py
│   ├── explainability/      shap_analysis.py, gradcam.py, audio_saliency.py
│   └── export/              onnx_export.py, artifact_writer.py
├── scripts/                 01_preprocess.py … 09_export_web_artifacts.py
├── backend/                 FastAPI inference service + Dockerfile
├── web/                     Next.js 14 site (Vercel)
├── reports/                 technical report, leakage, mapping sensitivity, limitations
└── tests/                   182 tests
```

---

## Running individual stages

Every script is idempotent and resumable — re-running one reuses cached
intermediates instead of recomputing them.

```bash
python scripts/01_preprocess.py    # validate, cache, split, leakage test, fit preprocessor
python scripts/02_train_numeric.py
python scripts/03_train_speech.py
python scripts/04_train_facial.py
python scripts/05_build_virtual_participants.py
python scripts/06_train_fusion.py
python scripts/07_evaluate_all.py
python scripts/08_explainability.py
python scripts/09_export_web_artifacts.py
```

| Flag | Effect |
|---|---|
| `--fast` / `--full` | select the profile from `config.yaml` |
| `--smoke` | 2 epochs over a few batches — verifies a run will not fail 15 minutes in |
| `--force` | retrain, ignoring existing checkpoints |
| `--device cpu\|cuda\|mps` | override auto-detection |
| `--use-wav2vec2` | fine-tune `facebook/wav2vec2-base` (GPU only; skipped with a warning on CPU) |
| `--from NN` / `--only NN` | (run_all) restrict which stages execute |

---

## The website

Eight pages, all reading from `web/public/artifacts/`:

| Page | What it does |
|---|---|
| `/` | the problem, architecture, headline results, 3-D scatter of fused embeddings |
| `/facial` | gallery / upload / camera → 7-emotion bars, stress level, live Grad-CAM++ |
| `/speech` | gallery clip / microphone → 8-emotion bars, mel-spectrogram, attention + saliency |
| `/numeric` | 18 live sliders → 4-class prediction, three gauges, live SHAP waterfall |
| `/fusion` | one input per modality → fused class, scores, modality attention donut |
| `/results` | every metric, ablation table with the control row highlighted, curves |
| `/history` | every run this session, with live aggregate statistics |
| `/about` | methodology, the alignment problem, limitations |

Facial and numeric inference run **in the browser** via ONNX, so those pages work
with no backend at all. Speech, fusion, Grad-CAM++ and live SHAP need the FastAPI
service; when it is unreachable the site falls back to precomputed test-split
results and shows a demo-mode badge rather than breaking.

---

## Reports

- [`reports/TECHNICAL_REPORT.md`](reports/TECHNICAL_REPORT.md) — full methodology, results, ablation, explainability
- [`reports/LIMITATIONS.md`](reports/LIMITATIONS.md) — read this before the results
- [`reports/leakage_analysis.md`](reports/leakage_analysis.md) — generated by script 01
- [`reports/mapping_sensitivity.md`](reports/mapping_sensitivity.md) — generated by script 05

---

## Licence and data

Code is provided for competition evaluation. The datasets are not redistributed;
`data/raw/` ships empty and git-ignored. RAVDESS and FER2013 remain under their
original licences and belong to their respective authors.

# Inference backend

FastAPI service providing the parts of the website that need PyTorch. Deployed
to Hugging Face Spaces; the Next.js frontend on Vercel calls it over CORS.

> Research decision-support prototype. Not a diagnostic tool.

---

## What runs here, and what does not

The split is deliberate. Vercel cannot run PyTorch, and routing every prediction
through a remote server would make the site unusable whenever that server is
cold.

| Runs in the browser (ONNX) | Runs here (PyTorch) |
|---|---|
| facial 7-class classifier | speech inference (CNN + BiGRU + attention) |
| numeric 4-class classifier | fusion inference and modality attention |
| numeric 3-score regressor | Grad-CAM++ (needs autograd) |
| | gradient saliency (needs autograd) |
| | exact TreeSHAP waterfalls |

If this service is unreachable, the site does not break: it serves precomputed
predictions from `sample_gallery.json` and shows a small "demo mode" badge.

---

## Endpoints

| Method | Path | Returns |
|---|---|---|
| `GET` | `/health` | per-model load status, device, which endpoints are live |
| `GET` | `/` | service info and a link to `/docs` |
| `POST` | `/predict/facial` | 7 probabilities, mapped stress level, confidence, Grad-CAM++ **array** + PNG |
| `POST` | `/predict/speech` | 8 probabilities, mapped stress level, mel **array** + PNG, attention[], saliency[] |
| `POST` | `/predict/numeric` | class, 3 scores, `shap_values[]`, `base_values[]`, reconciling waterfall |
| `POST` | `/predict/fusion` | class, confidence, 3 scores, `modality_weights{}`, per-branch outputs |

Interactive documentation is at `/docs` once the service is running.

**Every response returns raw numeric arrays alongside any image.** The PNGs are
a convenience for quick inspection; the arrays are the contract, and the
frontend renders its charts from them client-side.

### Examples

```bash
curl http://localhost:7860/health

curl -X POST http://localhost:7860/predict/facial \
     -F "file=@some_face.png"

curl -X POST http://localhost:7860/predict/speech \
     -F "file=@03-01-05-01-01-01-22.wav"

curl -X POST http://localhost:7860/predict/numeric \
     -H "Content-Type: application/json" \
     -d '{"features": {"Sleep_Quality": 2, "Social_Engagement": 1, "...": 0}}'

curl -X POST http://localhost:7860/predict/fusion \
     -H "Content-Type: application/json" \
     -d '{"features": {...}, "facial_sample_index": 12, "speech_sample_index": 7}'
```

`/predict/fusion` accepts any subset of the three modalities. Whatever is
omitted is masked out of the attention softmax, so `modality_weights` still sums
to 1 and describes only what was actually used.

---

## Running locally

From the **repository root**, with the virtual environment active:

```bash
uvicorn backend.main:app --reload --port 7860
```

Then point the frontend at it — create `web/.env.local`:

```
NEXT_PUBLIC_BACKEND_URL=http://localhost:7860
```

Models load at startup. Any that fail are recorded rather than raised, so a
partially trained `artifacts/models/` still gives a working `/health` and
whatever endpoints it can serve. Check what loaded:

```bash
curl -s http://localhost:7860/health | python -m json.tool
```

---

## Deploying to Hugging Face Spaces

### 1. Train first

The image bakes in the trained checkpoints, so run the pipeline before building:

```bash
python run_all.py --fast     # or --full
```

This must have produced:

```
artifacts/models/numeric_mlp.pt
artifacts/models/speech_branch.pt
artifacts/models/facial_branch.pt
artifacts/models/fusion_model.pt          (or artifacts/models/ablation/…)
artifacts/models/numeric/gbm_ensemble.pkl
data/processed/numeric/preprocessor.json
data/processed/speech/speech_preprocessor.json
data/processed/facial/facial_preprocessor.json
```

### 2. Create the Space

At <https://huggingface.co/new-space>:

- **Space name**: `multimodal-psych-ai-backend`
- **License**: your choice
- **SDK**: **Docker** → *Blank*
- **Hardware**: CPU basic is enough for the fast profile

### 3. Add the Space metadata

Hugging Face requires a `README.md` at the repository root of the Space with a
YAML front-matter block. Create it in the Space repo (not in this repo):

```yaml
---
title: Multimodal Psych AI Backend
emoji: 🧠
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

Inference backend for the Explainable Multimodal AI Framework.
Research prototype — not a diagnostic tool.
```

`app_port: 7860` must match the `EXPOSE` line in the Dockerfile.

### 4. Push

The Docker build context is the **repository root**, because the service
imports `src/` and reads `artifacts/`. Copy this project into the Space repo and
move the Dockerfile to its root:

```bash
git clone https://huggingface.co/spaces/<your-username>/multimodal-psych-ai-backend
cd multimodal-psych-ai-backend

# copy what the image needs
cp -r /path/to/multimodal-psych-ai/{src,backend,config.yaml,requirements.txt} .
cp -r /path/to/multimodal-psych-ai/artifacts/models artifacts/models
mkdir -p data/processed
cp -r /path/to/multimodal-psych-ai/data/processed/{numeric,facial} data/processed/
cp /path/to/multimodal-psych-ai/data/processed/speech/speech_preprocessor.json data/processed/speech/

# the Space expects the Dockerfile at the root
cp backend/Dockerfile ./Dockerfile
# ...and adjust the COPY paths, which are already root-relative

git lfs install
git lfs track "*.pt" "*.pkl" "*.npy"
git add .gitattributes .
git commit -m "Add inference backend"
git push
```

**Use Git LFS for the checkpoints.** Model files exceed the 10 MB plain-file
limit, and a push without LFS is rejected with a confusing error.

The build takes roughly 10 minutes on the first push (PyTorch is a large
install) and is cached afterwards.

### 5. Point the frontend at it

In your Vercel project settings, set:

```
NEXT_PUBLIC_BACKEND_URL=https://<your-username>-multimodal-psych-ai-backend.hf.space
```

Redeploy the frontend so the variable is baked into the client bundle.

---

## CORS

Configured in `config.yaml` under `backend.cors_origins`, plus a regex allowing
any `https://*.vercel.app` origin so preview deployments work without
reconfiguration. To lock it down to your production domain only, remove the
regex in `backend/main.py` and list the exact origin.

---

## Sizing and cold starts

The image is roughly 2.5 GB, dominated by PyTorch. On free CPU hardware a Space
sleeps after inactivity and takes about 60–90 seconds to wake. The frontend
handles this: it checks `/health` on load, shows the demo-mode badge while the
backend is unreachable, and switches to live inference once it answers.

`OMP_NUM_THREADS=2` is set in the Dockerfile because the free tier has limited
cores and PyTorch's default thread count causes contention rather than speed.

---

## Troubleshooting

**All endpoints return 503**
No trained checkpoints in the image. `curl /health` names each missing file.
Re-run the pipeline and rebuild.

**`OSError: sndfile library not found`**
The base image is missing `libsndfile1`. It is in the Dockerfile's `apt-get`
line; check the build log for an install failure.

**`ImportError: libGL.so.1`**
OpenCV needs `libgl1` even headless. Also in the Dockerfile.

**CORS errors in the browser console**
The frontend origin is not allowed. Add it to `backend.cors_origins` in
`config.yaml` and rebuild.

**Space build fails with "no space left on device"**
Free-tier build storage is limited. Remove `catboost` and `jupyter` from
`requirements.txt` for the backend image — neither is used at inference time.

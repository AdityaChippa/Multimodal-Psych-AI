# DEPLOY — local development, Vercel, and Hugging Face Spaces

Everything here is run from the **VS Code integrated terminal** (Ctrl+`), at the
repository root.

The site is split in two because Vercel cannot run PyTorch:

| Component | Host | What it does |
|---|---|---|
| `web/` | Vercel | the Next.js site; runs the facial and numeric models in-browser via ONNX |
| `backend/` | Hugging Face Spaces | speech inference, fusion, Grad-CAM++, gradient saliency, live SHAP |

The site works with **neither** deployed — it ships placeholder artifacts and
shows a demo-mode badge. It works with **only Vercel** — facial and numeric run
client-side. The backend adds the PyTorch-dependent pages.

**Contents**
1. [Local development](#1-local-development)
2. [Environment variables](#2-environment-variables)
3. [Deploy the frontend to Vercel](#3-deploy-the-frontend-to-vercel)
4. [Deploy the backend to Hugging Face Spaces](#4-deploy-the-backend-to-hugging-face-spaces)
5. [Supabase (optional)](#5-supabase-optional)
6. [Groq (optional)](#6-groq-optional)
7. [Refreshing the site after a new training run](#7-refreshing-the-site-after-a-new-training-run)
8. [Troubleshooting](#8-troubleshooting)

---

## 1. Local development

Three terminals, or three tabs of the same one.

```bash
# 1 — train (once)
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python run_all.py --fast

# 2 — inference backend
uvicorn backend.main:app --reload --port 7860
#    check: http://localhost:7860/health

# 3 — website
cd web
npm install
npm run dev
#    open:  http://localhost:3000
```

Before starting the site, point it at the backend — create `web/.env.local`:

```
NEXT_PUBLIC_BACKEND_URL=http://localhost:7860
```

Without that variable the site still runs; `/facial` and `/numeric` work fully
(browser ONNX), and `/speech` and `/fusion` show precomputed results with a
demo-mode badge.

---

## 2. Environment variables

Every variable is optional. `web/.env.example` documents them all; copy it to
`web/.env.local` for local development.

| Variable | Scope | Purpose | If unset |
|---|---|---|---|
| `NEXT_PUBLIC_BACKEND_URL` | client | FastAPI base URL | demo mode on `/speech` and `/fusion`; live Grad-CAM++ and SHAP unavailable |
| `NEXT_PUBLIC_SUPABASE_URL` | client | Supabase project URL | `/history` keeps runs in memory for the session |
| `NEXT_PUBLIC_SUPABASE_ANON_KEY` | client | Supabase anon key | as above |
| `GROQ_API_KEY` | **server only** | plain-language explanations via `/api/explain` | route returns a deterministic template built from the same numbers |
| `GROQ_MODEL` | server only | Groq model id | `llama-3.1-8b-instant` |

`GROQ_API_KEY` deliberately has **no `NEXT_PUBLIC_` prefix**, so Next.js never
bundles it into client JavaScript. It is read inside the route handler only.

The Supabase anon key *is* designed to be public — protect your data with Row
Level Security, not by hiding the key.

---

## 3. Deploy the frontend to Vercel

### 3.1 Install the CLI and log in

```bash
npm install -g vercel
vercel login
```

### 3.2 Make sure the artifacts are current

The site reads `web/public/artifacts/`. After training:

```bash
python scripts/09_export_web_artifacts.py
```

Those files are committed and uploaded with the build — Vercel does not run the
Python pipeline.

### 3.3 Deploy

```bash
cd web
vercel            # first run: links the project, asks a few questions
vercel --prod     # production deployment
```

Answer the prompts:

- *Set up and deploy?* **yes**
- *Which scope?* your account
- *Link to existing project?* **no** (first time)
- *Project name?* `multimodal-psych-ai`
- *In which directory is your code?* `./` — you are already in `web/`
- *Override settings?* **no** — Next.js is detected automatically

### 3.4 Add the environment variables

```bash
vercel env add NEXT_PUBLIC_BACKEND_URL production
# paste: https://<user>-<space-name>.hf.space

vercel env add GROQ_API_KEY production          # optional
vercel env add NEXT_PUBLIC_SUPABASE_URL production        # optional
vercel env add NEXT_PUBLIC_SUPABASE_ANON_KEY production   # optional

vercel --prod     # redeploy so the client bundle picks them up
```

`NEXT_PUBLIC_*` values are baked in at **build** time, so a redeploy is required
after changing any of them. Changing `GROQ_API_KEY` alone does not need one.

### 3.5 Verify

Open the production URL and check:

- the home page loads and the 3-D scatter rotates,
- `/results` shows real numbers, not the placeholder banner,
- `/numeric` sliders update the prediction (proves browser ONNX works),
- `/fusion` shows "live inference", not "demo mode" (proves the backend is reachable).

---

## 4. Deploy the backend to Hugging Face Spaces

Full instructions, including the Dockerfile layout and Git LFS setup:
[`backend/README.md`](backend/README.md). In brief:

1. Train first — the image bakes in the checkpoints.
2. Create a Space at <https://huggingface.co/new-space> with **SDK: Docker**.
3. Add the Space's root `README.md` with `sdk: docker` and `app_port: 7860` in
   its YAML front matter.
4. Copy `src/`, `backend/`, `config.yaml`, `requirements.txt`,
   `artifacts/models/` and the three `data/processed/*/…preprocessor.json` files
   into the Space repo, move `backend/Dockerfile` to its root, and push.
5. **Use Git LFS for `*.pt`, `*.pkl`, `*.npy`** — model files exceed the 10 MB
   plain-file limit and a push without LFS fails with a confusing error.
6. Put the resulting `https://<user>-<space>.hf.space` URL into Vercel as
   `NEXT_PUBLIC_BACKEND_URL` and redeploy the frontend.

The first build takes roughly 10 minutes (PyTorch is large) and is cached after.
On free CPU hardware the Space sleeps when idle and takes 60–90 seconds to wake;
the site handles that by showing the demo badge until `/health` answers.

---

## 5. Supabase (optional)

Powers persistent run history on `/history` and storage for uploaded media.

1. Create a project at <https://supabase.com>.
2. In the SQL editor:

```sql
create table predictions (
  id uuid primary key,
  at bigint not null,
  page text not null,
  predicted text not null,
  confidence double precision not null,
  scores jsonb,
  "modalityWeights" jsonb,
  detail text,
  live boolean not null default false
);

alter table predictions enable row level security;

-- Demo policy: anonymous insert and read. Tighten this for anything
-- beyond a competition demo.
create policy "anon insert" on predictions for insert to anon with check (true);
create policy "anon read"   on predictions for select to anon using (true);
```

3. Copy the project URL and anon key from *Settings → API* into the two
   `NEXT_PUBLIC_SUPABASE_*` variables.

Without this, `/history` still works — runs are kept for the browser session.

---

## 6. Groq (optional)

`/api/explain` turns SHAP values, Grad-CAM regions and modality attention
weights into one plain-language paragraph.

1. Get a key at <https://console.groq.com>.
2. `vercel env add GROQ_API_KEY production`.

The route's system prompt forbids diagnosis and medical advice and requires the
model to refer only to the numbers supplied. If the key is absent or Groq
returns an error, the route silently falls back to a deterministic template
built from the identical numbers — the feature degrades to something honest
rather than disappearing.

---

## 7. Refreshing the site after a new training run

```bash
python run_all.py --full                       # or --fast
python scripts/09_export_web_artifacts.py      # rewrites web/public/artifacts/
python scripts/build_report_tables.py          # rewrites the tables in README + report

cd web && vercel --prod                        # redeploy the site
```

No frontend code changes. Every number on the site — and in the README and
technical report — is read from the artifact bundle, so retraining is the only
step.

If the backend's checkpoints changed, rebuild and push the Space too.

---

## 8. Troubleshooting

**Site shows "demo mode" after deploying the backend**
`NEXT_PUBLIC_BACKEND_URL` is unset, wrong, or was added after the last build.
`NEXT_PUBLIC_*` values are baked in at build time — run `vercel --prod` again.

**CORS errors in the browser console**
The Vercel origin is not allowed. `backend/main.py` permits any
`https://*.vercel.app`; for a custom domain, add it to `backend.cors_origins` in
`config.yaml` and rebuild the Space.

**`/results` shows the placeholder banner in production**
`web/public/artifacts/` still contains placeholders. Run script 09 and redeploy.

**Vercel build fails on `onnxruntime-web`**
The `webpack` fallback in `next.config.mjs` handles the node-only imports; make
sure that file was committed.

**Backend returns 503 on every endpoint**
No trained checkpoints in the image. `curl https://…/health` names each missing
file.

**Space build fails: "no space left on device"**
Free-tier build storage is limited. Remove `catboost` and `jupyter` from
`requirements.txt` for the backend image — neither is used at inference time.

**Three.js scatter is blank**
`embeddings_3d.json` has no points, meaning script 09 has not run against a
trained fusion model. The page states this rather than rendering an empty canvas.

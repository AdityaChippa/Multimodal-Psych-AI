# SETUP — zero to running on a fresh machine

Written for a machine with **nothing installed**. Every command is
copy-pasteable. Total time on a clean laptop: about 25 minutes, most of it
`pip install` downloading PyTorch.

If you only want to see the website and not train anything, jump to
[§7 Run the website without training](#7-run-the-website-without-training).

**Contents**
1. [What you need](#1-what-you-need)
2. [Install Python](#2-install-python)
3. [Install Node.js](#3-install-nodejs)
4. [Install VS Code and its extensions](#4-install-vs-code-and-its-extensions)
5. [Create the virtual environment and install dependencies](#5-create-the-virtual-environment-and-install-dependencies)
6. [Place the datasets](#6-place-the-datasets)
7. [Run the website without training](#7-run-the-website-without-training)
8. [Run the pipeline](#8-run-the-pipeline)
9. [Run the backend](#9-run-the-backend)
10. [Verify the install](#10-verify-the-install)
11. [Common errors and fixes](#11-common-errors-and-fixes)

---

## 1. What you need

| Requirement | Version | Needed for |
|---|---|---|
| Python | 3.10, 3.11 or 3.12 | the ML pipeline and backend |
| Node.js | 18.17+ or 20 LTS | the Next.js website |
| Disk space | ~8 GB | datasets, PyTorch, node_modules |
| RAM | 8 GB minimum, 16 GB comfortable | facial training |
| GPU | optional | `--full` only; `--fast` is CPU-only by design |

Python **3.13 is not supported** — several pinned wheels (numba, lightgbm) have
no 3.13 build at these versions.

---

## 2. Install Python

### Windows

1. Download the **Windows installer (64-bit)** for Python 3.11 from
   <https://www.python.org/downloads/windows/>.
2. On the first screen of the installer, tick **"Add python.exe to PATH"**.
   This is the single most common cause of setup failure.
3. Click *Install Now*.
4. Open a **new** PowerShell window and check:

```powershell
python --version
```

Expected: `Python 3.11.x`.

> If Windows opens the Microsoft Store instead of printing a version, the
> "App execution aliases" for Python are intercepting the command. Go to
> *Settings → Apps → Advanced app settings → App execution aliases* and turn
> **off** both `python.exe` and `python3.exe` entries.

### macOS

Install [Homebrew](https://brew.sh) if you do not have it, then:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install python@3.11
python3.11 --version
```

Apple Silicon (M1–M4) is fully supported. Training uses the Metal (MPS) backend
automatically when it is available.

### Linux (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3-pip build-essential \
                    libsndfile1 ffmpeg
python3.11 --version
```

`libsndfile1` and `ffmpeg` are required by `soundfile` / `librosa` for reading
the wav files. On Fedora/RHEL: `sudo dnf install python3.11 libsndfile ffmpeg`.

---

## 3. Install Node.js

Only needed for the website (`web/`). Download the **20 LTS** installer from
<https://nodejs.org> and accept the defaults, or:

```bash
# macOS
brew install node@20

# Ubuntu / Debian
curl -fsSL https://deb.nodesource.com/setup_20.x | sudo -E bash -
sudo apt install -y nodejs
```

Verify:

```bash
node --version    # v20.x
npm --version     # 10.x
```

---

## 4. Install VS Code and its extensions

Download VS Code from <https://code.visualstudio.com>.

Open the project folder: **File → Open Folder →** select `multimodal-psych-ai`.

Install these extensions (Ctrl/Cmd+Shift+X, search by ID):

| Extension | ID | Why |
|---|---|---|
| Python | `ms-python.python` | interpreter selection, running scripts |
| Pylance | `ms-python.vscode-pylance` | type checking and IntelliSense |
| Jupyter | `ms-toolsai.jupyter` | runs `notebooks/01_EDA.ipynb` |
| ESLint | `dbaeumer.vscode-eslint` | website linting |
| Tailwind CSS IntelliSense | `bradlc.vscode-tailwindcss` | website class completion |
| YAML | `redhat.vscode-yaml` | `config.yaml` editing |

Or install them all from the integrated terminal:

```bash
code --install-extension ms-python.python
code --install-extension ms-python.vscode-pylance
code --install-extension ms-toolsai.jupyter
code --install-extension dbaeumer.vscode-eslint
code --install-extension bradlc.vscode-tailwindcss
code --install-extension redhat.vscode-yaml
```

Open the integrated terminal with **Ctrl+`** (backtick). Every command below is
run from there, at the repository root — the folder containing `config.yaml`.

---

## 5. Create the virtual environment and install dependencies

Run these **from the repository root**.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, allow local scripts for
your user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

then run the activation line again. (Command Prompt users:
`.\.venv\Scripts\activate.bat`.)

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Your prompt should now start with `(.venv)`.

### If you have an NVIDIA GPU

Install the CUDA build **instead of** `requirements.txt`:

```bash
nvidia-smi                                # confirm a driver is present
pip install -r requirements-gpu.txt
```

`requirements-gpu.txt` targets CUDA 12.1; the header comments explain the
one-line change for CUDA 11.8.

### Point VS Code at the environment

Press Ctrl/Cmd+Shift+P → **Python: Select Interpreter** → choose the one whose
path contains `.venv`. Without this, VS Code's Run button uses the system
Python and every import fails.

---

## 6. Place the datasets

Copy the three datasets into `data/raw/` following the layout in
[`data/raw/README.md`](data/raw/README.md):

```
data/raw/
├── numeric/mental_health_numeric.csv       4000 rows
├── speech/Actor_01 ... Actor_24/*.wav      1440 files
└── facial/0 ... 6/                         28,709 images
```

Check the layout before training — this takes two seconds and saves a lot of
confusion:

```bash
python scripts/01_preprocess.py --validate-only
```

It prints a per-modality report of what it found versus what it expected, and
exits non-zero if anything is wrong.

---

## 7. Run the website without training

The site ships with **placeholder artifacts** of the correct shape, so it runs
immediately — before any dataset is placed and before any model is trained.

```bash
cd web
npm install
npm run dev
```

Open <http://localhost:3000>. Numbers shown at this point come from the
placeholder JSONs and a "demo mode" badge is displayed. After a real training
run, `scripts/09_export_web_artifacts.py` overwrites them with the real ones —
no code change required.

---

## 8. Run the pipeline

From the repository root, with `(.venv)` active:

```bash
# CPU, reduced epochs, subsampled facial set — roughly 20 minutes.
# This is the recommended first run.
python run_all.py --fast
```

```bash
# Full training. Auto-detects CUDA; several hours on CPU.
python run_all.py --full
```

Each of the nine stages can also be run on its own, in this order. Every script
is idempotent — re-running one reuses cached intermediates instead of
recomputing them:

```bash
python scripts/01_preprocess.py
python scripts/02_train_numeric.py
python scripts/03_train_speech.py
python scripts/04_train_facial.py
python scripts/05_build_virtual_participants.py
python scripts/06_train_fusion.py
python scripts/07_evaluate_all.py
python scripts/08_explainability.py
python scripts/09_export_web_artifacts.py
```

Useful flags:

| Flag | Effect |
|---|---|
| `--fast` / `--full` | select the profile from `config.yaml` |
| `--force` | ignore caches and recompute from scratch |
| `--use-wav2vec2` | fine-tune `facebook/wav2vec2-base` for speech (needs a GPU; skipped with a warning on CPU) |
| `--device cpu\|cuda\|mps` | override auto-detection |
| `--validate-only` | (script 01) check `data/raw/` and exit |

Outputs land in `artifacts/` (models, metrics, figures) and are copied to
`web/public/artifacts/` by script 09. Refresh the browser to see the real
numbers.

---

## 9. Run the backend

The website's speech inference, fusion inference, Grad-CAM++ and audio saliency
need PyTorch, so they run in a small FastAPI service.

```bash
# from the repository root, with (.venv) active
uvicorn backend.main:app --reload --port 7860
```

Check it: <http://localhost:7860/health> should report which models loaded.

Tell the website where it lives — create `web/.env.local`:

```
NEXT_PUBLIC_BACKEND_URL=http://localhost:7860
```

If the backend is unreachable the site does not break: it falls back to
precomputed predictions from `sample_gallery.json` and shows a small
"demo mode" badge.

Deployment (Vercel for the site, Hugging Face Spaces for this backend) is
covered in [`DEPLOY.md`](DEPLOY.md).

---

## 10. Verify the install

```bash
python -c "import torch, lightgbm, librosa, shap, onnxruntime; print('imports OK')"
python -m src.config --profile fast --section seed
pytest -q
```

The middle command prints the resolved seed block and a config hash; if it
raises `ConfigError`, you are not in the repository root.

---

## 11. Common errors and fixes

**`ModuleNotFoundError: No module named 'src'`**
You are not in the repository root, or the venv is not active. `cd` to the
folder containing `config.yaml` and re-activate. Run scripts as
`python scripts/02_train_numeric.py`, not from inside `scripts/`.

**`ConfigError: Configuration file not found at .../config.yaml`**
Same cause. Every command runs from the repository root.

**PowerShell: `Activate.ps1 cannot be loaded because running scripts is disabled`**
`Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then
activate again.

**`pip install` fails building a wheel on Windows**
Install the **Microsoft C++ Build Tools** (Desktop development with C++
workload) from <https://visualstudio.microsoft.com/visual-cpp-build-tools/>,
reopen the terminal, retry.

**`OSError: sndfile library not found` / `NoBackendError` when loading wav files**
Linux: `sudo apt install -y libsndfile1 ffmpeg`. macOS: `brew install libsndfile
ffmpeg`. Windows: reinstall `soundfile` — `pip install --force-reinstall
soundfile==0.12.1`.

**`ImportError: numba needs NumPy 1.x` / numba–numpy conflict**
Something upgraded numpy past the pin. Fix:
`pip install "numpy==1.26.4" "numba==0.59.1" --force-reinstall`.

**`torch.cuda.is_available()` is `False` with an NVIDIA GPU**
You installed `requirements.txt` (CPU wheels). Reinstall with
`pip install -r requirements-gpu.txt --force-reinstall`.

**`RuntimeError: CUDA out of memory`**
Lower `facial.train.batch_size` (128 → 64 → 32) and `fusion.train.batch_size` in
`config.yaml`, or just use `--fast`.

**`DataError: data/raw/facial not found` (or the numeric/speech equivalents)**
The datasets are not in place. Re-read [`data/raw/README.md`](data/raw/README.md)
and run `python scripts/01_preprocess.py --validate-only`.

**Training is far slower than 20 minutes on `--fast`**
Check that `--fast` is actually being passed — the log header prints
`profile=fast`. Also lower `runtime.num_workers` to `0` on Windows, where
process-based data loading has high overhead.

**`npm run dev` fails with an engine or peer-dependency error**
Node must be 18.17+ (20 LTS recommended). `node --version` to check, then
`rm -rf node_modules package-lock.json && npm install`.

**Website shows "demo mode" after a successful training run**
The backend is not running (see §9) or `NEXT_PUBLIC_BACKEND_URL` is unset in
`web/.env.local`. Client-side ONNX pages (facial, numeric) still work without
it; speech and fusion need the backend.

**Port 3000 or 7860 already in use**
`npm run dev -- -p 3001` for the site;
`uvicorn backend.main:app --port 7861` for the backend (update
`NEXT_PUBLIC_BACKEND_URL` to match).

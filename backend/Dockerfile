# =============================================================================
# Inference backend — Hugging Face Spaces (Docker SDK) or any container host.
#
# Build and run locally:
#   docker build -f backend/Dockerfile -t psych-ai-backend .
#   docker run -p 7860:7860 psych-ai-backend
#
# Build context is the REPOSITORY ROOT, not backend/ — the service imports
# src/ and reads artifacts/, so both must be inside the image.
# =============================================================================

FROM python:3.11-slim

# libsndfile and ffmpeg are required by soundfile/librosa to decode wav uploads;
# libgl/libglib are required by opencv even in headless mode.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs as a non-root user with UID 1000 and expects the app
# to own its working directory. Creating the user explicitly makes the image
# behave identically on Spaces and on a plain Docker host.
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Dependencies first, so a code change does not invalidate the (slow) pip layer.
COPY --chown=appuser:appuser requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Application code and configuration.
COPY --chown=appuser:appuser config.yaml ./
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser backend/ ./backend/

# Trained artifacts. This directory must be populated before building — see
# backend/README.md. The service starts without it, but every /predict endpoint
# then returns 503 and /health explains which models are missing.
COPY --chown=appuser:appuser artifacts/models/ ./artifacts/models/
COPY --chown=appuser:appuser data/processed/numeric/ ./data/processed/numeric/
COPY --chown=appuser:appuser data/processed/speech/speech_preprocessor.json ./data/processed/speech/
COPY --chown=appuser:appuser data/processed/facial/ ./data/processed/facial/

USER appuser

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/appuser \
    TORCH_HOME=/home/appuser/.cache/torch \
    MPLCONFIGDIR=/home/appuser/.cache/matplotlib \
    OMP_NUM_THREADS=2

EXPOSE 7860

# Spaces polls the health endpoint; a failing check surfaces as a clear status
# in the Space UI instead of a silently dead container.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:7860/health',timeout=5).status==200 else 1)"

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]

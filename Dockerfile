# ─────────────────────────────────────────────────────────────
# NeuralForge — GPU-native Expert Knowledge Platform
# Base: RAPIDS (cuGraph + CUDA 12.5) on Python 3.12
# ─────────────────────────────────────────────────────────────
# A newer GPU may need a newer RAPIDS: set RAPIDS_IMAGE when building.
ARG RAPIDS_IMAGE=nvcr.io/nvidia/rapidsai/base:24.12-cuda12.5-py3.12
FROM ${RAPIDS_IMAGE}

WORKDIR /app

# The RAPIDS base runs as the unprivileged "rapids" user; apt needs root.
USER root

# System deps — ffmpeg for media ingestion
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Python deps — separate layer for caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY . .

# Create runtime directories and hand the app back to the unprivileged user
RUN mkdir -p data/logs data/graph && chown -R rapids:conda /app
USER rapids

# NeMo Guardrails otherwise reports usage to NVIDIA.
ENV NEMO_GUARDRAILS_NO_USAGE_STATS=1

EXPOSE 8090

# Health check against the API root
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import httpx; httpx.get('http://localhost:8090/health').raise_for_status()" || exit 1

# One worker: the graph store and scheduler live in process memory, so extra
# workers would overwrite each other's graph files and repeat every job.
CMD ["uvicorn", "forge.api.main:app", "--host", "0.0.0.0", "--port", "8090", "--workers", "1"]

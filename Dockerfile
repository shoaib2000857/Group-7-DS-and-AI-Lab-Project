# syntax=docker/dockerfile:1.7
# TerraWatch — Auto-Hardware Detecting Production Container
# IIT Madras BS DSAI Lab (BSDA4001) — Group 7
#
# Supported TORCH_BACKEND build arguments:
#   cpu      (default) : Universal x86_64/ARM64 CPU PyTorch + OpenCV + FastAPI
#   cu124              : NVIDIA CUDA 12.4 PyTorch + Triton fused selective-scan kernel
#   xpu                : Intel Arc GPU (PyTorch XPU backend)
#   openvino           : Intel Arc GPU / Core Ultra NPU (OpenVINO runtime + PyTorch CPU)
#   replay             : Ultra-lean evidence-replay / OpenCV mode (no PyTorch wheel)
#
# Example builds:
#   docker build -t terrawatch:cpu .
#   docker build --build-arg TORCH_BACKEND=cu124 -t terrawatch:cuda .
#   docker build --build-arg TORCH_BACKEND=openvino -t terrawatch:intel .

ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim AS base

ARG TORCH_BACKEND=cpu

LABEL org.opencontainers.image.title="TerraWatch" \
      org.opencontainers.image.description="Grounded satellite image change detection, captioning, and hybrid verification service" \
      org.opencontainers.image.authors="IIT Madras BS DSAI Lab Group 7" \
      org.opencontainers.image.licenses="MIT" \
      terrawatch.torch_backend="${TORCH_BACKEND}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TERRAWATCH_DEVICE=auto \
    TERRAWATCH_MODE=auto \
    TERRAWATCH_CHECKPOINTS_DIR=/app/models/checkpoints \
    TERRAWATCH_DB_PATH=/app/outputs/logs/workbench_audit.sqlite3 \
    TERRAWATCH_AUTO_DOWNLOAD=false \
    TERRAWATCH_ENABLE_VLM=false \
    TERRAWATCH_PORT=8000 \
    PORT=8000 \
    PYTHONPATH=/app

WORKDIR /app

# Minimal OS libraries for OpenCV headless, Pillow, and hardware probing
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install core Python dependencies first for optimal Docker layer caching
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/requirements.txt \
    && pip install "fastapi>=0.115,<1" "uvicorn[standard]>=0.30,<1" "python-multipart>=0.0.9" "opencv-python-headless>=4.10,<6" "gdown>=5.1,<6"

# Install hardware-specific ML runtime according to TORCH_BACKEND
RUN set -eux; \
    case "${TORCH_BACKEND}" in \
      cpu) \
        pip install --index-url https://download.pytorch.org/whl/cpu \
            torch torchvision \
        && pip install einops; \
        ;; \
      cu124) \
        pip install --index-url https://download.pytorch.org/whl/cu124 \
            torch torchvision \
        && pip install einops; \
        ;; \
      xpu) \
        pip install --index-url https://download.pytorch.org/whl/xpu \
            torch torchvision \
        && pip install einops; \
        ;; \
      openvino) \
        pip install --index-url https://download.pytorch.org/whl/cpu \
            torch torchvision \
        && pip install einops "openvino>=2024.4"; \
        ;; \
      replay|none) \
        echo "Skipping PyTorch installation (lightweight evidence-replay / OpenCV runtime)"; \
        ;; \
      *) \
        echo "Unsupported TORCH_BACKEND='${TORCH_BACKEND}'. Use cpu|cu124|xpu|openvino|replay." >&2; \
        exit 1; \
        ;; \
    esac

# Copy application source, API, UI, configs, scripts, and bundled held-out Test samples
COPY src/ /app/src/
COPY api/ /app/api/
COPY app/ /app/app/
COPY configs/ /app/configs/
COPY scripts/ /app/scripts/
COPY data/samples/ /app/data/samples/
COPY deployment/docker-entrypoint.sh /app/deployment/docker-entrypoint.sh

# Normalize line endings (supports Windows git checkouts) and create runtime directories
RUN sed -i 's/\r$//' /app/deployment/docker-entrypoint.sh \
    && chmod +x /app/deployment/docker-entrypoint.sh \
    && mkdir -p /app/models/checkpoints /app/outputs/logs /app/outputs/predictions

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=4)"

ENTRYPOINT ["/app/deployment/docker-entrypoint.sh"]

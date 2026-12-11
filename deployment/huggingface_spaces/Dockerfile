# syntax=docker/dockerfile:1.7
# TerraWatch — Hugging Face Spaces Docker Container
# Conforms to Hugging Face Spaces Docker requirements:
#   - Non-root user with UID 1000
#   - Listens on port 7860 (app_port: 7860 in README.md frontmatter)
#   - Writable /tmp for ephemeral SQLite audit database
#
# Build check from repository root:
#   docker build -f deployment/huggingface_spaces/Dockerfile -t terrawatch-hf .

FROM python:3.11-slim

ARG INSTALL_TORCH_CPU=false

LABEL org.opencontainers.image.title="TerraWatch Hugging Face Spaces" \
      org.opencontainers.image.description="Grounded satellite change detection, captioning, and verification workbench" \
      org.opencontainers.image.authors="IIT Madras BS DSAI Lab Group 7" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860 \
    TERRAWATCH_PORT=7860 \
    TERRAWATCH_DEVICE=auto \
    TERRAWATCH_MODE=auto \
    TERRAWATCH_CHECKPOINTS_DIR=/home/user/app/models/checkpoints \
    TERRAWATCH_DB_PATH=/tmp/terrawatch_audit.sqlite3 \
    TERRAWATCH_AUTO_DOWNLOAD=false \
    TERRAWATCH_ENABLE_VLM=false \
    HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PYTHONPATH=/home/user/app

# System runtime libraries for OpenCV headless and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create mandatory non-root Hugging Face Spaces user (uid 1000)
RUN useradd -m -u 1000 user

WORKDIR /home/user/app

# Install Python serving dependencies
RUN pip install --upgrade pip \
    && pip install \
        "fastapi>=0.115,<1" \
        "uvicorn[standard]>=0.30,<1" \
        "python-multipart>=0.0.9" \
        "pydantic>=2.7,<3" \
        "numpy>=1.26,<3" \
        "Pillow>=10.0,<13" \
        "opencv-python-headless>=4.10,<6" \
        "PyYAML>=6.0,<7" \
        "requests>=2.31,<3" \
        "gdown>=5.1,<6" \
    && if [ "${INSTALL_TORCH_CPU}" = "true" ]; then \
         pip install --index-url https://download.pytorch.org/whl/cpu \
             torch torchvision \
         && pip install einops; \
       fi

# Copy application code, static UI, configs, checkpoint scripts, and bundled held-out samples
COPY --chown=user:user src/ /home/user/app/src/
COPY --chown=user:user api/ /home/user/app/api/
COPY --chown=user:user app/ /home/user/app/app/
COPY --chown=user:user configs/ /home/user/app/configs/
COPY --chown=user:user scripts/ /home/user/app/scripts/
COPY --chown=user:user data/samples/ /home/user/app/data/samples/
COPY --chown=user:user deployment/huggingface_spaces/app.py /home/user/app/app.py

RUN mkdir -p /home/user/app/models/checkpoints /home/user/app/outputs/logs \
    && chown -R user:user /home/user/app

USER user

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/health', timeout=4)"

CMD ["python", "app.py"]

#!/usr/bin/env bash
set -euo pipefail

# TerraWatch Container Startup Entrypoint
# 1. Detects host compute accelerators (NVIDIA CUDA, Intel Arc GPU / NPU via XPU or OpenVINO,
#    Apple/ARM64, or universal CPU / Replay fallback) unless explicitly overridden.
# 2. Optionally downloads frozen SHA-256 verified checkpoints when TERRAWATCH_AUTO_DOWNLOAD=true.
# 3. Launches the FastAPI + Geospatial Workbench server via uvicorn (or executes custom CMD args).

log() {
    printf '[terrawatch-entrypoint] %s\n' "$*"
}

PORT_VALUE="${PORT:-${TERRAWATCH_PORT:-8000}}"
export PORT="${PORT_VALUE}"
export TERRAWATCH_PORT="${PORT_VALUE}"
export TERRAWATCH_CHECKPOINTS_DIR="${TERRAWATCH_CHECKPOINTS_DIR:-/app/models/checkpoints}"
export TERRAWATCH_DB_PATH="${TERRAWATCH_DB_PATH:-/app/outputs/logs/workbench_audit.sqlite3}"

mkdir -p "${TERRAWATCH_CHECKPOINTS_DIR}"
mkdir -p "$(dirname "${TERRAWATCH_DB_PATH}")"

detect_device() {
    local requested="${TERRAWATCH_DEVICE:-auto}"
    if [[ "${requested}" != "auto" && -n "${requested}" ]]; then
        printf '%s' "${requested}"
        return 0
    fi

    # 1. NVIDIA CUDA probe (driver + PyTorch CUDA runtime)
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >/dev/null 2>&1; then
            printf 'cuda'
            return 0
        fi
    fi

    # 2. Intel Arc GPU / Core Ultra NPU probe (/dev/dri or /dev/accel + XPU / OpenVINO)
    if ls /dev/dri/renderD* >/dev/null 2>&1 || ls /dev/accel/accel* >/dev/null 2>&1; then
        if python -c "import torch, sys; sys.exit(0 if hasattr(torch, 'xpu') and torch.xpu.is_available() else 1)" >/dev/null 2>&1; then
            printf 'xpu'
            return 0
        fi
        if python -c "from openvino import Core; import sys; devs = Core().available_devices; sys.exit(0 if any(d.startswith(('GPU', 'NPU')) for d in devs) else 1)" >/dev/null 2>&1; then
            printf 'openvino'
            return 0
        fi
    fi

    # 3. Apple Silicon MPS (if running natively on macOS) or ARM64 detection
    if python -c "import torch, sys; sys.exit(0 if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available() else 1)" >/dev/null 2>&1; then
        printf 'mps'
        return 0
    fi

    # 4. PyTorch CPU vs lightweight OpenCV evidence-replay fallback
    if python -c "import torch" >/dev/null 2>&1; then
        printf 'cpu'
        return 0
    fi

    printf 'replay'
}

DETECTED_DEVICE="$(detect_device)"
export TERRAWATCH_DEVICE="${DETECTED_DEVICE}"
ARCH="$(uname -m 2>/dev/null || echo unknown)"
log "Host architecture: ${ARCH} | Selected TERRAWATCH_DEVICE=${TERRAWATCH_DEVICE}"

# Optional automatic pretrained checkpoint download with SHA-256 verification
AUTO_DL="$(printf '%s' "${TERRAWATCH_AUTO_DOWNLOAD:-false}" | tr '[:upper:]' '[:lower:]')"
if [[ "${AUTO_DL}" == "true" || "${AUTO_DL}" == "1" || "${AUTO_DL}" == "yes" ]]; then
    if [[ -f "/app/scripts/download_checkpoints.py" ]]; then
        log "TERRAWATCH_AUTO_DOWNLOAD enabled — syncing selected checkpoints (D03_bit_lr3e4 + C06_rscama_frozen_clip)..."
        python /app/scripts/download_checkpoints.py \
            --selected-only \
            --out-dir "${TERRAWATCH_CHECKPOINTS_DIR}"
    else
        log "WARNING: scripts/download_checkpoints.py not found; continuing in bundled sample mode."
    fi
fi

# Allow running arbitrary one-off commands (e.g., reproduce_all.py or pytest)
if [[ "$#" -gt 0 ]]; then
    exec "$@"
fi

log "Starting TerraWatch FastAPI + Mission-Control Workbench on 0.0.0.0:${PORT_VALUE}"
exec uvicorn api.main:app --host 0.0.0.0 --port "${PORT_VALUE}"

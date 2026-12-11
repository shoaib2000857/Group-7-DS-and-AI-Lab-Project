#!/usr/bin/env bash
set -euo pipefail

# TerraWatch — GCP Cloud Run Serverless Deployment Script (Bash / Cloud Shell)
# IIT Madras BS DSAI Lab (BSDA4001) — Group 7
#
# Guardrails & Modes:
#   - Scale-to-zero (`--min-instances=0 --cpu-throttling`) => $0.00 idle compute.
#   - Hard burst cap (`MAX_INSTANCES=1` default) => prevents runaway billing.
#   - INSTALL_LIVE_NEURAL=true (default): 4 vCPU / 8 GiB + read-only GCS FUSE mount
#     for full live D03 BIT-ResNet18 + C06 RSCaMa neural inference on CPU.
#   - INSTALL_LIVE_NEURAL=false: 2 vCPU / 2 GiB lean Sample-Replay + OpenCV mode.
#   - SKIP_BUILD=true: fast ~20s resume reusing existing Artifact Registry image.
#
# Examples:
#   # Full live neural build + deploy
#   PROJECT_ID=terrawatch-iitm-g7 REGION=asia-south1 bash deployment/cloudrun/deploy.sh
#
#   # Fast 20s resume after pausing (no rebuild)
#   PROJECT_ID=terrawatch-iitm-g7 REGION=asia-south1 SKIP_BUILD=true bash deployment/cloudrun/deploy.sh
#
#   # Lean Sample-Replay deploy (no GCS bucket needed)
#   PROJECT_ID=terrawatch-iitm-g7 REGION=asia-south1 INSTALL_LIVE_NEURAL=false bash deployment/cloudrun/deploy.sh

PROJECT_ID="${PROJECT_ID:-}"
REGION="${REGION:-asia-south1}"
SERVICE_NAME="${SERVICE_NAME:-terrawatch}"
AR_REPO="${AR_REPO:-terrawatch}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
WEIGHTS_BUCKET="${WEIGHTS_BUCKET:-${PROJECT_ID}-weights}"
MAX_INSTANCES="${MAX_INSTANCES:-1}"
INSTALL_LIVE_NEURAL="${INSTALL_LIVE_NEURAL:-true}"
SKIP_BUILD="${SKIP_BUILD:-false}"

if [[ -z "${PROJECT_ID}" ]]; then
    echo "ERROR: PROJECT_ID is required. Example:" >&2
    echo "  PROJECT_ID=terrawatch-iitm-g7 REGION=asia-south1 bash deployment/cloudrun/deploy.sh" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${SERVICE_NAME}:${IMAGE_TAG}"

echo "==> Configuring GCP project (${PROJECT_ID}) and required APIs"
gcloud config set project "${PROJECT_ID}" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --quiet

if [[ "${SKIP_BUILD}" != "true" ]]; then
    if ! gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" >/dev/null 2>&1; then
        gcloud artifacts repositories create "${AR_REPO}" \
            --repository-format=docker \
            --location="${REGION}" \
            --description="TerraWatch Cloud Run container images"
    fi

    STAGE_DIR="$(mktemp -d /tmp/terrawatch-gcp-build-XXXXXX)"
    trap 'rm -rf "${STAGE_DIR}"' EXIT

    echo "==> Staging lean ~6.7 MiB Cloud Build context in ${STAGE_DIR}"
    python3 - "${REPO_ROOT}" "${STAGE_DIR}" <<'PY'
import pathlib, shutil, sys
repo, stage = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
def _ign(_d, names):
    return [n for n in names if n in {"__pycache__", ".pytest_cache", ".DS_Store", ".git"} or n.endswith((".pyc", ".pyo", ".sqlite3"))]
for rel in ("src", "api", "app", "configs"):
    shutil.copytree(repo / rel, stage / rel, ignore=_ign)
(stage / "scripts").mkdir(parents=True, exist_ok=True)
shutil.copy2(repo / "scripts" / "download_checkpoints.py", stage / "scripts" / "download_checkpoints.py")
shutil.copy2(repo / "scripts" / "train_captioner_full.py", stage / "scripts" / "train_captioner_full.py")
shutil.copytree(repo / "data" / "samples", stage / "data" / "samples", ignore=_ign)
shutil.copy2(repo / "deployment" / "cloudrun" / "Dockerfile.cloudrun", stage / "Dockerfile")
files = [p for p in stage.rglob("*") if p.is_file()]
print(f"Staged {len(files)} files ({sum(p.stat().st_size for p in files)/1048576:.2f} MiB)")
PY

    cat > "${STAGE_DIR}/cloudbuild.yaml" <<EOF
steps:
  - name: "gcr.io/cloud-builders/docker"
    args:
      - "build"
      - "--build-arg"
      - "INSTALL_LIVE_NEURAL=${INSTALL_LIVE_NEURAL}"
      - "-t"
      - "${IMAGE_URI}"
      - "."
images:
  - "${IMAGE_URI}"
EOF

    echo "==> Submitting Cloud Build: ${IMAGE_URI} (INSTALL_LIVE_NEURAL=${INSTALL_LIVE_NEURAL})"
    gcloud builds submit "${STAGE_DIR}" \
        --region="${REGION}" \
        --config="${STAGE_DIR}/cloudbuild.yaml" \
        --timeout=1200s
fi

if [[ "${INSTALL_LIVE_NEURAL}" == "true" ]]; then
    echo "==> Deploying ${SERVICE_NAME} in FULL LIVE NEURAL mode (4 vCPU / 8 GiB, min=0, max=${MAX_INSTANCES}, GCS FUSE=${WEIGHTS_BUCKET})"
    gcloud run deploy "${SERVICE_NAME}" \
        --image="${IMAGE_URI}" \
        --project="${PROJECT_ID}" \
        --region="${REGION}" \
        --platform=managed \
        --allow-unauthenticated \
        --port=8080 \
        --cpu=4 \
        --memory=8Gi \
        --concurrency=10 \
        --timeout=120 \
        --min-instances=0 \
        --max-instances="${MAX_INSTANCES}" \
        --cpu-throttling \
        --cpu-boost \
        --execution-environment=gen2 \
        --add-volume="name=weights,type=cloud-storage,bucket=${WEIGHTS_BUCKET},readonly=true" \
        --add-volume-mount="volume=weights,mount-path=/mnt/checkpoints" \
        --set-env-vars="TERRAWATCH_DEVICE=cpu,TERRAWATCH_MODE=auto,TERRAWATCH_CHECKPOINTS_DIR=/mnt/checkpoints,TERRAWATCH_BIT_SRC=/app/vendor/BIT_CD,TERRAWATCH_RSCAMA_SRC=/app/vendor/RSCaMa,TERRAWATCH_DB_PATH=/tmp/terrawatch_audit.sqlite3,TERRAWATCH_AUTO_DOWNLOAD=false,TERRAWATCH_ENABLE_VLM=false,OMP_NUM_THREADS=4"
else
    echo "==> Deploying ${SERVICE_NAME} in LEAN SAMPLE-REPLAY mode (2 vCPU / 2 GiB, min=0, max=${MAX_INSTANCES})"
    gcloud run deploy "${SERVICE_NAME}" \
        --image="${IMAGE_URI}" \
        --project="${PROJECT_ID}" \
        --region="${REGION}" \
        --platform=managed \
        --allow-unauthenticated \
        --port=8080 \
        --cpu=2 \
        --memory=2Gi \
        --concurrency=20 \
        --timeout=60 \
        --min-instances=0 \
        --max-instances="${MAX_INSTANCES}" \
        --cpu-throttling \
        --cpu-boost \
        --execution-environment=gen2 \
        --set-env-vars="TERRAWATCH_DEVICE=auto,TERRAWATCH_MODE=auto,TERRAWATCH_DB_PATH=/tmp/terrawatch_audit.sqlite3,TERRAWATCH_AUTO_DOWNLOAD=false,TERRAWATCH_ENABLE_VLM=false"
fi

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" --project="${PROJECT_ID}" --region="${REGION}" --format='value(status.url)')"
echo ""
echo "==> TerraWatch deployed successfully!"
echo "    Workbench UI : ${SERVICE_URL}/"
echo "    Benchmarks   : ${SERVICE_URL}/analytics/"
echo "    Provenance   : ${SERVICE_URL}/provenance/"
echo "    Status JSON  : ${SERVICE_URL}/status"
echo "    OpenAPI Docs : ${SERVICE_URL}/docs"
echo ""
echo "Pause/delete service when not in use:"
echo "    gcloud run services delete ${SERVICE_NAME} --region=${REGION} --project=${PROJECT_ID}"

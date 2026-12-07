#!/usr/bin/env bash
set -euo pipefail

# TerraWatch — GCP Cloud Run Serverless Deployment Script (Bash)
# IIT Madras BS DSAI Lab (BSDA4001) — Group 7
#
# Free-Tier / Ultra-Low-Cost Notes:
#   - GCP Cloud Run Always Free tier includes: 2,000,000 requests/month,
#     180,000 vCPU-seconds, and 360,000 GiB-seconds (in eligible Tier 1 regions).
#   - `--min-instances=0 --cpu-throttling` ensures scale-to-zero ($0.00 when idle).
#   - `--max-instances=2` strictly caps worst-case burst spend.
#   - Set a GCP Billing Budget alert (e.g., $1-$5) before exposing a public URL.
#
# Usage:
#   PROJECT_ID=my-gcp-project REGION=us-central1 SERVICE_NAME=terrawatch \
#     bash deployment/cloudrun/deploy.sh

PROJECT_ID="${PROJECT_ID:-}"
REGION="${REGION:-us-central1}"
SERVICE_NAME="${SERVICE_NAME:-terrawatch}"
AR_REPO="${AR_REPO:-terrawatch}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
INSTALL_TORCH_CPU="${INSTALL_TORCH_CPU:-false}"

if [[ -z "${PROJECT_ID}" ]]; then
    echo "ERROR: PROJECT_ID is required. Example:" >&2
    echo "  PROJECT_ID=my-gcp-project REGION=us-central1 SERVICE_NAME=terrawatch bash deployment/cloudrun/deploy.sh" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${AR_REPO}/${SERVICE_NAME}:${IMAGE_TAG}"

echo "==> Configuring GCP project (${PROJECT_ID}) and Artifact Registry (${REGION}/${AR_REPO})"
gcloud config set project "${PROJECT_ID}" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --quiet

if ! gcloud artifacts repositories describe "${AR_REPO}" --location="${REGION}" >/dev/null 2>&1; then
    gcloud artifacts repositories create "${AR_REPO}" \
        --repository-format=docker \
        --location="${REGION}" \
        --description="TerraWatch container images"
fi

# Generate temporary Cloud Build config so deployment/cloudrun/Dockerfile.cloudrun builds cleanly
CLOUDBUILD_CFG="$(mktemp /tmp/terrawatch-cloudbuild-XXXXXX.yaml)"
trap 'rm -f "${CLOUDBUILD_CFG}"' EXIT

cat > "${CLOUDBUILD_CFG}" <<EOF
steps:
  - name: "gcr.io/cloud-builders/docker"
    args:
      - "build"
      - "-f"
      - "deployment/cloudrun/Dockerfile.cloudrun"
      - "--build-arg"
      - "INSTALL_TORCH_CPU=${INSTALL_TORCH_CPU}"
      - "-t"
      - "${IMAGE_URI}"
      - "."
images:
  - "${IMAGE_URI}"
EOF

echo "==> Submitting container build to Cloud Build: ${IMAGE_URI}"
gcloud builds submit "${REPO_ROOT}" \
    --region="${REGION}" \
    --config="${CLOUDBUILD_CFG}"

echo "==> Deploying ${SERVICE_NAME} to Cloud Run (scale-to-zero, max-instances=2, cpu-throttling)"
gcloud run deploy "${SERVICE_NAME}" \
    --image="${IMAGE_URI}" \
    --region="${REGION}" \
    --platform=managed \
    --allow-unauthenticated \
    --port=8080 \
    --cpu=2 \
    --memory=2Gi \
    --concurrency=20 \
    --timeout=60 \
    --min-instances=0 \
    --max-instances=2 \
    --cpu-throttling \
    --cpu-boost \
    --set-env-vars="TERRAWATCH_DEVICE=auto,TERRAWATCH_MODE=auto,TERRAWATCH_CHECKPOINTS_DIR=/mnt/checkpoints,TERRAWATCH_DB_PATH=/tmp/terrawatch_audit.sqlite3,TERRAWATCH_ENABLE_VLM=false"

SERVICE_URL="$(gcloud run services describe "${SERVICE_NAME}" --region="${REGION}" --format='value(status.url)')"
echo ""
echo "==> TerraWatch deployed successfully!"
echo "    Workbench UI : ${SERVICE_URL}/"
echo "    Health Check : ${SERVICE_URL}/health"
echo "    OpenAPI Docs : ${SERVICE_URL}/docs"

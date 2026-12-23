# TerraWatch Deployment Guide

**IIT Madras BS in Data Science & Applications — DSAI Lab (BSDA4001), Group 7**  
*Priyanshu Agarwal · Sarthak Saini · Sujal Raj Pradhan · Shoaib Sadiq Salehmohamed*

TerraWatch ships with **five production-ready deployment packages** built around a single FastAPI service (`api.main:app`), automatic cross-hardware acceleration (`src/inference/hardware.py`), bundled held-out LEVIR-MCI Test samples (`data/samples/`), and SHA-256 verified pretrained checkpoints (`configs/model_registry.json`).

---

## Deployment Target Comparison

| Target | Primary Package Files | Default Port | Accelerator Support | Typical Cold Start / Per-Pair Latency | Footprint (Image / RAM) | Hosting Cost & Constraints |
|---|---|---|---|---|---|---|
| **1. Local Python** | `api/main.py`, `app/`, `scripts/download_checkpoints.py` | `8000` | Auto-detects **CUDA** (+ Triton), **Apple MPS**, **Intel XPU / OpenVINO**, **CPU**, or **Replay** | `<2 s` boot · `31 ms` (CUDA) / `~1.8 s` (CPU) / `<100 ms` (Replay) | `~0.5–3.5 GB` venv · `1–4 GB` RAM | **$0** (local workstation). Requires Python `3.10–3.12`. Full GPU/NPU access without container passthrough overhead. |
| **2. Docker Auto-Hardware** | `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `deployment/docker-entrypoint.sh` | `8000` | Multi-backend builds (`TORCH_BACKEND=cpu\|cu124\|xpu\|openvino\|replay`) + startup auto-detection | `3–5 s` boot · `35 ms` (CUDA) / `~1.9 s` (CPU) | `~1.1 GB` (CPU) / `~4.8 GB` (CUDA) / `~1.8 GB` (OpenVINO) | **$0** self-hosted. NVIDIA profile requires NVIDIA Container Toolkit; Intel profile requires Linux/WSL2 `/dev/dri` passthrough. |
| **3. GCP Cloud Run Serverless (CPU & GPU L4)** | `deployment/cloudrun/Dockerfile.cloudrun`, `Dockerfile.cloudrun.gpu`, `deploy.ps1`, `deploy-gpu.ps1`, `schedule-autokill.ps1` | `8080` (`$PORT`) | **CPU Live Neural (`D03+C06`, `1.09 s`)** OR **NVIDIA L4 24 GiB GPU (`D03+C06+Triton+Qwen3-VL-4B`)** via GCS FUSE | `~1.09 s` (CPU) · `~35 ms` D03+C06 / `~250 ms` VLM escalation (L4 GPU) | `4 vCPU / 8 GiB` (CPU) or `1× L4 / 4 vCPU / 16 GiB` (GPU) | CPU: **Always Free compute eligible** (`$0` idle). L4 GPU (`--no-gpu-zonal-redundancy`): `~$1.07/hr` active (`min=0, max=1`), armed with **22:30 IST Cloud Scheduler + Windows auto-kill** + `₹500` budget alert. |
| **4. Hugging Face Spaces (Gradio ZeroGPU)** | `deployment/huggingface_spaces/gradio_app.py`, `requirements.txt`, `README.md`, `push_space.py` | `7860` (`$PORT`) | **ZeroGPU (`zero-a10g`, dynamic NVIDIA H200/A10G)** via `@spaces.GPU` — live `D03` + pruned `C06` (`757 MiB`) + `Qwen3-VL-4B` | Instant ZeroGPU allocation (`~35 ms` D03+C06 + live `Qwen3-VL-4B`) | Pulls weights from `ShoaibSSM/terrawatch-checkpoints` | Included with **HF PRO** (`$0` extra per request). Scale-to-zero dynamic GPU allocation. |
| **5. Colab / Kaggle GPU Notebook** | `notebooks/TerraWatch_M6_Live_Demo.ipynb` | `8000` (iframe / tunnel) | Free cloud **NVIDIA T4 GPU** (16 GB VRAM) + CUDA PyTorch | `~60 s` setup · `~40 ms` live inference | `~1.7 GB` checkpoints (`D03` + `C06`) | **Free** T4 quota (session timeout ~4–12 h, non-persistent disk). Ideal fallback for reviewers without a local GPU. |

---

## 1. Local Python Deployment

Runs directly on Windows, macOS, or Linux with automatic hardware detection (`CUDA` → `MPS` → `Intel XPU / OpenVINO` → `CPU` → `Replay`).

```bash
# 1. Create and activate a Python 3.11 virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Install serving and pipeline dependencies
pip install -r requirements.txt

# 3. (Optional) Download SHA-256 verified pretrained weights (D03 detector + C06 captioner)
python scripts/download_checkpoints.py --selected-only

# 4. Launch the FastAPI service + Mission-Control Geospatial Workbench
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Open **`http://localhost:8000/`** for the interactive Workbench UI and **`http://localhost:8000/docs`** for OpenAPI Swagger documentation.

> **Zero-Download Quickstart:** Even without running Step 3, TerraWatch automatically boots in Sample-Replay + live OpenCV Stage C/D mode using the 8 authentic held-out LEVIR-MCI Test pairs bundled in `data/samples/`.

---

## 2. Docker Auto-Hardware Deployment

The root `Dockerfile` accepts `ARG TORCH_BACKEND` (`cpu`, `cu124`, `xpu`, `openvino`, or `replay`), and `deployment/docker-entrypoint.sh` probes the container at startup to set `TERRAWATCH_DEVICE` automatically.

### Using Docker Compose Profiles

```bash
# Universal CPU profile (works on Windows, macOS, and Linux)
docker compose --profile cpu up --build

# NVIDIA GPU profile (CUDA 12.4 + Triton fused selective-scan kernel)
docker compose --profile cuda up --build

# Intel Arc GPU / Core Ultra NPU profile (OpenVINO runtime + /dev/dri passthrough)
docker compose --profile intel up --build
```

To automatically download and SHA-256 verify `D03_bit_lr3e4` and `C06_rscama_frozen_clip` into the persistent `terrawatch_checkpoints` volume on first container startup:

```bash
TERRAWATCH_AUTO_DOWNLOAD=true docker compose --profile cpu up --build
```

### Direct Docker CLI Build & Run

```bash
# Build for a specific hardware target
docker build --build-arg TORCH_BACKEND=cpu -t terrawatch:cpu .
docker build --build-arg TORCH_BACKEND=cu124 -t terrawatch:cuda .
docker build --build-arg TORCH_BACKEND=openvino -t terrawatch:intel .

# Run (auto-detects device and exposes port 8000)
docker run --rm -p 8000:8000 -e TERRAWATCH_DEVICE=auto terrawatch:cpu

# Run offline reproducibility verification inside the container
docker run --rm terrawatch:cpu python scripts/reproduce_all.py --offline-sample
```

---

## 3. GCP Cloud Run Serverless Package (Verified Full Live Neural `D03` + `C06`)

Designed and verified on **Google Cloud Run (`asia-south1`, Gen2)** running the full live neural pipeline (**Stage A `D03_bit_lr3e4` BIT-ResNet18** + **Stage B `C06_rscama_frozen_clip` RSCaMa** + **Stage C OpenCV Witness** + **Stage D Calibrated Mask-First Hybrid**, excluding GPU-only `Qwen3-VL-4B`) with strict anti-bill-shock guardrails (`minScale: 0`, `maxScale: 1`, `--cpu-throttling`, and a `500 INR/month` billing budget alert).

**Measured Live Cloud Run Latency (`4 vCPU / 8 GiB`, warm custom PNG upload + `blur_r1.0`):**
- Stage A (`D03_bit_lr3e4` live neural): **`209.7 ms`**
- Stage B (`C06_rscama_frozen_clip` live neural): **`787.6 ms`**
- End-to-End Total (including Stage C crops + Stage D verification): **`1.09 s`**

### Key Files
- `deployment/cloudrun/Dockerfile.cloudrun` — Multi-mode production image (`INSTALL_LIVE_NEURAL=true` default installs pinned CPU PyTorch `2.8.0`, `transformers==4.39.3`, `BIT_CD`, `RSCaMa`, `CLIP`, pre-caches ResNet18 + CLIP ViT-B/32, and passes build-time smoke tests for both models; `INSTALL_LIVE_NEURAL=false` builds an ultra-lean `<3 s` Sample-Replay image).
- `deployment/cloudrun/service.yaml` — Knative Serving v1 / Cloud Run manifest (`minScale: 0`, `maxScale: 1`, `4 vCPU / 8 GiB`, read-only GCS FUSE checkpoint mount at `/mnt/checkpoints`, `/health` probes).
- `deployment/cloudrun/deploy.ps1` (Windows PowerShell) and `deployment/cloudrun/deploy.sh` (Linux / macOS / Cloud Shell) — Parameterized staging, Cloud Build, and Cloud Run deployment scripts with `-SkipBuild` / `SKIP_BUILD=true` for 20-second resume.

### Step-by-Step GCP Setup (One-Time Project, GCS Weights & Budget Alert)

```bash
# Set your project, region, and billing account ID
PROJECT_ID="terrawatch-iitm-g7"
REGION="asia-south1"
BILLING_ID="<YOUR_GCP_BILLING_ACCOUNT_ID>"
BUCKET="gs://${PROJECT_ID}-weights"

# 1. Authenticate & create an isolated project (easy to inspect or delete after grading)
gcloud auth login
gcloud projects create "${PROJECT_ID}" --name="TerraWatch IITM Group 7"
gcloud config set project "${PROJECT_ID}"
gcloud billing projects link "${PROJECT_ID}" --billing-account="${BILLING_ID}"

# 2. Enable only the minimal required APIs
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  billingbudgets.googleapis.com \
  --project="${PROJECT_ID}"

# 3. Create a hard 500 INR/month billing budget alert (emails at 50%, 90%, 100%)
PROJECT_NUM="$(gcloud projects describe "${PROJECT_ID}" --format='value(projectNumber)')"
gcloud billing budgets create \
  --billing-account="${BILLING_ID}" \
  --display-name="TerraWatch Hard Alert 500 INR" \
  --budget-amount="500INR" \
  --filter-projects="projects/${PROJECT_NUM}" \
  --threshold-rule=percent=0.5 \
  --threshold-rule=percent=0.9 \
  --threshold-rule=percent=1.0

# 4. Create private same-region GCS bucket & upload SHA-256 verified D03 + C06 weights
#    (Download locally first if needed: python scripts/download_checkpoints.py --selected-only)
gcloud storage buckets create "${BUCKET}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --uniform-bucket-level-access \
  --public-access-prevention

gcloud storage buckets add-iam-policy-binding "${BUCKET}" \
  --member="serviceAccount:${PROJECT_NUM}-compute@developer.gserviceaccount.com" \
  --role="roles/storage.objectViewer" \
  --project="${PROJECT_ID}"

gcloud storage cp models/checkpoints/detector/D03_bit_lr3e4/best.pt \
  "${BUCKET}/detector/D03_bit_lr3e4/best.pt"
gcloud storage cp models/checkpoints/captioner/C06_rscama_frozen_clip/best.pth \
  "${BUCKET}/captioner/C06_rscama_frozen_clip/best.pth"
```

### Build & Deploy Commands

**Windows PowerShell (Full Live Neural `D03` + `C06`):**
```powershell
.\deployment\cloudrun\deploy.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1"
```

**Linux / macOS / Cloud Shell (Full Live Neural `D03` + `C06`):**
```bash
PROJECT_ID="terrawatch-iitm-g7" REGION="asia-south1" bash deployment/cloudrun/deploy.sh
```

*(For ultra-lean Sample-Replay without GCS weights, append `-ReplayOnly` in PowerShell or `INSTALL_LIVE_NEURAL=false` in Bash.)*

### Operations Playbook: Pause, Resume (20 s), and Full Teardown

```bash
# PAUSE / TURN OFF public endpoint between presentations (zero public access, $0 compute)
gcloud run services delete terrawatch --region=asia-south1 --project=terrawatch-iitm-g7 --quiet
```

```powershell
# RESUME / TURN BACK ON in ~20 seconds (reuses prebuilt image + GCS weights, zero rebuild)
.\deployment\cloudrun\deploy.ps1 -ProjectId "terrawatch-iitm-g7" -Region "asia-south1" -SkipBuild
```

```bash
# Bash equivalent for 20-second resume:
PROJECT_ID="terrawatch-iitm-g7" REGION="asia-south1" SKIP_BUILD=true bash deployment/cloudrun/deploy.sh

# FULL ZERO-COST TEARDOWN after final grading (deletes Cloud Run, Artifact Registry image & GCS bucket)
gcloud projects delete terrawatch-iitm-g7
```

### Cloud Run Constraints & Cost Guardrails
- **Scale-to-zero (`--min-instances=0 --cpu-throttling`):** Incurs **$0.00** compute cost when idle; GCP Always Free covers `2M requests/month`, `180,000 vCPU-s`, and `360,000 GiB-s` (e.g., 30 demo requests ≈ `~35 s` active time = `<0.1%` of the monthly free tier).
- **Hard cap (`--max-instances=1`):** Physically limits concurrency to a single container instance, eliminating runaway bill shock.
- **Same-region GCS FUSE mount (`asia-south1`):** Zero egress charges for reading `D03` + `C06` at container startup; idle storage for `1.76 GiB` in GCS + Artifact Registry image is minimal (`< ₹25/month`, dropping to `₹0` after project deletion).
- **Ephemeral filesystem:** SQLite review records live in `/tmp/terrawatch_audit.sqlite3` per container instance; export audit bundles via `GET /api/export` or connect Cloud SQL / Firestore for multi-instance persistence.

---

## 4. Hugging Face Spaces Package

Built to comply strictly with Hugging Face Spaces Docker requirements: **non-root UID `1000`**, port **`7860`**, and valid YAML frontmatter in `README.md`.

### Key Files
- `deployment/huggingface_spaces/README.md` — HF Spaces YAML frontmatter (`sdk: docker`, `app_port: 7860`) and hardware tier notes.
- `deployment/huggingface_spaces/Dockerfile` — Non-root UID `1000` container exposing port `7860`.
- `deployment/huggingface_spaces/app.py` — Clean Python entrypoint launching `uvicorn.run("api.main:app", host="0.0.0.0", port=int(os.getenv("PORT", 7860)))`.

### Local Container Smoke Check

```bash
docker build -f deployment/huggingface_spaces/Dockerfile -t terrawatch-hf .
docker run --rm -p 7860:7860 terrawatch-hf
# Open http://localhost:7860/
```

See `deployment/huggingface_spaces/README.md` for staging and pushing to a Space remote on `huggingface.co/spaces/<org>/terrawatch`.

---

## 5. Google Colab / Kaggle GPU Notebook

For evaluators who want live CUDA inference (`D03_bit_lr3e4` + `C06_rscama_frozen_clip`) without a local NVIDIA GPU:

1. Open [`notebooks/TerraWatch_M6_Live_Demo.ipynb`](../notebooks/TerraWatch_M6_Live_Demo.ipynb) in Google Colab or Kaggle.
2. Select a **T4 GPU** runtime (`Runtime → Change runtime type → T4 GPU`).
3. Run Cells 1–3 to clone the repository, download and SHA-256 verify `D03_bit_lr3e4` + `C06_rscama_frozen_clip` via `scripts/download_checkpoints.py --selected-only`, and render T1 / T2 / Change Mask / Overlay / Atomic Verified Claims inline.
4. Optionally run Cell 4 to expose the interactive FastAPI Geospatial Workbench inside Colab's inline iframe or via a temporary `cloudflared` tunnel.

---

## Environment Variables Reference

| Variable | Default | Description |
|---|---|---|
| `TERRAWATCH_DEVICE` | `auto` | Compute backend override: `auto`, `cuda`, `mps`, `xpu`, `openvino`, `cpu`, or `replay`. |
| `TERRAWATCH_MODE` | `auto` | Runtime mode: `auto` (live neural if checkpoints + PyTorch exist, else bundled sample replay), `live`, or `replay`. |
| `TERRAWATCH_CHECKPOINTS_DIR` | `models/checkpoints` | Directory containing downloaded SHA-256 verified checkpoints. |
| `TERRAWATCH_AUTO_DOWNLOAD` | `false` | If `true`, container entrypoints automatically run `scripts/download_checkpoints.py --selected-only` on startup. |
| `TERRAWATCH_ENABLE_VLM` | `false` | Enables optional Stage D `Qwen/Qwen3-VL-4B-Instruct` visual referee escalation (requires `>=16 GB` GPU VRAM). |
| `TERRAWATCH_DB_PATH` | `outputs/logs/workbench_audit.sqlite3` | SQLite path for the append-only human-in-the-loop analyst review log (`/tmp/terrawatch_audit.sqlite3` on serverless platforms). |
| `PORT` / `TERRAWATCH_PORT` | `8000` (`8080` Cloud Run, `7860` HF Spaces) | HTTP bind port for `uvicorn api.main:app`. |
| `GOOGLE_DRIVE_FOLDER_ID` | `1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ` | Group 7 Google Drive folder hosting all 12 SHA-256 verified Milestone 4/5 checkpoints. |
| `HF_TOKEN` | *(empty)* | Optional Hugging Face Hub token for authenticated model downloads. |

---

## REST API Quick Verification

Once running on any target (substitute `8080` or `7860` as appropriate):

```bash
# Health & detected hardware profile
curl -s http://localhost:8000/health

# Full runtime status & SHA-256 checkpoint provenance
curl -s http://localhost:8000/status

# Analyze a curated held-out Test pair (JSON)
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"pair_file": "test_000032.png", "perturbation": "clean"}'

# Predict from custom uploaded T1/T2 PNGs (multipart/form-data)
curl -s -X POST http://localhost:8000/predict \
  -F "t1=@data/samples/test_accepted_building__levir_mci_test_test_000032/T1.png" \
  -F "t2=@data/samples/test_accepted_building__levir_mci_test_test_000032/T2.png" \
  -F "perturbation=clean"
```

---

## Operational Boundaries & Troubleshooting

- **Operational Scope:** TerraWatch is validated on **0.5 m GSD optical satellite imagery** for **road and building** changes. Out-of-ontology claims (e.g., land-cover transitions such as trees or water) and exact numeric counts are deterministically routed to `DEFER` for analyst inspection.
- **Small-Change Advisory:** Changes covering fewer than `655 px` (`<1%` of a `256×256` tile, `~164 m²`) display an automatic advisory banner noting lower detector recall on small structures.
- **Windows CRLF Line Endings in Shell Scripts:** `Dockerfile` automatically normalizes `deployment/docker-entrypoint.sh` (`sed -i 's/\r$//'`), and all shipped `.sh` files use LF endings.
- **Google Drive Rate Limits:** If `gdown` encounters temporary Drive throttling during `download_checkpoints.py`, re-run with `--verify-only` after manual download from the folder URL in `configs/model_registry.json`, or run in zero-download bundled sample mode.

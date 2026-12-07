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
| **3. GCP Cloud Run Serverless** | `deployment/cloudrun/Dockerfile.cloudrun`, `service.yaml`, `deploy.sh`, `deploy.ps1` | `8080` (`$PORT`) | CPU (lean OpenCV + Sample-Replay default; optional `INSTALL_TORCH_CPU=true` + GCS checkpoint mount) | **`<3 s` cold start** · `<120 ms` (Replay) | `~320 MB` lean image · `2 vCPU / 2 GiB` | **Always Free tier eligible** (2M req/mo, 180k vCPU-sec, 360k GiB-sec). Scale-to-zero (`minScale: 0`) = **$0 idle**. Ephemeral `/tmp` SQLite DB; stateless scaling up to `maxScale: 2`. |
| **4. Hugging Face Spaces** | `deployment/huggingface_spaces/README.md`, `Dockerfile`, `app.py` | `7860` (`$PORT`) | CPU Basic free tier (2 vCPU / 16 GB RAM) or paid ZeroGPU / Nvidia T4 | `~3 s` boot · `<120 ms` (Replay) / `~45 ms` (T4 GPU) | `~350 MB` lean image · non-root UID `1000` | **Free** on CPU Basic (sleeps after 48 h inactivity). Optional GPU upgrade for real-time custom uploads. Ephemeral `/tmp` audit DB. |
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

## 3. GCP Cloud Run Serverless Package

Designed for the **Google Cloud Run Always Free tier** (`minScale: 0`, `maxScale: 2`, `cpu: 2`, `memory: 2Gi`, `containerConcurrency: 20`, `timeoutSeconds: 60`, HTTP startup & liveness probes on `/health`).

### Key Files
- `deployment/cloudrun/Dockerfile.cloudrun` — Ultra-lean CPU image (`<3 s` cold start, non-root UID `1000`, listens on `$PORT` default `8080`, bundles `data/samples/`).
- `deployment/cloudrun/service.yaml` — Knative Serving v1 / Cloud Run manifest with scale-to-zero annotations and optional Cloud Storage FUSE checkpoint mount (`/mnt/checkpoints`).
- `deployment/cloudrun/deploy.sh` (Linux/macOS) and `deployment/cloudrun/deploy.ps1` (Windows PowerShell) — Parameterized Cloud Build + Cloud Run deployment scripts.

### Deploy Commands (Run Only When Ready to Publish)

**Linux / macOS:**
```bash
PROJECT_ID="your-gcp-project-id" \
REGION="us-central1" \
SERVICE_NAME="terrawatch" \
  bash deployment/cloudrun/deploy.sh
```

**Windows PowerShell:**
```powershell
.\deployment\cloudrun\deploy.ps1 `
  -ProjectId "your-gcp-project-id" `
  -Region "us-central1" `
  -ServiceName "terrawatch"
```

Pass `-InstallTorchCpu` (PowerShell) or `INSTALL_TORCH_CPU=true` (Bash) to bake CPU PyTorch into the image when mounting pretrained weights via Cloud Storage FUSE.

### Cloud Run Constraints & Cost Guardrails
- **Scale-to-zero (`--min-instances=0 --cpu-throttling`):** Incurs `$0.00` compute cost when idle; Tier 1 regions (e.g., `us-central1`) cover 2M requests/month, 180,000 vCPU-sec, and 360,000 GiB-sec under the Always Free quota.
- **Burst cap (`--max-instances=2`):** Prevents runaway billing under traffic spikes; configure a GCP Billing Budget alert before sharing the public URL.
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

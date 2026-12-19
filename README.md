# TerraWatch — Evidence-Grounded Satellite Image Change Detection, Captioning & Verification

**IIT Madras BS Data Science & AI Lab (BSDA4001) — Group 7**  
*Priyanshu Agarwal · Sarthak Saini · Sujal Raj Pradhan · Shoaib Sadiq Salehmohamed*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB.svg)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2F%20ASGI-009688.svg)](docs/api_doc.md)
[![Docker Ready](https://img.shields.io/badge/Docker-CPU%20%7C%20CUDA%20%7C%20Intel-2496ED.svg)](deployment/README.md)

---

## 1. Project Overview

**TerraWatch** is a four-stage remote-sensing change-analysis system and interactive geospatial workbench designed for **high-resolution ($\approx 0.5\,\text{m}$ GSD), near-nadir RGB urban and suburban road-and-building change monitoring**. Given a co-registered before-and-after satellite image pair ($T_1$ earlier, $T_2$ later), TerraWatch produces:

1. **Pixel-Level 3-Class Change Masks (`D03_bit_lr3e4`)** — Localizes `road` and `building` changes at $256 \times 256$ resolution with **75.93%** held-out Test Change-Class mIoU and **86.83%** Binary F1.
2. **Triton-Accelerated Change Captions (`C06_rscama_frozen_clip`)** — Generates concise natural-language summaries (**0.6126** Test BLEU-4, **0.9490** BERTScore-F1, **3.57%** unchanged false-alarm rate) with an exact fused Triton selective-scan kernel delivering **10.2×** faster training and **3.83×** faster inference on CUDA GPUs.
3. **Deterministic OpenCV Visual Witness (Stage C)** — Extracts atomic `(object, action, location, quantity)` claims, contextual $\ge 32\text{ px}$ $T_1$/$T_2$ crops, CIE-LAB luminance deltas, Sobel edge shifts, SSIM, rectilinearity, and alignment-jitter diagnostics on host CPU.
4. **Calibrated Mask-First Hybrid Verification (Stage D)** — Settles **90.27%** of claims deterministically without a VLM call, routes only ambiguous cases (`9.73%`) to frozen `Qwen/Qwen3-VL-4B-Instruct`, and enforces deterministic `DEFER` rules for exact numeric counts and out-of-ontology land cover—achieving **93.94%** proxy precision (**4.37×** lower selective risk than unverified captions), **0.0710** ECE, and **97.01% (`65/67`, Wilson 95% CI `[89.75%, 99.18%]`)** human-verified groundedness across all **120/120** closed blind-audit claims (`0` unresolved; `5.02×` lower hallucination rate than unverified captions).
5. **Aerospace Mission-Control Workbench & Production REST API** — Full FastAPI service (`api/main.py`) serving a statically exported **Next.js 15 + React 19 + TypeScript + Tailwind CSS + shadcn/ui (Radix) + Framer Motion + Recharts** Mission-Control Workbench (`frontend/` → `app/`) styled with Adobe Fonts (`Neue Haas Grotesk Display`, `Aktiv Grotesk`, `IBM Plex Mono`). Includes 3 dedicated views — **Workbench (`/`)**, **Benchmarks (`/analytics/`)**, and **Provenance (`/provenance/`)** — featuring an interactive Before/After wipe comparator, 4-panel strip, 1×–3× zoom, mask opacity HUD, 8-condition live stress perturbations, custom $T_1$/$T_2$ upload modal, blind Ground Truth drawer, and append-only SQLite analyst override log.

![TerraWatch Mission-Control Workbench](docs/assets/workbench_ui.png)

### System Architecture

```mermaid
flowchart LR
    IN["T1 & T2 Satellite Pair<br/>(256x256 RGB, 0.5m GSD)"] --> SA["Stage A: D03 BIT-ResNet18<br/>(11.94M params, 3-class mask)"]
    IN --> SB["Stage B: C06 RSCaMa<br/>(Frozen CLIP + Triton Fused Scan)"]

    SA --> SC["Stage C: Atomic Claim Parser<br/>+ OpenCV Structural Witness"]
    SB --> SC

    SC --> SD{"Stage D: Calibrated<br/>Mask-First Hybrid Verifier<br/>(Val-Locked Rules)"}
    SD -->|"90.27% Local / Deterministic"| OUT["Verdicts: ACCEPT / REJECT / DEFER<br/>+ Calibrated Confidence + Crops"]
    SD -->|"9.73% Ambiguous"| VLM["Frozen Qwen3-VL-4B-Instruct<br/>(tau_A=0.60, tau_R=0.75)"]
    VLM --> OUT

    OUT --> API["FastAPI REST Service<br/>(api/main.py)"]
    API --> UI["Next.js Mission-Control UI<br/>(frontend/ -> app/)"]
    API --> DB[("Append-Only SQLite<br/>Analyst Audit Store")]
```

### Quick Start (Under 2 Minutes on Any Machine)

```bash
git clone https://github.com/shoaib2000857/Group-7-DS-and-AI-Lab-Project.git
cd Group-7-DS-and-AI-Lab-Project
python -m venv .venv
source .venv/bin/activate                 # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Verify full reproducibility offline (zero GPU, zero network required)
python scripts/reproduce_all.py --offline-sample

# 2. Launch the FastAPI REST API + Interactive Geospatial Workbench UI
uvicorn api.main:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000 (Workbench UI) and http://127.0.0.1:8000/docs (OpenAPI Swagger)
```

---

## 2. Environment Setup

| Requirement | Specification |
|---|---|
| **Python** | `3.10` – `3.12` (tested across `3.11` and `3.13`) |
| **Operating Systems** | Windows 10/11, Ubuntu/Linux 22.04+, macOS 14+ (Apple Silicon) |
| **Auto-Detected Hardware** | [`src/inference/hardware.py`](src/inference/hardware.py) selects in order: **NVIDIA CUDA (+ Triton)** → **Apple Silicon MPS** → **Intel Arc XPU / OpenVINO NPU** → **CPU** → **Sample-Replay** |
| **Core Dependencies** | Root [`requirements.txt`](requirements.txt) (FastAPI, Uvicorn, Pydantic, OpenCV, NumPy, Pillow, SciPy, scikit-learn, gdown, PyYAML, PyTest, ReportLab, PyMuPDF) |
| **Stage-Specific Locks** | [`requirements-detector.txt`](requirements-detector.txt), [`requirements-captioner.txt`](requirements-captioner.txt), [`requirements-referee.txt`](requirements-referee.txt), [`requirements-data.txt`](requirements-data.txt) |

```bash
# Optional: install hardware-matched PyTorch wheels for live neural inference
# NVIDIA CUDA 12.6 / 12.4:
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install triton transformers>=4.39.3 einops==0.6.1

# Apple Silicon MPS or CPU:
pip install torch torchvision transformers einops

# Intel Arc GPU / Core Ultra NPU (OpenVINO):
pip install openvino>=2024.4.0
```

---

## 3. Configuration & Secrets

Copy [`.env.example`](.env.example) to `.env` to customize runtime behavior. **No API keys or cloud secrets are required** for local execution, offline reproduction, or public checkpoint downloads. Never commit `.env` to Git.

| Environment Variable | Default | Purpose |
|---|---|---|
| `TERRAWATCH_DEVICE` | `auto` | Compute override: `auto`, `cuda`, `mps`, `xpu`, `openvino`, `cpu`, or `replay` |
| `TERRAWATCH_MODE` | `auto` | `auto` (live neural when weights + PyTorch exist, else Sample-Replay), `live`, or `replay` |
| `TERRAWATCH_CHECKPOINTS_DIR` | `models/checkpoints` | Directory holding SHA-256 verified pretrained weights |
| `TERRAWATCH_SAMPLES_DIR` | `data/samples` | Directory containing bundled held-out Test trace bundles |
| `TERRAWATCH_PORT` / `PORT` | `8000` | HTTP bind port (`8080` on Cloud Run, `7860` on Hugging Face Spaces) |
| `TERRAWATCH_DB_PATH` | `outputs/logs/workbench_audit.sqlite3` | Append-only SQLite analyst review store |
| `TERRAWATCH_ENABLE_VLM` | `false` | Enables optional Stage D `Qwen3-VL-4B-Instruct` escalation (requires $\ge 12\text{–}16\text{ GB}$ VRAM) |
| `GOOGLE_DRIVE_FOLDER_ID` | `1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ` | Public Google Drive folder hosting all 12 frozen M4/M5 checkpoints |
| `HF_TOKEN` | *(empty)* | Optional Hugging Face Hub token (only if pulling gated models or a private checkpoint mirror) |
| `TERRAWATCH_HF_CHECKPOINTS_REPO` | *(empty)* | Optional Hugging Face Hub checkpoint mirror repo ID |

---

## 4. Data & Inputs

Raw satellite archives are governed under research-only / CC BY 4.0 licenses (see [`docs/LICENSES.md`](docs/LICENSES.md) and [`data/README.md`](data/README.md)) and are **never committed to Git**. Instead, **8 curated authentic held-out LEVIR-MCI Test bundles** (`data/samples/`) are committed with SHA-256 checksums in `data/samples/manifest.json` so the app and reproducibility verifier work out of the box.

| Dataset | Source & Pinned Revision | Splits Used | Format & Preprocessing |
|---|---|---|---|
| **LEVIR-MCI** | [HF `lcybuaa/LEVIR-MCI`](https://huggingface.co/datasets/lcybuaa/LEVIR-MCI) (`dff09c709999`) | **6,444** Train / **1,242** Val / **1,858** Test (`9,544` pairs, `47,720` captions) | `256 × 256` RGB (`0.5 m` GSD); masks `0=bg, 128=road, 255=building` → `{0,1,2}`; detector scaled `[-1,1]`; captioner `224 × 224` CLIP norm + 388-word train-only vocab |
| **SECOND-CC-AUG** | [Zenodo `16937571`](https://doi.org/10.5281/zenodo.16937571) (`CC BY 4.0`) | **530** Val + **1,142** Test (`1,672` pairs; train split unused) | Zero-shot 6-class semantic transfer (`building`, `non_vegetated_ground`, `low_vegetation`, `tree`, `water`, `playground`) |
| **Bundled Showcase (`data/samples/`)** | Committed directly in repo | **8** held-out Test pairs | Full trace bundles (`T1.png`, `T2.png`, masks, overlays, crops, `report.json`, SHA-256 `manifest.json`) |

```bash
# Governed data audit, zero-leakage split preparation, and verification (when training from raw data)
python -m src.data.cli audit --output outputs/data
python -m src.data.cli prepare --audit-dir outputs/data --output data/processed
python -m src.data.cli verify --processed data/processed --audit-dir outputs/data
```

---

## 5. Running the Application (Local Deployment)

Start the unified FastAPI REST backend and interactive Geospatial Workbench UI:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

- **Geospatial Workbench UI:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs (Swagger):** `http://127.0.0.1:8000/docs`

### Example Input Requests

```bash
# Health check & auto-detected hardware profile
curl -s http://127.0.0.1:8000/health

# Run inference on a held-out Test showcase pair (JSON)
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pair_file": "test_000032.png", "perturbation": "clean"}'

# Run inference on custom uploaded T1/T2 PNGs (multipart/form-data)
curl -s -X POST http://127.0.0.1:8000/predict \
  -F "t1=@data/samples/test_accepted_building__levir_mci_test_test_000032/T1.png" \
  -F "t2=@data/samples/test_accepted_building__levir_mci_test_test_000032/T2.png" \
  -F "perturbation=blur_r1.0"

# Append an analyst confirmation to the immutable SQLite audit log
curl -s -X POST http://127.0.0.1:8000/api/review \
  -H "Content-Type: application/json" \
  -d '{"pair_id":"levir_mci/test/test_000032","reviewer":"SSSM","model_verdict":"defer","human_action":"confirm_model","notes":"Verified building change and woods deferral."}'
```

### Expected Output Snapshot (`POST /predict`)

```json
{
  "pair_id": "levir_mci/test/test_000032",
  "mode": "sample_replay",
  "generated_caption": "some buildings appear in the woods",
  "verified_description": "some buildings appear in the woods",
  "overall_outcome": "defer",
  "telemetry": {
    "bldg_px": 1772,
    "road_px": 0,
    "changed_m2": 443.0,
    "changed_pct": 2.7,
    "det_sha12": "05345df154b4",
    "cap_sha12": "c5b80d6bf6b6"
  },
  "claims": [
    {
      "source_span": "some buildings appear in the woods",
      "object": "building",
      "action": "added",
      "decision": { "outcome": "accept", "probabilities": { "accept": 0.9463, "reject": 0.0, "defer": 0.0537 }, "route_reason": "mask_first_accept" }
    }
  ]
}
```

See [`docs/api_doc.md`](docs/api_doc.md) for all endpoints and schemas, and [`docs/user_guide.md`](docs/user_guide.md) for the full analyst walkthrough.

---

## 6. Model / Pipeline Execution & Resource Constraints

### Pretrained Checkpoints (Default Path)

```bash
# Download & SHA-256 verify selected deployment checkpoints (D03 45.68 MiB + C06 1,714.63 MiB)
python scripts/download_checkpoints.py --selected-only --out-dir models/checkpoints

# Or verify locally cached checkpoints offline
python scripts/download_checkpoints.py --verify-only --out-dir models/checkpoints
```

All 12 checkpoints and Google Drive IDs are catalogued in [`configs/model_registry.json`](configs/model_registry.json) and [`models/README.md`](models/README.md) ([Google Drive Folder](https://drive.google.com/drive/folders/1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ)).

### Optional Training Commands

```bash
# Selected Stage A Detector (D03 BIT-ResNet18 — 31.2 min on RTX 4060, 2,287 MB peak VRAM)
python scripts/train_detector_full.py --run-id D03_bit_lr3e4 --arch bit_resnet18 \
  --head-lr 3e-4 --backbone-lr 3e-5 --epochs 35 --batch-size 16 --accum-steps 2 \
  --loss focal_dice --scheduler cosine --freeze-epochs 5 --aug flip

# Selected Stage B Captioner (C06 Frozen-CLIP RSCaMa — 30.3 min on Tesla T4, 4,820 MB peak VRAM)
python scripts/train_captioner_full.py --run-id C06_rscama_frozen_clip --optimizer adamw \
  --lr 1e-4 --weight-decay 0.01 --scheduler cosine --freeze-encoder --epochs 8 --batch-size 12 --amp fp16
```

### Resource Constraints & Runtime Footprint

| Stage / Component | Disk Size | Peak Inference Memory | Measured P50 Latency (Batch 1) | Engineering Management |
|---|---:|---:|---|---|
| **Stage A: `D03_bit_lr3e4`** | 45.68 MiB | 551.5 MB VRAM (RTX 4060 / T4) | **7.64 ms** (RTX 4060) · **16.93 ms** (T4) · **20.52 ms** (M4 MPS) · **43.87 ms** (M4 CPU) | Lightweight 11.94M-param backbone runs comfortably on consumer GPUs and laptops |
| **Stage B: `C06_rscama_frozen_clip`** | 1,714.63 MiB | 3,518.4 MB VRAM (RTX 4060) | **23.30 ms** (RTX 4060 Triton, **3.83×** vs 89.35 ms reference) | Fused Triton selective scan accelerates CUDA; automatic pure-PyTorch reference fallback on MPS/XPU/CPU |
| **Stage C: OpenCV Witness** | 0 MiB | Host CPU RSS only | **5.72 ms** (M4 CPU) · **14.30 ms** (T4 host CPU) | Zero GPU requirement; deterministic crops and photometric/geometric metrics |
| **Stage D: `Qwen3-VL-4B` Referee** | HF Cache | 8,589.9 MB VRAM (T4 fp16, 2-img) | **243.7 ms** (T4, single-token logit softmax) | Mask-first hybrid cuts VLM calls by **90.27%** (`$0.0122 / 1k pairs` mixed T4 estimate); disabled by default on `<12 GB` hosts |

---

## 7. End-to-End Reproducibility

TerraWatch implements a single entry-point verification script ([`scripts/reproduce_all.py`](scripts/reproduce_all.py)) that defaults to pretrained SHA-256 checkpoints (no mandatory retraining) and also offers zero-network `--offline-sample` and full `--retrain` modes:

```bash
# Minimal working example (clean setup, zero GPU, zero network)
python scripts/reproduce_all.py --offline-sample

# Full pretrained checkpoint reproduction (downloads D03 + C06 if missing, verifies SHA-256 & tests)
python scripts/reproduce_all.py

# Run automated pytest verification directly
python -m pytest -q tests/test_reproducibility_and_api.py \
  POC/milestone5/tests/test_m5_hybrid_and_cli.py \
  POC/milestone5/tests/test_m5_compute_human_audit.py
```

For full instructions, SHA-256 verification tables, and the **Independent Fresh-Clone Verification Log**, see **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**.

---

## 8. Deployment Details

Five production-ready deployment packages are included and documented in **[`deployment/README.md`](deployment/README.md)**:

| Target | Launch / Build Command | Port | Hosting Constraints & Highlights |
|---|---|---:|---|
| **Local Python** | `uvicorn api.main:app --host 0.0.0.0 --port 8000` | `8000` | `$0`; auto-detects CUDA (+ Triton), Apple MPS, Intel XPU/OpenVINO, CPU, or Sample-Replay |
| **Docker Auto-Hardware** | `docker compose --profile cpu up --build` (or `--profile cuda` / `--profile intel`) | `8000` | Root [`Dockerfile`](Dockerfile) supports `TORCH_BACKEND=cpu\|cu124\|xpu\|openvino\|replay`; startup script [`deployment/docker-entrypoint.sh`](deployment/docker-entrypoint.sh) detects host accelerators |
| **GCP Cloud Run (Serverless)** | `bash deployment/cloudrun/deploy.sh` or `.\deployment\cloudrun\deploy.ps1` | `8080` | Always Free tier eligible (`2M req/mo`), `minScale: 0` (`$0` idle), `maxScale: 2`, `2 vCPU / 2 GiB`, `<3 s` cold start, `/health` probes, ephemeral `/tmp` SQLite |
| **Hugging Face Spaces** | [`deployment/huggingface_spaces/`](deployment/huggingface_spaces/) (`sdk: docker`, UID `1000`) | `7860` | Free on CPU Basic (sleeps after 48 h idle) or ZeroGPU / T4 for live custom CUDA inference |
| **Colab / Kaggle GPU Notebook** | [`notebooks/TerraWatch_M6_Live_Demo.ipynb`](notebooks/TerraWatch_M6_Live_Demo.ipynb) | `8000` | Free Tesla T4 GPU fallback; downloads pretrained `D03` + `C06` weights with SHA-256 checks and runs live inference inline |

---

## 9. Evaluation & Results (Held-Out LEVIR-MCI Test & SECOND-CC Transfer)

All Milestone 5 evaluations were executed once on frozen Milestone 4 checkpoints (zero retraining or test-set tuning) over **1,858 held-out LEVIR-MCI Test pairs** (`121.77M` pixels; `9,290` reference captions), **1,672 SECOND-CC-AUG pairs**, a **17-condition stress suite**, and a **150-pair (185-claim) blind verification & 240-rating human audit**:

| Module / Selected Model | Verified Held-Out Test Performance | Baseline / Ablation Context |
|---|---|---|
| **Stage A: `D03_bit_lr3e4`** (BIT-ResNet18) | **75.93%** Chg mIoU `[74.79, 77.04]` · **74.53%** Road IoU · **77.33%** Bldg IoU · **86.83%** Bin F1 · **0.9901** ROC-AUC · **0.9361** PR-AUC | Beats `A03` CNN on **12/17** stress conditions (`+33.63` mIoU at blur `r=2.0`, `+12.03` at `0.5×` downscale, `+4.57` under noise) and `+5.46` F1 on SECOND-CC transfer (`23.17%` vs `17.71%`); beats Otsu (`14.20%` F1) by `+72.63` pts |
| **Stage B: `C06_rscama_frozen_clip`** (RSCaMa) | **0.6126** BLEU-4 · **0.7324** ROUGE-L · **0.7360** METEOR · **1.3377** CIDEr-D · **0.9490** BERTScore-F1 · **3.57%** NC FA · **4.93%** Obj Hall | **2.64×** lower unchanged hallucination than upstream recipe `C01` (`9.42%`); **3.83×** faster inference via Triton fused scan (`23.30 ms` vs `89.35 ms`) |
| **Stage D: Calibrated Mask-First Hybrid** (Proxy Audit, 185 claims) | **93.94%** accepted precision · **6.06%** selective risk · **70.00%** contradicted catch · **90.27%** VLM call savings · **0.0710** ECE | **4.37×** lower selective risk than unverified captions (`26.49%`) and **3.50×** lower than standalone `Qwen3-VL` (`21.18%` at 100% VLM cost) |
| **Blind Dual-Rater Human Audit (Closed 120/120)** (240 dual ratings + 18 independent adjudications by `SM`) | **97.01% (`65/67`, CI `[89.75%, 99.18%]`)** human-verified groundedness · **2.99%** hallucination rate (`0` unresolved disputes) | `85.0%` (`102/120`) initial dual-rater agreement ($\kappa=0.384$); all `18` disputes independently adjudicated blind (`SM`). **`5.02×`** lower hallucination than unverified (`15.00%`), **`6.15×`** lower than Direct Qwen3-VL (`18.37%`), **`8.12×`** lower than 4-view VLM (`24.24%`). Proxy vs. human agreement is `70.83%` ($\kappa=0.365$) |

**Reproduce Evaluation Metrics:** Run `python scripts/reproduce_all.py --offline-sample` to cross-check all committed Milestone 5 receipts and test suites, or execute `scripts/eval_robustness_transfer.py` and `scripts/run_verification_audit.py` against a local LEVIR-MCI dataset mount.

**Validated Scope & Operational Boundaries:**
- **Not a general-purpose change detector:** Validated strictly for `0.5 m` GSD RGB urban/suburban **road and building** changes. On SECOND-CC zero-shot transfer, `70.46%` of changed pixels fall outside the road/building ontology (`22.80%` building recall); out-of-ontology claims deterministically `defer`.
- **Small-change sensitivity:** Detector F1 is `87.68%` on large changes (`>4,000 px` / `>1,000 m²`) but `48.88%` on `<1%` tile area (`<655 px` / `<164 m²`) and `12.99%` on tiny edits (`1–250 px` / `<62.5 m²`). The API and UI emit explicit small-change advisories so `no_change` is never misread as absolute proof against minor sheds or extensions.
- **Caption similarity ≠ factual correctness:** Lexical metrics (`BLEU-4`, `BERTScore-F1`) are evaluated separately from missed changes (`11.78%`), object hallucinations (`4.93%`), deterministic exact-count deferral (`T_exact_numeric_count`), and blind human groundedness.

---

## 10. Repository Structure

```text
Group-7-DS-and-AI-Lab-Project/
├── api/                         # FastAPI/ASGI REST service (api/main.py)
├── frontend/                    # Next.js 15 + TypeScript + shadcn/ui + Framer Motion + Recharts UI source
├── app/                         # Pre-built static export served directly by FastAPI (zero Node.js runtime needed)
├── src/                         # Modular core package
│   ├── data/                    # Governed dataset auditing, zero-leakage splitting, loaders
│   ├── models/                  # BIT-ResNet18, RSCaMa + Triton compat, atomic claim parser, Qwen3-VL referee
│   ├── evidence/                # Stage C OpenCV VisualEvidenceInspector & contextual crop extractor
│   ├── inference/               # Cross-hardware auto-detector (hardware.py) & hybrid verification pipeline
│   └── evaluation/              # Segmentation, captioning & selective-risk calibration metrics
├── scripts/                     # Single entry-point reproduce_all.py, download_checkpoints.py, trainers & evaluators
├── configs/                     # SHA-256 model_registry.json, datasets.yaml, training & pipeline configs
├── data/                        # Bundled 8-case held-out Test samples (data/samples/) & data/README.md
├── models/                      # Pretrained checkpoint cache directory & models/README.md (weights git-ignored)
├── deployment/                  # Docker entrypoint, GCP Cloud Run serverless, Hugging Face Spaces & deployment/README.md
├── notebooks/                   # EDA, M4 training notebooks & TerraWatch_M6_Live_Demo.ipynb (Colab GPU)
├── docs/                        # Comprehensive documentation (overview, technical_doc, user_guide, api_doc, LICENSES)
├── reports/                     # Official Milestone 1–6 Markdown & PDF reports + publication figures
├── presentation/                # Milestone review slide decks (PDF)
├── tests/                       # Automated unit, pipeline, reproducibility & REST API pytest suites
├── POC/                         # Archived Milestone 1–5 experiment receipts, human audit packets & builders
├── Dockerfile                   # Multi-backend auto-hardware container (cpu | cu124 | xpu | openvino | replay)
├── docker-compose.yml           # Hardware profiles: --profile cpu | cuda | intel
├── .env.example                 # Documented environment variable template
├── requirements.txt             # Core API, verification, testing & reporting dependencies
├── REPRODUCIBILITY.md           # Clean-room reproduction workflow & Independent Verification Log
└── LICENSE                      # MIT License (IIT Madras BS DSAI Lab Group 7)
```

---

## 11. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `uvicorn` fails with port already in use | Another process occupies port `8000` | Launch on another port: `uvicorn api.main:app --port 8080` (or set `TERRAWATCH_PORT=8080`) |
| Workbench runs in `sample_replay` instead of `live_neural` | Pretrained weights not yet downloaded or PyTorch not installed | Run `python scripts/download_checkpoints.py --selected-only` and install `torch`/`torchvision`, then restart |
| `gdown` encounters temporary Google Drive throttling | Public Drive download burst limit | Download manually from the [Group 7 Drive Folder](https://drive.google.com/drive/folders/1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ) into `models/checkpoints/`, then validate via `python scripts/download_checkpoints.py --verify-only` |
| CUDA Out-of-Memory when enabling `TERRAWATCH_ENABLE_VLM=true` | `Qwen3-VL-4B` fp16 peaks at `8,590 MB` VRAM (exceeds 8 GB GPUs) | Keep `TERRAWATCH_ENABLE_VLM=false` on $\le 8\text{ GB}$ GPUs (mask-first pipeline runs in `<4.1 GB` VRAM) or run VLM escalation on a `>=16 GB` T4/L4 GPU |
| Windows PowerShell script execution policy blocks `.venv\Scripts\Activate.ps1` | Local PowerShell policy | Run `.\.venv\Scripts\python.exe scripts/reproduce_all.py --offline-sample` directly without activating |

---

## 12. Team Contribution Summary (IIT Madras BS DSAI Lab — Group 7)

| Team Member | IITM Email | GitHub | Core Ownership & Contributions (Milestones 1–6) |
|---|---|---|---|
| **Priyanshu Agarwal** | `23f2003488@ds.study.iitm.ac.in` | `@23f2003488` | Stage C Visual Evidence Inspector (`OpenCV` structural witness, contextual crop sizing, quality flags), data audit support, and Blind Human Audit (`60` rated Test claims) |
| **Sarthak Saini** | `23f2005347@ds.study.iitm.ac.in` | `@Sarthak-Saini265` | Stage A Change Detection (`D03` BIT-ResNet18 architecture sweep, baseline benchmarking `A01`–`A04`), robustness evaluation support, and Blind Human Audit (`60` rated Test claims) |
| **Sujal Raj Pradhan** | `23f2004759@ds.study.iitm.ac.in` | `@SujalPradhan` | Stage B Change Captioning (`C06` RSCaMa sweep & semantic evaluation), cross-platform compute & latency profiling (RTX 4060, Colab T4, Apple M4), and Human Audit Aggregation (`60` rated Test claims) |
| **Shoaib Sadiq Salehmohamed** | `24f2000857@ds.study.iitm.ac.in` | `@shoaib2000857` | Stage D Calibrated Mask-First Hybrid Verifier, exact fused Triton selective-scan kernel (`10.2×` training / `3.83×` inference speedup), held-out Test & SECOND-CC transfer evaluation, Blind Human Audit (`60` rated Test claims), FastAPI/Workbench deployment, containerization, and end-to-end integration |

---

## 13. Future Improvements & Known Operational Boundaries

1. **Lossless Captioner Checkpoint Pruning (Completed — 55.84% Smaller):** Implemented and verified in [`scripts/prune_captioner_checkpoint.py`](scripts/prune_captioner_checkpoint.py) (`POC/milestone6/evidence/c06_pruning_receipt.json`), stripping `501.99M` unused inherited Mamba LM embedding parameters (`13` tensors) from `C06_rscama_frozen_clip` to shrink disk size from `1,714.63 MiB` to **`757.20 MiB`** with `0.0` weight delta across all `802/802` active tensors.
2. **Multi-Class & Multi-Region Expansion:** Jointly fine-tune Stage A/B on `SECOND-CC` (`3,241` train pairs), `S2Looking`, `WHU-CD`, and `LEVIR-CD+` to extend coverage beyond `0.5 m` Texas urban road/building imagery into vegetation, water, and diverse global geographies.
3. **Small-Structure Tiling & Sharpness-Gated Ensemble:** Add overlapping `2×` high-resolution patch tiling (`128 × 128` windows with Focal-Tversky small-object weighting) for `<164 m²` structures, plus a sharpness-gated `D03 + A03` ensemble with upstream cloud/haze screening.
4. **External Usability, Quantized Referee & Continuous Active Learning:** With all `120/120` blind human-audit labels closed (`0` unresolved via independent adjudicator `SM`), collect external non-team usability testing ([`docs/external_user_testing_protocol.md`](docs/external_user_testing_protocol.md)), quantize `Qwen3-VL-4B` to 4-bit for 8 GB GPUs, and feed exported SQLite analyst overrides into active learning.

---

## Documentation, Reports & Deliverables

### Comprehensive Technical Documentation (`/docs/` & Root)
- **[System Overview](docs/overview.md)** — Architecture summary, deployed components, and operational scope
- **[Technical Documentation](docs/technical_doc.md)** — Full 10-section engineering specification
- **[Analyst User Guide](docs/user_guide.md)** — Non-technical interactive workbench walkthrough & scenarios
- **[REST API Reference](docs/api_doc.md)** — Complete endpoint contracts, `curl` snippets, and JSON schemas
- **[External User Testing Protocol](docs/external_user_testing_protocol.md)** — 10-minute clean-install & 5-task unassisted analyst usability scorecard
- **[Licensing & Citations](docs/LICENSES.md)** — MIT code license, dataset licenses, and BibTeX references
- **[Reproducibility Guide](REPRODUCIBILITY.md)** — Clean-room workflow & Independent Fresh-Clone Verification Log
- **[Deployment Guide](deployment/README.md)** — Local, Docker, GCP Cloud Run, HF Spaces, and Colab GPU packages

### Milestone 1–6 Project Reports & Slide Decks
- **Milestone 1:** [Report (MD)](reports/Milestone1_Report.md) · [Report (PDF)](reports/DSAI%20Lab_Group%207_Milestone%201.pdf) · [Slides (PDF)](presentation/DSAI%20Lab_Group%207_Milestone%201_Slides.pdf)
- **Milestone 2:** [Data Preparation Report (MD)](reports/Milestone2_Report.md) · [Report (PDF)](reports/DSAI%20Lab_Group%207_Milestone%202.pdf)
- **Milestone 3:** [Model Selection & Architecture Report (MD)](reports/Milestone3_Report.md) · [Report (PDF)](reports/DSAI%20Lab_Group%207_Milestone%203.pdf)
- **Milestone 4:** [Model Training & Optimization Report (MD)](reports/Milestone4_Report.md) · [Report (PDF)](reports/DSAI%20Lab_Group%207_Milestone%204.pdf) · [Slides (PDF)](presentation/DSAI%20Lab_Group%207_Milestone%204_Slides.pdf)
- **Milestone 5:** [System Evaluation & Robustness Report (MD)](reports/Milestone5_Report.md) · [Report (PDF)](reports/DSAI%20Lab_Group%207_Milestone%205.pdf) · [Slides (PDF)](presentation/DSAI%20Lab_Group%207_Milestone%205_Slides.pdf)
- **Milestone 6 (Final):** [Final Project Report (MD)](reports/Milestone6_Final_Report.md) · [Final Project Report (PDF)](reports/DSAI%20Lab_Group%207_Milestone%206_Final_Report.pdf)

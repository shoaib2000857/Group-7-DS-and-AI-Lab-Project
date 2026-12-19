# TerraWatch — End-to-End Reproducibility Guide

This guide documents the complete, clean-room workflow for reproducing **TerraWatch** from a fresh clone of this repository—covering environment setup, pretrained SHA-256 checkpoint verification, single-command pipeline reproduction, API & Workbench execution, automated testing, and optional full retraining from raw LEVIR-MCI data.

> **Design Principle:** Reproducibility defaults to **frozen, SHA-256 verified pretrained checkpoints** (`configs/model_registry.json`) so any reviewer can verify all key results in minutes without spending GPU hours retraining from scratch. Full retraining from raw data remains available on demand via `--retrain`. Zero hard-coded local paths exist anywhere in top-level scripts, API services, hardware selectors, or container manifests.

---

## 1. Fast Path: Clean-Room Verification (`clone → setup → run → test`)

### Option A — Zero-Network, Zero-GPU Fresh-Clone Verification (~15 seconds)

Verify the environment, hardware detector, 12-checkpoint SHA-256 registry, all 8 bundled held-out Test trace packages (`data/samples/`), committed Milestone 4 & 5 evaluation receipts, and the automated `pytest` suites on **any laptop (Windows, macOS, or Linux)** without downloading large archives:

```bash
# 1. Clone the repository
git clone https://github.com/shoaib2000857/Group-7-DS-and-AI-Lab-Project.git
cd Group-7-DS-and-AI-Lab-Project

# 2. Create and activate an isolated Python 3.10–3.12 virtual environment
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 3. Install core dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the single entry-point reproducibility verifier (offline sample mode)
python scripts/reproduce_all.py --offline-sample
```

**Expected output:** Exit code `0`, all 4 stages reported `PASS`, verified headline metrics printed to console, and a machine-readable receipt written to `outputs/reproduction_report.json`.

### Option B — Full Pretrained Checkpoint Verification (Default Mode)

Automatically downloads and SHA-256 verifies the selected deployment stack (**`D03_bit_lr3e4`** `45.68 MiB` + **`C06_rscama_frozen_clip`** `1,714.63 MiB`) from Google Drive into `models/checkpoints/`, then executes all verification stages and tests:

```bash
# Optional: copy sample environment configuration
cp .env.example .env                 # Windows PowerShell: Copy-Item .env.example .env

# Run default single entry-point (pulls pretrained weights if not cached, then verifies & tests)
python scripts/reproduce_all.py
```

If you already downloaded checkpoints into a custom directory:

```bash
python scripts/reproduce_all.py --skip-download --checkpoints-dir models/checkpoints
```

---

## 2. Single Entry-Point CLI Reference (`scripts/reproduce_all.py`)

`scripts/reproduce_all.py` executes five deterministic stages in sequence:

1. **`1_environment_and_hardware`** — Probes Python version, OS, core packages, and compute backend via [`src/inference/hardware.py`](src/inference/hardware.py) (`CUDA + Triton` → `Apple MPS` → `Intel XPU / OpenVINO` → `CPU` → `Replay`).
2. **`2_integrity_verification`** — Validates all 12 SHA-256 entries and Google Drive file IDs in [`configs/model_registry.json`](configs/model_registry.json), verifies byte sizes and SHA-256 digests of all 8 bundled held-out Test traces in `data/samples/manifest.json`, and downloads/verifies selected pretrained checkpoints (unless `--offline-sample` or `--skip-download` is set).
3. **`3_samples_and_receipts`** — Replays every bundled `256 × 256` held-out Test trace and cross-checks key Milestone 4 & 5 metrics directly against committed evaluation receipts (`detector_test_full.json`, `captioner_test_full.json`, `test_verification_summary.json`, `human_audit_summary.json`, and config SHA-256 digests).
4. **`4_pytest_suite`** — Runs the automated Milestone 5 & Milestone 6 test suites (`POC/milestone5/tests/test_m5_hybrid_and_cli.py`, `POC/milestone5/tests/test_m5_compute_human_audit.py`, and `tests/test_reproducibility_and_api.py`).
5. **Structured Report Export** — Writes `outputs/reproduction_report.json` (`schema_version: terrawatch-reproduction-report-v1`) and prints a pass/fail summary table.

| CLI Flag | Default | Purpose |
|---|---|---|
| *(no flags)* | Default | Pulls selected pretrained checkpoints (`D03` + `C06`) if missing, verifies SHA-256 integrity, cross-checks all receipts, and runs `pytest` |
| `--offline-sample` | `False` | Zero-network, zero-GPU verification using bundled `data/samples/` and committed M4/M5 receipts |
| `--skip-download` | `False` | Verifies already-cached checkpoints without contacting Google Drive |
| `--all-checkpoints` | `False` | Downloads and verifies all 12 registry checkpoints (instead of only the 2 selected deployment models) |
| `--checkpoints-dir <path>` | `models/checkpoints` | Custom checkpoint cache directory (also configurable via `TERRAWATCH_CHECKPOINTS_DIR`) |
| `--retrain` | `False` | Runs full detector + captioner retraining scripts in sequence from prepared `data/processed/` |
| `--out <path>` | `outputs/reproduction_report.json` | Output path for the structured JSON reproduction receipt |
| `--skip-pytest` | `False` | Skips Stage 4 (`pytest`) for rapid smoke checks |

---

## 3. Pretrained Checkpoints & SHA-256 Provenance

Binary model weights (`.pt`, `.pth`, `.safetensors`) are never committed to Git. All 12 frozen Milestone 4/5 checkpoints are hosted in the canonical Google Drive folder ([`1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ`](https://drive.google.com/drive/folders/1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ)) and indexed with byte sizes and SHA-256 digests in [`configs/model_registry.json`](configs/model_registry.json).

### Download & Verify Commands

```bash
# Download selected deployment stack (D03_bit_lr3e4 + C06_rscama_frozen_clip, ~1.76 GiB total)
python scripts/download_checkpoints.py --selected-only --out-dir models/checkpoints

# Download all 12 frozen checkpoints (architecture & ablation baselines + 3-seed replications)
python scripts/download_checkpoints.py --all --out-dir models/checkpoints

# Download from an optional Hugging Face Hub mirror
python scripts/download_checkpoints.py --selected-only --hf-repo <org/terrawatch-checkpoints>

# Verify local checkpoint byte sizes and SHA-256 digests offline
python scripts/download_checkpoints.py --verify-only --out-dir models/checkpoints
```

### Registry Summary (Selected Stack + Key Baselines)

| Checkpoint ID | Role | Size (MiB) | Pinned SHA-256 Digest |
|---|---|---:|---|
| **`D03_bit_lr3e4`** | **Selected Detector** (`bit_resnet18`) | 45.68 | `05345df154b4d748432bccd72a439d3eddbda0fa2e10795ecdac29cd2cd38feb` |
| **`C06_rscama_frozen_clip`** | **Selected Captioner** (`rscama_vit_b32_frozen_clip`) | 1,714.63 | `c5b80d6bf6b6b0b2628c48d47df07ad77bc086ff0004bdd7160d0b0ff5545796` |
| `A01_ef_unet` | Detector Baseline (`ef_unet`) | 29.67 | `5831a24249abf330f65a0b2c278040b2908b9137a2e95472544ccf34f91a437a` |
| `A02_fc_siam_diff` | Detector Baseline (`fc_siam_diff`) | 29.67 | `32329cf708a7fed397c96689922eca2a2f29556108c35c214a1c332326b23105` |
| `A03_siam_r18_unet` | Clean CNN Challenger (`siam_resnet18_unet`) | 59.72 | `c9d2c9c994c63411096703397ee1842cde5ef917bee43d7b974a3f47c511e586` |
| `A04_changeformer` | Transformer Baseline (`changeformer`) | 156.67 | `fe137902d7dc4ca4816ab1e777f93d1f383cd132ca4542bc23a3b96c26ea6bc7` |
| `C01_rscama_ref` | Captioner Upstream Recipe | 1,714.63 | `979cff69acb852f22e24ca1edf2daaa9bf295bf69fc5c6f447c6508fdd24d7e3` |
| `C04_rscama_adamw_cos` | Captioner Unfrozen CLIP Baseline | 1,714.63 | `415cadc4abac43108aba91dca3ae547c0b8d95c8f69d6f66776e669857297e46` |
| `Qwen/Qwen3-VL-4B-Instruct` | Frozen Selective Visual Referee (HF) | ~8.5 GB VRAM | HF revision `ebb281ec70b05090aa6165b016eac8ec08e71b17` |

*(Plus 4 multi-seed replication checkpoints `D03_bit_lr3e4_s0`, `D03_bit_lr3e4_s2026`, `A03_siam_r18_unet_s0`, `A03_siam_r18_unet_s2026` also pinned in `configs/model_registry.json`.)*

---

## 4. Expected Verification Metrics

Running `python scripts/reproduce_all.py` asserts exact consistency with the verified held-out LEVIR-MCI Test benchmarks (1,858 pairs / 121.77M pixels / 9,290 human captions) and 150-pair (185-claim) blind verification audit:

| Stage & Benchmark | Metric | Expected Verified Value | Receipt Source |
|---|---|---:|---|
| **Stage A Detector (`D03_bit_lr3e4`)** | Test Change-Class mIoU (1,858 pairs) | **75.93%** `[74.79, 77.04]` | `POC/milestone5/evidence/test_detector_and_stress/detector_test_full.json` |
| **Stage A Detector (`D03_bit_lr3e4`)** | Test Road IoU / Building IoU | **74.53%** / **77.33%** | `detector_test_full.json` |
| **Stage A Detector (`D03_bit_lr3e4`)** | Test Binary F1 / Small (`<1%`) F1 | **86.83%** / **48.88%** | `detector_test_full.json` |
| **Stage A Detector (`D03_bit_lr3e4`)** | Test ROC-AUC / PR-AUC | **0.9901** / **0.9361** | `detector_test_full.json` |
| **Stage B Captioner (`C06_rscama_frozen_clip`)** | Test BLEU-4 / ROUGE-L / METEOR | **0.6126** / **0.7324** / **0.7360** | `POC/milestone5/evidence/test_captioner_and_verifier/captioner_test_full.json` |
| **Stage B Captioner (`C06_rscama_frozen_clip`)** | Test CIDEr-D / BERTScore-F1 / NC FA | **1.3377** / **0.9490** / **3.57%** | `captioner_test_full.json` |
| **Stage D Calibrated Hybrid Verifier** | Test Proxy Precision / Selective Risk (185 claims) | **93.94%** / **6.06%** | `POC/milestone5/evidence/test_captioner_and_verifier/test_verification_summary.json` |
| **Stage D Calibrated Hybrid Verifier** | VLM Call Savings / ECE | **90.27%** (`9.73%` calls) / **0.0710** | `test_verification_summary.json` |
| **Blind Dual-Rater Human Audit (Closed 120/120)** | Hybrid Human Groundedness (`65/67`, CI `[89.75%, 99.18%]`) | **97.01%** (`2.99%` hallucination; `5.02×` lower vs. unverified) | `POC/milestone5/evidence/human_audit/human_audit_summary.json` |
| **Blind Dual-Rater Human Audit (Coverage)** | Gold Labels (`102` dual-rater + `18` blind adjudicator `SM`) | **120/120** (`0` unresolved) | `POC/milestone5/evidence/human_audit/adjudications.csv` |

---

## 5. Launching & Testing the Deployed Application

```bash
# 1. Start the FastAPI backend & Geospatial Workbench UI locally
uvicorn api.main:app --host 127.0.0.1 --port 8000

# 2. Verify live endpoints in another terminal
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/status
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pair_file": "test_000032.png", "perturbation": "clean"}'

# 3. Run the complete Milestone 5 + Milestone 6 automated test suite directly
python -m pytest -q tests/test_reproducibility_and_api.py \
  POC/milestone5/tests/test_m5_hybrid_and_cli.py \
  POC/milestone5/tests/test_m5_compute_human_audit.py
```

---

## 6. Optional Full Retraining from Raw Data (`--retrain`)

To reproduce the training pipeline from raw LEVIR-MCI archives (~61.5 minutes / ~1.0 GPU-hour for both selected models on an RTX 4060 or Tesla T4):

```bash
# 1. Acquire LEVIR-MCI (HF revision dff09c709999b5b1f1f1806024811c65a6b14dfe) into data/raw/
#    and build governed zero-leakage manifests (6,444 Train / 1,242 Val / 1,858 Test):
python -m src.data.cli audit --output outputs/data
python -m src.data.cli prepare --audit-dir outputs/data --output data/processed
python -m src.data.cli verify --processed data/processed --audit-dir outputs/data

# 2. Run detector + captioner retraining via the single entry-point script
python scripts/reproduce_all.py --retrain
```

**Determinism Note:** Both trainers call `seed_everything(seed)` (`seed=42`, per-epoch shuffle `seed + epoch * 1009`). Detector training uses `cudnn.benchmark = True` for throughput; expected 3-seed training variability is `74.23% ± 0.28%` Val Change mIoU (`D03`) and `0.6297 ± 0.0183` Val BLEU-4 (`C06`).

---

## 7. Independent Fresh-Clone Verification Log

Per the mandatory **Independent Verification** requirement, at least one team member who was not the primary repository assembler performs a clean `git clone` into a fresh directory/machine, follows only this document and `README.md`, and records the exact outcome below before final submission.

| Field | Verification Record #1 (Teammate Independent Fresh-Clone Sign-Off) | Verification Record #2 (External Non-Team Reviewer & Usability Sign-Off) |
|---|---|---|
| **Verifier Name & GitHub Handle** | **Sujal Raj Pradhan** (`@SujalPradhan`) | *External reviewer outside Group 7 — see [External User Testing Protocol](docs/external_user_testing_protocol.md)* |
| **Verification Date (UTC)** | First run `2026-12-10 16:07 UTC` (`2a76edb`); passing rerun `2026-12-11 05:48 UTC` (`75dfc8f`) | `YYYY-MM-DD HH:MM UTC` |
| **Host OS, Python & Hardware** | macOS (`Darwin 25.5.0`) · Python `3.11.9` · Apple M4, CPU only (no PyTorch installed, replay backend) | *OS · Python · Browser* |
| **Clean-Clone Workflow Executed** | `git clone` → `venv` → `pip install -r requirements.txt` → `python scripts/reproduce_all.py --offline-sample` → `uvicorn api.main:app` | Part A clean install + Part B 5-task unassisted analyst usability test |
| **Key Results Reproduced?** | **`[x] Yes`** on rerun: `overall_status: pass`, 4/4 stages PASS, 72/72 sample files SHA-256 verified, 15/15 receipt checks, pytest `28 passed + 1 skipped`; headlines `D03 75.93%`, `C06 0.6126`, `Hybrid 93.94%`, `Human 62/62` | `[ ] Yes` / `[ ] Partial` |
| **API & Workbench Smoke Check** | **`[x]`** `GET /health 200` · **`[x]`** `GET /status 200` · **`[x]`** `POST /predict 200` (multipart T1/T2) · **`[x]`** `POST /analyze 200` · **`[x]`** UI loaded on `:8000` | `[ ] Part A & B Passed` |
| **Deviations / Issues Encountered & Fixes** | First run at `2a76edb` caught 3 fresh-clone issues (Windows CRLF sample hashes on macOS, FastAPI `Request` scope under `from __future__ import annotations`, offline local-weight test); all 3 fixed in `75dfc8f` (`.gitattributes` LF lock, top-level import, `pytest.skip` without weights) and verified green on a clean macOS clone with zero manual edits. Follow-up: `pandas` added to `requirements.txt` so bare `pytest tests/` also passes cleanly. | *Record external tester observations.* |

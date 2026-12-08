# TerraWatch — System Overview

## 1. Purpose & Problem Statement

Remote-sensing analysts monitoring urban development, road construction, and structural expansion across co-registered bitemporal satellite image pairs ($T_1$ earlier, $T_2$ later) face an operational divide:

1. **Pixel-level change masks** provide precise spatial localization but require manual visual synthesis across thousands of image tiles.
2. **Neural change-captioning models** generate fluent natural-language summaries, yet unconstrained text decoders can assert non-existent structures (hallucinations), emit unverifiable object counts, or omit real changes without signaling uncertainty.
3. **Standalone Vision-Language Models (VLMs)** carry substantial VRAM and per-call latency overhead while exhibiting high selective risk when queried unconditionally on dense overhead imagery.

**TerraWatch** bridges this gap with a four-stage, provenance-tracked change analysis pipeline that pairs a compact spatial change detector with a Triton-accelerated state-space captioner, a deterministic OpenCV structural witness, and a **Calibrated Mask-First Hybrid Verifier**. Every atomic claim in a generated description is resolved into an explicit operational state—**`accept`**, **`reject`**, or **`defer`**—with full visual evidence, calibrated confidence scores, and an append-only human review log exposed through a FastAPI service and interactive Geospatial Workbench UI.

---

## 2. Final System Architecture

TerraWatch processes co-registered bitemporal imagery through four modular stages under a strict SHA-256 checkpoint and data-provenance contract:

```mermaid
flowchart LR
    IN["Bitemporal Input<br/>(T1 & T2, 256x256 RGB<br/>0.5m GSD)"] --> SA["Stage A: Change Detector<br/>D03 BIT-ResNet18<br/>(11.94M params, 3-class mask)"]
    IN --> SB["Stage B: Change Captioner<br/>C06 RSCaMa Frozen-CLIP<br/>(Triton Fused Selective Scan)"]

    SA -->|"3-Class Mask<br/>(bg / road / bldg)"| SC["Stage C: Structural Witness<br/>Atomic Claim Parser +<br/>OpenCV Inspector & Crops"]
    SB -->|"Natural-Language<br/>Change Caption"| SC

    SC -->|"Atomic Claims +<br/>Witness Metrics + Mask Stats"| SD{"Stage D: Calibrated<br/>Mask-First Hybrid Verifier<br/>(Val-Locked Rules)"}

    SD -->|"90.27% Settled Locally<br/>(Mask-First / Count / Ontology)"| OUT["Verified Claim Verdicts<br/>(ACCEPT / REJECT / DEFER)"]
    SD -->|"9.73% Ambiguous<br/>(Weak Mask / Residual NC)"| VLM["Frozen Visual Referee<br/>Qwen3-VL-4B-Instruct<br/>(tau_A=0.60, tau_R=0.75)"]
    VLM --> OUT

    OUT --> API["FastAPI REST Backend<br/>(api/main.py)<br/>/health /status /predict /analyze"]
    API --> UI["Next.js Mission-Control UI<br/>(frontend/ -> app/)<br/>Workbench, Benchmarks & Provenance"]
    API --> DB[("Append-Only SQLite<br/>Analyst Override Store")]
```

### Stage-by-Stage Responsibilities

| Stage | Model / Engine | Key Specifications | Verified Held-Out Test Performance |
|---|---|---|---|
| **Stage A — Change Detection** | `D03_bit_lr3e4` (**BIT-ResNet18**) | 11.94M params · 45.68 MiB · 3 classes (`background`, `road`, `building`) · 7.64 ms P50 (RTX 4060) | **75.93%** Chg mIoU · **86.83%** Bin F1 · **0.9901** ROC-AUC · **0.9361** PR-AUC |
| **Stage B — Change Captioning** | `C06_rscama_frozen_clip` (**RSCaMa**) | Frozen CLIP ViT-B/32 + Bidirectional Mamba (`triton_fused_exact`) + 388-word train-only vocab · 23.30 ms P50 (RTX 4060, **3.83×** faster than reference scan) | **0.6126** BLEU-4 · **0.7324** ROUGE-L · **0.7360** METEOR · **1.3377** CIDEr-D · **0.9490** BERTScore-F1 · **3.57%** Unchanged FA |
| **Stage C — Visual Evidence Witness** | Atomic Claim Parser + **OpenCV Structural Inspector** | Extracts `(object, action, location, quantity)` atomic claims, contextual $\ge 32\,\text{px}$ $T_1$/$T_2$ crops, LAB luminance shift, Sobel edge density, block anomaly, SSIM, and alignment jitter · 14.30 ms P50 (T4 host CPU) | Deterministic extraction across all 185 Test claims; zero GPU requirement |
| **Stage D — Calibrated Hybrid Verifier** | **Mask-First Hybrid Policy** + selective `Qwen3-VL-4B-Instruct` | Validation-locked thresholds ($\tau_A = 0.60, \tau_R = 0.75$, `mask_alarm_px = 50`, `weak_mask_escalate_px = 200`); deterministic deferral for exact numeric counts and out-of-ontology claims | **93.94%** proxy precision (**6.06%** selective risk, 4.37× lower than unverified captions) · **90.27%** VLM call savings · **0.0710** ECE · **100.0%** (`62/62`) consensus human groundedness (`62/67 = 92.54%` worst-case bound) |

---

## 3. Deployed Components

TerraWatch is packaged as a unified, cross-hardware application with five deployment targets engineered for local workstations, containers, serverless cloud free tiers, and GPU notebooks:

| Component | Location | Runtime / Technology | Role & Capabilities |
|---|---|---|---|
| **REST Inference & Audit API** | [`api/main.py`](../api/main.py) | FastAPI + Uvicorn + Pydantic + SQLite | Serves `/health`, `/status`, `/api/meta`, `/analyze`, `/predict` (JSON & multipart upload), `/api/reviews`, `/api/review`, `/api/export`, and OpenAPI `/docs` |
| **Cross-Hardware Runtime Selector** | [`src/inference/hardware.py`](../src/inference/hardware.py) | PyTorch / Triton / OpenVINO / OpenCV | Auto-detects NVIDIA CUDA (+ Triton), Apple Silicon MPS, Intel Arc XPU / OpenVINO NPU, CPU, or zero-weight Sample-Replay mode |
| **Mission-Control Workbench UI** | [`frontend/`](../frontend/) → [`app/`](../app/) | Next.js 15 + React 19 + TypeScript + Tailwind + shadcn/ui + Framer Motion + Recharts + Adobe Fonts | Obsidian aerospace workbench with 3 routes (`/`, `/analytics/`, `/provenance/`), interactive Before/After wipe comparator, 4-panel strip, 1×–3× zoom, mask opacity HUD, 8-condition live perturbation simulator, custom image upload modal, blind GT drawer, Recharts benchmark suite, and append-only SQLite analyst override log |
| **Docker Auto-Hardware Container** | [`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml), [`deployment/docker-entrypoint.sh`](../deployment/docker-entrypoint.sh) | Python 3.11-slim + `cpu` / `cuda` / `intel` profiles | Hardware-aware entrypoint supporting automatic checkpoint download and `uvicorn` serving on port `8000` |
| **Serverless & Hosted Packages** | [`deployment/cloudrun/`](../deployment/cloudrun/), [`deployment/huggingface_spaces/`](../deployment/huggingface_spaces/) | GCP Cloud Run (scale-to-zero, port `8080`) & HF Spaces Docker (non-root uid `1000`, port `7860`) | Pre-configured, zero-idle-cost production manifests ready for cloud deployment |
| **Interactive GPU Notebook** | [`notebooks/TerraWatch_M6_Live_Demo.ipynb`](../notebooks/TerraWatch_M6_Live_Demo.ipynb) | Google Colab / Kaggle (Tesla T4 / L4) | One-click GPU inference using pretrained SHA-256 checkpoints with inline visual trace rendering |

---

## 4. Validated Operational Scope

TerraWatch is engineered and empirically validated as a **human-in-the-loop road-and-building change-analysis workbench for high-resolution ($\approx 0.5\,\text{m}$ GSD), near-nadir, cloud-free, co-registered RGB urban and suburban imagery**.

| Operational Domain | Readiness Status | Empirical Basis & Analyst Guidance |
|---|---|---|
| **Medium & large road/building changes** (`>1,000 px` / `>250 m²` at `0.5 m` GSD) | **Validated Primary Scope** | `87.68%` Binary F1 on `>4,000 px` and `73.80%` on `1,001–4,000 px` LEVIR-MCI Test scenes; primary domain for analyst triage |
| **Small & tiny structural edits** (`<655 px` / `<164 m²`; tiny `<250 px` / `<62.5 m²`) | **Advisory-Flagged (High Miss Sensitivity)** | `48.88%` F1 on `<1%` tile area (`12.99%` on `1–250 px`). The API and UI emit explicit small-change advisories so analysts never equate a `no_change` output with absolute proof against minor sheds or extensions |
| **Non-road/building land-cover changes** (trees, water, vegetation, bare soil, playgrounds) | **Explicitly Out of Ontology (`defer`)** | SECOND-CC zero-shot dissection confirms `70.46%` non-building pixel share; TerraWatch is scoped strictly for road/building monitoring (not general-purpose multi-class CD) and routes out-of-ontology text claims to `defer` |
| **Exact numeric counts** (e.g., *"two houses"*) | **Deterministic `defer`** | Semantic segmentation masks do not separate touching instances; the parser triggers `T_exact_numeric_count` and routes exact counts to human visual inspection |
| **Severe optical blur (`r >= 2.0`), cloud haze (`>=15%`), or misregistration (`>=4 px`)** | **Pre-Screening Recommended** | `D03` outperforms `A03` on 12 of 17 stress conditions (including `+33.63` mIoU at blur `r=2.0`), while heavy haze (`62.66%` mIoU) and `8 px` shift (`50.51%` mIoU) require standard cloud masking and co-registration upstream |

---

## 5. Documentation Map

- **[Technical Documentation](technical_doc.md)** — Complete engineering specification covering environment setup, data pipeline, model architectures, training/evaluation summaries, inference flow, deployment, design trade-offs, monitoring, and reproducibility.
- **[User Guide](user_guide.md)** — Non-technical analyst handbook for operating the TerraWatch Geospatial Workbench UI.
- **[API Reference](api_doc.md)** — Complete REST endpoint contracts, request/response schemas, and `curl` / Python examples.
- **[Licensing & Citations](LICENSES.md)** — MIT code license, dataset governance terms, upstream model licenses, and BibTeX citations.
- **[Reproducibility Guide](../REPRODUCIBILITY.md)** — Clean-room `clone → setup → download → run → test` workflow and independent fresh-clone verification log.

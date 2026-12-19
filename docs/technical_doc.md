# TerraWatch — Technical Documentation

This document specifies the complete engineering architecture, environment configuration, data governance pipeline, model training and evaluation protocols, inference contracts, deployment topologies, and reproducibility procedures for **TerraWatch** (IIT Madras BS DSAI Lab, BSDA4001 — Group 7).

---

## 1. Environment Setup

### 1.1 Runtime & Software Requirements

| Layer | Recommended Specification | Notes |
|---|---|---|
| **Python** | `3.10` – `3.12` (verified on `3.11` / `3.13` in M4–M5 receipts) | Use a dedicated virtual environment (`venv` or `conda`) |
| **Operating System** | Linux (Ubuntu 22.04+), Windows 10/11, macOS 14+ (Apple Silicon) | Cross-platform path handling via `pathlib.Path`; zero hard-coded local paths |
| **Core Serving & Verification** | `fastapi`, `uvicorn`, `pydantic`, `numpy`, `pillow`, `opencv-python-headless`, `scipy`, `scikit-learn`, `gdown`, `pyyaml`, `pytest` | Installed via root [`requirements.txt`](../requirements.txt) |
| **Deep Learning Runtime** | `torch >= 2.8.0`, `torchvision >= 0.23.0` | Install matching wheel for CUDA, MPS, Intel XPU/OpenVINO, or CPU |
| **Triton Fused Scan (CUDA)** | `triton >= 3.6.0` (Linux CUDA GPUs) | Enables `triton_fused_exact` (10.2× training / 3.83× inference speedup for RSCaMa); non-CUDA platforms fall back automatically to the exact PyTorch reference scan |
| **Stage-Specific Environments** | [`requirements-detector.txt`](../requirements-detector.txt), [`requirements-captioner.txt`](../requirements-captioner.txt) (`transformers==4.39.3`), [`requirements-referee.txt`](../requirements-referee.txt) (`transformers>=4.57` / `5.x`) | Captioner and Qwen3-VL referee use isolated `transformers` pins and exchange SHA-256 verified JSONL payloads |

### 1.2 Cross-Hardware Acceleration Matrix

[`src/inference/hardware.py`](../src/inference/hardware.py) automatically probes host compute hardware in priority order (overridable via `TERRAWATCH_DEVICE=auto|cuda|mps|xpu|openvino|cpu|replay`):

| Priority | Backend | Detection Probe | Active Runtime Behavior | Measured Reference Speed (Batch 1) |
|---:|---|---|---|---|
| 1 | **NVIDIA CUDA (+ Triton)** | `torch.cuda.is_available()` + `import triton` | Full live `D03` (bf16/fp16) + `C06` (`triton_fused_exact` scan) + Stage C Witness + optional `Qwen3-VL-4B` (requires $\ge 12\text{ GB}$ VRAM for co-resident referee) | RTX 4060: `D03` **7.64 ms**, `C06` **23.30 ms** P50; Colab T4: `D03` **16.93 ms**, `Qwen3-VL` **243.7 ms** P50 |
| 2 | **Apple Silicon MPS** | `torch.backends.mps.is_available()` | Live `D03` + `C06` (PyTorch reference scan) + Stage C Witness on unified memory | Apple M4 MPS: `D03` **20.52 ms**, `C06` (42-step upper bound) **193.86 ms** P50 |
| 3 | **Intel Arc GPU / Intel NPU** | `torch.xpu.is_available()` / `openvino.Core().available_devices` | Live `D03` + `C06` via Intel XPU / OpenVINO acceleration + Stage C Witness | Auto-detected when Intel XPU or OpenVINO runtime is installed |
| 4 | **CPU Execution** | `torch` available, no GPU accelerator | Live `D03` + `C06` (reference scan) + Stage C Witness on host CPU | Apple M4 CPU: `D03` **43.87 ms**, Witness **5.72 ms** P50 |
| 5 | **Zero-Weight Sample Replay** | Lightweight container / no checkpoints or PyTorch | Serves bundled authentic held-out Test traces (`data/samples/`) + live OpenCV Stage C Witness + live M5 Hybrid Verifier + live 8-condition perturbation simulator | Sub-50 ms response on 2 vCPU serverless free tiers (GCP Cloud Run / HF Spaces) |

### 1.3 Installation Commands

```bash
# 1. Clone and create virtual environment
git clone https://github.com/shoaib2000857/Group-7-DS-and-AI-Lab-Project.git
cd Group-7-DS-and-AI-Lab-Project
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Install base application, API, verification, and test dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Optional: install hardware-matched PyTorch for live neural inference
# NVIDIA CUDA 12.4:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# CPU / Apple Silicon MPS:
pip install torch torchvision
# Intel Arc / OpenVINO (optional):
pip install openvino
```

---

## 2. Data Pipeline

### 2.1 Governed Datasets & Zero-Leakage Splits

All dataset metadata, revisions, and license dispositions are codified in [`configs/datasets.yaml`](../configs/datasets.yaml) and enforced by [`src/data/`](../src/data/). Raw satellite archives are never committed to Git; `data/samples/` bundles 8 curated held-out Test trace packages so the application and offline verification suite execute cleanly immediately after cloning.

| Dataset Partition | Upstream Source & Pinned Revision | Pairs | Reference Captions | Supervised Classes | Role |
|---|---|---:|---:|---|---|
| **LEVIR-MCI Train** | Hugging Face `lcybuaa/LEVIR-MCI` (`dff09c709999b5b1f1f1806024811c65a6b14dfe`) | **6,444** | 32,220 (5/pair) | `background`, `road`, `building` | Model training; sole source of the 388-token captioner vocabulary (`min_freq = 5`) |
| **LEVIR-MCI Validation** | Same pinned LEVIR-MCI release | **1,242** (610 chg / 632 unchg) | 6,210 | `background`, `road`, `building` | Architecture & hyperparameter selection, robustness ladder, 120-pair (147-claim) verifier calibration |
| **LEVIR-MCI Test** | Same pinned LEVIR-MCI release | **1,858** (934 chg / 924 unchg) | 9,290 | `background`, `road`, `building` | Single-pass held-out benchmark (121.77M pixels) + 150-pair (185-claim) blind verification audit |
| **SECOND-CC-AUG Val / Test** | Zenodo [`16937571`](https://doi.org/10.5281/zenodo.16937571) (`md5:ca930ddb819d68a797938b940d1711f1`) | **530** Val + **1,142** Test | n/a | 6 classes (`building`, `non_vegetated_ground`, `low_vegetation`, `tree`, `water`, `playground`) | Zero-shot cross-dataset semantic transfer dissection (3,241-pair train split strictly unused) |

### 2.2 Preprocessing & Provenance Enforcement

- **Spatial Resolution & Encoding:** LEVIR-MCI tiles are `256 × 256` RGB images at nominal `0.5 m` ground sample distance (GSD). Ground-truth masks use deterministic integer encoding: `0` (`background`), `128` (`road`), and `255` (`building`), mapped to class indices `{0, 1, 2}` across all loaders and evaluators.
- **Stage-Specific Normalization:**
  - Stage A (`D03` BIT-ResNet18): `256 × 256` RGB scaled to `[-1, 1]`. Training uses paired random horizontal/vertical flips (`aug=flip`).
  - Stage B (`C06` RSCaMa): `224 × 224` RGB normalized with OpenAI CLIP ViT-B/32 mean/std statistics. Captions are tokenized with the strict 388-word train-only vocabulary (`max_len = 42`).
  - Stage C (OpenCV Witness): Operates directly on `uint8` `256 × 256` RGB arrays converted internally to CIE-LAB and grayscale for illumination-robust edge, SSIM, and alignment-jitter analysis.
- **Anti-Leakage Manifests:** `portable_data_receipt.json` locks the SHA-256 digests of the ordered pair-identifier lists (Train digest `2e38e5e22aa27c5b...`, Validation digest `bf165d95ac0a6a4f...`). Every full-data trainer asserts exact partition counts (`6,444 / 1,242 / 1,858`) and zero cross-split overlap. Inference workers receive only `(T1, T2)` pixels; ground-truth masks and captions are read solely by offline evaluation scripts.
- **Governance Exclusions:** `WHU-CDC` is marked `training_eligible: false` in `configs/datasets.yaml` due to an unverified derivative caption license. See [`docs/LICENSES.md`](LICENSES.md) for complete dataset licensing terms.

---

## 3. Model Architecture

### 3.1 Four-Stage Pipeline Architecture

```mermaid
flowchart TD
    subgraph Input["Input Layer"]
        T1["T1 Image (256x256 RGB)"]
        T2["T2 Image (256x256 RGB)"]
    end

    subgraph StageA["Stage A: Spatial Change Detection (D03_bit_lr3e4)"]
        BB["Siamese ResNet-18 Backbone<br/>(ImageNet Pretrained)"]
        TOK["Semantic Tokenizer (L=4 tokens/date)<br/>+ Bitemporal Transformer Encoder/Decoder"]
        HEAD["Elementwise |F1 - F2| + 3-Class Head<br/>(11.94M params, 17.45 GFLOPs)"]
        BB --> TOK --> HEAD
    end

    subgraph StageB["Stage B: Change Captioning (C06_rscama_frozen_clip)"]
        CLIP["Dual Frozen CLIP ViT-B/32<br/>(151.28M frozen params, 224x224)"]
        MAMBA["Bidirectional Spatial-Temporal Mamba<br/>(Exact Fused Triton Selective Scan)"]
        DEC["1-Layer Transformer Decoder<br/>(388-word train-only vocab, max_len=42)"]
        CLIP --> MAMBA --> DEC
    end

    subgraph StageC["Stage C: Structural Witness & Claim Parser"]
        PARSE["Atomic Claim Parser<br/>(object, action, location, quantity)"]
        CV["OpenCV Visual Inspector<br/>(>=32px Crops, PMR, Delta-LAB, Sobel, SSIM, Jitter)"]
    end

    subgraph StageD["Stage D: Calibrated Mask-First Hybrid Verifier"]
        GATE{"Deterministic Mask &<br/>Ontology/Count Rules<br/>(mask_alarm_px=50, weak=200)"}
        REF["Frozen Qwen3-VL-4B-Instruct<br/>Single-Token Logit Softmax {A,B,C}<br/>(tau_A=0.60, tau_R=0.75)"]
        VER["Final Verdict: ACCEPT / REJECT / DEFER<br/>+ Calibrated Confidence + Evidence Bundle"]
        GATE -->|"90.27% Resolved Locally"| VER
        GATE -->|"9.73% Escalated"| REF --> VER
    end

    T1 & T2 --> BB
    T1 & T2 --> CLIP
    HEAD -->|"3-Class Mask"| CV
    HEAD -->|"Class Pixel Counts"| GATE
    DEC -->|"Raw Caption"| PARSE
    PARSE -->|"Atomic Claims"| CV
    PARSE -->|"Triggers (Count / Ontology)"| GATE
    CV -->|"Witness Metrics + Crops"| GATE
```

### 3.2 Selected Component Specifications & Hyperparameters

| Component | Identifier & Implementation | Architecture Details | Locked Hyperparameters |
|---|---|---|---|
| **Stage A Detector** | `D03_bit_lr3e4` ([`src/models/detector_architectures.py`](../src/models/detector_architectures.py)) | Siamese ResNet-18 backbone + semantic tokenizer ($L=4$ tokens) + bitemporal Transformer encoder/decoder + 3-class segmentation head. **11,944,043** params (45.68 MiB; 17.45 GFLOPs/pair). | AdamW (`head_lr=3e-4`, `backbone_lr=3e-5`, `wd=0.01`), Cosine schedule, Focal ($\gamma=2, w=[0.10, 0.45, 0.45]$) + Soft Dice, 5-epoch backbone freeze, effective batch 32 (`16×2`), grad clip `1.0`, bf16 AMP, 35-epoch cap (early stopped at 32; best epoch 24). |
| **Stage B Captioner** | `C06_rscama_frozen_clip` ([`src/models/captioner.py`](../src/models/captioner.py)) | Frozen CLIP ViT-B/32 dual visual encoder (151.28M) + bidirectional Mamba spatial-temporal fusion (231.90M active SSM params) using `triton_fused_exact` + 1-layer Transformer decoder (13.63M) over 388-word train-only vocabulary. Total recorded: 898.81M (245.53M trainable; 1,714.63 MiB). | AdamW (`lr=1e-4`, `wd=0.01`), Cosine schedule, Cross-Entropy (`label_smoothing=0.0`), `freeze_encoder=True`, batch size 12, grad clip `5.0`, fp16 AMP, 8 epochs (best epoch 6). |
| **Stage C Witness** | Atomic Parser + OpenCV Witness ([`src/models/claims.py`](../src/models/claims.py), [`src/evidence/visual_inspector.py`](../src/evidence/visual_inspector.py)) | Decomposes captions into `(object, action, location, quantity)` atomic claims; extracts contextual crops ($\ge 32\text{ px}$, `25%` padding) and computes Patch Match Ratio (PMR), CIE-LAB luminance shift, Sobel edge density, block anomaly, SSIM, rectilinearity, and sub-pixel alignment jitter. | `min_crop_size=32`, `crop_padding_fraction=0.25`, `mask_alarm_px=50`. Pure CPU deterministic execution (14.30 ms P50 on T4 host CPU; 5.72 ms P50 on Apple M4 CPU). |
| **Stage D Hybrid Verifier** | Calibrated Mask-First Hybrid ([`src/inference/verification_pipeline.py`](../src/inference/verification_pipeline.py)) | Deterministic mask-first routing paired with selective escalation to frozen `Qwen/Qwen3-VL-4B-Instruct` (4.44B params, HF rev `ebb281ec70b0`, single-forward-pass softmax over `{A: accept, B: reject, C: defer}` via `logits_to_keep=1`). | Locked on Validation (120 pairs / 147 claims): `tau_accept=0.60`, `tau_reject=0.75`, `mask_alarm_px=50`, `weak_mask_escalate_px=200`, `residual_no_change_escalate_px=10`. Deterministic `defer` on `T_exact_numeric_count` and `T_out_of_mask_ontology`. |

---

## 4. Training Summary (Milestone 4)

The Milestone 4 controlled training campaign executed **33 full-data runs** (24 detector runs and 9 captioner runs; **681 total epochs**; **16.63 GPU-hours** total across RTX 4060 8 GB, Colab Tesla T4 15 GB, and Colab L4 24 GB) on the governed 6,444-pair LEVIR-MCI training split, with strict model selection on the 1,242-pair validation split:

- **Detector Sweep (`D01`–`D16` & `A01`–`A04`):** Evaluated 5 architectures (`A01_ef_unet`, `A02_fc_siam_diff`, `A03_siam_r18_unet`, `A04_changeformer`, `bit_resnet18`) plus a 16-run one-factor-at-a-time BIT sweep covering learning rate, weight decay, effective batch size, LR schedule, loss function, backbone warm-up freeze, and augmentation.
  - **Key Finding:** Differential learning rates (`3e-4` head / `3e-5` backbone) delivered the largest BIT improvement (`+2.72` pts Val mIoU over `D01`, cutting Val FA@50px from `18.04%` to `6.80%`), while Focal + Soft Dice outperformed weighted cross-entropy by `+7.95` mIoU points.
  - **Selected Checkpoint (`D03_bit_lr3e4`):** Trained in **31.2 min** on RTX 4060 (`58.6 s/ep`, `2,287 MB` peak VRAM); Val Change-Class mIoU = **74.54%** (3-seed stability across seeds `42, 0, 2026`: **74.23% ± 0.28%**). Selected over clean-CNN challenger `A03` (`75.02%` Val) based on decisive blur resilience (`+12.38` to `+30.37` pts Val mIoU), lower clean Val false alarms (`6.80%` vs `8.54%`), and stronger zero-shot SECOND-CC recall.
- **Captioner Sweep (`C01`–`C07`) & Triton Kernel Engineering:** Engineered an exact fused Triton selective-scan kernel (`triton_fused_exact`) matching FP32 reference gradients within `1.2e-7` to `4.4e-7` relative error, cutting per-epoch training time on a Tesla T4 from `38.5 min` (`2,310 s`) to **`227 s`**—a **10.2× training speedup** that reduced the 9-run captioner matrix from an estimated 37 GPU-hours to **3.88 GPU-hours**.
  - **Selected Checkpoint (`C06_rscama_frozen_clip`):** Trained in **30.3 min** on Tesla T4 (`4,820 MB` peak VRAM, `649 MB` lower than unfrozen CLIP); Val BLEU-4 = **0.6358** (3-seed stability: **0.6297 ± 0.0183**), Val ROUGE-L = **0.7405**, Val Unchanged FA = **3.32%**.
- **Single-Pass Selected Retraining Budget:** Reproducing both selected checkpoints (`D03` + `C06`) once from scratch takes **61.5 minutes (~1.0 GPU-hour)**.

---

## 5. Evaluation Summary (Milestone 5)

All evaluations were executed in a single pass on frozen Milestone 4 checkpoints (SHA-256 verified before loading) across **1,858 held-out LEVIR-MCI Test pairs** (`121.77M` pixels; `9,290` reference captions), **1,672 SECOND-CC-AUG pairs**, a **17-condition deterministic perturbation suite**, and a **150-pair (185-claim) blind verification audit** paired with a **240-rating blind human audit**.

### 5.1 Stage A — Change Detection (1,858 Held-Out Test Pairs)

| Model | Params (M) | Chg mIoU (%) | 95% Bootstrap CI | Road IoU (%) | Bldg IoU (%) | Bin F1 (%) | Small (<1%) F1 (%) | ROC-AUC | PR-AUC | FA@50px (%) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`D03_bit_lr3e4` (Selected)** | 11.94 | **75.93** | `[74.79, 77.04]` | **74.53** | **77.33** | **86.83** | 48.88 | **0.9901** | **0.9361** | 10.28 |
| `A03_siam_r18_unet` | 15.63 | 76.73 | `[75.55, 77.84]` | 74.94 | 78.52 | 87.49 | 49.10 | 0.9909 | 0.9411 | 8.23 |
| `A01_ef_unet` | 7.76 | 77.36 | `[76.19, 78.45]` | 75.62 | 79.11 | 87.73 | 51.17 | 0.9913 | 0.9434 | 7.68 |
| `A02_fc_siam_diff` | 7.76 | 74.48 | `[73.03, 75.83]` | 72.71 | 76.25 | 85.81 | 54.77 | 0.9890 | 0.9335 | 4.55 |
| `A04_changeformer` | 41.04 | 74.38 | `[73.08, 75.55]` | 72.26 | 76.50 | 85.99 | 46.63 | 0.9889 | 0.9274 | 9.52 |
| `otsu_diff` (Non-Learning Control) | 0.00 | n/a | n/a | n/a | n/a | 14.20 | n/a | 0.5559 | 0.1148 | 100.00 |

- **Class Separation:** Road-vs-building confusion is minimal (`0.23%` of road pixels predicted as building; `0.32%` of building pixels predicted as road).
- **Scale Sensitivity (Operational Boundary):** `D03` achieves `87.68%` F1 on large changes (`>4,000 px` / `>1,000 m²`) and `73.80%` on medium changes (`1,001–4,000 px`), tapering to `62.92%` on `251–1,000 px`, `48.88%` on `<1%` tile area (`<655 px` / `<164 m²`), and `12.99%` on tiny edits (`1–250 px` / `<62.5 m²`). Consequently, TerraWatch displays an explicit small-change advisory whenever predicted footprint falls below `655 px` (`164 m²`), reinforcing that a `no_change` output signifies absence of large road/building construction rather than absolute ground stability for minor sheds or extensions.

### 5.2 Stage B — Change Captioning (1,858 Held-Out Test Pairs)

| Model | BLEU-4 | Changed BLEU-4 | ROUGE-L | METEOR | CIDEr-D | BERTScore-F1 | NC FA (%) | Changed Miss (%) | Obj Hall (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C06_rscama_frozen_clip` (Selected)** | **0.6126** | 0.3686 | **0.7324** | **0.7360** | **1.3377** | **0.9490** | **3.57** | 11.78 | **4.93** |
| `C00_rscama_released` (External Ref) | 0.6551 | 0.4004 | 0.7556 | 0.7560 | 1.3930 | 0.9514 | 1.19 | 12.31 | 2.73 |
| `C04_rscama_adamw_cos` (Unfrozen) | 0.6101 | 0.4077 | 0.7381 | 0.7430 | 1.3530 | 0.9507 | 5.74 | 6.53 | 6.22 |
| `C01_rscama_ref` (Upstream Recipe) | 0.6135 | 0.3759 | 0.7152 | 0.7199 | 1.2819 | 0.9460 | 9.42 | 5.14 | 8.93 |
| `bit_mask_template` (Deterministic) | 0.4893 | 0.1613 | 0.6427 | 0.6435 | 1.0734 | 0.9398 | 10.28 | 3.00 | 11.66 |
| `always_no_change` (Control) | 0.5101 | 0.0001 | 0.6019 | 0.5623 | 1.0130 | 0.9291 | 0.00 | 100.00 | 0.00 |

- **Triton Inference Acceleration:** On RTX 4060, `triton_fused_exact` reduces `C06` P50 inference latency from `89.35 ms` to **`23.30 ms`** (**3.83× speedup**).
- **Distinguishing Caption Similarity from Factual Correctness:** Text similarity metrics (`BLEU-4`, `ROUGE-L`, `METEOR`, `CIDEr-D`, `BERTScore-F1`) quantify lexical/embedding proximity to reference sentences and cannot independently guarantee factual accuracy—the trivial `always_no_change` control still scores `0.5101` BLEU-4 and `0.9291` BERTScore-F1. TerraWatch therefore tracks factual reliability separately via four orthogonal axes: unchanged-scene false alarms (`NC FA = 3.57%`), missed changes (`11.78%`), class-level object hallucinations (`4.93%`), and downstream Stage D claim verification with deterministic exact-count deferral (`T_exact_numeric_count`) and blind human groundedness auditing.

### 5.3 Stage D — Calibrated Mask-First Hybrid Verification & Blind Human Audit

| Policy (150 Stratified Test Pairs, 185 Atomic Claims) | Accept (%) | Defer (%) | Reject (%) | Proxy Precision (%) | Selective Risk (%) | Contradicted Catch (%) | VLM Call Rate (%) | ECE $\downarrow$ | Brier $\downarrow$ | AURC $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1. Unverified Captioner` | 100.0 | 0.0 | 0.0 | 73.51 | 26.49 | 0.00 | 0.0 | n/a | n/a | n/a |
| `3. Witness-Only Checker` | 51.9 | 10.3 | 37.8 | 73.96 | 26.04 | 16.67 | 0.0 | n/a | n/a | n/a |
| `4. Direct Qwen3-VL (tau=0.70)` | 46.0 | 43.2 | 10.8 | 78.82 | 21.18 | 3.33 | 100.0 | 0.3000 | 0.3142 | 0.2024 |
| `5. 4-View Reinspection-All` | 55.1 | 29.7 | 15.1 | 69.61 | 30.39 | 3.33 | 100.0 | 0.4464 | 0.4417 | 0.2298 |
| `2. BIT Mask-Only Checker` | 76.8 | 10.3 | 13.0 | 93.66 | 6.34 | 70.00 | 0.0 | n/a | n/a | n/a |
| **`7. M5 Calibrated Mask-First Hybrid`** | **71.4** | **15.1** | **13.5** | **93.94** | **6.06** | **70.00** | **9.73 (-90.27%)** | **0.0710** | **0.1041** | **0.0948** |

- **Proxy vs. Human-Verified Evaluation Regimes:** Automated proxy labels derived from 2-class road/building ground-truth masks serve as an objective policy-ranking benchmark (`93.94%` hybrid precision, `6.06%` selective risk — **4.37× lower risk** than unverified captions and **3.50× lower** than unconditional Qwen3-VL, at **$0.0122 per 1,000 pairs** mixed-platform T4 estimate vs. `$0.0519` for Direct Qwen3-VL). Because mask proxies cannot validate non-road/building terms (e.g., *"in the woods"*), proxy and closed `120/120` human gold labels agree on `70.83%` of claims ($\kappa = 0.365$).
- **Blind Dual-Rater Human Audit (Closed 120/120 Gold Labels, 0 Unresolved):** Four raters (`SSSM`, `PA`, `SS`, `SRP`) rated 60 claims each blind to all model outputs (`85.0%` pooled exact agreement, `102/120` consensus claims, $\kappa = 0.384$, `100%` error-category agreement on contradicted claims), and all `18` inter-rater disagreements were independently adjudicated blind by non-team adjudicator **`SM`** (`POC/milestone5/evidence/human_audit/adjudications.csv`, `0` unresolved). Across all `120/120` closed gold labels, the Calibrated Mask-First Hybrid achieves **`97.01%` (`65/67`, Wilson 95% CI `[89.75%, 99.18%]`) human-verified groundedness** with a **`2.99%` hallucination rate**—**`5.02×` lower** than unverified captions (`15.00%`, `102/120`), **`6.15×` lower** than Direct `Qwen3-VL-4B` (`18.37%`, `40/49`), and **`8.12×` lower** than 4-view VLM reinspection (`24.24%`, `50/66`).

### 5.4 Robustness & Cross-Dataset Generalization

- **17-Condition Held-Out Test Perturbation Suite (`D03` vs. `A03`):** `D03` outperforms `A03` on **12 of 17 conditions**, maintaining `72.10%` mIoU at blur `r=1.0` (`+11.98` pts over `A03`), `40.54%` at heavy blur `r=2.0` (**`+33.63` pts** over `A03`'s `6.91%`), `71.98%` under `0.5×` downscaling (`+12.03` pts), and `65.66%` under sensor noise $\sigma=15$ (`+4.57` pts). Localized `15%` cloud haze on $T_2$ is the primary stress boundary where `A03` leads (`69.13%` vs. `62.66%` mIoU), motivating cloud screening upstream.
- **Captioner 200-Pair Corruption Probe:** `C06` remains stable across blur (`0.5373` vs. `0.5482` clean BLEU-4), darkening (`0.5508`), and haze (`0.5487`).
- **SECOND-CC-AUG Zero-Shot Transfer (`1,142` Test Pairs):** 6-class semantic dissection establishes that **70.46%** of SECOND-CC changed pixels belong to classes outside LEVIR-MCI's road/building ontology (`non_vegetated_ground` `32.95%`, `low_vegetation` `25.56%`, `tree` `9.81%`, `water` `1.51%`, `playground` `0.62%`). On the overlapping `building` class, `D03` attains `22.80%` zero-shot recall (`88%` accurately labeled building) and `23.17%` aggregate any-change F1 (`+5.46` pts above `A03`). This quantitatively anchors TerraWatch's operational scope: reliable road/building monitoring on `0.5 m` urban/suburban imagery, with multi-region or multi-class deployment requiring domain fine-tuning.

---

## 6. Inference Pipeline

### 6.1 End-to-End Request Flow

1. **Input Ingestion:** Accepts either a curated `pair_id` / `pair_file`, random held-out Test sampling, base64 JSON (`t1_b64`, `t2_b64`), or multipart file upload (`t1`, `t2`), plus an optional deterministic `perturbation` ID (`clean`, `blur_r1.0`, `blur_r2.0`, `downscale_0.5x`, `noise_sigma15`, `brightness_0.75x`, `shift_4px`, `cloud_haze_15pct`).
2. **Preprocessing & Perturbation:** Images are decoded to `256 × 256` RGB `uint8` arrays; requested stress perturbations are applied deterministically (`seed=2026`).
3. **Stage A & B Execution:**
   - *Live Neural Mode* (checkpoints present + PyTorch available): runs `D03_bit_lr3e4` (3-class mask + road/building pixel area in px and $\text{m}^2$) and `C06_rscama_frozen_clip` (caption via Triton fused scan on CUDA or reference scan on MPS/XPU/CPU).
   - *Sample-Replay / Lightweight Fallback Mode*: loads bundled held-out Test trace masks/captions (or runs live OpenCV difference segmentation for custom uploads) and executes live Stage C Witness + Stage D Calibrated Hybrid Verifier.
4. **Stage C & D Execution:** Extracts atomic claims, generates $\ge 32\text{ px}$ $T_1$/$T_2$ contextual crops and OpenCV structural diagnostics, evaluates mask-first hybrid gating rules (escalating ambiguous claims to `Qwen3-VL-4B` when `TERRAWATCH_ENABLE_VLM=true`), attaches operational scope & small-change advisories, and returns the structured JSON response.

### 6.2 Python & `curl` Inference Snippets

**Python client example:**

```python
import requests

BASE_URL = "http://127.0.0.1:8000"

# 1. Inspect runtime hardware & loaded checkpoints
status = requests.get(f"{BASE_URL}/status", timeout=10).json()
print("Runtime mode:", status["mode"], "| Hardware:", status["hardware"]["selected_backend"])

# 2. Run inference on a held-out Test showcase pair with optional blur perturbation
resp = requests.post(
    f"{BASE_URL}/predict",
    json={"pair_file": "test_000032.png", "perturbation": "clean"},
    timeout=30,
)
resp.raise_for_status()
result = resp.json()
print("Caption:", result["generated_caption"])
print("Overall Outcome:", result["overall_outcome"])
for claim in result["claims"]:
    dec = claim["decision"]
    print(f"  - [{dec['outcome'].upper()}] {claim['source_span']} (route={dec['route_reason']})")
```

**`curl` multipart custom upload example:**

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "t1=@data/samples/test_accepted_building__levir_mci_test_test_000032/T1.png" \
  -F "t2=@data/samples/test_accepted_building__levir_mci_test_test_000032/T2.png" \
  -F "perturbation=clean"
```

---

## 7. Deployment Details

TerraWatch supports five production-ready deployment topologies documented in [`deployment/README.md`](../deployment/README.md):

| Target | Entry Point / Manifest | Default Port | Compute Tier | Highlights |
|---|---|---|---|---|
| **1. Local FastAPI + Workbench UI** | `uvicorn api.main:app --host 0.0.0.0 --port 8000` | `8000` | CUDA / MPS / Intel XPU / CPU / Replay | Next.js 15 Mission-Control UI at `/` (`/analytics/`, `/provenance/`), Swagger API docs at `/docs`, live SQLite audit store |
| **2. Docker Auto-Hardware Container** | [`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml), [`deployment/docker-entrypoint.sh`](../deployment/docker-entrypoint.sh) | `8000` | `cpu`, `cuda`, or `intel` (`/dev/dri`) profiles | Startup hardware probe sets `TERRAWATCH_DEVICE`; optional `TERRAWATCH_AUTO_DOWNLOAD=true` fetches SHA-256 checkpoints |
| **3. GCP Cloud Run (Serverless)** | [`deployment/cloudrun/Dockerfile.cloudrun`](../deployment/cloudrun/Dockerfile.cloudrun), [`service.yaml`](../deployment/cloudrun/service.yaml), `deploy.sh` / `deploy.ps1` | `8080` (`$PORT`) | Serverless CPU (`2 vCPU`, `2 GiB RAM`, `minScale: 0`, `maxScale: 2`) | Free-tier friendly (`2M req/mo`), `<3s` cold start, pre-bundled `data/samples/`, `/health` liveness & startup probes |
| **4. Hugging Face Spaces** | [`deployment/huggingface_spaces/Dockerfile`](../deployment/huggingface_spaces/Dockerfile), `README.md`, `app.py` | `7860` | HF CPU Basic (free) or ZeroGPU / T4 | Compliant non-root user (`uid 1000`), YAML SDK frontmatter (`sdk: docker`) |
| **5. Google Colab / Kaggle GPU Notebook** | [`notebooks/TerraWatch_M6_Live_Demo.ipynb`](../notebooks/TerraWatch_M6_Live_Demo.ipynb) | Interactive / Tunnel | Tesla T4 (15 GB) or L4 (24 GB) | Downloads pretrained `D03` + `C06` checkpoints with SHA-256 verification and runs full GPU inference inline |

---

## 8. System Design Considerations

- **Strict Stage Modularity:** Detector (`src/models/detector_architectures.py`), captioner (`src/models/captioner.py`), claim parser (`src/models/claims.py`), structural witness (`src/evidence/visual_inspector.py`), verifier (`src/inference/verification_pipeline.py`), and hardware detector (`src/inference/hardware.py`) expose clean Python interfaces and JSON contracts, allowing any single stage to be upgraded or benchmarked independently.
- **Cross-Hardware Portability:** Decoupling the Triton selective-scan kernel behind an automatic runtime check enables 3.83× faster inference on CUDA GPUs while guaranteeing identical numerical execution via PyTorch reference scans on Apple MPS, Intel XPU/OpenVINO, and CPU hosts.
- **Zero-Leakage Provenance:** Every artifact—dataset manifests (`portable_data_receipt.json`), 12 model checkpoints (`configs/model_registry.json`), and runtime API status responses (`/status`)—propagates SHA-256 digests so every displayed mask and verdict is cryptographically traceable to its exact weights.
- **Append-Only Auditability:** Model verdicts are immutable in the SQLite audit database (`outputs/logs/workbench_audit.sqlite3`); human analyst overrides (`confirm`, `override_accept`, `override_reject`, `flag`) append timestamped records rather than mutating original predictions, and `/api/export` downloads the complete JSON audit trail.
- **VRAM & Resource Management:**
  - `D03` requires only `551.5 MB` peak inference VRAM (`45.68 MiB` on disk).
  - `C06` requires `3,518.4 MB` peak inference VRAM (`1,714.63 MiB` on disk, including `502.0M` unused inherited Mamba LM embedding parameters that can be pruned to ~757 MiB without changing outputs).
  - `Qwen3-VL-4B-Instruct` peaks at `8,589.9 MB` (2-image float16) on Tesla T4; selective routing cuts VLM invocations by **90.27%**, and keeping `TERRAWATCH_ENABLE_VLM=false` by default lets the full mask-first pipeline run smoothly inside 4–8 GB consumer GPUs or CPU-only serverless containers.

---

## 9. Error Handling & Monitoring

| Mechanism | Implementation | Operational Guarantee |
|---|---|---|
| **Health & Readiness Probes** | `GET /health` (lightweight HTTP 200 for container/Cloud Run liveness & startup) and `GET /status` (deep telemetry: hardware profile, loaded weights, SHA-256 digests, uptime, sample count) | Zero-downtime orchestration in Docker Compose, Cloud Run, and HF Spaces |
| **Graceful Hardware & Weight Fallback** | `src/inference/hardware.py` + `api/main.py` | Missing GPU drivers, unavailable Triton, or absent checkpoints cleanly transition to CPU or Sample-Replay mode with explicit `mode` and `hardware` metadata—never crashing startup |
| **Strict Input Validation** | Pydantic request models + PIL RGB decoding + perturbation allowlist | Invalid base64 payloads, missing pair IDs, or unsupported perturbation keys return structured HTTP `400`/`422` JSON diagnostics |
| **Per-Stage Latency Telemetry** | High-resolution `time.perf_counter()` timers per stage (`detector_ms`, `captioner_ms`, `witness_ms`, `verifier_ms`, `total_ms`) | Returned in every `/analyze` and `/predict` payload for real-time bottleneck monitoring |
| **Safe Uncertainty Deferral & Advisories** | Deterministic `T_exact_numeric_count`, `T_out_of_mask_ontology`, and `<655 px` (`<164 m²`) small-change advisories | Prevents silent overconfidence on out-of-scope land cover, touching-object counts, or tiny structures |

---

## 10. Reproducibility Checklist

| Requirement | Implementation & Verification Anchor |
|---|---|
| **Zero Hard-Coded Paths** | All top-level scripts (`scripts/download_checkpoints.py`, `scripts/reproduce_all.py`), `api/`, `src/inference/hardware.py`, and `deployment/` use relative `Path` resolution and environment variables documented in [`.env.example`](../.env.example). Verified by automated regex scan in `tests/test_reproducibility_and_api.py`. |
| **Pinned Seeds** | Primary seed `42` across trainers and `configs/pipeline.json`; multi-seed stability verified across `{42, 0, 2026}`; deterministic per-epoch shuffle (`seed + epoch * 1009`); deterministic perturbation RNG (`seed = 2026`). |
| **SHA-256 Checkpoint Registry** | All 12 trained checkpoints (`D03`, `A01`–`A04`, `C06`, `C01`, `C04`, plus seed replications) and 2 Hugging Face model revisions are pinned in [`configs/model_registry.json`](../configs/model_registry.json) and fetched via `python scripts/download_checkpoints.py --selected-only`. |
| **Single Entry-Point Script** | `python scripts/reproduce_all.py` defaults to pulling pretrained SHA-256 checkpoints (no mandatory retraining), verifies environment/hardware, validates receipts and key M4/M5 metrics, executes the `pytest` suite, and writes `outputs/reproduction_report.json`. Supports `--offline-sample` (zero-network, zero-GPU) and `--retrain` (full retraining from scratch). |
| **Independent Verification** | Fresh-clone reproduction procedure and teammate sign-off log are recorded in [`REPRODUCIBILITY.md`](../REPRODUCIBILITY.md). |

---

## 11. Maintenance Notes & Engineering Roadmap

### Retraining or Updating Models

```bash
# Retrain selected Stage A detector (D03 BIT-ResNet18, ~31 min on RTX 4060)
python scripts/train_detector_full.py \
  --run-id D03_bit_lr3e4 --arch bit_resnet18 \
  --head-lr 3e-4 --backbone-lr 3e-5 --epochs 35 \
  --batch-size 16 --accum-steps 2 --loss focal_dice \
  --scheduler cosine --freeze-epochs 5 --aug flip

# Retrain selected Stage B captioner (C06 Frozen-CLIP RSCaMa, ~30 min on Tesla T4)
python scripts/train_captioner_full.py \
  --run-id C06_rscama_frozen_clip --optimizer adamw \
  --lr 1e-4 --weight-decay 0.01 --scheduler cosine \
  --freeze-encoder --epochs 8 --batch-size 12 --amp fp16
```

After retraining, compute SHA-256 digests and update `configs/model_registry.json` and `configs/pipeline.json`, then run `python scripts/reproduce_all.py` to validate end-to-end integrity.

### High-ROI Future Upgrades

1. **Lossless Captioner Checkpoint Pruning (Completed — 55.84% Smaller):** Implemented and verified via `scripts/prune_captioner_checkpoint.py` (`POC/milestone6/evidence/c06_pruning_receipt.json`), stripping `502.0M` unused inherited Mamba LM token-embedding parameters (`13` tensors) from `C06_rscama_frozen_clip` to reduce disk size from `1,714.63 MiB` to **`757.20 MiB`** with `0.0` weight delta across all `802/802` active tensors.
2. **Multi-Class & Multi-Region Fine-Tuning:** Jointly fine-tune Stage A/B on `SECOND-CC` (`3,241` train pairs), `S2Looking`, and `LEVIR-CD+` to extend coverage beyond Texas `0.5 m` road/building imagery.
3. **Sharpness-Gated `D03 + A03` Ensemble & Cloud Pre-Screening:** Combine `D03`'s blur resilience (`+33.63` mIoU at `r=2.0`) with `A03`'s clean-data (`+0.80`) and cloud-haze (`+6.48`) advantages, paired with sub-pixel co-registration upstream.
4. **4-Bit Quantized Referee & Human-in-the-Loop Active Learning:** Building on the closed `120/120` third-party human-audit gold labels (`SM`, `0` unresolved), quantize `Qwen3-VL-4B-Instruct` to fit co-resident inside 8 GB GPUs and periodically fine-tune on exported SQLite analyst overrides.

### Maintainers (IIT Madras BS DSAI Lab — Group 7)

| Maintainer | Email | GitHub | Ownership Area |
|---|---|---|---|
| **Priyanshu Agarwal** | `23f2003488@ds.study.iitm.ac.in` | `@23f2003488` | Stage C Visual Evidence Inspector & Blind Audit |
| **Sarthak Saini** | `23f2005347@ds.study.iitm.ac.in` | `@Sarthak-Saini265` | Stage A Change Detection (BIT-ResNet18) & Blind Audit |
| **Sujal Raj Pradhan** | `23f2004759@ds.study.iitm.ac.in` | `@SujalPradhan` | Stage B Captioning (RSCaMa), Compute Profiling & Human Audit Aggregation |
| **Shoaib Sadiq Salehmohamed** | `24f2000857@ds.study.iitm.ac.in` | `@shoaib2000857` | Stage D Hybrid Verifier, Triton Acceleration, Held-Out Test Eval, Deployment & Integration |

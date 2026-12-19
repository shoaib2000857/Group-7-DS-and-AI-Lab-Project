# TerraWatch: Intelligent Satellite Image Change Detection and Analysis — Milestone 6 Final Project Report

## Abstract

TerraWatch is an end-to-end, evidence-grounded satellite change-detection, change-captioning, and claim-verification platform engineered for high-resolution ($\approx 0.5\,\text{m}$ GSD), near-nadir RGB urban and suburban imagery. Remote-sensing analysts monitoring road construction and building development confront an operational gap between dense segmentation masks—which localize pixels accurately but are slow to summarize at scale—and neural change-captioning models—which generate fluent prose yet risk omitting subtle edits, hallucinating non-existent structures, or asserting unverifiable object counts. TerraWatch resolves this gap through a modular four-stage pipeline executed under a strict SHA-256 provenance and anti-leakage contract: (1) a 3-class **Bitemporal Image Transformer (`D03_bit_lr3e4`, BIT-ResNet18)** producing background, road-change, and building-change masks; (2) a **Frozen-CLIP RSCaMa state-space captioner (`C06_rscama_frozen_clip`)** accelerated by a custom exact fused Triton selective-scan kernel delivering a **10.2× training speedup** and **3.83× inference speedup**; (3) an **Atomic Claim Parser and deterministic OpenCV Structural Visual Witness** extracting contextual crops and photometric/geometric diagnostics; and (4) a **Calibrated Mask-First Hybrid Verifier** that resolves unambiguous claims deterministically and escalates only blind-spot cases to a frozen `Qwen/Qwen3-VL-4B-Instruct` visual referee.

Across 33 full-data Milestone 4 training runs (681 epochs, 16.63 GPU-hours across RTX 4060, Tesla T4, and L4 GPUs) on the governed 9,544-pair LEVIR-MCI cohort (`6,444` train / `1,242` validation / `1,858` test) and single-pass Milestone 5 evaluation on all 1,858 locked Test pairs (121.77 million pixels, 9,290 human reference captions), TerraWatch meets every quantitative target. `D03_bit_lr3e4` achieves **75.93% Change-Class mIoU** (`[74.79, 77.04]` 95% CI), **86.83% Binary F1**, **0.9901 ROC-AUC**, and **0.9361 PR-AUC** at **7.64 ms P50** on an RTX 4060, outperforming the clean-domain CNN challenger (`A03_siam_r18_unet`) on 12 of 17 perturbation stress conditions (including `+33.63` mIoU points under severe blur and `+12.03` points under $0.5\times$ downsampling). `C06_rscama_frozen_clip` reaches **0.6126 BLEU-4**, **0.7324 ROUGE-L**, **0.7360 METEOR**, **1.3377 CIDEr-D**, and **0.9490 BERTScore-F1** at **23.30 ms P50** while cutting unchanged-scene hallucinations to **3.57%** (`2.64×` lower than the upstream training recipe `C01`). On the 150-pair (185-claim) held-out Test verification audit, the validation-locked Calibrated Mask-First Hybrid Verifier achieves **93.94% accepted proxy precision** (**6.06% selective risk**, `4.37×` lower than unverified captions and `3.50×` lower than standalone `Qwen3-VL-4B`), reduces expected calibration error `4.2×` (`0.0710` vs. `0.3000`), and cuts VLM invocations by **90.27%** (reducing mixed-platform T4 inference cost to **$0.0122 per 1,000 pairs**). In the fully closed **120/120** blind dual-rater human evaluation over 120 hard-enriched Test claims (240 blind dual ratings + 18 blind third-party adjudications by independent adjudicator `SM`, `0` unresolved), the hybrid attains **97.01% human-verified groundedness (`65/67`, Wilson 95% CI `[89.75%, 99.18%]`)** with a **2.99%** hallucination rate—**`5.02×` lower** than unverified captions (`15.00%`) and **`6.15×` lower** than direct `Qwen3-VL-4B` (`18.37%`).

In Milestone 6, TerraWatch transitions from validated research artifacts into a production-ready, fully reproducible software product: a **FastAPI REST inference and audit service**, a redesigned zero-CDN **Geospatial Workbench UI** with interactive wipe/mask-opacity inspection and append-only SQLite analyst logging, automatic cross-hardware detection (**NVIDIA CUDA / Apple Silicon MPS / Intel Arc XPU & OpenVINO / CPU / zero-dependency Sample-Replay**), five turnkey deployment packages (**Local, Auto-Hardware Docker, GCP Cloud Run free-tier serverless, Hugging Face Spaces, and Google Colab GPU Notebook**), a comprehensive `/docs/` engineering suite, and a single entry-point reproducibility harness (`scripts/reproduce_all.py`) backed by SHA-256-verified pretrained checkpoints.

---

## 1. Introduction

### 1.1 Problem Statement and Operational Motivation

Multi-temporal overhead Earth observation imagery enables municipal planners, infrastructure auditors, and urban analysts to monitor road construction, residential expansion, and structural demolition across wide geographic footprints. Modern deep-learning workflows split this task across two specialized paradigms that exhibit complementary blind spots:

- **Pixel-level semantic change detection** localizes altered pixels accurately across bitemporal pairs $(T_1, T_2)$, but reviewing thousands of raw segmentation overlays manually does not scale to city-wide monitoring and offers no structured narrative summary.
- **Neural remote-sensing change captioning and multimodal LLMs (VLMs)** summarize visual transitions in natural language, but fluent descriptions routinely suffer from silent failure modes: hallucinating buildings or roads in unchanged scenes, omitting genuine structural edits, confusing object classes, or asserting inaccurate counts (e.g., *"two houses"* when four appear) that lexical metrics such as BLEU and BERTScore barely penalize.

TerraWatch addresses a concrete systems-engineering question formulated in Milestone 1 and carried through Milestone 6 deployment: **How can an automated bitemporal satellite analysis pipeline convert an ordered image pair $(T_1, T_2)$ into both a localized change mask and a plain-language change report while systematically verifying every atomic factual claim against visual evidence and deferring ambiguous assertions for human review?**

### 1.2 The Four-Stage TerraWatch Architecture

TerraWatch resolves the reliability-versus-interpretability trade-off through four modular, independently verifiable stages connected by typed JSON schemas and cryptographic SHA-256 provenance:

1. **Stage A — Spatial Change Detection (`D03_bit_lr3e4`).** A compact 3-class Bitemporal Image Transformer (BIT-ResNet18, 11.94M parameters) segments `background`, `road_change`, and `building_change` at $256 \times 256$ resolution, delivering high resilience under optical blur, resolution loss, and sensor noise.
2. **Stage B — Bitemporal Change Captioning (`C06_rscama_frozen_clip`).** A Remote Sensing Change Mamba (RSCaMa) model pairs a frozen CLIP ViT-B/32 visual encoder with bidirectional state-space temporal fusion—accelerated via a custom exact fused Triton selective-scan kernel—and a Transformer decoder over a strict 388-token training-only vocabulary.
3. **Stage C — Atomic Claim Parsing and Deterministic Visual Witness.** A rule-grounded parser decomposes generated captions into atomic `(object, action, quantity, location)` claims, localizes matching connected components in original-frame pixel coordinates, extracts padded contextual crops (`min 32 × 32 px`, 25% margin), and computes deterministic OpenCV structural diagnostics (LAB luminance shift, Sobel edge density, block anomaly, SSIM, rectilinearity, visibility flags, and sub-pixel registration jitter).
4. **Stage D — Calibrated Mask-First Hybrid Verifier and Audit Workbench.** Rather than invoking an expensive 4B VLM unconditionally on every sentence, Stage D deterministically accepts well-supported road/building claims, deterministically rejects mask-contradicted hallucinations, deterministically defers out-of-ontology topics (e.g., vegetation, water) and explicit numeric counts (`T_exact_numeric_count`), and selectively escalates only BIT blind spots (`removed` claims, hedged/residual `no_change` claims, and weak-mask `<200 px` claims) to a frozen `Qwen/Qwen3-VL-4B-Instruct` referee. All masks, crops, calibrated probabilities, trigger codes, and human analyst overrides are surfaced in an interactive Geospatial Workbench UI backed by an append-only SQLite audit log.

![Four-stage TerraWatch concept pipeline linking bitemporal imagery, pixel detection, caption generation, visual witness inspection, and selective claim verification.](figures/m1_pipeline.png)

### 1.3 Project Objectives and Operational Scope

Across Milestones 1 through 6, Group 7 executed five core engineering objectives:

- **O1 — Governed Data Foundation (Milestone 2):** Audit 100% of source records, eliminate cross-split duplicates and mask/caption supervision conflicts, enforce strict target isolation, and establish SHA-256-verified Train/Validation/Test manifests.
- **O2 — Rigorous Model Development & Acceleration (Milestones 3–4):** Benchmark five detector architectures and systematically optimize BIT-ResNet18 and RSCaMa on full governed training data while engineering custom Triton GPU kernels to eliminate state-space training bottlenecks.
- **O3 — Calibrated Selective Claim Verification (Milestones 4–5):** Design and lock a validation-calibrated verification policy that suppresses caption hallucinations, preserves coverage, reduces VLM compute cost by >70%, and validates factual groundedness through blind dual-rater human inspection.
- **O4 — Stress Robustness & Operational Boundary Characterization (Milestone 5):** Quantify detector and captioner behavior across a 17-condition perturbation suite, scale-stratified physical footprints, and zero-shot cross-dataset transfer to SECOND-CC-AUG so end users receive explicit, evidence-backed reliability guidance.
- **O5 — Production Deployment, Documentation & Reproducibility (Milestone 6):** Package the frozen system into a cross-hardware FastAPI + Geospatial Workbench application with containerized/serverless/notebook deployment targets, comprehensive technical documentation, and a single-command reproducibility suite.

> **Validated Operational Scope:** TerraWatch is engineered and validated specifically as a **road-and-building change-analysis and human-in-the-loop triage system for high-resolution ($\approx 0.5\,\text{m}$ GSD), near-nadir, cloud-free RGB urban and suburban imagery**. It is explicitly scoped against general-purpose multi-class land-cover monitoring and unattended zero-error automation; out-of-ontology claims, explicit object counts, and sub-164 m² micro-changes receive structured deferrals or operational advisories.

---

## 2. Literature Review (Milestone 1)

Milestone 1 synthesized 25 foundational and contemporary studies spanning bitemporal change detection, remote-sensing change captioning, vision-language reasoning, and grounded factual verification. This survey established both the baselines benchmarked in Milestones 3–5 and the exact verification gap addressed by TerraWatch.

### 2.1 Bitemporal Change Detection: From Siamese CNNs to Token Transformers

Early deep change detection formalized paired image comparison through **FC-EF**, **FC-Siam-Conc**, and **FC-Siam-Diff** (Daudt et al., 2018), demonstrating that weight-sharing Siamese encoders with explicit feature differencing provide strong inductive biases for co-registered aerial pairs. Subsequent benchmark audits (*A Change Detection Reality Check*, Corley et al., 2024) confirmed that well-regularized U-Net and ResNet-backed Siamese CNNs remain remarkably competitive on clean in-domain datasets when evaluated under fair protocols.

To capture long-range spatial-temporal context beyond local convolutional receptive fields, **BIT (Bitemporal Image Transformer)** (Chen et al., 2022) projects dense CNN feature maps into compact semantic visual tokens, models bitemporal interactions via Transformer self-attention, and projects context-enriched tokens back into pixel space—delivering global relational reasoning at modest parameter count (11.94M parameters). **ChangeFormer** (Bandara & Patel, 2022) extended this direction using a 4-stage hierarchical MiT vision transformer encoder and MLP difference decoder (41.04M parameters). Our empirical comparison in Milestones 4–5 directly validates this architectural trade-off: compact Siamese CNNs (`A01_ef_unet`, `A03_siam_r18_unet`) edge out Transformers by 0.8–1.4 mIoU points on pristine imagery, whereas BIT's global token attention confers decisive robustness under optical blur, downsampling, and sensor noise at `5.9×` lower latency than ChangeFormer.

### 2.2 Remote-Sensing Change Captioning and State-Space Fusion

Natural-language change description progressed from CNN-RNN attention architectures to dedicated bitemporal transformers such as **Chg2Cap** (Chang & Ghamisi, 2023) and state-space sequence models led by **RSCaMa** (Liu et al., 2024), which pairs a CLIP ViT-B/32 visual encoder with bidirectional Mamba spatial-temporal difference scanning. Parallel multimodal LLM frameworks—including **Change-Agent** (Liu et al., 2024, introducing the LEVIR-MCI dataset), **ChangeChat** (Deng et al., 2024), **CCExpert** (Wang et al., 2024), **KCFI** (Yang et al., 2024), **TEOChat** (Irvin et al., 2025), and **TerraScope** (Shu et al., 2026)—demonstrated interactive multi-task change dialogue and pixel-grounded visual reasoning.

### 2.3 Factual Grounding, Selective Verification, and the TerraWatch Contribution

Recent evaluation research—notably **FMScore** (Ricci et al., 2026) and **Spot-the-shift** (Liberatori et al., 2026)—established a critical insight: standard $n$-gram and embedding caption metrics (BLEU, ROUGE-L, METEOR, CIDEr-D, BERTScore) measure stylistic proximity to human references rather than atomic factual accuracy. Table 2.1 summarizes the literature matrix that guided TerraWatch's architectural decisions.

**Table 2.1. Literature synthesis across detection, captioning, VLM reasoning, and factual verification.**

| Study / Family | Primary Mechanism | Key Empirical Takeaway | Implication for TerraWatch Design |
|---|---|---|---|
| FC-Siam (Daudt et al., 2018); Reality Check (Corley et al., 2024) | Early-fusion & Siamese difference CNNs | Well-tuned CNNs form indispensable clean-domain baselines | Benchmark `A01_ef_unet`, `A02_fc_siam_diff`, and `A03_siam_r18_unet` directly against Transformers |
| BIT (Chen et al., 2022); ChangeFormer (Bandara & Patel, 2022) | Semantic token Transformer vs. hierarchical MiT Transformer | Global temporal context strengthens spatial reasoning across dates | Select BIT-ResNet18 for compact latency (`7.64 ms`) and superior degradation resilience |
| Chg2Cap (Chang & Ghamisi, 2023); RSCaMa (Liu et al., 2024) | Dedicated change-captioning encoders & Mamba temporal fusion | Specialist change architectures vastly outperform zero-shot VLMs on concise change phrasing | Adopt RSCaMa + frozen CLIP ViT-B/32 and accelerate Mamba scan with an exact Triton kernel |
| Change-Agent (Liu et al., 2024); ChangeChat (Deng et al., 2024); CCExpert (Wang et al., 2024) | Joint perception-tool agents & instruction-tuned EO MLLMs | Coupling perception and language improves task coverage, but shared perception errors propagate silently | Decouple generation from verification and enforce explicit `accept` / `reject` / `defer` gating |
| FMScore (Ricci et al., 2026); Spot-the-shift (Liberatori et al., 2026); TerraScope (Shu et al., 2026) | Atomic fact matching & pixel-grounded visual reasoning | Text similarity does not verify atomic factual claims, counts, or out-of-ontology assertions | Build Stage C OpenCV witness + Stage D Calibrated Mask-First Hybrid Verifier + blind human audit |

**Synthesized Contribution:** Rather than claiming that combining a detector and captioner is novel, TerraWatch contributes a **controlled, calibration-verified selective verification architecture**. By comparing seven verification policies on identical held-out Test claims—and auditing them with both automated proxies and 240 blind human ratings—TerraWatch demonstrates empirically why unconditional VLM prompting degrades both precision and economics, whereas deterministic mask-first resolution paired with targeted VLM escalation achieves the Pareto frontier of precision, calibration, and compute efficiency.

---

## 3. Dataset and Methodology (Milestones 2–3)

### 3.1 Governed Dataset Preparation and Anti-Leakage Contract (Milestone 2)

Milestone 2 conducted a byte-level audit of all **10,077 source image pairs** (`40,308` PNG image and label files; `50,385` reference captions) in the primary **LEVIR-MCI** release (Hugging Face revision `dff09c709999b5b1f1f1806024811c65a6b14dfe`, nominal `0.5 m` GSD RGB tiles at `256 × 256` pixels from Texas, USA). The audit verified zero corrupt images, zero missing image-mask-caption joins, and pixel-exact equivalence between grayscale and color masks, while identifying two subtle data-integrity hazards that would otherwise corrupt joint training and evaluation:

1. **Mask-versus-caption supervision conflicts (`511` pairs, `5.07%`):** Pairs whose pixel change mask and reference caption change flag disagreed. Rather than silently mutating upstream labels, all 511 pairs were quarantined into an explicit exclusion ledger.
2. **Exact duplicate image-pair groups (`16` groups, including `5` spanning Train and Test):** Detected via SHA-256 pixel hashing and cross-checked with perceptual hashing. Each duplicate group retains exactly one copy under strict evaluation priority (`Test > Validation > Train`), eliminating cross-split leakage without altering official split boundaries.

In total, `533` records (with overlapping reasons) were cleanly excluded, producing the strict governed **9,544-pair LEVIR-MCI cohort** (`67.52% / 13.01% / 19.47%` Train/Val/Test). Every split manifest and ordered pair-ID list is locked by cryptographic SHA-256 digests in `portable_data_receipt.json` (e.g., Train pair-ID digest `2e38e5e2...`, Validation digest `bf165d95...`), which every training and evaluation script asserts at startup.

**Table 3.1. Governed dataset contract across in-domain training/evaluation and cross-dataset transfer.**

| Dataset & Partition | Source & License | Retained Pairs | Captions | Mask / Label Encoding | Role in TerraWatch |
|---|---|---:|---:|---|---|
| **LEVIR-MCI Train** | HF `lcybuaa/LEVIR-MCI` (rev `dff09c70`, research) | **6,444** | 32,220 | 3-class (`0` bg, `128` road, `255` bldg → `{0,1,2}`) | Full-data training only; sole source of 388-token captioner vocabulary (min freq ≥ 5) |
| **LEVIR-MCI Validation** | HF `lcybuaa/LEVIR-MCI` (strict split) | **1,242** (610 chg / 632 unchg) | 6,210 | 3-class `{0, 1, 2}` | Checkpoint selection, OFAT sweeps, robustness ladder, 120-pair (147-claim) verifier calibration |
| **LEVIR-MCI Test** | HF `lcybuaa/LEVIR-MCI` (strict split) | **1,858** (934 chg / 924 unchg) | 9,290 | 3-class `{0, 1, 2}`; 121.77M total pixels | Single-pass held-out benchmark, 17-condition stress suite, 150-pair (185-claim) verification & 120-claim human audit |
| **SECOND-CC-AUG Val** | Zenodo `16937571` (CC BY 4.0) | **530** | n/a | 6-class semantic change (`building`, `non_veg_ground`, `low_veg`, `tree`, `water`, `playground`) | Zero-shot cross-dataset detector transfer (evaluation only; zero training exposure) |
| **SECOND-CC-AUG Test** | Zenodo `16937571` (CC BY 4.0) | **1,142** | n/a | 6-class semantic change | Zero-shot cross-dataset detector transfer & 6-class semantic ontology dissection |

**Key Exploratory Findings Guiding Model Design:**
- **Severe Class Imbalance:** Across the 9,544 retained pairs, pixels are **91.24% background**, **5.11% building change**, and **3.65% road change** (`91.06%` background on Test). Pair distribution spans 4,743 unchanged, 1,611 building-only, 497 road-only, and 2,693 dual-class pairs. Standard pixel accuracy is therefore misleading (`always_background` scores `91.06%`), dictating Foreground Change-Class mIoU and Focal + Soft Dice loss.
- **Scale Asymmetry and Illumination Drift:** Median changed area among changed masks is `12.60%`, while `408` of `5,099` changed source masks cover `<1%` of the tile (`<655 px`), motivating scale-stratified reporting. Median temporal luminance shift ($T_2 - T_1$) is `-26.67` on a 0–255 scale, demonstrating why non-learning pixel-difference controls fail catastrophically (`100%` unchanged false alarms).
- **Caption Repetition:** All unchanged reference pairs share a single five-sentence boilerplate set, proving that corpus BLEU-4 alone can reward trivial *"no change"* outputs (`0.5101` BLEU-4 for `always_no_change`) and necessitating separate changed-pair BLEU-4 and factual hallucination diagnostics.

![Executed Milestone 2 data preparation pipeline enforcing SHA-256 verification, conflict quarantine, duplicate removal, and strict reference isolation.](figures/m2_data_flow.png)

### 3.2 Modular System Architecture and Interface Contracts (Milestone 3)

Milestone 3 defined the four-stage pipeline contracts, worker isolation boundaries, and early validation screens prior to full-scale training. Crucially, ground-truth segmentation masks and reference captions reside strictly in an offline evaluation store and never enter inference workers.

![Four-stage TerraWatch system architecture showing isolated model workers, atomic claim extraction, OpenCV visual witness inspection, and guarded report composition.](figures/m3_system_architecture.png)

**Table 3.2. Modular interface contracts across all four TerraWatch stages.**

| Stage | Module & Frozen Artifact | Input Contract | Output Contract | Key Safeguard / Design Control |
|---|---|---|---|---|
| **Stage A** | `D03_bit_lr3e4` (BIT-ResNet18, 11.94M params) | Paired `B × 2 × 3 × 256 × 256` RGB tensors scaled to `[-1, 1]` | `B × 3 × 256 × 256` logits & categorical mask (`0` bg, `1` road, `2` bldg) | Nearest-neighbor mask restoration to native resolution; zero training-mask leakage |
| **Stage B** | `C06_rscama_frozen_clip` (CLIP ViT-B/32 + Mamba + Decoder) | Paired `224 × 224` CLIP-normalized RGB frames | Greedy natural-language caption (max 42 tokens, 388-word train-only vocab) | Exact fused Triton selective scan on CUDA; pure-PyTorch reference scan on MPS/CPU |
| **Stage C** | Claim Parser (`claims.py`) + OpenCV Witness (`visual_evidence.py`) | Generated caption, Stage A mask, and raw `T1`/`T2` RGB frames | Atomic claims (`object`, `action`, `quantity`, `location`), padded crops (`≥32 × 32 px`, +25%), LAB/Sobel/SSIM/jitter metrics | Separates indefinite articles (*"a house"*) from explicit numeric counts (*"two houses"*) to prevent over-deferral |
| **Stage D** | Calibrated Mask-First Hybrid Verifier + `Qwen3-VL-4B-Instruct` | Atomic claims, Stage A mask counts, Stage C witness metrics, and `T1`/`T2` frames | Per-claim `accept` / `reject` / `defer`, calibrated support probability, trigger codes, verified summary, audit record | Val-locked thresholds (`τ_A=0.60`, `τ_R=0.75`, `mask_alarm_px=50`); single-pass 3-token logit scoring (`logits_to_keep=1`) |

Milestone 3 also validated every architectural choice before committing GPU training budget: (1) an 83-test local unit suite verified schema integrity, crop transforms, and reference isolation; (2) a 100-pair captioning screen confirmed that specialist RSCaMa (`78.69%` strict / `88.89%` in-scope precision, `0/40` unchanged false alarms) decisively outperformed zero-shot `Qwen3-VL-4B` (`55.70%` strict, `11/40` FA) and `SmolVLM2-2.2B` (`37.76%` strict, `33/40` FA); and (3) a 150-claim L4 referee screen established that image-backed `Qwen3-VL-4B` (`56.7%` raw agreement) outperformed both text-only `Qwen3-4B` (`41.3%`) and evidence-only prompting (`45.3%`), justifying its role as the targeted visual referee.

---

## 4. Model Development and Hyperparameter Tuning (Milestone 4)

Milestone 4 executed a disciplined, full-data training and optimization campaign across 100% of the governed LEVIR-MCI training split (`6,444` pairs, `32,220` captions) validated after every epoch on all `1,242` Validation pairs. In total, Group 7 completed **33 full-data training runs** (`24` detector runs across 5 neural architectures plus `9` controlled captioner runs), totaling **681 epochs** and **16.63 GPU-hours** (`997.8` minutes; `$8.75` at AWS `g4dn.xlarge` T4 pricing) across an RTX 4060 Laptop GPU (`8 GB`, 14 runs, `6.66` GPU-hrs), Colab Tesla T4 (`15 GB`, 16 runs, `9.07` GPU-hrs), and Colab NVIDIA L4 (`24 GB`, 3 runs, `0.90` GPU-hrs). Every run wrote a SHA-256-indexed `run.json` and per-epoch `history.jsonl` receipt.

### 4.1 Detector Architecture Comparison and OFAT Hyperparameter Sweep (`D01`–`D16`)

Five distinct neural architectures were benchmarked under identical full-data training conditions (`A01_ef_unet`, `A02_fc_siam_diff`, `A03_siam_r18_unet`, `A04_changeformer`, and `BIT-ResNet18`), alongside a 16-arm one-factor-at-a-time (OFAT) hyperparameter sweep on `BIT-ResNet18` anchored to reference baseline `D01_bit_ref` (`71.82%` Val Change mIoU, `18.04%` Val FA@50px). Continuous versus checkpoint-resumed training equivalence was verified prior to the sweep (`3.11 × 10⁻⁴` loss delta).

**Table 4.1. Summary of Milestone 4 full-data detector optimization and architecture benchmarking on LEVIR-MCI Validation (1,242 pairs).**

| Factor / Role | Run ID | Key Setting / Architecture | Best Ep | Val Chg mIoU (%) | Δ vs `D01` | Val Bin F1 (%) | Val FA@50px (%) | Train Time / VRAM |
|---|---|---|---:|---:|---:|---:|---:|---|
| *BIT Reference* | `D01_bit_ref` | BIT-R18: Head `1e-4` / BB `1e-5`, WD `0.01`, EB `32`, Cos, Focal+Dice, Frz `5`, Flip | 27 | 71.82 | — | 84.57 | 18.04 | 34.2 m / 2.29 GB |
| **Learning Rate (Selected)** | **`D03_bit_lr3e4` (Selected)** | **BIT-R18: Head `3e-4` / BB `3e-5` (3× higher)** | **24** | **74.54** | **+2.72** | **86.25** | **6.80** | **31.2 m / 2.29 GB** |
| Low Learning Rate | `D02_bit_lr3e5` | Head `3e-5` / BB `3e-6` (3× lower) | 20 | 64.55 | -7.27 | 79.87 | 33.39 | 24.0 m / 2.29 GB |
| Loss Ablation (No Focal) | `D10_bit_cedice` | Weighted CE + Soft Dice | 22 | 68.44 | -3.38 | 82.47 | 29.59 | 23.8 m / 2.29 GB |
| Loss Ablation (WCE Only) | `D11_bit_wce` | Weighted Cross-Entropy only | 22 | 63.87 | -7.95 | 79.27 | 40.98 | 23.6 m / 2.29 GB |
| Backbone Freeze | `D13_bit_frozen` | Permanently frozen ResNet-18 (0.25M trainable) | 23 | 62.45 | -9.37 | 78.61 | 17.41 | 19.0 m / 2.17 GB |
| Immediate Unfreeze | `D12_bit_unfreeze0` | Unfreeze backbone at epoch 0 | 20 | 71.70 | -0.12 | 84.39 | 21.68 | 25.2 m / 2.75 GB |
| Augmentation Ablation | `D14_bit_noaug` | No geometric augmentation | 20 | 69.68 | -2.14 | 83.23 | 24.53 | 24.1 m / 2.29 GB |
| Photometric Aug | `D15_bit_photo` | Independent photometric jitter on $T_1$/$T_2$ | 22 | 68.34 | -3.48 | 82.41 | 25.63 | 24.0 m / 2.29 GB |
| Batch Size 64 | `D07_bit_eb64` | Effective batch `64` (`16 × 4`) | 20 | 67.94 | -3.88 | 82.08 | 27.85 | 45.5 m / 2.29 GB |
| Weight Decay Extremes | `D04` / `D05` | WD `0.001` / WD `0.05` | 20 | 69.94 | -1.88 | 83.38 | 24.37 / 24.53 | 45.6 / 24.2 m |
| Arch Baseline (CNN) | `A03_siam_r18_unet` | Siamese ResNet18-UNet (15.63M) | 22 | 75.02 | +3.20 | 86.42 | 8.54 | 35.1 m / 1.41 GB |
| Arch Baseline (Early) | `A01_ef_unet` | Early-Fusion UNet (7.76M) | 23 | 73.60 | +1.78 | 85.65 | 8.39 | 38.9 m / 2.29 GB |
| Arch Baseline (Diff) | `A02_fc_siam_diff` | FC-Siam-Diff (7.76M) | 17 | 71.60 | -0.22 | 84.16 | 4.11 | 49.1 m / 3.08 GB |
| Arch Baseline (ViT) | `A04_changeformer` | ChangeFormer MiT-B2 (41.04M) | 22 | 70.46 | -1.36 | 83.99 | 10.60 | 69.0 m / 6.57 GB |

**Key Optimization Takeaways:**
- **Differential Learning Rate Scaling (`3e-4` head / `3e-5` backbone) Is the Top Performance Lever:** Raising the differential learning rate 3× in `D03_bit_lr3e4` boosted Validation Change mIoU by `+2.72` points over `D01` (`74.54%`) while cutting unchanged-scene false alarms `2.65×` (`18.04%` → `6.80%`).
- **Focal + Soft Dice Loss Essential Under 10:1 Background Imbalance:** Removing Focal weighting (`D10`: `-3.38` pts) or both Focal and Dice (`D11`: `-7.95` pts, `40.98%` FA@50px) severely degraded boundary precision on hard unchanged tiles.
- **5-Epoch Warmup Freeze & Paired Flip Augmentation:** Keeping ResNet-18 frozen for the first 5 epochs stabilizes token-head initialization before backbone adaptation (unfreezing at epoch 5 triggers an immediate `+4%` to `+6%` mIoU surge), whereas permanent freezing (`D13`) drops `-9.37` points and immediate unfreezing (`D12`) raises false alarms. Paired flips (`+2.14` pts over `D14`) outperform independent photometric jitter (`D15`, `D16`), which injects artificial inter-date radiometric differences.
- **Multi-Seed Reproducibility & Selection Rationale:** Across three random seeds (`42`, `0`, `2026`), both leading detector families exhibit sub-0.3% variance (`D03`: `74.23% ± 0.28%`, `A03`: `74.73% ± 0.27%`). Although `A03` edged `D03` by `0.48` points on clean Validation (`75.02%` vs. `74.54%`), `D03_bit_lr3e4` was selected as the production detector strictly on Validation evidence because it lowered clean unchanged false alarms (`6.80%` vs. `8.54%`), dominated `A03` on the Validation blur ladder (`+12.38` pts at $r=1.0$ and `+30.37` pts at $r=2.0$), and led SECOND-CC Validation transfer (`22.44%` vs. `13.94%` F1).

![Full-data Milestone 4 detector training loss and validation Change-Class mIoU convergence across BIT-ResNet18 arms and architectural baselines.](figures/m4_detector_learning_curves.png)

### 4.2 Custom Exact Fused Triton Selective-Scan Kernel & Captioner Sweep (`C01`–`C07`)

Upstream RSCaMa executes 24 bidirectional Mamba selective scans per batch. Because prebuilt `mamba_ssm` CUDA wheels were unavailable for Python 3.13 / CUDA 13.0, the pure-PyTorch reference scan required **38.5 minutes per epoch** (`2,310 s/ep`) on a Tesla T4—making a 9-run, 58-epoch full-data captioner sweep (`~37 GPU-hours`) prohibitively slow. Group 7 engineered an **exact forward-and-backward fused Triton autograd kernel (`triton_fused_exact`)** in `train_captioner.py`, mathematically verified to match FP32 reference gradients within **`1.2 × 10⁻⁷` to `4.4 × 10⁻⁷` relative error**. This kernel accelerated training by **10.2×** down to **227.3 seconds/epoch (`3.8 min/ep`)**, completing the entire 9-run captioner matrix in **3.88 GPU-hours** at `4.82–5.89 GB` peak VRAM, and delivering a **3.83× inference speedup** on RTX 4060 (`89.35 ms` → `23.30 ms` P50).

**Table 4.2. Controlled full-data RSCaMa captioner hyperparameter matrix on LEVIR-MCI Validation (1,242 pairs, 388-token train-only vocabulary).**

| Factor Explored | Run ID | Configuration | Best Ep | Val BLEU-4 | Val ROUGE-L | Changed BLEU-4 | Val CE | NC FA (%) | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Upstream Recipe* | `C01_rscama_ref` | Adam `1e-4`, Const, Unfrozen CLIP, EB `12` | 5 | 0.6296 | 0.7275 | 0.3916 | 1.2514 | 7.75 | 5,469 MB |
| High LR | `C02_rscama_lr3e4` | Adam `3e-4` (diverged non-finite ep 2) | 0 | 0.4956 | 0.6765 | 0.2272 | 1.5260 | 0.79 | 5,469 MB |
| Low LR | `C03_rscama_lr3e5` | Adam `3e-5` (under-learned changes) | 0 | 0.6214 | 0.7177 | 0.2447 | 2.2182 | 0.47 | 5,469 MB |
| Optimizer + Cosine | `C04_rscama_adamw_cos` | AdamW (`WD=0.01`) + Cosine, Unfrozen CLIP | 6 | 0.6264 | 0.7498 | 0.4380 | 1.2653 | 5.70 | 5,469 MB |
| Label Smoothing | `C05_rscama_ls01` | Label smoothing `0.1` + AdamW/Cos | 3 | 0.5963 | 0.7421 | 0.4151 | 2.1336 | 6.80 | 5,469 MB |
| **Frozen CLIP (Selected)** | **`C06_rscama_frozen_clip` (Selected)** | **Frozen CLIP ViT-B/32 + AdamW/Cos (`1e-4`)** | **6** | **0.6358** | **0.7405** | **0.4047** | **1.3147** | **3.32** | **4,820 MB** |
| Effective Batch 24 | `C07_rscama_eb24` | Adam `1e-4`, EB `24` (`12 × 2`) | 3 | 0.6281 | 0.7400 | 0.4068 | 1.3791 | 6.49 | 5,888 MB |
| *External Benchmark* | `C00_rscama_released` | Upstream released weights (468-word vocab) | — | 0.6668 | 0.7624 | 0.4161 | — | 1.42 | — |

Freezing CLIP ViT-B/32 (`C06_rscama_frozen_clip`) achieved the highest primary-seed Validation BLEU-4 (`0.6358`; 3-seed mean `0.6297 ± 0.0183`), reduced peak training VRAM by `649 MB` (`4,820 MB` vs. `5,469 MB`), and cut unchanged-scene hallucinations more than in half on Validation (`3.32%` vs. `7.75%` for `C01`). Combined with `D03_bit_lr3e4`, training the complete selected detector-plus-captioner stack requires just **61.5 minutes (`~1.0 GPU-hour`)** end to end.

![Full-data Milestone 4 RSCaMa captioner training cross-entropy and validation BLEU-4 trajectories accelerated 10.2x by the exact fused Triton selective-scan kernel.](figures/m4_captioner_learning_curves.png)

### 4.3 Stage C Visual Witness & Stage D Verifier Calibration (Validation-Locked)

On the stratified 120-pair (147-claim) Milestone 4 Validation audit (`40` unchanged, `30` building-only, `15` road-only, `20` mixed, `15` small-change), Milestone 4 established two crucial empirical findings that shaped the production verifier: (1) feeding 4-view cropped strips directly to `Qwen3-VL-4B` lowered proxy precision (`72.41%`) compared with full-image 2-view queries (`82.43%`), and (2) running a 4B VLM on every claim incurred unnecessary latency and `17.57%` selective risk. Consequently, Group 7 designed and locked the **Calibrated Mask-First Hybrid Verifier** exclusively on Validation (`tau_accept = 0.60`, `tau_reject = 0.75`, `mask_alarm_px = 50`, `weak_mask_escalate_px = 200`, `residual_no_change_escalate_px = 10`). On Validation, this locked policy achieved **94.50% accepted proxy precision** (`5.50%` selective risk) while reducing VLM invocations by **89.1%** (`10.9%` call rate) before held-out Test evaluation ever began.

---

## 5. Evaluation and Analysis (Milestone 5)

Milestone 5 executed a locked, single-pass evaluation of all frozen Milestone 4 checkpoints across **1,858 held-out LEVIR-MCI Test pairs** (`121.77 million pixels`, `9,290` human reference captions), **1,672 zero-shot SECOND-CC-AUG pairs**, a **17-condition perturbation stress suite**, a **150-pair (185-claim) blind Test verification audit**, a **240-rating blind dual-rater human evaluation**, and a **4-platform computational profile**. Zero retraining, zero re-tuning, and zero post-hoc checkpoint switching occurred after Test was opened. Every metric is backed by SHA-256-verified JSON evidence receipts and 1,000-resample bootstrap 95% confidence intervals.

### 5.1 Change Detection Evaluation (1,858 Held-Out Test Pairs)

**Table 5.1. Held-out LEVIR-MCI Test detector performance across 1,858 pairs (121.77M pixels, 1,000-resample 95% bootstrap CIs).**

| Detector Model | Arch | Chg mIoU (%) | 95% CI | Road IoU (%) | Bldg IoU (%) | Bin F1 (%) | Small (<1%) F1 (%) | ROC-AUC | PR-AUC | FA@50px (%) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`D03_bit_lr3e4` (Selected)** | `bit_resnet18` | **75.93** | `[74.79, 77.04]` | 74.53 | 77.33 | **86.83** | 48.88 | **0.9901** | **0.9361** | 10.28 |
| `A03_siam_r18_unet` | `siam_r18_unet` | 76.73 | `[75.55, 77.84]` | 74.94 | 78.52 | 87.49 | 49.10 | 0.9909 | 0.9411 | 8.23 |
| `A01_ef_unet` | `ef_unet` | 77.36 | `[76.19, 78.45]` | 75.62 | 79.11 | 87.73 | 51.17 | 0.9913 | 0.9434 | 7.68 |
| `A02_fc_siam_diff` | `fc_siam_diff` | 74.48 | `[73.03, 75.83]` | 72.71 | 76.25 | 85.81 | 54.77 | 0.9890 | 0.9335 | 4.55 |
| `A04_changeformer` | `changeformer` | 74.38 | `[73.08, 75.55]` | 72.26 | 76.50 | 85.99 | 46.63 | 0.9889 | 0.9274 | 9.52 |
| `otsu_diff` (Control) | Non-learning | n/a | n/a | n/a | n/a | 14.20 | n/a | 0.5559 | 0.1148 | 100.00 |
| `always_background` | Constant 0 | 0.00 | n/a | 0.00 | 0.00 | 0.00 | 0.00 | 0.5000 | n/a | 0.00 |

`D03_bit_lr3e4` generalizes cleanly from Validation (`74.54%`) to held-out Test (**75.93% Change mIoU**, `+1.39` pts above Validation), clearing all target thresholds (`≥74.0%` mIoU, `≥85.0%` F1, `≥0.98` ROC-AUC). Compared with the `41.04M`-parameter `ChangeFormer` baseline, `D03` achieves higher Test mIoU (`+1.55` pts) at **`3.4×` fewer parameters**, **`15.9×` fewer GFLOPs** (`17.45` vs. `277.79`), and **`5.9×` lower latency** (`7.64 ms` vs. `45.39 ms` P50). Across all 121.77M Test pixels, cross-class confusion between roads and buildings is minimal (`0.23%` of road pixels predicted as building; `0.32%` of building pixels predicted as road); foreground errors stem primarily from boundary fragmentation and missed extent (`15.80%` road, `12.53%` building predicted as background).

![Pixel-level ROC and Precision-Recall curves across all five neural detectors and the Otsu pixel-difference control over 121.77 million held-out LEVIR-MCI Test pixels.](figures/m5_roc_pr_curves.png)

#### Physical Footprint Stratification and Small-Change User Guidance

Stratifying `D03_bit_lr3e4` across ground-truth physical change footprints (at nominal `0.5 m` GSD, where `1 pixel ≈ 0.25 m²`) reveals a sharp, practically vital scale boundary:

- **Large structural/corridor projects (`>4,000 px` / `>1,000 m²`, 659 pairs):** **87.68% Binary F1** (`77.26%` mIoU) — highly reliable detection.
- **Medium developments (`1,001–4,000 px` / `250–1,000 m²`, 186 pairs):** **73.80% Binary F1**.
- **Small edits (`251–1,000 px` / `63–250 m²`, 69 pairs):** **62.92% Binary F1**; across the `<1%` tile-area cohort (`<655 px` / `<164 m²`, 64 pairs), F1 is **48.88%**.
- **Tiny micro-structures (`1–250 px` / `0.25–62.5 m²`, 20 pairs):** **12.99% Binary F1**, with `5/20` pairs receiving zero predicted pixels.

**Practical Implication for End Users:** Headline Test scores (`75.93%` mIoU, `86.83%` F1) are weighted toward large multi-building estates and arterial roads. Analysts inspecting isolated sheds, minor home extensions, or narrow alleys (`<164 m²`) must be explicitly informed that approximately half of `<164 m²` edits and the majority of `<62.5 m²` edits can be missed. Accordingly, a `no_change` verdict communicates *"no large-scale road or building change detected"* rather than absolute ground stability—a boundary surfaced directly via an automated **Small-Change Operational Advisory** in the Milestone 6 Geospatial Workbench UI whenever detected area falls below `655 px` (`<164 m²`).

![Held-out Test detector Binary F1 stratified by physical change area (left) and unchanged-scene false-alarm operating curve across pixel thresholds 1 to 500 (right).](figures/m5_stratified_area_performance.png)

### 5.2 Change Captioning Evaluation: Text Similarity vs. Factual Correctness

**Table 5.2. Held-out LEVIR-MCI Test captioning similarity and factual-correctness diagnostics (1,858 pairs, 9,290 references).**

| Captioner Model | BLEU-1 | BLEU-4 | Changed BLEU-4 | ROUGE-L | METEOR | CIDEr-D | BERTScore-F1 | NC FA (%) | Changed Miss (%) | Obj Hall (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C06_rscama_frozen_clip` (Selected)** | 0.8421 | **0.6126** | 0.3686 | 0.7324 | 0.7360 | 1.3377 | **0.9490** | **3.57** | 11.78 | **4.93** |
| `C00_rscama_released` (External 468-vocab) | 0.8613 | 0.6551 | 0.4004 | 0.7556 | 0.7560 | 1.3930 | 0.9514 | 1.19 | 12.31 | 2.73 |
| `C04_rscama_adamw_cos` (Unfrozen CLIP) | 0.8504 | 0.6101 | 0.4077 | 0.7381 | 0.7430 | 1.3530 | 0.9507 | 5.74 | 6.53 | 6.22 |
| `C01_rscama_ref` (Upstream Recipe) | 0.8359 | 0.6135 | 0.3759 | 0.7152 | 0.7199 | 1.2819 | 0.9460 | 9.42 | 5.14 | 8.93 |
| `bit_mask_template` (Deterministic) | 0.7529 | 0.4893 | 0.1613 | 0.6427 | 0.6435 | 1.0734 | 0.9398 | 10.28 | 3.00 | 11.66 |
| `always_no_change` (Control) | 0.6414 | 0.5101 | 0.0001 | 0.6019 | 0.5623 | 1.0130 | 0.9291 | 0.00 | 100.00 | 0.00 |

`C06_rscama_frozen_clip` achieves **0.6126 BLEU-4** and **0.9490 BERTScore-F1**, outperforming deterministic `bit_mask_template` decisively across ROUGE-L (`+0.0896`, Wilcoxon $p = 9.5 \times 10^{-63}$), CIDEr-D (`+0.2643`, $p = 3.3 \times 10^{-57}$), and BERTScore (`+0.0092`, $p = 3.9 \times 10^{-55}$), while achieving the lowest unchanged-scene hallucination rate (`3.57%`, `33/924` pairs) and lowest object hallucination rate (`4.93%`, `54/1,096` claims) of all trained models (`2.64×` fewer unchanged hallucinations than `C01_rscama_ref`).

**Distinguishing Caption Similarity from Factual Correctness:** Automatic text-similarity metrics measure lexical or contextual proximity to reference strings, not truth-conditional accuracy: `always_no_change` scores `0.5101` BLEU-4 and `0.9291` BERTScore-F1 while missing `100%` of real changes, and replacing a single numeral (*"two houses"* vs. *"four houses"*) barely perturbs BLEU or BERTScore. TerraWatch therefore decouples evaluation into five explicit axes: (1) **Lexical/Semantic Similarity** (`BLEU-4`, `Changed BLEU-4`, `ROUGE-L`, `METEOR`, `CIDEr-D`, `BERTScore-F1`); (2) **Omission / Missed Changes** (`11.78%` `Changed Miss` for `C06`, mitigated downstream by the verifier's `70.00%` contradicted-claim catch rate on false *"no change"* captions); (3) **Unsupported / Hallucinated Claims** (`3.57%` `NC FA`, `4.93%` `ObjHall`, and downstream `6.06%` selective risk); (4) **Object-Count Errors**, deterministically isolated via the atomic parser trigger `T_exact_numeric_count` (`6/185` Test claims) and routed to `defer` because semantic masks cannot separate touching building instances; and (5) **Overall Factual Groundedness**, verified directly by blind human inspection on raw `T1`/`T2` crops.

![Held-out Test captioning quality across BLEU-4, ROUGE-L, METEOR, and BERTScore-F1 (left) alongside unchanged-scene hallucination, missed-change, and object-hallucination rates (right).](figures/m5_captioner_semantic_comparison.png)

### 5.3 Calibrated Mask-First Hybrid Verification (150 Pairs, 185 Test Claims)

Applying the validation-locked hybrid policy (`tau_accept = 0.60`, `tau_reject = 0.75`, `mask_alarm_px = 50`) untouched to **150 stratified held-out Test pairs** (`50` unchanged, `35` building-only, `20` road-only, `25` mixed, `20` small-change; **185 atomic claims**: `136` proxy-supported, `30` proxy-contradicted, `19` proxy-unverifiable) confirms strong out-of-sample transfer (`94.50%` Val → `93.94%` Test precision).

**Table 5.3. Held-out Test comparison of all seven claim-verification policies (150 pairs, 185 claims, proxy labels).**

| Verification Policy | Accept (%) | Defer (%) | Reject (%) | Accepted Precision (%) | Selective Risk (%) | Supported Recall (%) | Contradicted Catch (%) | VLM Call Rate (%) | ECE ↓ | Brier ↓ | AURC ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1. Unverified Captioner` | 100.0 | 0.0 | 0.0 | 73.51 | 26.49 | 100.00 | 0.00 | 0.0 | n/a | n/a | n/a |
| `3. Witness-Only Checker` | 51.9 | 10.3 | 37.8 | 73.96 | 26.04 | 52.21 | 16.67 | 0.0 | n/a | n/a | n/a |
| `4. Direct Qwen3-VL (τ=0.70)` | 46.0 | 43.2 | 10.8 | 78.82 | 21.18 | 49.26 | 3.33 | 100.0 | 0.3000 | 0.3142 | 0.2024 |
| `5. 4-View Reinspection-All` | 55.1 | 29.7 | 15.1 | 69.61 | 30.39 | 52.21 | 3.33 | 100.0 | 0.4464 | 0.4417 | 0.2298 |
| `6. M4 Triggered Reinspection` | 55.1 | 29.7 | 15.1 | 69.61 | 30.39 | 52.21 | 3.33 | 68.7 | n/a | n/a | n/a |
| `2. BIT Mask-Only Checker` | 76.8 | 10.3 | 13.0 | 93.66 | 6.34 | 97.79 | 70.00 | 0.0 | n/a | n/a | n/a |
| **`7. M5 Calibrated Mask-First Hybrid`** | **71.4** | **15.1** | **13.5** | **93.94** | **6.06** | **91.18** | **70.00** | **9.7 (-90.3%)** | **0.0710** | **0.1041** | **0.0948** |

**Key Verification Findings:**
- **Pareto Dominance Over Unverified Captions and Unconditional VLMs:** The Calibrated Mask-First Hybrid cuts selective risk **`4.37×`** vs. unverified captions (`6.06%` vs. `26.49%`), **`3.50×`** vs. standalone Direct `Qwen3-VL-4B` (`21.18%`), and **`5.01×`** vs. 4-View Reinspection (`30.39%`), accepting **0 of 19** proxy-unverifiable claims while catching **70.00%** (`21/30`) of contradicted claims.
- **90.27% VLM Compute Reduction:** Only **18 of 185 claims (`9.73%`)** escalate to `Qwen3-VL-4B` (`15` residual/hedged `no_change` claims and `3` weak-mask `<200 px` claims). The remaining `167` claims resolve deterministically in `~15 ms` (`120` mask-first accepts, `24` mask-first rejects, `23` ontology/count deferrals).
- **Superior Probability Calibration:** Expected Calibration Error drops **`4.2×`** (`0.0710` vs. `0.3000` for Direct `Qwen3-VL`), Brier score drops **`3.0×`** (`0.1041` vs. `0.3142`), and AURC drops **`2.1×`** (`0.0948` vs. `0.2024`). In the top confidence bin `[0.9, 1.0]` (`n = 123`), mean predicted confidence (`0.9517`) matches empirical support (`0.9512`) within `0.0005`. While BIT Mask-Only tracks closely on in-ontology proxy precision (`93.66%`), only the Hybrid provides principled VLM escalation for BIT blind spots (`removed` edits, weak masks, residual `no_change` disputes) and calibrated probabilistic gating.

![Held-out Test verifier policy comparison (left), acceptance-threshold risk-coverage sweep (center), and reliability/calibration diagram (right) across 185 atomic claims.](figures/m5_hybrid_verifier_calibration.png)

### 5.4 Blind Dual-Rater Human Audit (240 Ratings) and Proxy vs. Human Distinction

To evaluate visual factual groundedness independently of automated mask proxies, all four team members (`SSSM`, `PA`, `SS`, `SRP`) independently rated a hard-enriched **120-claim held-out Test packet (`M5T_001`–`M5T_120`, 240 total ratings, 0 blank rows, 0 schema violations)** through the TerraWatch Blind Audit Web App. The packet includes every claim not accepted by the hybrid or not proxy-supported plus a random sample (`seed=2026`) of accepted claims, shuffled and strictly blinded to all model verdicts, probabilities, trigger flags, and proxy labels (enforced programmatically by `m5_compute_human_audit.py`).

- **Inter-Rater Agreement:** Across four overlapping 30-claim slices (`SSSM×PA`: `100.0%`, $\kappa=1.000$; `PA×SS`: `83.3%`, $\kappa=0.468$; `SS×SRP`: `70.0%`, $\kappa=0.082$; `SRP×SSSM`: `86.7%`, $\kappa=0.000$ due to `100%` supported prevalence in `SRP`), raters achieved **85.0% exact agreement (`102/120`)**, **100.0% error-category agreement (`8/8`)**, and pooled Cohen's $\kappa = 0.384$ (reflecting high expected chance agreement $p_e \approx 0.76$ under the Feinstein–Cicchetti prevalence paradox).
- **Complete Third-Party Adjudication Closure (`120/120` Gold Labels, `0` Unresolved):** On the initial `102` dual-rater consensus claims, the Calibrated Mask-First Hybrid achieved `100.00%` (`62/62`, `0` agreed hallucinations), leaving `18` inter-rater disagreements (including `5` of the hybrid's `67` packet accepts: claims `46, 64, 69, 73, 85`) with an analytical worst-case sensitivity floor of `92.54%` (`62/67`). Prior to final Milestone 6 sign-off, all `18` disputes were independently adjudicated blind to all model outputs, proxy labels, and original rater identities by non-team third-party adjudicator **`SM`** via the local Blind Adjudication Web App (`POC/milestone5/scripts/adjudication_app.py`; signed receipt `POC/milestone5/evidence/human_audit/adjudications.csv`, SHA-256 `ab8f208d732f87ee...`), closing **120/120 gold labels (`0` unresolved)**: `8` disputes resolved as `supported` (`claims 46, 48, 64, 68, 73, 75, 81, 96`) and `10` as `contradicted` (`claims 33, 50, 60, 62, 69, 72, 85, 103, 104, 118`—`9` `missed_change`, `1` `hallucinated_object`). Among the `5` disputed hybrid accepts, `3` resolved as `supported` and `2` (`69, 85`) as `contradicted` (`missed_change`). Across the complete **120/120** human gold standard, the Calibrated Mask-First Hybrid achieves **97.01% human-verified groundedness (`65/67`, Wilson 95% CI `[89.75%, 99.18%]`, `2.99%` hallucination rate)**—landing cleanly inside the pre-adjudication `[92.54%, 100.0%]` envelope and cutting human-verified hallucinations **`5.02×`** vs. Unverified Captions (`85.00%` grounded / `15.00%` hallucination, `102/120`), **`6.15×`** vs. Direct `Qwen3-VL-4B` (`81.63%` / `18.37%`, `40/49`), and **`8.12×`** vs. 4-View Reinspection (`75.76%` / `24.24%`, `50/66`), while matching BIT Mask-Only (`97.40%`, `75/77`) with calibrated VLM escalation and deterministic ontology/count deferral.

![Blind dual-rater pooled confusion matrix (left) and per-slice Cohen's kappa across all four 30-claim slices (right) over 240 blind human ratings.](figures/m5_human_audit_agreement.png)

**Table 5.4. Direct distinction between automatic proxy verification scores and blind human-verified evaluation.**

| Evaluation Dimension | Automatic Proxy Evaluation (185 Claims) | Blind Dual-Rater Human Audit (120 Claims / 240 Ratings) |
|---|---|---|
| **Labeling Source** | Programmatically derived from 2-class road/building GT masks + reference captions | Direct visual inspection of 4-panel `T1`/`T2` raw image & crop strips by two blinded raters per claim |
| **Hybrid Groundedness / Risk** | **93.94%** (`124/132` proxy-supported; **6.06%** selective risk; `88.06%` on 120-claim packet) | **97.01%** (`65/67`, Wilson 95% CI `[89.75%, 99.18%]`, **2.99%** hallucination rate) across **120/120** closed gold labels (`0` unresolved) |
| **Proxy vs. Human Alignment** | Exact agreement `70.83%` ($\kappa = 0.365$, `n=120`): proxy marks `19/19` visually valid non-road/building claims (e.g., *"in the woods"*) as `unverifiable` and `14` visually supported claims as `contradicted` due to strict 50-px mask conservatism | Captures true visual factuality beyond the 2-class mask ontology across all `120` hard-enriched Test claims (`102` dual-rater consensus + `18` blind independent third-party adjudications by `SM`) |
| **Operational Interpretation** | Conservative, scalable development & policy-ranking benchmark for in-ontology claims | Direct visual groundedness confirmation supporting human-in-the-loop deployment triage |

### 5.5 Robustness Stress Suite, SECOND-CC Transfer, and Operational Reliability Envelope

To quantify degradation under realistic imaging shifts, `D03_bit_lr3e4` and `A03_siam_r18_unet` were evaluated across a deterministic **17-condition held-out Test stress suite** (`1,858` pairs each), complemented by a **200-pair captioner corruption probe** on `C06` and a **6-class semantic dissection** on zero-shot **SECOND-CC-AUG Test (`1,142` pairs)**.

**Table 5.5. Highlighted results from the 17-condition held-out Test stress suite (`D03_bit_lr3e4` vs. `A03_siam_r18_unet`).**

| Stress Condition | Category | `D03` Chg mIoU (%) | `D03` FA@50px (%) | `A03` Chg mIoU (%) | `A03` FA@50px (%) | Δ mIoU (`D03 − A03`) | Winner |
|---|---|---:|---:|---:|---:|---:|---|
| `clean` | Reference | 75.93 | 10.28 | 76.73 | 8.23 | -0.80 | `A03` |
| `blur_both_r1.0` | Optical Blur | **72.10** | 10.39 | 60.12 | 1.73 | **+11.98** | `D03` |
| `blur_both_r2.0` | Optical Blur | **40.54** | 6.17 | 6.91 | 0.00 | **+33.63** | `D03` |
| `downscale_both_0.5x` | Resolution Loss | **71.98** | 10.28 | 59.94 | 1.62 | **+12.03** | `D03` |
| `noise_t2_sigma15` | Sensor Noise | **65.66** | 10.17 | 61.09 | 8.33 | **+4.57** | `D03` |
| `jpeg_both_q20` | Compression | **68.66** | 20.13 | 67.81 | 8.55 | **+0.85** | `D03` |
| `shift_t2_4px` / `shift_t2_8px` | Misregistration | **64.56 / 50.51** | 10.39 / 13.31 | 63.85 / 49.16 | 8.33 / 16.67 | **+0.72 / +1.35** | `D03` |
| `rotate_t2_5deg` | In-Plane Rotation | **50.83** | 18.83 | 48.55 | 27.06 | **+2.29** | `D03` |
| `cloud_haze_t2_15pct` | Atmospheric Haze | 62.66 | 26.95 | **69.13** | 16.56 | -6.48 | `A03` |
| `cross_sensor_radiometric` | Synthetic Sensor Shift | 74.76 | 13.53 | **76.13** | 6.82 | -1.38 | `A03` |

`D03_bit_lr3e4` wins **12 of 17 conditions**, maintaining `72.10%` mIoU under blur $r=1.0$ and `71.98%` under $0.5\times$ downsampling (within `4` points of clean) where `A03` drops `16.7` points and collapses to `6.91%` at blur $r=2.0$. Conversely, localized `15%` cloud haze on $T_2$ (`-6.48` pts vs. `A03`) and `≥4 px` misregistration identify clear pre-processing requirements (cloud masking and sub-pixel co-registration). Meanwhile, `C06_rscama_frozen_clip` demonstrates remarkable resilience on the 200-pair corruption probe (`0.5482` clean BLEU-4 vs. `0.5373` blur, `0.5508` brightness `0.75`, and `0.5487` cloud haze), aided by its frozen CLIP ViT-B/32 visual features.

![Extended 17-condition held-out Test detector stress comparison (left) and 200-pair C06 captioner corruption probe (right).](figures/m5_extended_robustness.png)

#### Zero-Shot SECOND-CC 6-Class Semantic Dissection & Operational Reliability Envelope

Zero-shot evaluation on **SECOND-CC-AUG Test (`1,142` pairs)** provides exact empirical boundaries for cross-dataset generalization. Aggregate binary any-change F1 drops to **23.17%** for `D03` (`58.29%` precision, `14.46%` recall) and **17.71%** for `A03` (`83.80%` precision, `9.90%` recall). Dissecting ground-truth pixels across SECOND-CC's six classes explains this drop quantitatively: **70.46% of all SECOND-CC changed pixels fall outside LEVIR-MCI's building supervision** (`non_vegetated_ground` `32.95%`, `low_vegetation` `25.56%`, `tree` `9.81%`, `water` `1.51%`, `playground` `0.62%`). On the overlapping `building` class (`29.54%` of pixels), `D03` achieves its highest zero-shot recall (**22.80%**, with `88%` typed accurately as building, leading `A03`'s `16.64%` by `+6.16` pts), while recall on unsupervised classes stays between `2.39%` and `13.48%`. This establishes cleanly that cross-region or multi-class deployment requires target-domain fine-tuning.

![SECOND-CC Test 6-class semantic ontology composition (left) and zero-shot per-class pixel recall comparing D03_bit_lr3e4 and A03_siam_r18_unet (right).](figures/m5_second_cc_6class.png)

**Table 5.6. TerraWatch Operational Reliability Envelope for End-User Deployment.**

| Operational Regime | Support Status | Empirical Basis | Deployed System Guidance |
|---|---|---|---|
| **High-res ($\approx 0.5\,\text{m}$ GSD), near-nadir, cloud-free RGB urban/suburban imagery — road/building edits `>1,000 px` (`>250 m²`)** | **Validated Scope** | LEVIR-MCI Test: `75.93%` Chg mIoU, `86.83%` Bin F1 (`87.68%` on `>4,000 px`, `73.80%` on `1k–4k px`) | Primary operational domain for human-in-the-loop triage |
| **Small road/building edits (`<655 px` / `<164 m²`) & tiny structures (`<62.5 m²`)** | **Limited (Advisory Active)** | `<1%` F1 = `48.88%`; `1–250 px` F1 = `12.99%` (`5/20` missed) | Workbench emits explicit Small-Change Advisory; `no_change` does not rule out micro-edits |
| **Non-road/building land cover (vegetation, trees, water, bare ground, disaster)** | **Out of Scope** | SECOND-CC Test: `70.46%` non-building pixels; `2.39%–13.48%` recall; `23.17%` F1 | Not a general-purpose change detector; Stage D deterministically routes claims to `defer` |
| **Cross-region / cross-sensor urban buildings without local adaptation** | **Requires Fine-Tuning** | SECOND-CC Test zero-shot building recall `22.80%`, unchanged FA@50 `25.08%` | Fine-tune `D03` and `C06` on target-region tiles via `--retrain` before production use |
| **Severe blur (`r ≥ 2.0`), localized haze (`≥15%`), or `≥4 px` misregistration** | **Degraded** | `D03` mIoU: `40.54%` (`blur r=2.0`), `62.66%` (`cloud haze`), `50.51%` (`8 px shift`) | Apply upstream cloud screening and sub-pixel co-registration prior to inference |

![Five authentic held-out Test end-to-end traces flowing through D03 mask overlay, C06 caption, OpenCV contextual crops, and Calibrated Mask-First Hybrid verification.](figures/m5_test_e2e_traces.png)

### 5.6 Cross-Platform Computational Profile and Inference Economics

All pipeline stages were benchmarked with identical warmup and synchronized timing harnesses across **four compute backends**: NVIDIA RTX 4060 Laptop GPU (`8 GB`), Google Colab Tesla T4 (`15 GB`), Apple M4 MPS, and Apple M4 CPU.

**Table 5.7. Cross-platform per-stage inference latency (batch 1 P50), peak memory, and throughput.**

| **Pipeline Stage** | **RTX 4060 (CUDA)** | **Colab Tesla T4 (CUDA)** | **Apple M4 (MPS)** | **Apple M4 (CPU)** | **GCP Cloud Run (4 vCPU / 8 GiB)** |
|---|---|---|---|---|---|
| **Stage A: Detector `D03`** | **7.64 ms** (`551.5 MB`, `129.8` p/s) | **16.93 ms** (`551.3 MB`, `57.2` p/s) | **20.52 ms** (`1,371.7 MB`, `48.2` p/s) | **43.87 ms** (`22.7` p/s) | **209.7 ms** (live CPU PyTorch) |
| **Stage B: Captioner `C06` (Triton)** | **23.30 ms** (`3,518.4 MB`, **3.83×**) | Not profiled (`227.3 s/ep` train) | n/a (no Triton) | n/a (no Triton) | n/a (no Triton) |
| **Stage B: Captioner `C06` (Ref Scan)** | `89.35 ms` (`11.5` p/s) | Not profiled | `193.86 ms`* (`4,403.8 MB`) | `438.37 ms`* (`2.28` p/s) | **787.6 ms** (live GCS FUSE) |
| **Stage C: OpenCV Witness (per claim)** | Host CPU (`3,461 MB` RSS) | **14.30 ms** (`1,925.7 MB` RSS) | Host CPU (`3,071.5 MB` RSS) | **5.72 ms** | **~15 ms** (host CPU) |
| **Stage D: `Qwen3-VL-4B` (2-img)** | Not profiled (`>8 GB` VRAM) | **243.7 ms** (`8,590 MB` VRAM) | Not profiled | Not profiled | Disabled (`TERRAWATCH_ENABLE_VLM=false`) |
| **Practical Deployment Implication** | High-throughput batch scanning (`~25+` pairs/s) & real-time UI | Full 4-stage cloud GPU + optional VLM escalation (`9.73%` calls) | Offline local analyst laptop (`~0.2 s/pair` interactive) | Portable offline laptop review (`~0.5 s/pair`) | Zero-GPU serverless web triage (`1.09 s` end-to-end; `$0` idle) |

*\*Note: Apple M4 captioner timings execute full 42-step random-weight decoding (conservative upper bound vs. `8.69` mean trained steps on RTX 4060).*

**Inference Economics:** Because Stage D scores three verdict-label logits in a single forward pass (`logits_to_keep=1`, `243.7 ms` P50 vs. `7.6 s` free-text generation in Milestone 3) and the Calibrated Mask-First Hybrid invokes `Qwen3-VL-4B` on only `9.73%` of claims (`0.120` calls/pair), the mixed-platform T4 cost estimate (`$0.526/hr` AWS `g4dn.xlarge`) drops from **`$0.0519` per 1,000 pairs** (`0.355 s/pair`, `2.81 pairs/s`) for Direct `Qwen3-VL` to **`$0.0122` per 1,000 pairs** (`0.084 s/pair`, `11.92 pairs/s`)—a **76.5% cloud cost reduction** alongside a `+15.12`-point gain in proxy precision.

![Cross-platform detector latency across four hardware backends (left) and per-stage latency breakdown highlighting the 3.83x Triton captioner speedup (right).](figures/m5_compute_profile.png)

---

## 6. Deployment and Documentation (Milestone 6)

Milestone 6 transforms the validated TerraWatch models and evidence artifacts into an accessible, production-engineered deployment stack that runs seamlessly across heterogeneous hardware—from local laptops and GPU workstations to Docker containers, free-tier cloud serverless endpoints, Hugging Face Spaces, and Google Colab—while satisfying every requirement of the Milestone 6 Deliverable Structure and TA M. Nagarajan's Reproducibility Mandate.

### 6.1 Production FastAPI Service, Plain-English Explainability & Analyst Workbench UI

The Milestone 5 local prototype has been refactored into a cleanly separated FastAPI backend service (`api/main.py`) and a statically exported **Next.js 15 + React 19 + TypeScript + Tailwind CSS + shadcn/ui + Recharts** Mission-Control Workbench (`frontend/` → `app/`), launchable via `uvicorn api.main:app --host 0.0.0.0 --port 8000` with zero Node.js runtime dependency.

- **REST API Surface, Plain-English Explainability & Automated Limitation Warnings (`api/main.py`):** Exposes interactive OpenAPI documentation at `/docs`, serves the 3-route Workbench UI at `/`, `/analytics/`, and `/provenance/`, provides runtime telemetry via `GET /health` and `GET /status`, exposes curated showcase bundles, stress perturbations, operational scope metadata, and cross-hardware benchmarks (`hardware_benchmarks`) via `GET /api/meta`, executes end-to-end analysis via `POST /analyze` and `POST /predict` (JSON and `multipart/form-data`), and persists immutable case-level and per-claim analyst decisions (`claim_id`, `claim_text`, `model_verdict`, `human_action`, `notes`) via `GET /api/reviews`, `POST /api/review`, and `GET /api/export`.
- **Automated Analyst Warnings & Decision Clarity:** Every inference response includes:
  1. **`decision_summary` (Case-Level Plain-English Summary):** Explicitly separates what was confirmed automatically, what remains uncertain, why the overall case is marked `DEFER` when a partial claim is unverified, and the exact action expected from the analyst.
  2. **Per-Claim `plain_explanation` & `expected_action`:** Replaces raw internal routing codes (e.g., `deterministic_defer_ontology_or_exact_count`) with plain analyst sentences (e.g., *"Human review required: the system only monitors roads and buildings and cannot independently verify vegetation-related or surrounding land-cover descriptions."*).
  3. **Automated Limitation Warning Advisories (`operational_advisories`):** Actively warns users at inference time across all three validated risk boundaries: (a) **Small Changes (`<655 px` / `<164 m²`, plus zero-change small-structure reminders)**, (b) **Atmospheric Haze & Low-Sharpness Detection** (computed live from dark-channel/contrast haze proxies and Laplacian sharpness variance on uploaded `T1`/`T2` imagery), and (c) **Unfamiliar Geographic Region Cautions** on custom uploaded tiles outside the `0.5 m` Texas LEVIR-MCI training domain.
  4. **Append-Only Per-Claim SQLite Audit Trail:** Preserves the original AI verdict (`model_verdict`) and the human analyst's action (`accept_claim`, `reject_claim`, `request_further_review`, `confirm_model`, `override_accept`, `override_reject`, `flag`) in separate columns with timestamps and one-click JSON export (`/api/export`).

### 6.2 Automatic Cross-Hardware Detection and Runtime Selection

To eliminate machine-specific configuration failures across evaluators' laptops and cloud VMs, `src/inference/hardware.py` implements deterministic priority hardware detection controlled by `TERRAWATCH_DEVICE=auto|cuda|mps|xpu|openvino|cpu|replay`:

1. **NVIDIA CUDA:** Probes `torch.cuda.is_available()`, reports GPU model and VRAM, and enables `triton_fused_exact` selective scan automatically whenever Triton is installed (`7.64 ms` D03 + `23.30 ms` C06 on RTX 4060).
2. **Apple Silicon MPS:** Probes `torch.backends.mps.is_available()` and routes RSCaMa seamlessly to its pure-PyTorch reference scan so Apple M-series laptops run locally without CUDA dependencies.
3. **Intel Arc GPU & Intel NPU:** Probes `torch.xpu.is_available()` and `openvino.Core().available_devices` to surface Intel XPU / OpenVINO accelerators cleanly.
4. **Standard CPU Fallback:** Runs PyTorch CPU inference when no GPU accelerator is present.
5. **Zero-Dependency Sample-Replay & Live OpenCV Mode:** On lightweight serverless containers (e.g., 2 GB RAM GCP Cloud Run or free-tier Hugging Face Spaces) where multi-gigabyte checkpoints or PyTorch GPU wheels are omitted, TerraWatch operates immediately using the bundled 8 held-out Test trace packages (`data/samples/`), live OpenCV Stage C `VisualEvidenceInspector`, live Milestone 5 Calibrated Mask-First Hybrid Verifier, and live perturbation simulation—even supporting custom uploaded `T1`/`T2` imagery via OpenCV change-diff fallback with clear runtime-mode labeling.

### 6.3 Multi-Target Deployment Matrix

TerraWatch ships with five syntax-verified, turnkey deployment packages documented in `deployment/README.md`:

**Table 6.1. TerraWatch Milestone 6 multi-target deployment options and operational profiles.**

| Deployment Target | Package Artifacts | Port / Entrypoint | Target Hardware & Cost Tier | Intended Use Case |
|---|---|---|---|---|
| **1. Local Python** | `api/main.py`, `app/`, `requirements.txt`, `.env.example` | `:8000` (`uvicorn api.main:app`) | Any laptop or workstation (CUDA / MPS / Intel / CPU / Replay) | Local analyst workbench, development, and grader evaluation |
| **2. Auto-Hardware Docker** | `Dockerfile`, `docker-compose.yml`, `deployment/docker-entrypoint.sh`, `.dockerignore` | `:8000` (profiles: `cpu`, `cuda`, `intel`) | Auto-detects `nvidia-smi`, `/dev/dri` Intel GPU/NPU, or CPU at container boot | Portable reproducible container across Linux/Windows/WSL hosts |
| **3. GCP Cloud Run Serverless (Live Verified)** | `deployment/cloudrun/Dockerfile.cloudrun`, `service.yaml`, `deploy.sh`, `deploy.ps1` | `:8080` (`min=0`, `max=1`, `4 vCPU / 8 GiB`, GCS FUSE weights) | GCP Always Free compute (`$0` idle) + `500 INR` budget alert; `1.09 s` live `D03+C06` | Full live neural (`D03 + C06 + Stage C + Stage D`) public serverless demo with 20s pause/resume |
| **4. Hugging Face Spaces** | `deployment/huggingface_spaces/README.md`, `Dockerfile` (uid `1000`), `app.py` | `:7860` (Docker SDK, non-root user) | Requires HF PRO for Docker Spaces (HF Model repos remain free for checkpoint mirrors) | Optional hosted Docker Space or free HF Hub weight mirror (`ShoaibSSM/terrawatch-checkpoints`) |
| **5. Colab / Kaggle GPU Notebook** | `notebooks/TerraWatch_M6_Live_Demo.ipynb` | Interactive Jupyter + optional tunnel | Free Colab Tesla T4 (`15 GB` VRAM) | Full live GPU inference (`D03` + `C06` + optional `Qwen3-VL-4B`) without local GPU |

### 6.4 Single Entry-Point Reproducibility and Technical Documentation Suite

Directly addressing TA M. Nagarajan's Reproducibility Mandate (Dec 7, 2026), TerraWatch removes all hard-coded local paths from top-level code and implements a complete `clone → setup → download → run → test` workflow:

- **Pretrained Checkpoint Registry & Downloader (`configs/model_registry.json`, `scripts/download_checkpoints.py`):** Pins all 12 Milestone 4 checkpoints (with exact byte sizes, SHA-256 digests, and Google Drive file IDs in folder `1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ`) plus both pinned Hugging Face revisions (`Qwen/Qwen3-VL-4B-Instruct` and `lcybuaa/RSCaMa`). Weights are never committed to Git; `download_checkpoints.py --selected-only` downloads the production pair (`D03_bit_lr3e4` `45.68 MiB` + `C06_rscama_frozen_clip` `1,714.63 MiB`) and validates every SHA-256 digest automatically.
- **Single Entry-Point Reproducibility Script (`scripts/reproduce_all.py`):** Defaults to pulling and verifying pretrained checkpoints rather than forcing multi-hour retraining from scratch, while providing `--offline-sample` for zero-network, zero-GPU verification against bundled `data/samples/` and committed Milestone 4/5 receipts, and `--retrain` to invoke the full detector and captioner training pipelines sequentially. In a single command, it runs: (1) environment & hardware detection, (2) SHA-256 checkpoint or sample-bundle integrity checks, (3) numerical cross-verification of headline metrics (`75.93%` Test mIoU, `0.6126` BLEU-4, `93.94%` proxy precision, `97.01%` / `65/67` closed `120/120` human groundedness with `0` unresolved), (4) the full automated `pytest` suite (`tests/test_reproducibility_and_api.py`, `test_m5_hybrid_and_cli.py`, `test_m5_compute_human_audit.py`), and (5) writes a structured `outputs/reproduction_report.json` summary.
- **Verified `C06` Checkpoint Pruning (`scripts/prune_captioner_checkpoint.py` — 55.84% Size Reduction Implemented):** Addressing model efficiency directly, Group 7 implemented and executed lossless checkpoint pruning on `C06_rscama_frozen_clip/best.pth`, stripping all `13` unused inherited Mamba LM token-embedding tables (`*.embeddings.weight`, totaling `501,995,520` dead parameters / `957.48 MiB`). Verified in `POC/milestone6/evidence/c06_pruning_receipt.json`, pruning reduces the captioner checkpoint from **`1,714.63 MiB` (`1,797,923,010` bytes) to `757.20 MiB` (`793,985,755` bytes, SHA-256 `65e00922c8368a68...`)—saving `957.43 MiB` (`55.84%`)** with **`0.0` maximum absolute difference across all `802/802` retained active tensors (`bit_identical_active_weights: true`)**. `api/main.py` natively validates and loads both full and pruned checkpoints.
- **Independent Clean-Room Verification & External Usability Testing (`REPRODUCIBILITY.md`, `docs/external_user_testing_protocol.md`):** Independent fresh-clone verification was executed by teammate **Sujal Raj Pradhan (`@SujalPradhan`)** on macOS Apple M4 (`Python 3.11.9`, commit `75dfc8f`, `2026-12-11 05:48 UTC`) after catching and resolving three real cross-platform issues (Windows CRLF vs. LF sample SHA-256 lock via `.gitattributes`, top-level FastAPI `Request` annotation resolution, and offline skipping of local-weight tests): all 4 stages passed (`72/72` SHA-256 sample checks, `15/15` receipts, `28 passed + 1 skipped`, and live `/health`, `/status`, `/predict`, `/analyze`, UI `:8000`). To complement internal team verification, `docs/external_user_testing_protocol.md` provides a self-contained 10-minute clean-install and 5-task unassisted analyst usability test scorecard ready for external non-team sign-off prior to final defense.
- **Comprehensive `/docs/` Suite and 13-Point README:** Technical documentation is cleanly separated from narrative reporting under `/docs/` (`overview.md`, `technical_doc.md`, `user_guide.md`, `api_doc.md`, `external_user_testing_protocol.md`, and `LICENSES.md` alongside root MIT `LICENSE`), complemented by `REPRODUCIBILITY.md` and a root `README.md` fulfilling all 13 items of the TA Deployment & Reproducibility Checklist.

---

## 7. Conclusion and Future Work

### 7.1 Key Engineering Takeaways

Across Milestones 1 through 6, TerraWatch delivers a cohesive, quantitatively verified, and deployment-ready satellite change-analysis platform:

1. **Data Integrity Precedes Modeling:** Byte-level auditing of 10,077 source pairs removed `511` mask/caption conflicts and `5` cross-split Train/Test duplicates, establishing a leak-free `9,544`-pair cohort with deterministic SHA-256 manifest enforcement.
2. **Robustness Over Pristine-Only Optimization:** Although Siamese CNN baselines (`A01`, `A03`) edge `BIT-ResNet18` (`D03`) by `0.80–1.43` mIoU points on pristine Test imagery, `D03` achieves `75.93%` Test mIoU / `0.9901` ROC-AUC while winning `12/17` stress conditions (up to `+33.63` mIoU points under blur) and matching `ChangeFormer` at `5.9×` lower latency.
3. **Systems Engineering Unlocks State-Space Models:** Authoring an exact fused Triton selective-scan autograd kernel (`triton_fused_exact`, `10⁻⁷` gradient agreement) transformed RSCaMa from an impractical `38.5 min/ep` sequential scan into a `3.8 min/ep` (`10.2×` faster) full-data training workflow and `23.30 ms` (`3.83×` faster) inference engine.
4. **Selective Mask-First Hybrid Verification Beats Unconditional VLMs:** Resolving unambiguous road/building claims against the `D03` mask and OpenCV witness while reserving `Qwen3-VL-4B` for targeted blind spots cut selective risk `4.37×` vs. unverified captions (`6.06%` vs. `26.49%`), cut VLM calls by `90.27%`, improved calibration `4.2×` (`ECE 0.0710`), reduced inference cost `76.5%` (`$0.0122 / 1,000` pairs), and achieved **97.01% (`65/67`, Wilson 95% CI `[89.75%, 99.18%]`)** human-verified groundedness across the fully closed **120/120** blind human audit (`5.02×` lower hallucination rate than unverified captions).
5. **Production Accessibility Without Compromising Provenance:** Milestone 6 packages the complete system into a cross-hardware FastAPI + zero-CDN Geospatial Workbench application with five deployment targets, explicit operational scope advisories, and single-command SHA-256-verified reproducibility.

**Deployment Readiness Verdict:** TerraWatch is **deployment-ready for controlled human-in-the-loop urban triage** on high-resolution ($\approx 0.5\,\text{m}$ GSD), cloud-free, co-registered RGB imagery targeting medium-to-large road and building edits (`>250 m²`), where approximately `15%` of atomic claims (out-of-ontology topics, exact counts, and ambiguous escalations) are surfaced cleanly for analyst review inside the append-only audit workbench.

### 7.2 Structured Future Improvement Plan

Building on the completed `55.84%` lossless `C06` checkpoint pruning (`1,714.63 MiB` → `757.20 MiB`) and the live GCP Cloud Run deployment (`1.09 s` end-to-end CPU neural inference), Group 7 defines a concrete four-pillar engineering roadmap targeting the exact empirical boundaries identified in Milestone 5:

1. **Closing Small-Structure Recall (`<164 m²` / `<655 px`):**
   - *Root Cause:* Downsampling `256 × 256` tiles through ResNet-18 stride-8/16 stages attenuates `1–250 px` sheds and narrow home extensions (`12.99%` F1 on tiny edits; `48.88%` on `<1%` tile area).
   - *Concrete Engineering Plan:* Introduce overlapping `2×` high-resolution patch tiling (`128 × 128` windows with 25% overlap upscaled to `256 × 256` and stitched via Gaussian blending), add high-resolution stride-2 FPN skip connections to BIT-ResNet18, and train with small-object Focal-Tversky loss upweighting tiles with `<1%` changed area. Target: lift `<1%` Binary F1 from `48.88%` to `≥68%` without raising `FA@50px` above `10%`.
2. **Generalizing Across Unfamiliar Geographic Regions:**
   - *Root Cause:* LEVIR-MCI covers Texas urban/suburban layouts (`0.5 m` GSD), causing zero-shot building recall to drop to `22.80%` on Chinese urban imagery (`SECOND-CC`) due to roof-material, shadow-angle, and density shifts.
   - *Concrete Engineering Plan:* Jointly fine-tune `D03` and `C06` across multi-region open benchmarks (`S2Looking` global off-nadir scenes, `LEVIR-CD+`, and `WHU-CD`) using paired cross-date color-constancy normalization and lightweight LoRA/adapter domain tuning when onboarding a new municipality (`50–100` labeled local pairs). Target: raise cross-region building recall from `22.80%` to `≥65%`.
3. **Expanding Beyond Road & Building Land-Cover Categories:**
   - *Root Cause:* `70.46%` of changed pixels in `SECOND-CC` represent vegetation, trees, bare ground, water, or playgrounds, forcing Stage D to deterministically `DEFER` valid contextual phrases such as *"in the woods"*.
   - *Concrete Engineering Plan:* Extend Stage A from a 3-class head (`bg/road/building`) to a 7-class semantic change head (`bg`, `building`, `road`, `vegetation/trees`, `bare_ground`, `water`, `other_built`) trained jointly on `LEVIR-MCI` + `SECOND-CC` (`3,241` train pairs) + `SYSU-CD`, expand Stage B's 388-word vocabulary accordingly, and progressively promote verified vegetation/water classes from deterministic `DEFER` into mask-first verification.
4. **Atmospheric Resilience, Quantized Referee & Continuous Active Learning:**
   - Building on the completed **120/120** independent third-party human-audit closure (`SM`, `0` unresolved), collect external non-team usability sign-off (`docs/external_user_testing_protocol.md`), pair upstream cloud/haze screening with a sharpness-gated `D03 + A03` ensemble (`+6.48` haze margin + `+33.63` blur margin), evaluate 4-bit quantized `Qwen3-VL-4B` for `8 GB` GPUs, and feed exported SQLite analyst overrides back into periodic active-learning fine-tuning cycles.

<!-- PAGEBREAK -->

## 8. References

1. Daudt, R. C., Le Saux, B., & Boulch, A. (2018). *Fully Convolutional Siamese Networks for Change Detection*. IEEE ICIP.
2. Chen, H., Qi, Z., & Shi, Z. (2022). *Remote Sensing Image Change Detection with Transformers (BIT)*. IEEE TGRS, 60, 1–14.
3. Bandara, W. G. C., & Patel, V. M. (2022). *A Transformer-Based Siamese Network for Change Detection (ChangeFormer)*. IEEE IGARSS.
4. Corley, I., Robinson, C., & Ortiz, A. (2024). *A Change Detection Reality Check*. arXiv:2402.06994.
5. Liu, C., Yang, K., Qi, Z., Chen, H., Zou, Z., & Shi, Z. (2024). *Change-Agent: Toward Interactive Comprehensive Remote Sensing Change Interpretation and Analysis (LEVIR-MCI)*. IEEE TGRS.
6. Liu, C., Yang, K., Qi, Z., Chen, H., Zou, Z., & Shi, Z. (2024). *RSCaMa: Remote Sensing Image Change Captioning with State Space Model*. IEEE GRSL, doi:10.1109/LGRS.2024.3404604.
7. Chang, S., & Ghamisi, P. (2023). *Changes to Captions: An Attentive Network for Remote Sensing Change Captioning (Chg2Cap)*. IEEE TGRS.
8. Deng, P., Zhou, W., & Wu, H. (2024). *ChangeChat: An Interactive Model for Remote Sensing Change Analysis via Multimodal Instruction Tuning*. arXiv:2409.08582.
9. Wang, Z., et al. (2024). *CCExpert: Advancing MLLM Capability in Remote Sensing Change Captioning with Difference-Aware Integration*. arXiv:2411.11360.
10. Yang, C., et al. (2024). *Enhancing Perception of Key Changes in Remote Sensing Image Change Captioning (KCFI)*. arXiv:2409.12612.
11. Irvin, J. A., et al. (2025). *TEOChat: A Large Vision-Language Assistant for Temporal Earth Observation Data*. ICLR.
12. Ricci, R., Bazi, Y., & Melgani, F. (2026). *Remote Sensing Change Captioning Meets Large Language and Vision Models (FMScore)*. ISPRS JPRS, 239, 793–807.
13. Liberatori, B., et al. (2026). *Spot-the-shift: Evaluating Grounded Image Difference Captioning of Long-Term Changes*. arXiv:2609.10356.
14. Shu, Y., et al. (2026). *TerraScope: Pixel-Grounded Visual Reasoning for Earth Observation*. IEEE/CVF CVPR, 16712–16722.
15. Yang, K., et al. (2022). *Asymmetric Siamese Networks for Semantic Change Detection in Aerial Images (SECOND / SECOND-CC-AUG)*. IEEE TGRS; Zenodo 16937571 (CC BY 4.0).
16. Qwen Team (2025). *Qwen3-VL-4B-Instruct Model Card*. Hugging Face revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`.
17. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP ViT-B/32)*. ICML.

---

## Appendix A: Frozen SHA-256 Model Checkpoint Registry

All pretrained weights are mirrored in Google Drive and verified via `configs/model_registry.json` and `scripts/download_checkpoints.py` without committing binary weights to Git:

- **Google Drive Checkpoint Mirror:** `https://drive.google.com/drive/folders/1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ`

| Checkpoint ID | Role | Architecture | Size (MiB) | SHA-256 Digest (First 16 Hex) | Drive File ID |
|---|---|---|---:|---|---|
| **`D03_bit_lr3e4` (Selected)** | Production Detector | `bit_resnet18` | 45.68 | `05345df154b4d748` | `126knNP8kf5MiOV9UFl3nUTdgkHmh1wcF` |
| `D03_bit_lr3e4_s0` / `s2026` | Detector Seed Replications | `bit_resnet18` | 45.68 | `782e3522` / `0d7fbda1` | `1oMbeu44...` / `1qz14A6o...` |
| `A01_ef_unet` | Arch Baseline | `ef_unet` | 29.67 | `5831a24249abf330` | `1t7raXnv7I_5JJswQiEUpbNy7chz6ppRX` |
| `A02_fc_siam_diff` | Arch Baseline | `fc_siam_diff` | 29.67 | `32329cf708a7fed3` | `12fubbRnELngO7s3rCqRb2H0aZMVnHy4C` |
| `A03_siam_r18_unet` (+s0, s2026) | Clean CNN Challenger | `siam_r18_unet` | 59.72 | `c9d2c9c994c63411` | `1ePVu6BezwjS6neC3n2_0kfr__B-OtRYF` |
| `A04_changeformer` | Transformer Baseline | `changeformer` | 156.67 | `fe137902d7dc4ca4` | `13GLuQGtb09ljZBJ4aQ7uL4N7HtDoirEm` |
| **`C06_rscama_frozen_clip` (Selected)** | Production Captioner | `rscama_frozen_clip` | 1,714.63 | `c5b80d6bf6b6b0b2` | `1g1hgrENJYE_XH-OvpBD7MCOnwiySZL_8` |
| `C01_rscama_ref` | Captioner Baseline | `rscama_adam` | 1,714.63 | `979cff69acb852f2` | `1gYbq-BOPXXxOyjpX9tJQyxQvLjnmFBSu` |
| `C04_rscama_adamw_cos` | Captioner Baseline | `rscama_adamw_cos` | 1,714.63 | `415cadc4abac4310` | `1G1Xmt9-MDMiRcEOyQpHpRMOmUZCsEGeT` |
| `C00_rscama_released` | External Benchmark (HF) | `lcybuaa/RSCaMa` | 1,714.63 | `5eeba271fb7c2ff4` | HF rev `3e527e6656b62cc6` |
| `Qwen/Qwen3-VL-4B-Instruct` | Selective Visual Referee | 4B Vision-Language | ~8.5 GB | HF rev `ebb281ec70b05090` | Hugging Face Hub |

---

## Appendix B: Production REST API Endpoint Summary

| Method & Endpoint | Request Format | Response Payload Summary |
|---|---|---|
| `GET /` | Browser HTTP GET | Serves the statically exported Next.js 15 Mission-Control Workbench (`app/`: `/`, `/analytics/`, `/provenance/`) |
| `GET /health` | None | Lightweight liveness probe: `{"status": "ok", "mode": "...", "hardware": {...}}` |
| `GET /status` | None | Detailed runtime telemetry: detected hardware backend, loaded checkpoints, SHA-256 digests, sample count, uptime |
| `GET /api/meta` | None | Curated 8 held-out Test showcase pairs, 8 live perturbations, operational scope metadata, registry digests |
| `POST /analyze` | JSON (`pair_id` / `random_sample` / `t1_b64`+`t2_b64`, `perturbation`) | Full inference bundle: `decision_summary` (plain-English case breakdown), stage latencies, `changed_pct`/`changed_m2`, base64 images/masks/overlays, generated & verified captions, atomic claims with `plain_explanation` & `expected_action`, calibrated probabilities, witness crops, and live operational/haze/blur/small-change advisories |
| `POST /predict` | JSON or `multipart/form-data` (`t1`, `t2`, `perturbation`) | External REST alias to `/analyze` for programmatic clients, `curl`, and automated CI tests |
| `GET /api/reviews` | Query filter (optional) | Lists append-only SQLite analyst review records preserving immutable model verdicts alongside reviewer actions |
| `POST /api/review` | JSON (`pair_id`, `reviewer`, `model_verdict`, `human_action`, `notes`, optional `claim_id`, `claim_text`) | Appends a timestamped case-level or per-claim human-in-the-loop analyst decision to `workbench_audit.sqlite3` (HTTP `201`) |
| `GET /api/export` | Query (`pair_id` optional) | Exports complete JSON provenance & audit bundle for external compliance archival |

---

## Appendix C: Repository Map and Team Contribution Summary

```text
Group-7-DS-and-AI-Lab-Project/
├── api/           # FastAPI REST service (main.py)
├── app/           # Zero-CDN Geospatial Workbench UI (HTML/CSS/JS)
├── src/           # Core models, claims, OpenCV witness & hardware selector
├── scripts/       # reproduce_all.py & SHA-256 download_checkpoints.py
├── configs/       # Pinned SHA-256 model_registry.json & pipeline configs
├── data/          # Bundled 8 held-out Test samples (data/samples/)
├── models/        # Pretrained checkpoint target dir & models/README.md
├── deployment/    # Docker, GCP Cloud Run, HF Spaces & deployment/README.md
├── notebooks/     # Google Colab / Kaggle GPU live demo notebook
├── docs/          # overview, technical_doc, user_guide, api_doc, LICENSES
├── tests/         # Reproducibility, path-hygiene & REST API pytest suite
├── reports/       # Milestone 1-5 PDFs, Milestone 6 Final Report & figures/
├── POC/           # Milestone 1-6 experimental scripts & evidence receipts
└── Dockerfile, docker-compose.yml, requirements.txt, .env.example, README.md
```

### Group 7 Team Contributions (IIT Madras BS DSAI Lab, BSDA4001)

- **Priyanshu Agarwal (`23f2003488`):** Stage C OpenCV Visual Evidence Inspector, contextual crop engineering, Milestone 2–3 component verification, and blind human audit (`60` ratings).
- **Sarthak Saini (`23f2005347`):** Stage A Change Detection (`BIT-ResNet18` & baseline benchmarking), Milestone 3 local benchmark verification, and blind human audit (`60` ratings).
- **Sujal Raj Pradhan (`23f2004759`):** Stage B Bitemporal Captioning (`RSCaMa`), cross-platform Apple M4 compute profiling, human-audit aggregation (`m5_compute_human_audit.py`), and blind human audit (`60` ratings).
- **Shoaib Sadiq Salehmohamed (`24f2000857`):** Stage D Calibrated Mask-First Hybrid Verifier, exact fused Triton selective-scan kernel (`10.2×` speedup), full-data Milestone 4 sweeps, held-out Test evaluation, blind human audit (`60` ratings), and Milestone 6 deployment & reproducibility integration.

---

## Appendix D: Reproducibility Verification Checklist

| Verification Step | Exact Command / Artifact | Expected Outcome |
|---|---|---|
| **1. Clone & Environment** | `python -m venv .venv && pip install -r requirements.txt` | Clean Python 3.10–3.12 virtual environment with zero hard-coded local paths |
| **2. Zero-Network Offline Verification** | `python scripts/reproduce_all.py --offline-sample` | Exit code `0`; verifies hardware detection, bundled `data/samples/` integrity, M4/M5 receipt metrics (`75.93%` mIoU, `0.6126` BLEU-4, `93.94%` hybrid precision), and full `pytest` suite; writes `outputs/reproduction_report.json` |
| **3. Pretrained Weights Download** | `python scripts/download_checkpoints.py --selected-only` | Downloads `D03_bit_lr3e4` (`45.68 MiB`) and `C06_rscama_frozen_clip` (`1,714.63 MiB`) from Google Drive and verifies SHA-256 digests against `configs/model_registry.json` |
| **4. Full Pretrained Reproduction** | `python scripts/reproduce_all.py` | Default entry-point pulling verified checkpoints, executing inference checks, and validating all test suites (optional `--retrain` runs full detector + captioner training) |
| **5. Local API & Workbench Launch** | `uvicorn api.main:app --host 0.0.0.0 --port 8000` | HTTP `200` on `/`, `/health`, `/status`, `/api/meta`, `/docs`; interactive Geospatial Workbench UI live at `http://localhost:8000` |
| **6. Independent Clean-Room & External Sign-Off** | `REPRODUCIBILITY.md` & `docs/external_user_testing_protocol.md` | **Completed** by teammate Sujal Raj Pradhan (`@SujalPradhan`, macOS M4, `75dfc8f`, 4/4 stages PASS); external non-team install + 5-task usability protocol staged for pre-defense sign-off |

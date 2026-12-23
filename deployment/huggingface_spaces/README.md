---
title: TerraWatch — Satellite Change Analysis
emoji: 🛰️
colorFrom: green
colorTo: indigo
sdk: gradio
sdk_version: 5.23.1
app_file: app.py
suggested_hardware: zero-a10g
pinned: false
license: mit
short_description: Grounded satellite change detection & verification
---

# TerraWatch — Grounded Satellite Change Analysis (ZeroGPU)

**IIT Madras BS DSAI Lab (BSDA4001) — Group 7**

TerraWatch is a 4-stage evidence-grounded remote-sensing change analysis platform built for **0.5 m GSD bi-temporal road and building change triage**:

1. **Stage A — Change Detection (`D03_bit_lr3e4`)**: BIT-ResNet18 semantic change detector (**75.93%** LEVIR-MCI Test Change-Class mIoU, **86.83%** Binary F1, wins `12/17` perturbation stress conditions).
2. **Stage B — Change Captioning (`C06_rscama_frozen_clip`, pruned `757.20 MiB`)**: Frozen-CLIP RSCaMa state-space captioner (**0.6126** Test BLEU-4, **0.9490** BERTScore-F1, **3.57%** unchanged false-alarm rate; lossless `55.84%` pruned checkpoint from `ShoaibSSM/terrawatch-checkpoints`).
3. **Stage C — Visual Witness (`VisualEvidenceInspector`)**: Deterministic OpenCV geometric and photometric crop inspector ($\Delta\text{Lab}$, Sobel edge density, PMR, SSIM, rectilinearity, alignment/visibility flags).
4. **Stage D — Calibrated Mask-First Hybrid Verifier + Live `Qwen/Qwen3-VL-4B-Instruct`**: Settles `90.27%` of claims deterministically without a VLM call, escalates ambiguous cases to pinned `Qwen/Qwen3-VL-4B-Instruct` on **Hugging Face ZeroGPU**, and deterministically defers exact numeric counts and out-of-ontology classes — achieving **93.94%** proxy precision (`4.37×` lower selective risk than unverified captions) and **97.01% (`65/67`, Wilson 95% CI `[89.75%, 99.18%]`)** human-verified groundedness across all **120/120** closed blind-audit claims (`0` unresolved).

> **Operational Scope:** Validated on `0.5 m` GSD overhead RGB imagery for **road and building** changes. Changes under `655 px` (`<1%` of a `256×256` tile, `~164 m²`), hazy/blurred imagery, exact numeric counts, and out-of-ontology land cover (such as woodland/vegetation) automatically emit plain-English analyst advisories and defer for human review.

---

## Running & Pushing This Space

```bash
# Push to Hugging Face Spaces with ZeroGPU (requires HF PRO login)
python deployment/huggingface_spaces/push_space.py --repo-id ShoaibSSM/terrawatch --hardware zero-a10g
```

Weights are pulled automatically from **`ShoaibSSM/terrawatch-checkpoints`** (`D03_bit_lr3e4/best.pt` `45.68 MiB` + pruned `C06_rscama_frozen_clip/best_pruned.pth` `757.20 MiB`).

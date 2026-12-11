---
title: TerraWatch — Satellite Change Analysis
emoji: 🛰️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
fullWidth: true
pinned: false
license: mit
short_description: Grounded satellite change detection & hybrid verification
---

# TerraWatch — Satellite Change Analysis (Hugging Face Spaces)

**IIT Madras BS DSAI Lab (BSDA4001) — Group 7**

TerraWatch is a 4-stage grounded remote-sensing change analysis workbench designed for **0.5 m GSD bi-temporal road and building change triage**:

1. **Stage A — Change Detection (`D03_bit_lr3e4`)**: BIT-ResNet18 semantic change detector (`75.93%` LEVIR-MCI Test Change mIoU).
2. **Stage B — Change Captioning (`C06_rscama_frozen_clip`)**: RSCaMa visual-language change captioner (`0.6126` Test BLEU-4).
3. **Stage C — Visual Witness (`VisualEvidenceInspector`)**: Parameter-free OpenCV geometric and photometric crop inspector (PMR, $\Delta\text{Lab}$, rectilinearity, quality flags).
4. **Stage D — Calibrated Mask-First Hybrid Verifier**: Routes atomic claims (`ACCEPT` / `REJECT` / `DEFER`), achieving `93.94%` proxy precision with `90.27%` VLM call savings and `62/62` (`100.0%`) consensus human groundedness (`62/67` = `92.54%` worst-case bound).

---

## Hardware Tiers & Runtime Modes

| HF Spaces Hardware Tier | Cost | Active Runtime Mode | Typical End-to-End Latency | Best For |
|---|---|---|---|---|
| **CPU Basic** (2 vCPU, 16 GB RAM) | **Free** | Bundled held-out Test Sample-Replay + Live OpenCV Stage C/D + Perturbations (or CPU neural inference when `TERRAWATCH_AUTO_DOWNLOAD=true`) | `<120 ms` (sample replay) / `~1.8 s` (CPU weights) | Public evaluation, zero-cost portfolio demo, API testing |
| **ZeroGPU / Nvidia T4 Small** (16 GB VRAM) | Paid / Grant | Full live CUDA inference (`D03_bit_lr3e4` + `C06_rscama_frozen_clip` + Triton fused scan) | `~35–60 ms` per 256×256 pair | Live custom satellite upload at interactive frame rates |

> **Operational Scope Note:** Performance is validated on `0.5 m` optical satellite imagery for **road and building** changes. Changes smaller than `655 px` (`<1%` of a `256×256` tile, `~164 m²`) trigger an automatic small-change advisory for human-in-the-loop review.

---

## Available Endpoints (Port `7860`)

- `GET /` — Interactive Mission-Control Geospatial Workbench UI
- `GET /health` — Lightweight liveness & hardware probe
- `GET /status` — Full runtime diagnostics, hardware profile, and SHA-256 checkpoint provenance
- `GET /api/meta` — Curated showcase cases, stress perturbations, and operational scope metadata
- `POST /analyze` — JSON inference endpoint (`pair_id`, `random_sample`, or base64 `t1_b64` + `t2_b64` + `perturbation`)
- `POST /predict` — REST alias accepting JSON or `multipart/form-data` (`t1`, `t2`, `perturbation`)
- `GET /api/reviews` & `POST /api/review` — Append-only SQLite analyst review audit trail
- `GET /docs` — Interactive OpenAPI (Swagger) documentation

---

## Deploying to Hugging Face Spaces (When Ready)

1. Create a new Space on Hugging Face with **SDK = Docker** (Blank template).
2. From the root of this repository, copy the Space frontmatter README and Dockerfile into a Space staging directory (or push a dedicated branch where `README.md` and `Dockerfile` at the Space root come from `deployment/huggingface_spaces/`):

```bash
# Example: stage a clean Space push directory without modifying main
mkdir -p /tmp/terrawatch-hf-space
cp -r src api app configs scripts data /tmp/terrawatch-hf-space/
mkdir -p /tmp/terrawatch-hf-space/deployment/huggingface_spaces
cp deployment/huggingface_spaces/app.py /tmp/terrawatch-hf-space/deployment/huggingface_spaces/app.py
cp deployment/huggingface_spaces/Dockerfile /tmp/terrawatch-hf-space/Dockerfile
cp deployment/huggingface_spaces/README.md /tmp/terrawatch-hf-space/README.md
```

3. Push `/tmp/terrawatch-hf-space` to `https://huggingface.co/spaces/<your-org>/terrawatch`.
4. Optional Space Variables (Settings → Variables and secrets):
   - `TERRAWATCH_AUTO_DOWNLOAD=true` to fetch SHA-256 verified `D03_bit_lr3e4` and `C06_rscama_frozen_clip` weights on container startup.
   - `TERRAWATCH_ENABLE_VLM=false` (recommended on CPU Basic; set `true` only on GPU tiers with `>=16 GB` VRAM).

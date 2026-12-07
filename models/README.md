# TerraWatch Model Checkpoints & Provenance Registry (`models/`)

All trained model weights (`.pt`, `.pth`, `.bin`, `.onnx`, `.safetensors`, `.ckpt`) are excluded from Git via `.gitignore` and distributed with full cryptographic provenance via `configs/model_registry.json` and Google Drive.

- **Canonical Google Drive Checkpoint Folder:** [TerraWatch Frozen Checkpoints](https://drive.google.com/drive/folders/1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ)
- **Registry Source of Truth:** `configs/model_registry.json` (12 frozen checkpoints + 2 Hugging Face models)
- **Automated Downloader & Verifier:** `scripts/download_checkpoints.py`

---

## Selected Production Deployment Stack

| Stage | Model ID | Architecture | Verified Held-Out Test Metric | Local Relative Path |
| :--- | :--- | :--- | :--- | :--- |
| **Stage A — Change Detector** | `D03_bit_lr3e4` | BIT-ResNet18 (3-class: bg / road / building) | **75.93% Change mIoU**, 86.83% Binary F1, 0.9901 ROC-AUC | `models/checkpoints/detector/D03_bit_lr3e4/best.pt` |
| **Stage B — Change Captioner** | `C06_rscama_frozen_clip` | RSCaMa (Frozen CLIP ViT-B/32 + 3-layer CaMa, 388-token vocab) | **0.6126 BLEU-4**, 0.7324 ROUGE-L, 0.9490 BERTScore F1, 3.57% unchanged FA | `models/checkpoints/captioner/C06_rscama_frozen_clip/best.pth` |
| **Stage C — Visual Witness** | `VisualEvidenceInspector` | Parameter-free OpenCV crop & photometric/structural verifier | Deterministic (zero learned weights) | Built-in (`src/verification/visual_evidence.py`) |
| **Stage D — Selective Referee** | `Qwen/Qwen3-VL-4B-Instruct` | Vision-Language Referee (`ebb281ec70b0...`, bfloat16) | **93.94% Proxy Precision**, **100.0% Consensus Human Groundedness (62/62)**, **90.27% VLM Call Savings** | Auto-fetched from Hugging Face Hub when `TERRAWATCH_ENABLE_VLM=true` |

### Locked Stage D Hybrid Verifier Policy (`calibrated_mask_first_hybrid_v1`)
Calibrated strictly on the LEVIR-MCI Validation set (120 pairs / 147 claims) and frozen prior to Test evaluation:
- `tau_accept = 0.60`, `tau_reject = 0.75`
- `mask_alarm_px = 50`, `weak_mask_escalate_px = 200`, `residual_no_change_escalate_px = 10`
- `min_crop_size = 32`, `crop_padding_fraction = 0.25`

---

## Quick Download & SHA-256 Verification Commands

```bash
# Download the selected deployment stack (D03_bit_lr3e4 + C06_rscama_frozen_clip, ~1.76 GB total)
python scripts/download_checkpoints.py --selected-only --out-dir models/checkpoints

# Download all 12 frozen Milestone 4/5 checkpoints (including architecture baselines & seed replications)
python scripts/download_checkpoints.py --all --out-dir models/checkpoints

# Verify existing local checkpoints against SHA-256 digests (zero network calls)
python scripts/download_checkpoints.py --verify-only --out-dir models/checkpoints

# Optional: download from a Hugging Face Hub mirror instead of Google Drive
python scripts/download_checkpoints.py --selected-only --hf-repo <org/repo> --out-dir models/checkpoints
```

`scripts/download_checkpoints.py` downloads into temporary `.part` files, validates both byte length and full SHA-256 checksum against `configs/model_registry.json`, and promotes weights into `models/checkpoints/` only after integrity verification succeeds.

---

## Complete Frozen Checkpoint Registry (12 Checkpoints)

| Checkpoint ID | Role | Architecture | Size (Bytes) | SHA-256 Digest (Full) | Google Drive File ID |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **`D03_bit_lr3e4`** | **Selected Detector** | `bit_resnet18` | 47,898,192 | `05345df154b4d748432bccd72a439d3eddbda0fa2e10795ecdac29cd2cd38feb` | `126knNP8kf5MiOV9UFl3nUTdgkHmh1wcF` |
| `D03_bit_lr3e4_s0` | Detector Seed Replication | `bit_resnet18` | 47,898,192 | `782e352207804d761be6942ed5b730c4939fab59ff0285872be3718e4da10d45` | `1oMbeu44r-NktTFrN-0_vBYnOTQPAv_Jo` |
| `D03_bit_lr3e4_s2026` | Detector Seed Replication | `bit_resnet18` | 47,898,000 | `0d7fbda18cc943ac0f5ff70b36319dd084993146c6ae8be3cf9e191a53b91534` | `1qz14A6on1EKlBI0fjk7Xd4wLhcZAvgnW` |
| `A01_ef_unet` | Detector Baseline | `ef_unet` | 31,114,207 | `5831a24249abf330f65a0b2c278040b2908b9137a2e95472544ccf34f91a437a` | `1t7raXnv7I_5JJswQiEUpbNy7chz6ppRX` |
| `A02_fc_siam_diff` | Detector Baseline | `fc_siam_diff` | 31,110,751 | `32329cf708a7fed397c96689922eca2a2f29556108c35c214a1c332326b23105` | `12fubbRnELngO7s3rCqRb2H0aZMVnHy4C` |
| `A03_siam_r18_unet` | Detector Baseline | `siam_resnet18_unet` | 62,621,663 | `c9d2c9c994c63411096703397ee1842cde5ef917bee43d7b974a3f47c511e586` | `1ePVu6BezwjS6neC3n2_0kfr__B-OtRYF` |
| `A03_siam_r18_unet_s0` | Detector Seed Replication | `siam_resnet18_unet` | 62,621,663 | `1b3474c7b33f13749580210308c471ae189ce194c678a933729dfb769d678890` | `1sXSNC1Fu3A7KgWBWyxsh7wzwM5Yustgq` |
| `A03_siam_r18_unet_s2026` | Detector Seed Replication | `siam_resnet18_unet` | 62,621,663 | `ad063b288b245554256412d95d4e5e5787f588a6e4de012bcf85acb97dc2d9a8` | `1BOGA2LWwcfpunXMNoQru2B4QXvWHf03J` |
| `A04_changeformer` | Detector Baseline | `changeformer` | 164,282,148 | `fe137902d7dc4ca4816ab1e777f93d1f383cd132ca4542bc23a3b96c26ea6bc7` | `13GLuQGtb09ljZBJ4aQ7uL4N7HtDoirEm` |
| **`C06_rscama_frozen_clip`** | **Selected Captioner** | `rscama_vit_b32_frozen_clip` | 1,797,923,010 | `c5b80d6bf6b6b0b2628c48d47df07ad77bc086ff0004bdd7160d0b0ff5545796` | `1g1hgrENJYE_XH-OvpBD7MCOnwiySZL_8` |
| `C01_rscama_ref` | Captioner Ablation | `rscama_vit_b32_unfrozen_adam` | 1,797,923,010 | `979cff69acb852f22e24ca1edf2daaa9bf295bf69fc5c6f447c6508fdd24d7e3` | `1gYbq-BOPXXxOyjpX9tJQyxQvLjnmFBSu` |
| `C04_rscama_adamw_cos` | Captioner Ablation | `rscama_vit_b32_unfrozen_adamw_cos` | 1,797,923,010 | `415cadc4abac43108aba91dca3ae547c0b8d95c8f69d6f66776e669857297e46` | `1G1Xmt9-MDMiRcEOyQpHpRMOmUZCsEGeT` |

### Hugging Face Hub Pinned Models

| Repository | Role | Pinned Revision | Notes |
| :--- | :--- | :--- | :--- |
| `Qwen/Qwen3-VL-4B-Instruct` | Selective Visual Referee | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | `bfloat16`; triggered on only 9.73% of Test claims |
| `lcybuaa/RSCaMa` (`RSCaMa.pth`) | Released Captioner Benchmark | `3e527e6656b62cc615eab1d2f3fb73777cbbf62c` | `sha256: 5eeba271fb7c2ff4722b725cbf5ce1a1fdc0a33ddf1b077dcf5381aebd643449` |

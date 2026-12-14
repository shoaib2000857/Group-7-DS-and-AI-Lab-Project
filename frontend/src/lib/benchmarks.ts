// Verified held-out LEVIR-MCI Test (1,858 pairs), SECOND-CC (1,142 Test pairs),
// 17-condition stress suite, 185-claim proxy audit, 240-rating human audit, and
// 4-platform compute profile metrics from reports/Milestone5_Report.md.

export const DETECTOR_TEST_METRICS = [
  { model: "D03 BIT-R18 (Sel.)", miou: 75.93, f1: 86.83, roadIou: 74.53, bldgIou: 77.33, prAuc: 93.61, fa50: 10.28, selected: true },
  { model: "A03 Siam-R18-UNet", miou: 76.73, f1: 87.49, roadIou: 74.94, bldgIou: 78.52, prAuc: 94.11, fa50: 8.23, selected: false },
  { model: "A01 EF-UNet", miou: 77.36, f1: 87.73, roadIou: 75.62, bldgIou: 79.11, prAuc: 94.34, fa50: 7.68, selected: false },
  { model: "A02 FC-Siam-Diff", miou: 74.48, f1: 85.81, roadIou: 72.71, bldgIou: 76.25, prAuc: 93.35, fa50: 4.55, selected: false },
  { model: "A04 ChangeFormer", miou: 74.38, f1: 85.99, roadIou: 72.26, bldgIou: 76.50, prAuc: 92.74, fa50: 9.52, selected: false },
];

export const VERIFIER_POLICY_METRICS = [
  { policy: "M5 Hybrid (Sel.)", precision: 93.94, vlmRate: 9.73, risk: 6.06, ece: 0.071, humanAgreed: 100.0 },
  { policy: "BIT Mask-Only", precision: 93.66, vlmRate: 0.0, risk: 6.34, ece: null, humanAgreed: 100.0 },
  { policy: "Direct Qwen3-VL", precision: 78.82, vlmRate: 100.0, risk: 21.18, ece: 0.300, humanAgreed: 92.5 },
  { policy: "Witness-Only", precision: 73.96, vlmRate: 0.0, risk: 26.04, ece: null, humanAgreed: null },
  { policy: "Unverified C06", precision: 73.51, vlmRate: 0.0, risk: 26.49, ece: null, humanAgreed: 92.16 },
  { policy: "4-View Reinsp.", precision: 69.61, vlmRate: 100.0, risk: 30.39, ece: 0.446, humanAgreed: 88.89 },
];

export const STRESS_TEST_METRICS = [
  { condition: "Blur r=2.0", d03: 40.54, a03: 6.91, delta: 33.63 },
  { condition: "Downscale 0.5x", d03: 71.98, a03: 59.94, delta: 12.03 },
  { condition: "Blur r=1.0", d03: 72.10, a03: 60.12, delta: 11.98 },
  { condition: "Noise σ=15", d03: 65.66, a03: 61.09, delta: 4.57 },
  { condition: "Rotate 5°", d03: 50.83, a03: 48.55, delta: 2.29 },
  { condition: "Shift 8px", d03: 50.51, a03: 49.16, delta: 1.35 },
  { condition: "JPEG q20", d03: 68.66, a03: 67.81, delta: 0.85 },
  { condition: "Clean Ref.", d03: 75.93, a03: 76.73, delta: -0.80 },
  { condition: "Cross-Sensor", d03: 74.76, a03: 76.13, delta: -1.38 },
  { condition: "Cloud Haze 15%", d03: 62.66, a03: 69.13, delta: -6.48 },
];

export const AREA_STRATA_METRICS = [
  { stratum: "Tiny (0.25–62.5 m²)", pxRange: "1–250 px", pairs: 20, f1: 12.99, miou: 8.85 },
  { stratum: "Small (<1% / <164 m²)", pxRange: "1–655 px", pairs: 64, f1: 48.88, miou: 28.4 },
  { stratum: "Small (63–250 m²)", pxRange: "251–1,000 px", pairs: 69, f1: 62.92, miou: 31.59 },
  { stratum: "Medium (250–1k m²)", pxRange: "1,001–4,000 px", pairs: 186, f1: 73.80, miou: 54.79 },
  { stratum: "Large (>1,000 m²)", pxRange: ">4,000 px", pairs: 659, f1: 87.68, miou: 77.26 },
];

export const COMPUTE_LATENCY_METRICS = [
  { stage: "D03 RTX 4060", ms: 7.64, platform: "RTX 4060 CUDA" },
  { stage: "D03 Colab T4", ms: 16.93, platform: "Colab T4 CUDA" },
  { stage: "D03 Apple M4 MPS", ms: 20.52, platform: "Apple M4 MPS" },
  { stage: "C06 Triton (4060)", ms: 23.30, platform: "RTX 4060 Triton" },
  { stage: "D03 Apple M4 CPU", ms: 43.87, platform: "Apple M4 CPU" },
  { stage: "C06 Ref Scan (4060)", ms: 89.35, platform: "RTX 4060 Ref" },
  { stage: "Qwen3-VL 2-img (T4)", ms: 243.7, platform: "Colab T4 FP16" },
];

export const CHECKPOINT_REGISTRY_SUMMARY = [
  { name: "D03_bit_lr3e4", role: "Selected Detector", arch: "bit_resnet18", sizeMiB: 45.68, sha256: "05345df154b4d748432bccd72a439d3eddbda0fa2e10795ecdac29cd2cd38feb", driveId: "126knNP8kf5MiOV9UFl3nUTdgkHmh1wcF" },
  { name: "C06_rscama_frozen_clip", role: "Selected Captioner", arch: "rscama_vit_b32_frozen_clip", sizeMiB: 1714.63, sha256: "c5b80d6bf6b6b0b2628c48d47df07ad77bc086ff0004bdd7160d0b0ff5545796", driveId: "1g1hgrENJYE_XH-OvpBD7MCOnwiySZL_8" },
  { name: "A03_siam_r18_unet", role: "Clean Challenger", arch: "siam_resnet18_unet", sizeMiB: 59.72, sha256: "c9d2c9c994c63411096703397ee1842cde5ef917bee43d7b974a3f47c511e586", driveId: "1ePVu6BezwjS6neC3n2_0kfr__B-OtRYF" },
  { name: "A01_ef_unet", role: "Detector Baseline", arch: "ef_unet", sizeMiB: 29.67, sha256: "5831a24249abf330f65a0b2c278040b2908b9137a2e95472544ccf34f91a437a", driveId: "1t7raXnv7I_5JJswQiEUpbNy7chz6ppRX" },
  { name: "A02_fc_siam_diff", role: "Detector Baseline", arch: "fc_siam_diff", sizeMiB: 29.67, sha256: "32329cf708a7fed397c96689922eca2a2f29556108c35c214a1c332326b23105", driveId: "12fubbRnELngO7s3rCqRb2H0aZMVnHy4C" },
  { name: "A04_changeformer", role: "Transformer Baseline", arch: "changeformer", sizeMiB: 156.67, sha256: "fe137902d7dc4ca4816ab1e777f93d1f383cd132ca4542bc23a3b96c26ea6bc7", driveId: "13GLuQGtb09ljZBJ4aQ7uL4N7HtDoirEm" },
  { name: "C01_rscama_ref", role: "Captioner Baseline", arch: "rscama_vit_b32_unfrozen_adam", sizeMiB: 1714.63, sha256: "979cff69acb852f22e24ca1edf2daaa9bf295bf69fc5c6f447c6508fdd24d7e3", driveId: "1gYbq-BOPXXxOyjpX9tJQyxQvLjnmFBSu" },
  { name: "C04_rscama_adamw_cos", role: "Captioner Baseline", arch: "rscama_vit_b32_unfrozen_adamw_cos", sizeMiB: 1714.63, sha256: "415cadc4abac43108aba91dca3ae547c0b8d95c8f69d6f66776e669857297e46", driveId: "1G1Xmt9-MDMiRcEOyQpHpRMOmUZCsEGeT" },
];

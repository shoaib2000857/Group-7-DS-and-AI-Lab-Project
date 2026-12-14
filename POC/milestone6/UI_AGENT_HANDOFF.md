# TerraWatch — Project Context & TA Feedback Handoff (UI Scope)

## 1. Project Identity & Team
- **Project:** **TerraWatch** — Evidence-Grounded Satellite Image Change Detection, Captioning & Verification
- **Course:** IIT Madras BS Data Science & AI Lab (`BSDA4001`), **Group 7**
- **Team Roster (exact names):**
  - `Priyanshu Agarwal` (`@23f2003488`)
  - `Sarthak Saini` (`@Sarthak-Saini265`)
  - `Sujal Raj Pradhan` (`@SujalPradhan`)
  - `Shoaib Sadiq Salehmohamed` (`@shoaib2000857`, review initials **SSSM**)
- **Final Presentation Slot:** December 23, 7:00 PM – 8:00 PM (40 min slides + live demo, 20 min Q&A).
- **Repository Working Rules (`AGENTS.md`):**
  - Plain descriptive branch names (no `feat/` prefixes unless explicitly requested).
  - Create PRs only when explicitly asked by Shoaib.
  - Keep POC/experimental artifacts under `POC/`.
  - Never commit `.pt`, `.pth`, `.bin`, `.safetensors`, `.sqlite3`, `frontend/node_modules/`, `frontend/.next/`, or `frontend/out/`.

---

## 2. Four-Stage System Overview (What Has Been Built & Verified)
TerraWatch analyzes co-registered before-and-after satellite image pairs (`T1` earlier, `T2` later, `256 × 256` RGB, `~0.5 m` GSD) for urban/suburban **road and building** changes:

1. **Stage A — Change Detection (`D03_bit_lr3e4`, BIT-ResNet18, 11.94M params, 45.68 MiB):**
   - 3-class pixel segmentation (`0 = background`, `1 = road`, `2 = building`).
   - Held-out LEVIR-MCI Test (`1,858` pairs): **75.93%** Change-Class mIoU (`[74.79, 77.04]`), **74.53%** Road IoU, **77.33%** Building IoU, **86.83%** Binary F1, **0.9901** ROC-AUC, **0.9361** PR-AUC.
   - Small-change stratification: **87.68%** F1 on large changes (`>4,000 px` / `>1,000 m²`), **48.88%** F1 on `<1%` tile area (`<655 px` / `<164 m²`), **12.99%** on tiny edits (`1–250 px` / `<62.5 m²`).
   - Stress robustness (`17` conditions): outperforms `A03` CNN on `12/17` conditions (including `+33.63` mIoU at blur `r=2.0`); primary stress boundary is heavy localized cloud haze (`15%`, `62.66%` mIoU) and large shift (`8 px`, `50.51%` mIoU).
   - Cross-dataset transfer (`SECOND-CC-AUG`, `1,142` Test pairs): `70.46%` of changed pixels lie outside the road/building ontology; `22.80%` zero-shot building recall. Validated strictly for `0.5 m` RGB road/building monitoring (not a general-purpose multi-class change detector).

2. **Stage B — Change Captioning (`C06_rscama_frozen_clip`, RSCaMa, Frozen CLIP ViT-B/32 + Bidirectional Mamba):**
   - Held-out Test: **0.6126** BLEU-4, **0.7324** ROUGE-L, **0.7360** METEOR, **1.3377** CIDEr-D, **0.9490** BERTScore-F1, **3.57%** unchanged false-alarm rate, **4.93%** object hallucination, **11.78%** missed change.
   - Custom exact fused Triton selective-scan kernel on CUDA: **10.2×** training speedup and **3.83×** inference speedup (`23.30 ms` vs `89.35 ms` on RTX 4060).

3. **Stage C — Visual Evidence Witness (`src/evidence/visual_inspector.py` + `src/models/claims.py`):**
   - Decomposes captions into atomic `(object, action, location, quantity)` claims.
   - Extracts contextual `>= 32 px` `T1`/`T2` crops and computes CIE-LAB luminance delta, Sobel structural edge shift, SSIM, pixel-match ratio (PMR), rectilinearity, and visibility/quality flags on host CPU.

4. **Stage D — Calibrated Mask-First Hybrid Verifier (`src/inference/verification_pipeline.py`, `api/main.py`):**
   - Resolves **90.27%** of claims deterministically without a VLM call; routes only ambiguous cases (`9.73%`) to frozen `Qwen/Qwen3-VL-4B-Instruct` (disabled on CPU deployments / `<12 GB` VRAM).
   - Deterministically routes exact numeric counts (`T_exact_numeric_count`) and out-of-ontology land cover (e.g., woods/vegetation/water/bareland, `T_out_of_mask_ontology`) to `DEFER`.
   - Held-out Test proxy audit (`150` pairs, `185` claims): **93.94%** proxy precision (**6.06%** selective risk, `4.37×` lower than unverified captions), **70.00%** contradicted catch, **0.0710** ECE.
   - Blind dual-rater human audit (`120` claims, `240` ratings, `85.0%` agreement, `102` consensus / `18` open disputes): **100.0% (`62/62`, CI `[94.2%, 100.0%]`)** consensus groundedness, **`92.54%` (`62/67`)** worst-case bound across open disputes.

5. **Measured Cross-Hardware Latency (Already Benchmarked):**
   - **NVIDIA RTX 4060 8 GB (CUDA + Triton):** `D03` `7.64 ms`, `C06` `23.30 ms` (`3.83×` vs `89.35 ms` reference).
   - **Colab Tesla T4 15 GB (CUDA):** `D03` `16.93 ms`, Stage C CPU `14.30 ms`, `Qwen3-VL-4B` `243.7 ms` (only on `9.73%` escalated claims).
   - **Apple Silicon M4:** `D03` `20.52 ms` (MPS) / `43.87 ms` (CPU), Stage C CPU `5.72 ms`.
   - **GCP Cloud Run (4 vCPU / 8 GiB, CPU live neural via GCS FUSE):** `D03` `209.7 ms`, `C06` `787.6 ms`, end-to-end total `1.09 s` on warm custom upload.
   - **Sample-Replay Mode (any laptop CPU, no PyTorch):** `<120 ms` end-to-end on the 8 bundled held-out Test showcase pairs.

---

## 3. Current Frontend, Backend & Deployment State

### Frontend (`frontend/` → Static Export into `app/`)
- **Framework & Libraries (`frontend/package.json`):** Next.js `15.5.29` (App Router, `output: "export"`, `trailingSlash: true`), React `19`, TypeScript `5.7`, Tailwind CSS `v4`, Radix UI / shadcn primitives (`dialog`, `scroll-area`, `select`, `separator`, `slider`, `switch`, `tabs`, `tooltip`), Framer Motion `12.4`, Lucide React, Recharts `2.15`.
- **Fonts:** Shoaib's Adobe Fonts CC Pro kit loaded in `frontend/src/app/layout.tsx`:
  `https://use.typekit.net/rro4vyl.css` (`neue-haas-grotesk-display`, `aktiv-grotesk`, `acumin-pro`, `ibm-plex-mono`).
- **Theme:** Obsidian monochrome dark aerospace theme (`#05070A` / `#0A0E14`, `1px` hairline borders, cyan/emerald/amber/red semantic accents).
- **Build & Sync Workflow:**
  - `cd frontend && npm run export:app` runs `next build && node scripts/sync-to-app.mjs`, syncing `frontend/out/` into `app/` (preserving `app/README.md`).
  - FastAPI (`api/main.py`) serves `app/` directly with zero Node.js runtime dependency (including `/_next/*`, `/`, `/index.txt`, `/analytics/`, `/analytics/index.txt`, `/provenance/`, `/provenance/index.txt`).
  - Local dev proxy configured in `frontend/next.config.ts` (`npm run dev` on `:3000` proxying API calls to `127.0.0.1:8000`).
- **Existing Frontend Source Files:**
  - `frontend/src/app/layout.tsx` & `globals.css`
  - `frontend/src/app/page.tsx` — Mission Workbench (`/`): 3-column layout (Left: 8 held-out Test showcase queue + 8-condition stress selector + custom upload button; Center: `SpatialViewport`; Right: `InspectorPanel`).
  - `frontend/src/app/analytics/page.tsx` — Benchmarks (`/analytics/`): 5 interactive Recharts charts for Milestone 5 results.
  - `frontend/src/app/provenance/page.tsx` — Provenance & API (`/provenance/`): Live hardware status, 12-checkpoint SHA-256 registry with copy buttons, and `curl` snippets.
  - `frontend/src/components/top-nav.tsx`
  - `frontend/src/components/spatial-viewport.tsx` — Before/After wipe slider (starts at 24%), 4-Panel Strip, 1×–3× zoom mode, mask opacity slider, overlay toggle.
  - `frontend/src/components/inspector-panel.tsx` — Tabs for Claims (verdict pill, route code, confidence bar, witness metrics, T1/T2 crops), Telemetry, Ground Truth (blind-by-default switch), and Audit Log (reviewer form + history).
  - `frontend/src/components/upload-dialog.tsx` — Custom `T1`/`T2` PNG/JPEG upload modal.
  - `frontend/src/lib/types.ts` & `frontend/src/lib/utils.ts`

### Backend API (`api/main.py`)
- **Launch:** `uvicorn api.main:app --host 127.0.0.1 --port 8000`
- **Endpoints:**
  - `GET /health` — liveness & hardware mode
  - `GET /status` — full runtime mode (`live_neural` / `detector_only_hybrid` / `sample_replay`), `framework`, `loaded_models`, `checkpoint_shas`, `active_capabilities`, `sample_count`, `audit_entry_count`
  - `GET /api/meta` — `showcase` (8 bundled held-out Test pairs in `data/samples/`), `perturbations` (8 stress conditions), `operational_scope`
  - `POST /analyze` & `POST /api/analyze` — JSON `{ pair_file | pair_id | random_sample | t1_b64+t2_b64, perturbation, caption? }`
  - `POST /predict` — REST alias accepting JSON or `multipart/form-data` (`t1`, `t2`, `perturbation`, `pair_id`, `caption`)
  - `GET /api/reviews` — recent append-only SQLite analyst review records
  - `POST /api/review` — appends `{ pair_id, reviewer, model_verdict, human_action, notes, mode?, perturbation? }` (returns `201`)
  - `GET /api/export` — downloads full JSON provenance & audit bundle (`audit_entries`)
  - `GET /docs` — FastAPI Swagger UI
- **Current `/analyze` Response Schema (`frontend/src/lib/types.ts`):**
  - Top-level: `pair_id`, `source_file`, `mode`, `perturbation`, `generated_caption`, `verified_description`, `overall_outcome` (`accept` | `reject` | `defer`), `telemetry`, `images` (`t1_b64`, `t2_b64`, `mask_b64`, `overlay_b64`, `overlay_rgba_b64`), `claims[]`, `operational_advisories[]`, `ground_truth`.
  - Per-claim: `claim_id`, `source_span`, `object`, `action`, `location`, `quantity`, `bbox`, `mask_only_decision`, `decision` (`outcome`, `probabilities`, `route_reason`, `vlm_triggered`, `reason_codes`), `triggers`, `mask_summary`, `witness`, `crop_t1_b64`, `crop_t2_b64`.
- **Automated Tests (must stay green):**
  - `python scripts/reproduce_all.py --offline-sample` (checks 72 sample SHA-256s, 15 receipts, zero hard-coded local paths across `api/` and `app/`, and `28–29` pytest assertions).
  - Live deployment verified on GCP Cloud Run (`terrawatch-iitm-g7`, `asia-south1`, `4 vCPU / 8 GiB`, `min=0, max=1`, full `live_neural` `D03 + C06` via GCS FUSE; currently paused between evaluations via `deployment/cloudrun/deploy.ps1`).

---

## 4. Verbatim TA Feedback on the Application & UI (M. Nagarajan, Dec 13)

### Message 1 — Feedback on TerraWatch Application (Milestone 6, 5:06 PM)
> The application has a professional appearance and demonstrates good integration of image comparison, change detection, claim verification and audit functionality.
>
> However, I suggest the following improvements:
> - **User friendliness:** Simplify the interface and reduce technical terminology. The application should be usable by a non-technical analyst without extensive training.
> - **Readability:** Increase font sizes, improve contrast and avoid truncated case descriptions.
> - **Decision clarity:** Clearly explain the difference between an overall DEFER decision and individual ACCEPT/REJECT/DEFER claim decisions.
> - **Explainability:** Along with the decision and confidence score, provide a simple explanation of why the system reached that decision.
> - **Image inspection:** Improve zooming, image navigation and highlighting of changed areas, particularly small changes.
> - **Human review:** Make it easy for an analyst to accept, reject or defer a claim, record comments and preserve the reviewer's decision in the audit trail.
> - **Performance:** Demonstrate processing performance on different hardware configurations, particularly CPU and GPU, and explain the implications for practical use.
> - **User testing:** Obtain feedback from a person unfamiliar with the project to establish whether the application can be used independently without guidance from the development team.
>
> The application is technically impressive, but the next step should be to make it simpler, clearer and more intuitive for its intended users. The objective should be to build not merely a working AI application, but a practical tool that an analyst can use with confidence.

### Message 2 — Important Functional Improvements (5:14 PM)
> **1. Clarify the final decision**
> In the demo, the overall case was marked DEFER, while Claim 1 was ACCEPT and Claim 2 was DEFER.
> This is logically possible, but an ordinary user may find it confusing.
> The application should clearly explain:
> - What has been accepted?
> - What remains uncertain?
> - Why has the overall case been deferred?
> - What action is expected from the human reviewer?
>
> **2. Improve the explanation of AI decisions**
> For example, instead of displaying only:
> `deterministic_defer_ontology_or_exact_count`
> Display:
> `"Human review required: the system cannot independently verify vegetation-related changes."`
> This would make the application much easier to understand.
>
> **3. Provide a clear analyst action**
> When a claim is deferred, the reviewer should have an obvious way to:
> - Accept the claim.
> - Reject the claim.
> - Request further review.
> - Record a reason or comment.
> The audit trail should preserve the original AI decision and the reviewer's decision separately.
>
> **4. One important observation from the demo**
> The displayed caption was: `"A house appears in the woods."`
> The system has split this into two claims:
> - Building added — ACCEPT.
> - Vegetation added — DEFER.
> This is a useful demonstration of the claim-verification concept. However, the application should explain that the system has accepted the building-related claim but cannot independently verify the vegetation-related claim.
> That explanation would help users understand the value of the four-stage pipeline without needing to understand its underlying algorithms.
>
> **Usability test bar:**
> *If this application is handed over to a municipal or remote-sensing analyst who has not participated in this project, can that person upload two satellite images, understand the results, make a review decision and retrieve the audit record without assistance?*

### Related Operational Warning Feedback (from 4:54 PM M6 Gaps)
> - **Limitations need to be addressed:** The system has difficulty with very small changes, haze, and images from unfamiliar regions. Please explain how users will be warned about these limitations.

---

## 5. Parallel Coordination Boundary (Avoid Merge Conflicts)
- **Other parallel agent (non-UI track)** is handling:
  - Backend enrichment in `api/main.py` (additive, backward-compatible JSON fields for plain-English case/claim explanations, live haze/blur/small-change/region advisories, optional per-claim `claim_id` in `/api/review` SQLite table, and `hardware_benchmarks` in `/api/meta`) — without breaking any existing fields.
  - `C06` captioner checkpoint pruning (`scripts/prune_captioner_checkpoint.py`), 18-disagreement blind adjudication packets & closure CLI, Sujal's `REPRODUCIBILITY.md` merge + external user-testing protocol, and updated `reports/Milestone6_Final_Report.md` / PDF.
- **UI scope:** `frontend/` and rebuilding the static export into `app/` via `cd frontend && npm run export:app`. (If additional backend fields are needed beyond what exists in `api/main.py`, keep changes strictly additive and verify `python scripts/reproduce_all.py --offline-sample` passes.)

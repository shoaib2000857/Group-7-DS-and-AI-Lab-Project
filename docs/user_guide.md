# TerraWatch — Analyst User Guide

Welcome to the **TerraWatch Mission-Control Workbench** — a production **Next.js 15 + TypeScript + shadcn/ui + Framer Motion + Recharts** web application built for remote-sensing analysts, urban planners, and geospatial reviewers to inspect satellite image changes with transparent visual evidence, claim-level verification, interactive benchmark telemetry, and cryptographic weight provenance.

![TerraWatch Mission-Control Workbench](assets/workbench_ui.png)

---

## 1. Application Overview

TerraWatch compares two co-registered overhead satellite images of the same location taken at different times (**$T_1$ Before** and **$T_2$ After**) and produces:

1. **A color-coded pixel change map** highlighting newly constructed or modified **buildings** and **roads**.
2. **A plain-English change summary** automatically generated from the pair.
3. **Claim-by-claim verification verdicts** (**`ACCEPT`**, **`REJECT`**, or **`DEFER`**) backed by zoomed visual crops, confidence bars, and structural measurements.
4. **An immutable analyst review log** where human reviewers can confirm, override, or flag individual decisions and export an audit report.

### Validated Operational Scope

TerraWatch is purpose-built for **high-resolution ($\approx 0.5\,\text{m}$ GSD), near-nadir, cloud-free RGB urban and suburban imagery** monitoring **road and building changes**:

- **High reliability:** Medium and large structural/road changes (`> 1,000 px` / `> 250 m²` at `0.5 m` GSD).
- **Advisory zone:** Small individual structures (`< 655 px` / `< 164 m²`, such as small sheds, minor home extensions, or narrow alleys). Whenever a scene shows zero or `< 164 m²` detected change, the workbench displays a clear small-change advisory reminding analysts to visually verify minor edits rather than treating `no_change` as proof of absolute ground stability.
- **Explicit deferral:** Claims referencing exact numerical counts (e.g., *"two houses"*) or land-cover classes outside the road/building ontology (e.g., *"in the woods"*, vegetation, water, parking lots) are automatically routed to **`DEFER`** for direct analyst inspection.

---

## 2. Launching the Workbench

### Option A — Local Python Server (Fastest Setup)

```bash
# From the repository root (after installing requirements.txt)
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in any modern browser (Chrome, Edge, Firefox, Safari). FastAPI serves the pre-built static Next.js export (`app/`) directly with zero Node.js runtime dependency, offering three views via the top navigation bar:
- **`/` (Workbench):** Interactive 3-column mission desk (Held-Out Test Queue, Spatial Wipe / 4-Panel / Zoom Viewport, and Claims / Telemetry / Ground Truth / SQLite Audit Inspector).
- **`/analytics/` (Benchmarks):** Five interactive Milestone 5 Recharts visualizations (stress degradation, selective-risk precision/coverage, cross-hardware latency, Triton speedup, and human audit agreement).
- **`/provenance/` (Provenance):** Live auto-detected hardware telemetry, all 12 SHA-256 checkpoints from `configs/model_registry.json` with 1-click SHA copy, and ready-to-paste REST API snippets.

> **Runtime Modes:** If you have downloaded the pretrained checkpoints (`python scripts/download_checkpoints.py --selected-only`), TerraWatch automatically activates **Live Neural Mode** on your detected GPU (NVIDIA CUDA, Apple MPS, Intel XPU/OpenVINO) or CPU. Without downloaded weights, it boots instantaneously in **Sample-Replay Mode** using 8 bundled held-out Test scenes with live OpenCV structural inspection, live hybrid verification, and live perturbation simulation.

### Option B — One-Command Docker Launch

```bash
docker compose --profile cpu up --build
```

Then open **[http://localhost:8000](http://localhost:8000)**. For NVIDIA GPU or Intel Arc/NPU acceleration, substitute `--profile cuda` or `--profile intel`.

---

## 3. Inputs & Outputs Explained

### Inputs You Can Provide

| Input Method | How to Use It | Ideal Use Case |
|---|---|---|
| **Curated Showcase Cards (8 Cases)** | Click any of the 8 color-coded scenario cards in the left control bar | Exploring accepted building/road changes, caught hallucinations, exact-count deferrals, ontology deferrals, and small `<1%` edits |
| **Random Held-Out Test Pair** | Click **Random Held-Out Test Pair** | Spot-checking unbiased scenes from the locked LEVIR-MCI Test set |
| **Custom Image Upload** | Click **Upload Custom Pair** in the left control bar to open the modal and drop your own **$T_1$ (Before)** and **$T_2$ (After)** PNG/JPEG satellite tiles | Analyzing custom co-registered `0.5 m` RGB image pairs (automatically resized to `256 × 256` RGB) |
| **Stress Perturbation Selector** | Choose one of 8 conditions (`Clean`, `Blur r=1.0`, `Blur r=2.0`, `0.5x Downscale`, `Noise sigma=15`, `Darkening 0.75x`, `4px Shift`, `15% Cloud Haze`) before or during inspection | Stress-testing how image degradation impacts mask detection and claim verification |

### Outputs Displayed in the Workbench

| Panel / Element | What It Shows | How Analysts Read It |
|---|---|---|
| **Top Status Bar** | Active Hardware & Mode badge (`CUDA`, `MPS`, `Intel XPU`, `CPU`, or `Sample-Replay`), SHA-256 checkpoint provenance pill, `/docs` API link, and **Export JSON** button | Confirms which compute backend and verified weights produced the current view |
| **Interactive Viewer** | Before ($T_1$) / After ($T_2$) wipe comparison slider, translucent 3-class mask overlay (**Building** & **Road** highlights), and view tabs (**Wipe Slider**, **4-Panel Strip**, **Side-by-Side Zoom**) | Drag the vertical wipe handle left/right to inspect raw visual evidence; tune **Mask Opacity (0–100%)** to confirm boundary alignment |
| **Stage Telemetry Strip** | Per-stage latency (`Stage A`, `Stage B`, `Stage C`, `Stage D`, `Total ms`), changed area in pixels and square meters (`px` & `m²` at `0.5 m` GSD), and active kernel mode | Tracks real-time inference performance and physical change footprint |
| **Operational Advisory Ribbon** | Context-aware scope notice (`0.5 m` road/building domain) and automatic highlight when detected change is `< 655 px` (`< 164 m²`) | Alerts analysts immediately when a scene falls in the small-change or out-of-ontology regime |
| **Caption vs. Verified Output** | Side-by-side comparison of raw Stage B caption text and Stage D verified description | Immediately highlights when an ungrounded or contradicted caption has been held back for review |
| **Atomic Claim Cards** | One card per extracted claim with **`ACCEPT`** (green), **`REJECT`** (red), or **`DEFER`** (amber) pill, routing badge (e.g., `mask_first_accept`, `exact_count_defer`, `ontology_defer`, `vlm_escalated`), calibrated confidence bar, OpenCV witness metrics (edge change, luminance shift, SSIM, quality flags), and zoomed $T_1$/$T_2$ evidence crops | Lets reviewers verify each statement directly against zoomed ground pixels without hunting across the full tile |
| **Ground Truth Drawer** | Collapsed by default behind **Reveal Ground Truth** (available on held-out Test pairs) | Keeps inspection blind first; one click reveals reference masks, pixel metrics, and 5 human reference captions |
| **Analyst Audit Log** | Reviewer name input, action selector (`Confirm`, `Override Accept`, `Override Reject`, `Flag for Follow-Up`), free-text notes, and chronological history | Appends an immutable timestamped decision to SQLite without overwriting the original model verdict |

---

## 4. Step-by-Step Interactive Walkthrough

### Step 1: Select a Scene and Inspect the Wipe Slider
1. In the left workspace, click **`Building in Woods (test_000032.png)`**.
2. Drag the **Before / After Wipe Slider** smoothly across the tile to compare $T_1$ (earlier forest/clearing) against $T_2$ (new buildings constructed in the upper-left quadrant).
3. Adjust the **Mask Overlay Opacity** slider between `0%` and `100%` to verify that the predicted building mask hugs the new rooflines accurately.
4. Switch between **Wipe Slider**, **4-Panel Strip** ($T_1$, $T_2$, Mask, Overlay), and **Side-by-Side Zoom** depending on your inspection preference.

### Step 2: Review Atomic Claims & Zoomed Witness Crops
1. Look at the right-hand **Claim Verification** panel for `test_000032.png`.
2. Notice how the raw caption (*"some buildings appear in the woods"*) is decomposed into two independent atomic claims:
   - **Claim 1 (`building` added):** **`ACCEPT`** (`mask_first_accept`, `1,772` building pixels $\approx 443\,\text{m}^2$, high calibrated confidence). Inspect the paired $T_1$/$T_2$ contextual zoom crops right inside the card.
   - **Claim 2 (`woods` land-cover context):** **`DEFER`** (`out_of_mask_ontology`). Because TerraWatch's detector supervises only roads and buildings, the system cleanly defers the vegetation phrase for human confirmation instead of guessing.

### Step 3: Test Robustness Under Live Stress Perturbations
1. Open the **Perturbation** dropdown above the viewer and select **`Optical Blur (r=1.0)`** or **`Localized Cloud Haze (15%)`**.
2. Click **Run Analysis** (or let the selector auto-refresh).
3. Observe how the perturbed $T_1$/$T_2$ tiles update immediately alongside refreshed Stage C witness quality flags, updated mask footprints, and live stage latencies.

### Step 4: Upload Your Own Satellite Pair
1. Click **Upload Custom Pair** in the bottom of the left workspace to launch the modal dialog.
2. Drop or browse for your co-registered **$T_1$ (Before)** image and **$T_2$ (After)** image (PNG, JPG, or WebP).
3. Click **Run Pipeline**. TerraWatch normalizes both images to `256 × 256` RGB, runs the full available pipeline, and renders the interactive wipe viewport, mask overlay, atomic claims, and operational advisories.

### Step 5: Reveal Ground Truth (Optional Post-Inspection Check)
1. On any held-out LEVIR-MCI Test pair, click **Reveal Ground Truth** below the viewer.
2. Compare the predicted mask against the reference mask and inspect the 5 human reference captions. Ground truth is strictly isolated from inference workers and only fetched for analyst post-review verification.

### Step 6: Record an Analyst Review & Export the Audit Trail
1. Scroll to the **Human-in-the-Loop Audit Log** in the right workspace.
2. Enter your analyst initials or name (e.g., `SSSM`), choose an action (`Confirm Verdict`, `Override Accept`, `Override Reject`, or `Flag`), and add a brief rationale (e.g., *"Confirmed two new buildings in upper-left clearing; woods context visually accurate"*).
3. Click **Submit Review**. The entry is appended immediately to the SQLite audit table while keeping the original model verdict intact.
4. Click **Export JSON** in the top bar at any time to download the complete review session audit bundle.

---

## 5. Curated Example Scenarios

All 8 bundled showcase scenes come directly from the locked held-out LEVIR-MCI Test split (`data/samples/`):

| Showcase File | Scenario Tag | Stage B Generated Caption | Stage D Verifier Behavior & What to Observe |
|---|---|---|---|
| `test_000032.png` | **Accept + Defer** | *"some buildings appear in the woods"* | Building addition **Accepted** (`1,772 px`); *"woods"* context deterministically **Deferred** (`out_of_mask_ontology`) |
| `test_000789.png` | **Accept Road** | *"a road appears in the bareland"* | Clean single-claim road construction **Accepted** via mask-first verification |
| `test_000175.png` | **Caught Hallucination** | *"the scene is the same as before"* | Stage A detects clear building construction contradicting the false *"no change"* caption; Stage D **Rejects** the missed-change hallucination and holds back the caption |
| `test_000381.png` | **Ontology Defer** | *"a villa is built in the woods"* | Demonstrates dual-claim separation: structural claim scored against mask while vegetation context is **Deferred** |
| `test_000389.png` | **Exact-Count Defer** | *"two houses are built in the woods"* | Parser detects explicit numeral (*"two"*) and triggers `T_exact_numeric_count`, safely **Deferring** count verification to human eyes |
| `test_000013.png` | **Unchanged** | *"the two scenes seem identical"* | Zero predicted mask pixels; unchanged verdict cleanly **Accepted** with small-change advisory |
| `test_000050.png` | **Small (`<1%`)** | *"a house appears in the top left corner of the scene"* | Small localized building change (`< 1%` tile area); triggers the small-change operational advisory ribbon |
| `test_000123.png` | **Multi-Claim** | *"a road is built across the woods and some houses are built along the road"* | Compound multi-claim sentence decomposed into separate road and building claims, both **Accepted** with distinct contextual crops |

---

## 6. Visual Reference Gallery

Representative held-out Test end-to-end visual traces (input $T_1$/$T_2$, `D03` mask overlay, `C06` caption, OpenCV contextual crops, and Calibrated Mask-First Hybrid verdicts):

![TerraWatch Held-Out Test End-to-End Traces](../reports/figures/m5_test_e2e_traces.png)

Perturbation stress-test response across the 17-condition held-out Test matrix and 200-pair captioner probe:

![TerraWatch 17-Condition Stress Suite and Captioner Robustness](../reports/figures/m5_extended_robustness.png)

---

## 7. Troubleshooting

| Issue | Likely Cause | Resolution |
|---|---|---|
| **Browser shows "Connection Refused" on `localhost:8000`** | Uvicorn server is not running or bound to another port | Start with `uvicorn api.main:app --host 127.0.0.1 --port 8000`, or set `TERRAWATCH_PORT=8080` if port `8000` is occupied |
| **Top bar shows `Sample-Replay` instead of `Live Neural`** | Pretrained weights are not yet in `models/checkpoints/` or PyTorch is not installed | Run `python scripts/download_checkpoints.py --selected-only` and ensure `torch` is installed, then restart the server |
| **Uploaded custom images show noisy or shifted masks** | Uploaded $T_1$ and $T_2$ tiles are not co-registered, contain heavy cloud haze, or are outside `0.5 m` RGB resolution | Co-register $T_1$/$T_2$ to sub-pixel alignment and screen heavy cloud cover before upload; verify spatial scale is near `0.5 m` GSD |
| **A claim is marked `DEFER` even when the change looks obvious** | The claim contains an exact number (*"two houses"*) or a non-road/building term (*"woods"*, *"parking lot"*) | Expected safety behavior — inspect the zoomed crops and record a `Confirm` or `Override Accept` entry in the Audit Log |
| **Review submission fails to persist** | Write permissions missing on `outputs/logs/` | Ensure `outputs/logs/` is writable or point `TERRAWATCH_DB_PATH` in `.env` to a writable path |

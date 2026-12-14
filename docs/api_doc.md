# TerraWatch — REST API Documentation

TerraWatch exposes a production ASGI REST API built with **FastAPI** (with seamless Starlette ASGI compatibility) in [`api/main.py`](../api/main.py). It powers both programmatic change-analysis clients and the interactive Geospatial Workbench UI (`app/`).

Interactive OpenAPI documentation is automatically served at **`/docs`** and the raw OpenAPI 3.1 schema at **`/openapi.json`**.

---

## 1. Base URLs by Deployment Target

| Deployment Target | Default Base URL | Default Port | Notes |
|---|---|---|---|
| **Local Development (`uvicorn`)** | `http://127.0.0.1:8000` | `8000` | Launch via `uvicorn api.main:app --host 0.0.0.0 --port 8000` |
| **Docker / Docker Compose** | `http://localhost:8000` | `8000` | Override host port via `TERRAWATCH_PORT` |
| **GCP Cloud Run (Serverless)** | `https://<service>-<hash>.a.run.app` | `8080` (`$PORT`) | Scale-to-zero (`minScale: 0`), HTTPS terminated by Cloud Run |
| **Hugging Face Spaces (Docker)** | `https://<org>-terrawatch.hf.space` | `7860` | Non-root container (`uid 1000`), HTTPS terminated by HF Spaces |

No API authentication headers are required for local or demo deployments. Cross-Origin Resource Sharing (CORS) is enabled for browser workbench clients.

---

## 2. Endpoint Summary

| Method | Endpoint | Alias(es) | Purpose |
|---|---|---|---|
| `GET` | `/` | — | Serves the interactive Geospatial Workbench UI (`app/index.html`) |
| `GET` | `/health` | — | Lightweight liveness probe for Docker, Cloud Run, and HF Spaces |
| `GET` | `/status` | — | Detailed runtime status, hardware profile, loaded models, SHA-256 digests, uptime |
| `GET` | `/api/meta` | — | Curated showcase pairs, supported perturbations, operational scope metadata, and cross-hardware `hardware_benchmarks` |
| `POST` | `/predict` | — | Primary inference endpoint accepting **JSON** or **`multipart/form-data`** (`t1`, `t2`) |
| `POST` | `/analyze` | `/api/analyze` | JSON inference endpoint for showcase, random Test sampling, or base64 $T_1$/$T_2$ |
| `GET` | `/api/reviews` | `/reviews` | Lists recent analyst audit entries from the append-only SQLite store |
| `POST` | `/api/review` | `/reviews` | Appends an immutable analyst review / override record (`HTTP 201`) |
| `GET` | `/api/export` | — | Downloads the complete JSON provenance and audit bundle (`terrawatch_audit_bundle.json`) |
| `GET` | `/docs` | `/openapi.json` | Interactive API explorer and OpenAPI 3.1 JSON schema |

---

## 3. System & Metadata Endpoints

### 3.1 `GET /health`

Lightweight liveness and hardware probe used by container `HEALTHCHECK` and Cloud Run `startupProbe` / `livenessProbe`.

```bash
curl -s http://127.0.0.1:8000/health
```

**Response (`200 OK`):**

```json
{
  "status": "ok",
  "mode": "sample_replay",
  "hardware": {
    "selected_backend": "cuda",
    "torch_device": "cuda",
    "device_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
    "kernel_mode": "triton_fused_scan",
    "torch_available": true,
    "cuda_available": true,
    "triton_available": true,
    "mps_available": false,
    "xpu_available": false,
    "openvino_available": false,
    "vram_total_mb": 8188,
    "cpu_count": 16,
    "available_backends": ["cuda", "cpu", "replay"]
  }
}
```

### 3.2 `GET /status`

Returns complete operational telemetry, loaded checkpoints, cryptographic SHA-256 digests, and audit store counts.

```bash
curl -s http://127.0.0.1:8000/status
```

**Key Response Fields (`200 OK`):**

| Field | Type | Description |
|---|---|---|
| `status` | `string` | `"ok"` when healthy |
| `mode` | `string` | Active runtime mode: `"live_neural"`, `"detector_only_hybrid"`, or `"sample_replay"` |
| `framework` | `string` | `"fastapi"` or `"starlette-asgi"` |
| `hardware` | `object` | Serialized `HardwareProfile` from `src/inference/hardware.py` |
| `loaded_models` | `string[]` | List of active in-memory neural models (e.g., `["D03_bit_lr3e4", "C06_rscama_frozen_clip"]`) |
| `checkpoint_shas` | `object` | Full and 12-char prefix SHA-256 digests for `D03_bit_lr3e4` and `C06_rscama_frozen_clip` |
| `checkpoints_present` | `object` | Boolean availability map for selected checkpoints in `TERRAWATCH_CHECKPOINTS_DIR` |
| `sample_count` | `integer` | Count of bundled held-out Test traces discovered (default `8`) |
| `active_capabilities` | `string[]` | Enabled pipeline stages (`stage_a_d03_bit_live`, `stage_c_opencv_witness`, etc.) |
| `uptime_sec` | `number` | Seconds elapsed since service initialization |
| `audit_entry_count` | `integer` | Total immutable records in SQLite audit database |

### 3.3 `GET /api/meta`

Returns UI bootstrap metadata: 8 curated showcase entries, 8 supported stress perturbations, checkpoint SHA-256 prefixes, and the `operational_scope` envelope (`gsd_meters: 0.5`, `tile_size_px: 256`, `small_change_advisory_px: 655`, `in_scope_classes`, `deferred_out_of_ontology`).

```bash
curl -s http://127.0.0.1:8000/api/meta
```

---

## 4. Inference Endpoints (`POST /predict` & `POST /analyze`)

`POST /predict` accepts **either** `application/json` (identical schema to `POST /analyze`) **or** `multipart/form-data` for direct binary image file uploads.

### 4.1 Request Formats

#### Mode A — Curated Showcase or Held-Out Test Pair (JSON)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pair_file": "test_000032.png", "perturbation": "clean"}'
```

#### Mode B — Random Held-Out Test Pair with Stress Perturbation (JSON)

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"random_sample": true, "perturbation": "blur_r1.0"}'
```

#### Mode C — Direct Multipart File Upload (`POST /predict`)

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "t1=@data/samples/test_accepted_building__levir_mci_test_test_000032/T1.png" \
  -F "t2=@data/samples/test_accepted_building__levir_mci_test_test_000032/T2.png" \
  -F "perturbation=clean" \
  -F "pair_id=custom/site_alpha_2026"
```

#### Mode D — Base64 Custom Image Pair (JSON)

```json
{
  "pair_id": "custom/site_alpha_2026",
  "t1_b64": "data:image/png;base64,iVBORw0KGgo...",
  "t2_b64": "data:image/png;base64,iVBORw0KGgo...",
  "perturbation": "clean",
  "caption": "optional analyst-supplied caption override"
}
```

**Supported `perturbation` values:** `clean` (default), `blur_r1.0`, `blur_r2.0`, `downscale_0.5x`, `noise_sigma15`, `brightness_0.75x`, `shift_4px`, `cloud_haze_15pct`.

### 4.2 Example Response (`200 OK`)

```json
{
  "pair_id": "levir_mci/test/test_000032",
  "source_file": "test_000032.png",
  "mode": "sample_replay",
  "perturbation": "clean",
  "generated_caption": "some buildings appear in the woods",
  "verified_description": "some buildings appear in the woods",
  "overall_outcome": "defer",
  "telemetry": {
    "device": "cpu",
    "device_name": "CPU (16 cores, AMD64)",
    "gpu": "CPU (16 cores, AMD64)",
    "kernel_mode": "pytorch_reference_scan",
    "stage_a_ms": 1.12,
    "stage_b_ms": 0.25,
    "stage_c_ms": 12.48,
    "stage_d_ms": 0.14,
    "det_ms": 1.12,
    "cap_ms": 0.25,
    "hyb_ms": 13.02,
    "total_ms": 14.39,
    "road_px": 0,
    "bldg_px": 1772,
    "changed_px": 1772,
    "changed_m2": 443.0,
    "changed_pct": 2.7,
    "gsd_m": 0.5,
    "det_sha12": "05345df154b4",
    "cap_sha12": "c5b80d6bf6b6"
  },
  "images": {
    "t1_b64": "data:image/png;base64,...",
    "t2_b64": "data:image/png;base64,...",
    "mask_b64": "data:image/png;base64,...",
    "overlay_b64": "data:image/png;base64,...",
    "overlay_rgba_b64": "data:image/png;base64,..."
  },
  "claims": [
    {
      "claim_id": "levir_mci/test/test_000032:c0",
      "source_span": "some buildings appear in the woods",
      "object": "building",
      "action": "added",
      "location": null,
      "quantity": "few",
      "bbox": [16, 11, 100, 108],
      "mask_only_decision": "accept",
      "decision": {
        "outcome": "accept",
        "probabilities": {
          "accept": 0.9463,
          "reject": 0.0,
          "defer": 0.0537
        },
        "vlm_triggered": false,
        "route_reason": "mask_first_accept",
        "reason_codes": []
      },
      "triggers": ["T_witness_disagrees_no_visual_change"],
      "mask_summary": {
        "target_class": "building",
        "class_change_pixels": 1772,
        "any_change_pixels": 1772,
        "road_pixels": 0,
        "building_pixels": 1772,
        "matching_components": 1,
        "total_class_components": 1,
        "selected_component_area_px": 1766
      },
      "witness": {
        "visible_change": false,
        "confidence": 0.749,
        "state_transition": "no_physical_change",
        "observations": "No verifiable physical structural change visible in this crop...",
        "pmr": 2.02,
        "lab_delta": 19.45,
        "rectilinearity": 0.412,
        "ssim_score": 0.154,
        "structural_edge_change": -0.0398,
        "crop_mean_diff": 37.87,
        "quality_flags": ["registered_good_contrast"],
        "visibility_flags": ["t1_clear", "t2_clear"]
      },
      "crop_t1_b64": "data:image/png;base64,...",
      "crop_t2_b64": "data:image/png;base64,..."
    }
  ],
  "operational_advisories": [
    {
      "code": "operational_scope",
      "severity": "info",
      "title": "0.5m Road & Building Operational Envelope",
      "message": "Validated for 0.5m GSD RGB road and building monitoring. Out-of-ontology classes (vegetation, water, bareland) and exact numeric counts deterministically defer for analyst verification."
    }
  ],
  "ground_truth": null
}
```

### 4.3 Response Field Definitions

| Field | Type | Meaning |
|---|---|---|
| `pair_id` | `string` | Unique identifier for the analyzed image pair |
| `mode` | `string` | Execution path used: `live_neural`, `detector_only_hybrid`, `sample_replay`, or `opencv_fallback_custom` |
| `decision_summary` | `object` | Plain-English case-level breakdown (`overall_label`, `what_is_accepted`, `what_is_uncertain`, `why_overall_deferred`, `recommended_action`, `counts`) |
| `claims[].plain_explanation` | `string` | Non-technical explanation of why the AI accepted, rejected, or deferred that individual claim |
| `claims[].expected_action` | `string` | Clear analyst action guidance for that claim |
| `operational_advisories` | `object[]` | Automatic warnings covering small-change footprints (`<655 px` / `<164 m²`), live haze/cloud washout, low sharpness/blur, unfamiliar geographies on custom uploads, and non-structural deferrals |
| `generated_caption` | `string` | Raw natural-language change description from Stage B (`C06` or fallback) |
| `verified_description` | `string` | Filtered summary containing only `accept`-verdict spans (or review-required notice) |
| `overall_outcome` | `string` | Aggregate pair verdict: `"reject"` if any claim is rejected, else `"defer"` if any claim is deferred, else `"accept"` |
| `telemetry` | `object` | Per-stage timing (`stage_a_ms`..`stage_d_ms`, `total_ms`), physical footprint (`road_px`, `bldg_px`, `changed_px`, `changed_m2`, `changed_pct` at `0.5 m` GSD), hardware backend, and checkpoint SHA-256 prefixes |
| `images` | `object` | Base64 PNG data URLs for $T_1$, $T_2$, colorized 3-class mask, blended overlay, and transparent RGBA overlay (`overlay_rgba_b64`) for dynamic opacity sliders |
| `claims[]` | `array` | Atomic claims with extracted `(object, action, location, quantity)`, padded `bbox` `[x0, y0, x1, y1]`, `decision` (`outcome`, calibrated `probabilities`, `vlm_triggered`, `route_reason`, `reason_codes`), `triggers`, `mask_summary`, Stage C `witness` diagnostics (`pmr`, `lab_delta`, `rectilinearity`, `ssim_score`, `quality_flags`), and zoomed `crop_t1_b64`/`crop_t2_b64` |
| `operational_advisories[]` | `array` | Structured scope notices (`operational_scope`, `small_change_footprint` when `0 < changed_px < 655`, `ontology_guard_triggered`, `perturbation_active`, `opencv_custom_fallback`) |
| `ground_truth` | `object \| null` | Populated only when reference masks exist locally (for post-prediction reveal); never read by inference workers |

---

## 5. Human-in-the-Loop Audit Endpoints

### 5.1 `POST /api/review` (alias `POST /reviews`)

Appends an immutable analyst review record to the SQLite audit database (`TERRAWATCH_DB_PATH`). Original model verdicts are never modified.

```bash
curl -X POST http://127.0.0.1:8000/api/review \
  -H "Content-Type: application/json" \
  -d '{
    "pair_id": "levir_mci/test/test_000032",
    "reviewer": "SSSM",
    "model_verdict": "defer",
    "human_action": "confirm_model",
    "notes": "Confirmed new building footprint; woods context verified manually.",
    "mode": "sample_replay",
    "perturbation": "clean"
  }'
```

**Response (`201 Created`):**

```json
{
  "id": 1,
  "ts": "2026-12-08 02:00:00 UTC",
  "pair_id": "levir_mci/test/test_000032",
  "reviewer": "SSSM",
  "model_verdict": "defer",
  "human_action": "confirm_model",
  "notes": "Confirmed new building footprint; woods context verified manually.",
  "mode": "sample_replay",
  "perturbation": "clean"
}
```

### 5.2 `GET /api/reviews` (alias `GET /reviews`)

Returns the most recent audit log records (newest first). Supports `?limit=<1..500>` (default `50`).

```bash
curl -s "http://127.0.0.1:8000/api/reviews?limit=20"
```

### 5.3 `GET /api/export`

Downloads the complete JSON audit & provenance bundle (`Content-Disposition: attachment; filename="terrawatch_audit_bundle.json"`), including current `/status`, `operational_scope`, and up to 500 recent `audit_entries`.

```bash
curl -s http://127.0.0.1:8000/api/export -o terrawatch_audit_bundle.json
```

---

## 6. Error Codes

| HTTP Status | Cause | Response Format |
|---|---|---|
| `400 Bad Request` | Invalid JSON body, missing `reviewer` name, or malformed base64 image | `{"detail": "<reason>"}` |
| `404 Not Found` | Requested `pair_id` / `pair_file` not found in `data/samples/` or mounted LEVIR root | `{"detail": "Unknown sample pair '...'"}` |
| `500 Internal Server Error` | Unexpected runtime or image decoding exception | `{"detail": "<exception message>"}` |

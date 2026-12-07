# TerraWatch Mission-Control Geospatial Workbench UI (`app/`)

Static, zero-CDN frontend served directly by `api/main.py` at `/` (with assets mounted under `/static/`).

## Files

| File | Role |
| :--- | :--- |
| `index.html` | Two-column mission-control layout with showcase selector, drag-and-drop uploader, multi-view bitemporal inspector, telemetry tiles, operational advisories, atomic claim verification cards, and analyst audit panel |
| `styles.css` | Offline-safe dark-slate geospatial design system with glass/panel hierarchy, responsive breakpoints, and accessible contrast |
| `app.js` | Vanilla ES2020 frontend controller integrating `/api/meta`, `/analyze`, `/api/reviews`, `/api/review`, and `/api/export` |

## Key Interactive Capabilities

1. **Curated Held-Out Test Showcase (8 Cases)** + **Random Held-Out Test Pair** sampling.
2. **Drag-and-Drop Custom T1 / T2 Uploader** with live thumbnail previews and optional custom claim caption.
3. **Live 8-Condition Stress Perturbation Simulator** (optical blur, spatial downscale, sensor noise, darkening, misregistration shift, localized cloud haze).
4. **Interactive Bitemporal Inspector**:
   - **Wipe Slider**: pointer-draggable T1/T2 curtain paired with a **0–100% Mask Overlay Opacity Slider** using transparent RGBA overlays.
   - **4-Panel Strip**: T1, T2, T2 + Change Overlay, and 3-Class Mask side by side.
   - **Side-by-Side Zoom**: synchronized 1x / 2x / 3x inspection across T1 and T2 + Mask.
5. **Stage-by-Stage Telemetry & Physical Footprint**: per-stage latency (`Stage A`, `Stage B`, `Stage C`, `Stage D`, `Total`) plus detected area in pixels and square meters at `0.5m` GSD.
6. **Operational Scope & Small-Change Advisories**: highlights the 0.5m road/building operational boundary and flags small-change footprints (`< 655 px` / `< 164 m²`).
7. **Atomic Claim Cards & Stage C Witness**: calibrated probability bars, route badges, disagreement triggers, physical witness metrics (`PMR`, `ΔLab`, `rectilinearity`, `SSIM`), and zoomed T1/T2 crops.
8. **Append-Only Analyst Audit Log**: preserves immutable model verdicts alongside analyst confirmations/overrides in SQLite, with 1-click JSON provenance export (`/api/export`).

## Running Locally

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Then open [http://localhost:8000](http://localhost:8000) in any modern browser.

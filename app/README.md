# TerraWatch Mission-Control Workbench (`frontend/` → `app/`)

The TerraWatch web interface is a production **Next.js 15 (App Router) + TypeScript + Tailwind CSS v4** aerospace workbench built with **shadcn/ui (Radix UI primitives)**, **Framer Motion**, **Lucide React**, **Recharts**, and **Adobe Fonts** (`Neue Haas Grotesk Display`, `Aktiv Grotesk`, `IBM Plex Mono`).

## Architecture
- **Source (`frontend/`):** Modular React/TypeScript application with three routes:
  - `/` — **Mission Workbench:** 3-column geospatial shell (Held-Out Test Queue & Stress Perturbation Rail, Interactive Before/After Wipe Comparator + 4-Panel Forensic Strip + 1×–3× Loupe Zoom with continuous Mask Opacity control, and Tabbed Claims / Telemetry / Ground Truth / SQLite Audit Inspector).
  - `/analytics/` — **Benchmark Analytics:** Interactive Recharts visualizations of Milestone 5 detector rankings, 7-policy verifier Pareto precision vs. VLM calls, 17-condition stress suite, change-area stratification, and cross-platform compute latency.
  - `/provenance/` — **API & Provenance:** Live runtime hardware diagnostics, 12-checkpoint SHA-256 registry with one-click copy, and REST API `curl` quickstart snippets.
- **Static Production Export (`app/`):** Pre-built via `cd frontend && npm run export:app` and served directly by FastAPI (`uvicorn api.main:app --host 0.0.0.0 --port 8000`) with zero Node.js runtime dependency in local, Docker, GCP Cloud Run, or Hugging Face Spaces deployments.

## Local Frontend Development
```bash
# Terminal 1 — FastAPI backend
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Next.js dev server with API proxy
cd frontend
npm install
npm run dev   # http://127.0.0.1:3000

# Rebuild static production export into app/
npm run export:app
```

# TerraWatch UI Redesign Brief — Aerospace / Deep-Tech Mission Control

> **Captured:** 2026-12-08 (for immediate execution next session)  
> **Target:** Replace the temporary vanilla HTML/CSS/JS prototype in `app/` with a true production-grade React / Next.js application worthy of a SpaceX / NASA JPL / Planet Labs Earth-observation research team.

---

## 1. Visual & Design Direction
- **Reference Benchmark:** SpaceX Dragon/Starlink telemetry interfaces, NASA JPL mission dashboards, Planet Labs Explorer, Linear, and Vercel Geist.
- **Color System (Disciplined, Non-"Joker" Palette):**
  - **Surfaces:** Deep carbon obsidian (`#06080B` canvas, `#0B0F14` elevated panel, `#111720` interactive surface) with crisp `1px` hairline structural dividers (`rgba(255,255,255,0.08)`).
  - **Typography Ink:** High-contrast crisp off-white (`#F1F5F9`), secondary muted slate (`#94A3B8`), subtle telemetry labels (`#64748B`).
  - **Surgical Semantic Accents ONLY (never gaudy or clashing):**
    - Primary orbital telemetry / road mask: calibrated steel-cyan (`#38BDF8`)
    - Verified Accept: muted precision emerald (`#10B981`)
    - Defer / Advisory: calibrated instrumentation amber (`#F59E0B`)
    - Reject / Building mask: controlled signal red (`#EF4444`)
- **Typography (Adobe Fonts CC Pro + Tabular Monospace):**
  - **Shoaib's Live Adobe Fonts Web Project:** `<link rel="stylesheet" href="https://use.typekit.net/rro4vyl.css">` (Kit ID: `rro4vyl`; `NEXT_PUBLIC_ADOBE_FONTS_KIT_ID=rro4vyl`) — includes **Neue Haas Grotesk Display/Text Pro**, **Aktiv Grotesk**, **Acumin Pro**, **IBM Plex Mono**, **Input Mono** / **Source Code Pro** (also installed locally on Windows!).
  - Primary pairing to inspect from `rro4vyl.css` tomorrow: **Neue Haas Grotesk Display Pro** (headers) + **Aktiv Grotesk** or **Acumin Pro** (dense UI body) + **IBM Plex Mono** (tabular telemetry/SHA/latency), with automatic fallback (`Inter` + `JetBrains Mono`) for offline/fresh clones.
  - Enforce `tabular-nums` on every latency, pixel count, probability, IoU, and SHA-256 display.
- **Layout & Alignment Discipline:**
  - Strict 8-pt spacing system, zero misaligned cards, zero cramped sidebars, zero awkward wrapping.
  - **3-Column Aerospace Workbench Shell** (full-viewport, zero wasted whitespace, responsive):
    1. **Left Navigation Rail (`260px`, collapsible):** Curated 8 Held-Out Test Cases with subtle status indicators, Random Held-Out Pair trigger, Custom `T1`/`T2` Upload modal, and Stress Perturbation selector.
    2. **Center Full-Bleed Spatial Viewport (flex-1):** High-precision interactive `T1 ↔ T2` Wipe Comparator with floating bottom HUD dock (Mode switcher: `Compare | 4-Panel | Loupe Zoom`, Mask Overlay Opacity slider, Legend toggles, Live `m²` & `px` readout, subtle scanline/loading animation during GPU inference).
    3. **Right Analysis Inspector (`400px`, tabbed):**
       - **Tab 1 — Verification:** Generated `C06` caption, Verified Description, Operational Scope / Small-Change alert banner (when applicable), clean Atomic Claim cards with smooth probability meters, Stage C witness metrics (`PMR`, `ΔLab`, `Rectilinearity`), and crisp `T1`/`T2` zoom crop pair.
       - **Tab 2 — Telemetry:** Stage-by-stage latency waterfall (`Stage A D03`, `Stage B C06 Triton`, `Stage C Witness`, `Stage D Hybrid`), hardware profile badge (CUDA/MPS/Intel XPU-NPU/CPU/Replay), and SHA-256 checkpoint provenance.
       - **Tab 3 — Ground Truth:** Hidden by default behind explicit reveal toggle (zero-leakage demonstration); shows official GT mask overlay, live Change mIoU / Binary F1, and 5 human reference captions.
       - **Tab 4 — Audit Log:** Human-in-the-loop override form + append-only SQLite audit timeline + one-click JSON export.
  - **Top Navigation Bar:** Switch smoothly between **Workbench**, **Benchmark Analytics** (interactive Recharts visualizations of M4/M5 detector, captioner, hybrid calibration, stress-test & human-audit metrics), and **API & Provenance** (live `/health`, `/status`, SHA-256 registry, copyable `curl` snippets).

## 2. Frontend Engineering Stack
- **Framework:** **Next.js (App Router) + TypeScript + Tailwind CSS** (`output: 'export'` static build served directly by FastAPI `api/main.py` in production/Docker/Cloud Run/HF Spaces, plus `next dev` proxy to `localhost:8000` in development!).
- **Component & Motion Libraries:**
  - **shadcn/ui** (Radix UI primitives: Tabs, Dialog, Tooltip, Slider, Select, Badge, ScrollArea, Separator, Sheet, Switch)
  - **Framer Motion** (subtle, purposeful `150–250ms` cubic-bezier transitions, animated tab indicator, smooth layout shifts)
  - **Lucide React** (thin `1.5px` stroke aerospace/engineering icons)
  - **Recharts** (clean dark-mode interactive charts for the Benchmark Analytics view)
  - Select refined **Magic UI / 21st.dev / Aceternity** primitives (e.g., subtle border-beam on active inference, animated number tickers for telemetry, clean Bento cards — used with high restraint!).

## 3. Quality & Verification Gate Before Sign-Off
- Zero alignment glitches, zero overlapping text, zero clipped controls across `1440×900`, `1280×800`, and narrow viewports.
- Live headless browser visual inspection of every view & tab before declaring done.
- Seamless integration with `api/main.py`, `Dockerfile`, `deployment/cloudrun/`, and `deployment/huggingface_spaces/` so a single container still serves both API and UI!

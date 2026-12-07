# TerraWatch Datasets, Governance & Sample Bundles (`data/`)

TerraWatch trains and evaluates on governed, leakage-audited bitemporal optical satellite imagery. Large raw archives and prepared tensors remain out of Git (enforced by `.gitignore`), while **8 authentic held-out LEVIR-MCI Test trace bundles** are bundled in `data/samples/` so the API, Geospatial Workbench UI, and `scripts/reproduce_all.py --offline-sample` run immediately on a fresh clone with zero dataset downloads.

---

## Directory Schema

```text
data/
├── README.md                  # This technical guide
├── raw/                       # Immutable source archives or mounted dataset mirrors (git-ignored)
├── processed/                 # Governed train/val/test manifests, targets & references (git-ignored)
├── sample/                    # Synthetic fixture metadata for unit tests
└── samples/                   # 8 curated held-out LEVIR-MCI Test trace bundles (tracked in Git)
    ├── manifest.json          # SHA-256 integrity manifest for all bundled files
    └── <trace_folder>/
        ├── T1.png                       # 256x256 RGB pre-change satellite tile (0.5 m GSD)
        ├── T2.png                       # 256x256 RGB post-change satellite tile (0.5 m GSD)
        ├── detector_response.mask.png   # Frozen D03_bit_lr3e4 3-class prediction mask
        ├── mask_overlay.png             # Rendered T2 + predicted change overlay
        ├── report.json                  # Full Stage A–D trace (caption, claims, probabilities, witness)
        ├── review_inputs.json           # Evidence review bundle metadata
        └── crops/                       # Stage C contextual T1/T2 verification crops
```

---

## Primary Governed Datasets

| Dataset | Role in TerraWatch | Governed Split Counts | Ground Sampling / Resolution | Source & License Disposition |
| :--- | :--- | :--- | :--- | :--- |
| **LEVIR-MCI** | Primary training, validation & held-out Test benchmark (roads, buildings, 5 captions/pair) | **9,544 pairs** (6,444 Train / 1,242 Val / 1,858 Test; 32,220 Train captions) | 0.5 m/px, 256×256 RGB (`sha256:8f7d5229...`) | [Hugging Face `lcybuaa/LEVIR-MCI`](https://huggingface.co/datasets/lcybuaa/LEVIR-MCI) — Research-only; retain publisher attribution |
| **SECOND-CC-AUG** | Zero-shot 6-class semantic transfer & operational reliability evaluation | **1,672 pairs** (6 semantic land-cover classes + change captions) | 0.5–3.0 m/px, 512×512 RGB (`md5:ca930ddb...`) | [Zenodo `10.5281/zenodo.16937571`](https://doi.org/10.5281/zenodo.16937571) — **CC BY 4.0**; preserve attribution |
| **LEVIR-CC / CD / CD+ / S2Looking / SYSU-CD / ChangeChat-105k** | Registry-tracked auxiliary sources (explicitly isolated by `image_family` to prevent cross-split leakage) | Documented in `configs/datasets.yaml` | 0.5–0.8 m/px | Research-only / CC BY 4.0 annotations (`configs/datasets.yaml`) |
| **WHU-CDC** | Excluded from fitting | N/A | N/A | Excluded: derivative caption mirror license not established |

### Anti-Leakage & Label Governance Contract
- **Zero train/val/test contamination:** All splits are verified by exact cryptographic hash (`SHA-256`) and perceptual duplicate clustering (`outputs/data/perceptual_candidates.json`) across related image families (`levir_cc_mci`).
- **Strict single-pass held-out Test split:** The 1,858 LEVIR-MCI Test pairs were locked through Milestone 4 model selection and evaluated once in Milestone 5.
- **Strict caption vocabulary:** The 388-token captioner vocabulary (`vocab_threshold=5`) is built exclusively from the 6,444 LEVIR-MCI Train pairs.
- **Target class encoding (LEVIR-MCI):** `0 = background`, `1 = road change`, `2 = building change`. Detector tensors use float32 `[B, 2, 3, H, W]` in `[0, 1]`; VLMs consume uint8 RGB images.

---

## Bundled Held-Out Test Samples (`data/samples/`)

Eight authentic LEVIR-MCI Test cases are committed under `data/samples/` with cryptographic hashes recorded in `data/samples/manifest.json`:

| Sample Pair | Showcase Tag | Demonstrated Pipeline Behavior |
| :--- | :--- | :--- |
| `levir_mci/test/test_000032` | `Accept + Defer` | Building addition accepted via mask; out-of-ontology `woods` claim deterministically deferred |
| `levir_mci/test/test_000789` | `Accept Road` | Road construction on bareland cleanly accepted with zero VLM calls |
| `levir_mci/test/test_000175` | `Caught Hallucination` | False "no change" caption caught and rejected by the D03 change mask |
| `levir_mci/test/test_000381` | `Ontology Defer` | Out-of-ontology landscape reference safely deferred to human review |
| `levir_mci/test/test_000389` | `Exact-Count Defer` | Exact numeric claim (`"two houses"`) deterministically deferred without guessing |
| `levir_mci/test/test_000013` | `Unchanged` | Zero-change scene cleanly accepted |
| `levir_mci/test/test_000050` | `Small (<1%)` | Localized corner building change illustrating small-footprint operational guidance (`<655 px` / `<164 m²`) |
| `levir_mci/test/test_000123` | `Multi-Claim` | Compound road + buildings scene with multi-claim verification |

---

## Full Data Acquisition & Preprocessing Commands

To reproduce the full governed dataset preparation pipeline locally (required only for `--retrain` or full 1,858-pair Test sweeps):

```bash
# 1. Install data pipeline dependencies
pip install -r requirements-data.txt

# 2. Download pinned LEVIR-MCI / SECOND-CC archives into data/raw/ (verifies publisher checksums)
python -c "from pathlib import Path; from src.data.acquire import download; download('levir_mci', Path('data/raw'))"

# 3. Run leakage audit, governed split preparation, and dataset verification
python -m src.data.cli audit --output outputs/data
python -m src.data.cli prepare --audit-dir outputs/data --output data/processed
python -m src.data.cli verify --processed data/processed --audit-dir outputs/data
```

Dataset paths can also be supplied via `--data-root <path>` or `TERRAWATCH_<DATASET_ID>` environment variables (see `configs/datasets.yaml`).

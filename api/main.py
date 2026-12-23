"""TerraWatch Production Deployment Backend (FastAPI / ASGI).

Serves both the REST API and the Mission-Control Geospatial Workbench UI (`app/`).
Launch with:
    uvicorn api.main:app --host 0.0.0.0 --port 8000

Supports automatic cross-hardware selection (CUDA + Triton, Apple MPS, Intel XPU /
OpenVINO, CPU, and zero-dependency Evidence-Replay / Sample Mode) via
`src.inference.hardware`. Zero hard-coded local paths.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import sqlite3
import sys
import tempfile
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageFilter

try:
    from fastapi import Request  # type: ignore
except ImportError:
    try:
        from starlette.requests import Request  # type: ignore
    except ImportError:
        Request = Any  # type: ignore

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evidence.visual_inspector import VisualEvidenceInspector
from src.inference.hardware import detect_hardware, select_runtime_mode
from src.inference.verification_pipeline import (
    candidate_box_and_components,
    compute_contextual_bbox,
    compute_disagreement_triggers,
    mask_only_decision,
)
from src.models.claims import extract_claims, to_contract

try:
    from POC.milestone5.scripts.run_terrawatch_inference import route_mask_first_hybrid
except Exception:
    def route_mask_first_hybrid(
        claim_dict: dict,
        mask_only_dec: str,
        mask_summary: dict,
        triggers: List[str],
        forced_reasons: List[str],
        vlm_probs: Optional[Dict[str, float]] = None,
        tau_accept: float = 0.60,
        tau_reject: float = 0.75,
    ) -> Dict[str, Any]:
        """Val-locked Calibrated Mask-First Hybrid Verifier routing decision."""
        obj = claim_dict["claim"]["object"]
        act = claim_dict["claim"]["action"]
        trigs = set(triggers)
        forced = set(forced_reasons)
        any_px = int(mask_summary.get("any_change_pixels", 0))
        cls_px = int(mask_summary.get("class_change_pixels", 0))

        if (
            "T_out_of_mask_ontology" in trigs
            or "T_exact_numeric_count" in trigs
            or "exact_count_without_independent_instance_evidence" in forced
            or "exact_numeric_count_unverified" in forced
        ):
            return {
                "outcome": "defer",
                "probabilities": {"accept": 0.50, "reject": 0.0, "defer": 0.50},
                "vlm_triggered": False,
                "route_reason": "deterministic_defer_ontology_or_exact_count",
                "reason_codes": sorted(forced | (trigs & {"T_out_of_mask_ontology", "T_exact_numeric_count"})),
            }

        if mask_only_dec == "reject":
            return {
                "outcome": "reject",
                "probabilities": {"accept": 0.05, "reject": 0.95, "defer": 0.0},
                "vlm_triggered": False,
                "route_reason": "mask_first_reject",
                "reason_codes": ["mask_contradicts_claim"],
            }

        escalate_reason = None
        if act == "removed":
            escalate_reason = "vlm_escalate_direction_removed"
        elif act == "no_change" and (any_px >= 10 or "T_hedged_claim" in trigs):
            escalate_reason = "vlm_escalate_no_change_residual_or_hedged"
        elif act == "added" and obj in ("road", "building") and cls_px < 200:
            escalate_reason = "vlm_escalate_weak_mask_support"

        if not escalate_reason:
            conf = 0.94 if (act == "no_change" and any_px == 0) else min(0.96, 0.84 + 0.12 * min(cls_px / 2000.0, 1.0))
            return {
                "outcome": "accept",
                "probabilities": {"accept": round(conf, 4), "reject": 0.0, "defer": round(1.0 - conf, 4)},
                "vlm_triggered": False,
                "route_reason": "mask_first_accept",
                "reason_codes": [],
            }

        if vlm_probs is None:
            return {
                "outcome": "defer",
                "probabilities": {"accept": 0.50, "reject": 0.0, "defer": 0.50},
                "vlm_triggered": True,
                "route_reason": f"{escalate_reason}->vlm_unavailable_safe_defer",
                "reason_codes": [escalate_reason, "vlm_referee_disabled"],
            }

        p_a = float(vlm_probs.get("accept", 0.0))
        p_r = float(vlm_probs.get("reject", 0.0))
        p_d = float(vlm_probs.get("defer", max(0.0, 1.0 - p_a - p_r)))
        if p_r >= tau_reject:
            out = "reject"
        elif p_a >= tau_accept:
            out = "accept"
        else:
            out = "defer"
        return {
            "outcome": out,
            "probabilities": {"accept": round(p_a, 4), "reject": round(p_r, 4), "defer": round(p_d, 4)},
            "vlm_triggered": True,
            "route_reason": f"{escalate_reason}->vlm_{out}",
            "reason_codes": [escalate_reason],
        }


APP_DIR = REPO_ROOT / "app"
GSD_METERS = 0.5
PX_AREA_M2 = GSD_METERS * GSD_METERS  # 0.25 m^2 per pixel at 0.5m GSD
SMALL_CHANGE_THRESHOLD_PX = 655       # 1.0% of 256x256 tile (~163.75 m^2)

SHOWCASE_PAIRS: List[Dict[str, str]] = [
    {
        "file": "test_000032.png",
        "pair_id": "levir_mci/test/test_000032",
        "tag": "Accept + Defer",
        "outcome_hint": "defer",
        "title": "Building in Woods (Accepted + Out-of-Ontology Defer)",
    },
    {
        "file": "test_000789.png",
        "pair_id": "levir_mci/test/test_000789",
        "tag": "Accept Road",
        "outcome_hint": "accept",
        "title": "Road Construction on Bareland",
    },
    {
        "file": "test_000175.png",
        "pair_id": "levir_mci/test/test_000175",
        "tag": "Caught Hallucination",
        "outcome_hint": "reject",
        "title": "Missed-Change Hallucination Rejected by Mask",
    },
    {
        "file": "test_000381.png",
        "pair_id": "levir_mci/test/test_000381",
        "tag": "Ontology Defer",
        "outcome_hint": "defer",
        "title": "Villa Accepted, 'Woods' Deterministically Deferred",
    },
    {
        "file": "test_000389.png",
        "pair_id": "levir_mci/test/test_000389",
        "tag": "Exact-Count Defer",
        "outcome_hint": "defer",
        "title": "Numeric Count ('Two Houses') Safely Deferred",
    },
    {
        "file": "test_000013.png",
        "pair_id": "levir_mci/test/test_000013",
        "tag": "Unchanged",
        "outcome_hint": "accept",
        "title": "Zero-Change Scene Cleanly Accepted",
    },
    {
        "file": "test_000050.png",
        "pair_id": "levir_mci/test/test_000050",
        "tag": "Small (<1%)",
        "outcome_hint": "accept",
        "title": "Small Localized Corner Building Change",
    },
    {
        "file": "test_000123.png",
        "pair_id": "levir_mci/test/test_000123",
        "tag": "Multi-Claim",
        "outcome_hint": "accept",
        "title": "Compound Road + Houses Scene",
    },
]

PERTURBATIONS: List[Dict[str, str]] = [
    {"id": "clean", "label": "Clean (No Perturbation)"},
    {"id": "blur_r1.0", "label": "Optical Blur (r=1.0)"},
    {"id": "blur_r2.0", "label": "Heavy Defocus Blur (r=2.0)"},
    {"id": "downscale_0.5x", "label": "0.5x Spatial Downscale"},
    {"id": "noise_sigma15", "label": "Sensor Noise (sigma=15)"},
    {"id": "brightness_0.75x", "label": "T2 Darkening (0.75x)"},
    {"id": "shift_4px", "label": "T2 Misregistration (4px Shift)"},
    {"id": "cloud_haze_15pct", "label": "Localized Cloud Haze (15%)"},
]

OPERATIONAL_SCOPE: Dict[str, Any] = {
    "gsd_meters": GSD_METERS,
    "tile_size_px": 256,
    "tile_footprint_m2": int(256 * 256 * PX_AREA_M2),
    "in_scope_classes": ["building", "road", "no_change"],
    "deferred_out_of_ontology": ["vegetation", "woods", "trees", "water", "bareland", "exact_numeric_counts"],
    "small_change_advisory_px": SMALL_CHANGE_THRESHOLD_PX,
    "small_change_advisory_m2": round(SMALL_CHANGE_THRESHOLD_PX * PX_AREA_M2, 2),
    "summary": (
        "Validated for 0.5m GSD overhead RGB road & building change monitoring "
        "(LEVIR-MCI Test mIoU 75.93%, Hybrid proxy precision 93.94%, 97.01% closed 120/120 human-audit groundedness [65/67]). "
        "Out-of-ontology classes and exact numeric counts deterministically defer to human analysts."
    ),
}

HARDWARE_BENCHMARKS: List[Dict[str, Any]] = [
    {
        "tier": "NVIDIA RTX 4060 (8 GB VRAM, CUDA + Triton)",
        "stage_a_ms": 7.64,
        "stage_b_ms": 23.30,
        "stage_c_ms": 6.5,
        "end_to_end_ms": 37.5,
        "mode": "live_neural",
        "practical_use": "Real-time interactive triage & high-throughput municipal batch scanning (~25+ pairs/sec).",
    },
    {
        "tier": "Google Colab Tesla T4 (15 GB VRAM, CUDA)",
        "stage_a_ms": 16.93,
        "stage_b_ms": 48.0,
        "stage_c_ms": 14.30,
        "end_to_end_ms": 103.0,
        "mode": "live_neural (+ optional Qwen3-VL on 9.73% escalations @ 243.7 ms)",
        "practical_use": "Full 4-stage cloud GPU inference including optional VLM escalation on ambiguous claims.",
    },
    {
        "tier": "Apple Silicon M4 (MPS / Unified Memory)",
        "stage_a_ms": 20.52,
        "stage_b_ms": 180.0,
        "stage_c_ms": 5.72,
        "end_to_end_ms": 206.0,
        "mode": "live_neural (PyTorch reference scan)",
        "practical_use": "Offline laptop analyst workstation with smooth sub-second responsiveness.",
    },
    {
        "tier": "GCP Cloud Run Serverless (4 vCPU / 8 GiB, CPU Live Neural)",
        "stage_a_ms": 209.7,
        "stage_b_ms": 787.6,
        "stage_c_ms": 15.0,
        "end_to_end_ms": 1089.9,
        "mode": "live_neural (GCS FUSE weights, scale-to-zero)",
        "practical_use": "Zero-GPU serverless web deployment (~1.1 s per custom uploaded pair; $0 when idle).",
    },
    {
        "tier": "Standard Laptop CPU (Sample-Replay / No PyTorch)",
        "stage_a_ms": 1.0,
        "stage_b_ms": 0.3,
        "stage_c_ms": 12.0,
        "end_to_end_ms": 45.0,
        "mode": "sample_replay",
        "practical_use": "Instant offline audit review, reproducibility checks, and lightweight OpenCV triage on any PC.",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def img_to_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def bytes_to_rgb256(raw: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.Resampling.BILINEAR)
    return np.array(im, dtype=np.uint8)


def b64_to_rgb256(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    return bytes_to_rgb256(raw)


def apply_perturbation(t1: np.ndarray, t2: np.ndarray, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    if not mode or mode == "clean":
        return t1.copy(), t2.copy()
    rng = np.random.default_rng(2026)
    a, b = t1.copy(), t2.copy()
    if mode == "blur_r1.0":
        a = np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(radius=1.0)))
        b = np.array(Image.fromarray(b).filter(ImageFilter.GaussianBlur(radius=1.0)))
    elif mode == "blur_r2.0":
        a = np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(radius=2.0)))
        b = np.array(Image.fromarray(b).filter(ImageFilter.GaussianBlur(radius=2.0)))
    elif mode == "downscale_0.5x":
        h, w = a.shape[:2]
        a = np.array(
            Image.fromarray(a)
            .resize((w // 2, h // 2), Image.Resampling.BILINEAR)
            .resize((w, h), Image.Resampling.BILINEAR)
        )
        b = np.array(
            Image.fromarray(b)
            .resize((w // 2, h // 2), Image.Resampling.BILINEAR)
            .resize((w, h), Image.Resampling.BILINEAR)
        )
    elif mode == "noise_sigma15":
        noise = rng.normal(0.0, 15.0, size=b.shape)
        b = np.clip(b.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif mode == "brightness_0.75x":
        b = np.clip(b.astype(np.float32) * 0.75, 0, 255).astype(np.uint8)
    elif mode == "shift_4px":
        shifted = np.zeros_like(b)
        shifted[:, 4:] = b[:, :-4]
        shifted[:, :4] = b[:, :1]
        b = shifted
    elif mode == "cloud_haze_15pct":
        h, w = b.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = int(h * 0.42), int(w * 0.55)
        dist2 = ((yy - cy) / (h * 0.24)) ** 2 + ((xx - cx) / (w * 0.28)) ** 2
        alpha = np.clip(0.78 * np.exp(-0.5 * dist2), 0.0, 0.78)[:, :, None]
        b = np.clip(b.astype(np.float32) * (1.0 - alpha) + 245.0 * alpha, 0, 255).astype(np.uint8)
    return a, b


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """0=bg (dark slate), 1=road (sky cyan), 2=building (coral red)."""
    out = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    out[:, :] = [13, 24, 34]
    out[mask == 1] = [56, 189, 248]
    out[mask == 2] = [248, 113, 113]
    return out


def make_transparent_overlay(mask: np.ndarray, bbox: Optional[List[int]] = None) -> np.ndarray:
    """RGBA overlay layer containing only change mask + candidate box for live opacity blending."""
    rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    rgba[mask == 1] = [56, 189, 248, 210]
    rgba[mask == 2] = [248, 113, 113, 220]
    if bbox and len(bbox) == 4:
        x0, y0, x1, y1 = [max(0, min(rgba.shape[1] - 1, int(v))) for v in bbox]
        if x1 > x0 + 2 and y1 > y0 + 2:
            lime = np.array([217, 237, 133, 255], dtype=np.uint8)
            for t in range(2):
                rgba[max(0, y0 + t), x0:x1] = lime
                rgba[min(rgba.shape[0] - 1, y1 - t), x0:x1] = lime
                rgba[y0:y1, max(0, x0 + t)] = lime
                rgba[y0:y1, min(rgba.shape[1] - 1, x1 - t)] = lime
    return rgba


def blend_overlay(t2: np.ndarray, mask: np.ndarray, bbox: Optional[List[int]] = None) -> np.ndarray:
    out = t2.astype(np.float32).copy()
    road = mask == 1
    bldg = mask == 2
    out[road] = out[road] * 0.45 + np.array([56, 189, 248], dtype=np.float32) * 0.55
    out[bldg] = out[bldg] * 0.42 + np.array([248, 113, 113], dtype=np.float32) * 0.58
    res = np.clip(out, 0, 255).astype(np.uint8)
    if bbox and len(bbox) == 4:
        x0, y0, x1, y1 = [max(0, min(res.shape[1] - 1, int(v))) for v in bbox]
        if x1 > x0 + 2 and y1 > y0 + 2:
            lime = np.array([217, 237, 133], dtype=np.uint8)
            for t in range(2):
                res[max(0, y0 + t), x0:x1] = lime
                res[min(res.shape[0] - 1, y1 - t), x0:x1] = lime
                res[y0:y1, max(0, x0 + t)] = lime
                res[y0:y1, min(res.shape[1] - 1, x1 - t)] = lime
    return res


def decode_mask_png(path: Path) -> np.ndarray:
    """Decode either raw 0/1/2 class masks or LEVIR-MCI 0/128/255 label PNGs."""
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.max() <= 2:
        return arr.astype(np.uint8)
    out = np.zeros_like(arr, dtype=np.uint8)
    out[(arr >= 64) & (arr < 192)] = 1
    out[arr >= 192] = 2
    return out


def compute_mask_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    ious: List[float] = []
    for cls, name in [(1, "road_iou"), (2, "bldg_iou")]:
        inter = int(((pred == cls) & (gt == cls)).sum())
        union = int(((pred == cls) | (gt == cls)).sum())
        if union > 0:
            val = inter / union
            res[name] = round(val * 100.0, 2)
            ious.append(val)
        else:
            res[name] = None
    res["change_miou"] = round((sum(ious) / len(ious)) * 100.0, 2) if ious else 100.0
    p_bin = pred > 0
    g_bin = gt > 0
    tp = int((p_bin & g_bin).sum())
    fp = int((p_bin & ~g_bin).sum())
    fn = int((~p_bin & g_bin).sum())
    res["binary_f1"] = round((2 * tp / max(1, 2 * tp + fp + fn)) * 100.0, 2) if (tp + fp + fn) > 0 else 100.0
    res["gt_road_px"] = int((gt == 1).sum())
    res["gt_bldg_px"] = int((gt == 2).sum())
    return res


class AuditStore:
    """Append-only SQLite audit log preserving immutable model verdicts alongside analyst actions."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS workbench_reviews ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts TEXT NOT NULL, "
                "pair_id TEXT NOT NULL, "
                "claim_id TEXT NOT NULL DEFAULT '', "
                "claim_text TEXT NOT NULL DEFAULT '', "
                "reviewer TEXT NOT NULL, "
                "model_verdict TEXT NOT NULL, "
                "human_action TEXT NOT NULL, "
                "notes TEXT NOT NULL, "
                "mode TEXT NOT NULL DEFAULT 'sample_replay', "
                "perturbation TEXT NOT NULL DEFAULT 'clean')"
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(workbench_reviews)").fetchall()}
            if "claim_id" not in cols:
                conn.execute("ALTER TABLE workbench_reviews ADD COLUMN claim_id TEXT NOT NULL DEFAULT ''")
            if "claim_text" not in cols:
                conn.execute("ALTER TABLE workbench_reviews ADD COLUMN claim_text TEXT NOT NULL DEFAULT ''")

    def add(
        self,
        pair_id: str,
        reviewer: str,
        model_verdict: str,
        human_action: str,
        notes: str = "",
        mode: str = "sample_replay",
        perturbation: str = "clean",
        claim_id: str = "",
        claim_text: str = "",
    ) -> Dict[str, Any]:
        reviewer_clean = reviewer.strip()[:120]
        if not reviewer_clean:
            raise ValueError("Reviewer name is required.")
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        notes_clean = notes.strip()[:1000]
        claim_id_clean = claim_id.strip()[:180]
        claim_text_clean = claim_text.strip()[:300]
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            cur = conn.execute(
                "INSERT INTO workbench_reviews(ts, pair_id, claim_id, claim_text, reviewer, model_verdict, human_action, notes, mode, perturbation) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    ts,
                    pair_id.strip()[:160],
                    claim_id_clean,
                    claim_text_clean,
                    reviewer_clean,
                    model_verdict.strip()[:32],
                    human_action.strip()[:64],
                    notes_clean,
                    mode[:48],
                    perturbation[:48],
                ),
            )
            rid = cur.lastrowid
        return {
            "id": rid,
            "ts": ts,
            "pair_id": pair_id.strip(),
            "claim_id": claim_id_clean,
            "claim_text": claim_text_clean,
            "reviewer": reviewer_clean,
            "model_verdict": model_verdict.strip(),
            "human_action": human_action.strip(),
            "notes": notes_clean,
            "mode": mode,
            "perturbation": perturbation,
        }

    def recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT id, ts, pair_id, claim_id, claim_text, reviewer, model_verdict, human_action, notes, mode, perturbation "
                "FROM workbench_reviews ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "pair_id": r[2],
                "claim_id": r[3],
                "claim_text": r[4],
                "reviewer": r[5],
                "model_verdict": r[6],
                "human_action": r[7],
                "notes": r[8],
                "mode": r[9],
                "perturbation": r[10],
            }
            for r in rows
        ]

    def count(self) -> int:
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute("SELECT COUNT(*) FROM workbench_reviews").fetchone()
        return int(row[0]) if row else 0


class TerraWatchService:
    """Unified inference & replay orchestrator backing all FastAPI endpoints."""

    def __init__(self) -> None:
        self.started_at = time.time()
        self.lock = threading.Lock()
        self.inspector = VisualEvidenceInspector(min_crop_size=24)

        self.checkpoints_dir = Path(os.getenv("TERRAWATCH_CHECKPOINTS_DIR", str(REPO_ROOT / "models" / "checkpoints")))
        self.runtime = select_runtime_mode(checkpoints_dir=self.checkpoints_dir)
        self.mode: str = self.runtime["mode"]
        self.hardware: Dict[str, Any] = self.runtime["hardware"]

        self.registry_path, self.registry = self._load_registry()
        self.checkpoint_shas = self._extract_registry_shas()

        self.samples_dir, self.sample_index, self.sample_list = self._discover_samples()

        db_path = Path(os.getenv("TERRAWATCH_DB_PATH", str(REPO_ROOT / "outputs" / "logs" / "workbench_audit.sqlite3")))
        self.audit = AuditStore(db_path)

        # Optional full LEVIR-MCI dataset mount (zero hard-coded paths)
        levir_env = os.getenv("TERRAWATCH_LEVIR_ROOT", "").strip()
        self.levir_root = Path(levir_env) if levir_env else None
        self.levir_test_files: List[str] = []
        self.levir_gt_captions: Dict[str, List[str]] = {}
        if self.levir_root and (self.levir_root / "images" / "test" / "A").is_dir():
            self.levir_test_files = sorted(p.name for p in (self.levir_root / "images" / "test" / "A").glob("*.png"))
            cap_json = self.levir_root / "LevirCCcaptions.json"
            if cap_json.is_file():
                try:
                    raw_caps = json.loads(cap_json.read_text(encoding="utf-8"))
                    for item in raw_caps.get("images", []):
                        if item.get("split") == "test":
                            self.levir_gt_captions[item["filename"]] = [s["raw"].strip() for s in item.get("sentences", [])]
                except Exception:
                    pass

        # Optional live PyTorch models (loaded lazily or if checkpoints + sources exist)
        self.det_model = None
        self.cap_models = None
        self.cap_proc = None
        self.vocab: Dict[str, int] = {}
        self.inv_vocab: Dict[int, str] = {}
        self.skip_toks: set = set()
        self.live_kernel_mode: str = self.hardware.get("kernel_mode", "opencv_hybrid_replay")
        self.loaded_models: List[str] = []
        self.vlm_enabled: bool = os.getenv("TERRAWATCH_ENABLE_VLM", "false").strip().lower() in {"true", "1", "yes"}
        self.vlm_preload: bool = os.getenv("TERRAWATCH_PRELOAD_VLM", "false").strip().lower() in {"true", "1", "yes"}
        self.vlm_repo: str = os.getenv("TERRAWATCH_VLM_REPO", "Qwen/Qwen3-VL-4B-Instruct").strip()
        self.vlm_revision: str = os.getenv("TERRAWATCH_VLM_REVISION", "ebb281ec70b05090aa6165b016eac8ec08e71b17").strip()
        self.vlm_referee = None
        self.vlm_load_error: Optional[str] = None
        self._try_load_live_models()
        if self.vlm_enabled and self.vlm_preload:
            self._ensure_vlm_referee()

    def _load_registry(self) -> Tuple[Optional[Path], Dict[str, Any]]:
        for cand in [
            REPO_ROOT / "configs" / "model_registry.json",
            REPO_ROOT / "POC" / "milestone5" / "configs" / "model_registry.json",
        ]:
            if cand.is_file():
                try:
                    return cand, json.loads(cand.read_text(encoding="utf-8"))
                except Exception:
                    continue
        return None, {}

    def _extract_registry_shas(self) -> Dict[str, str]:
        ckpts = self.registry.get("checkpoints", {})
        det_sha = ckpts.get("D03_bit_lr3e4", {}).get("sha256", "05345df154b4")
        cap_sha = ckpts.get("C06_rscama_frozen_clip", {}).get("sha256", "c5b80d6bf6b6")
        return {
            "D03_bit_lr3e4": det_sha,
            "C06_rscama_frozen_clip": cap_sha,
            "det_sha12": det_sha[:12],
            "cap_sha12": cap_sha[:12],
        }

    def _discover_samples(self) -> Tuple[Optional[Path], Dict[str, Path], List[Dict[str, Any]]]:
        candidates: List[Path] = []
        env_dir = os.getenv("TERRAWATCH_SAMPLES_DIR", "").strip()
        if env_dir:
            candidates.append(Path(env_dir))
        candidates.append(REPO_ROOT / "data" / "samples")
        candidates.append(REPO_ROOT / "POC" / "milestone5" / "evidence" / "test_captioner_and_verifier" / "test_e2e_traces")

        chosen: Optional[Path] = None
        for c in candidates:
            if c.is_dir() and any((child / "report.json").is_file() for child in c.iterdir() if child.is_dir()):
                chosen = c
                break

        index: Dict[str, Path] = {}
        samples: List[Dict[str, Any]] = []
        if chosen is None:
            return None, index, samples

        for child in sorted(chosen.iterdir()):
            rep_file = child / "report.json"
            if not child.is_dir() or not rep_file.is_file():
                continue
            try:
                rep = json.loads(rep_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            pair_id = str(rep.get("pair_id", child.name))
            stem = pair_id.split("/")[-1]
            fname = f"{stem}.png" if not stem.endswith(".png") else stem
            for key in {pair_id, stem, fname, child.name}:
                index[key] = child
            samples.append(
                {
                    "pair_id": pair_id,
                    "file": fname,
                    "folder": child.name,
                    "category": rep.get("trace_category", ""),
                    "caption": rep.get("generated_caption", ""),
                }
            )
        return chosen, index, samples

    def _try_load_live_models(self) -> None:
        if self.mode not in {"live_neural", "detector_only_hybrid"}:
            return
        try:
            import torch  # type: ignore

            torch_dev = self.hardware.get("torch_device") or "cpu"
            det_path = self.runtime.get("detector_ckpt")
            bit_src = os.getenv("TERRAWATCH_BIT_SRC", "").strip() or None

            if det_path and Path(det_path).is_file():
                from src.models.detector_architectures import build_model

                self.det_model, _, _, _ = build_model("bit_resnet18", torch_dev, bit_src, None)
                state = torch.load(det_path, map_location="cpu", weights_only=False)
                self.det_model.load_state_dict(state["model"], strict=True)
                self.det_model.to(torch_dev).eval()
                self.loaded_models.append("D03_bit_lr3e4")
                self.checkpoint_shas["D03_bit_lr3e4"] = sha256_file(Path(det_path))
                self.checkpoint_shas["det_sha12"] = self.checkpoint_shas["D03_bit_lr3e4"][:12]

            cap_path = self.runtime.get("captioner_ckpt")
            rscama_src = os.getenv("TERRAWATCH_RSCAMA_SRC", "").strip()
            if cap_path and Path(cap_path).is_file() and rscama_src and Path(rscama_src).is_dir():
                from scripts.train_captioner_full import build_rscama_components

                c_state = torch.load(cap_path, map_location="cpu", weights_only=False)
                self.vocab = c_state["vocab"]
                self.inv_vocab = {int(v): w for w, v in self.vocab.items()}
                self.skip_toks = {self.vocab[w] for w in ("<START>", "<END>", "<NULL>") if w in self.vocab}
                self.cap_models, self.cap_proc, km = build_rscama_components(Path(rscama_src), self.vocab, torch_dev)
                pruned_unused = set(c_state.get("pruned_unused_keys") or [])
                for m, k in zip(self.cap_models, ["encoder_dict", "encoder_trans_dict", "decoder_dict"]):
                    if k == "encoder_trans_dict" and pruned_unused:
                        incompat = m.load_state_dict(c_state[k], strict=False)
                        unexpected = list(incompat.unexpected_keys)
                        missing_active = [mk for mk in incompat.missing_keys if mk not in pruned_unused]
                        if unexpected or missing_active:
                            raise RuntimeError(
                                f"Pruned C06 checkpoint mismatch: missing_active={missing_active}, unexpected={unexpected}"
                            )
                    else:
                        m.load_state_dict(c_state[k], strict=True)
                    m.to(torch_dev).eval()
                self.live_kernel_mode = km
                self.loaded_models.append("C06_rscama_frozen_clip")
                self.checkpoint_shas["C06_rscama_frozen_clip"] = sha256_file(Path(cap_path))
                self.checkpoint_shas["cap_sha12"] = self.checkpoint_shas["C06_rscama_frozen_clip"][:12]
        except Exception as exc:
            self.hardware.setdefault("notes", []).append(f"Live neural init skipped ({exc}); using Sample-Replay mode.")
            self.det_model = None
            self.cap_models = None
            self.mode = "sample_replay"

        if self.det_model is None and self.mode != "sample_replay":
            self.mode = "sample_replay"

    def _ensure_vlm_referee(self):
        """Lazily initialize pinned Qwen3-VL-4B-Instruct referee when TERRAWATCH_ENABLE_VLM=true."""
        if not self.vlm_enabled:
            return None
        if self.vlm_referee is not None:
            return self.vlm_referee
        if self.vlm_load_error is not None:
            return None
        with self.lock:
            if self.vlm_referee is not None:
                return self.vlm_referee
            try:
                import torch  # type: ignore
                from src.inference.verification_pipeline import Qwen3VLReferee

                dev = self.hardware.get("torch_device") or ("cuda" if torch.cuda.is_available() else "cpu")
                t0 = time.perf_counter()
                self.vlm_referee = Qwen3VLReferee(
                    repo=self.vlm_repo,
                    revision=self.vlm_revision,
                    device=dev,
                )
                load_s = round(time.perf_counter() - t0, 2)
                if "Qwen3-VL-4B-Instruct" not in self.loaded_models:
                    self.loaded_models.append("Qwen3-VL-4B-Instruct")
                print(
                    f"[terrawatch-vlm] loaded model={self.vlm_repo} rev={self.vlm_revision[:12]} "
                    f"device={dev} dtype={self.vlm_referee.metadata.get('dtype')} load_sec={load_s}",
                    flush=True,
                )
            except Exception as exc:
                self.vlm_load_error = str(exc)
                print(f"[terrawatch-vlm] init skipped ({exc}); escalated claims will safely defer.", flush=True)
                self.vlm_referee = None
        return self.vlm_referee

    def _invoke_vlm_referee(
        self,
        contract: Dict[str, Any],
        t1_rgb: np.ndarray,
        t2_rgb: np.ndarray,
    ) -> Tuple[Optional[Dict[str, float]], float, Optional[Dict[str, Any]]]:
        """Run live Qwen3-VL-4B-Instruct on an escalated ambiguous claim."""
        ref = self._ensure_vlm_referee()
        if ref is None:
            return None, 0.0, None
        direct_state = {
            "claim": contract["source_span"],
            "structured_claim": contract["claim"],
            "temporal_order": "T1_earlier_T2_later",
        }
        with tempfile.TemporaryDirectory(prefix="tw_vlm_") as td:
            p1 = str(Path(td) / "T1.png")
            p2 = str(Path(td) / "T2.png")
            Image.fromarray(t1_rgb).save(p1)
            Image.fromarray(t2_rgb).save(p2)
            with self.lock:
                t0 = time.perf_counter()
                raw_dir = ref.decide(direct_state, [p1, p2], mode="direct_full_image")
                vlm_ms = (time.perf_counter() - t0) * 1000.0
        probs = raw_dir.get("probabilities")
        dev = self.hardware.get("torch_device") or "cuda"
        print(
            f"[terrawatch-vlm] escalation claim='{contract['source_span']}' model={self.vlm_repo} "
            f"device={dev} outcome={raw_dir.get('outcome')} probs={probs} vlm_ms={vlm_ms:.1f}",
            flush=True,
        )
        return probs, vlm_ms, {
            "model": self.vlm_repo,
            "revision": self.vlm_revision[:12],
            "device": dev,
            "vlm_ms": round(vlm_ms, 2),
        }

    def _inspect_witness_enriched(
        self,
        c1: np.ndarray,
        c2: np.ndarray,
        claimed_object: str,
        claimed_action: str,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Run Stage C VisualEvidenceInspector and extract physical witness metrics (PMR, Delta-Lab, rectilinearity)."""
        raw = self.inspector.inspect_crop_pair(
            c1,
            c2,
            claimed_object=claimed_object or "building",
            claimed_action=claimed_action or "added",
        )
        h, w = c1.shape[:2]
        if h >= self.inspector.min_crop_size and w >= self.inspector.min_crop_size:
            norm_t1, norm_t2, _lum = self.inspector.normalize_illumination_meanshift(c1, c2)
            _mean_b, _max_b, pmr = self.inspector.compute_localized_block_metrics(norm_t1, norm_t2)
            _e2, ortho2, _ = self.inspector.compute_edge_density(norm_t2)
            lab1 = cv2.cvtColor(norm_t1, cv2.COLOR_RGB2LAB).astype(np.float32)
            lab2 = cv2.cvtColor(norm_t2, cv2.COLOR_RGB2LAB).astype(np.float32)
            lab_delta = float(np.mean(np.linalg.norm(lab2 - lab1, axis=2)))
        else:
            pmr = 0.0
            ortho2 = 0.0
            lab_delta = 0.0

        enriched = {
            "visible_change": raw.get("visible_change"),
            "confidence": round(float(raw.get("confidence", 0.0) or 0.0), 3),
            "state_transition": raw.get("state_transition", "no_physical_change"),
            "observations": raw.get("observations", ""),
            "pmr": round(float(pmr), 2),
            "lab_delta": round(float(lab_delta), 2),
            "rectilinearity": round(float(ortho2), 3),
            "ssim_score": round(float(raw.get("ssim_score", 0.0) or 0.0), 3),
            "structural_edge_change": round(float(raw.get("structural_edge_change", 0.0) or 0.0), 4),
            "crop_mean_diff": round(float(raw.get("crop_mean_diff", 0.0) or 0.0), 2),
            "quality_flags": list(raw.get("quality_flags", [])),
            "visibility_flags": list(raw.get("visibility_flags", [])),
        }
        return raw, enriched

    @staticmethod
    def _mask_to_caption(mask: np.ndarray) -> str:
        """Synthesize a concise road/building change statement directly from a 3-class change mask."""
        road_px = int((mask == 1).sum())
        bldg_px = int((mask == 2).sum())
        if road_px + bldg_px < 50:
            return "the two scenes seem identical"
        if bldg_px >= 50 and road_px >= 50:
            return "a road and some buildings appear in the scene"
        if road_px >= 50:
            return "a road appears in the scene"
        return "some buildings appear in the scene"

    def _estimate_opencv_change_mask(self, t1_rgb: np.ndarray, t2_rgb: np.ndarray) -> Tuple[np.ndarray, str]:
        """Lightweight OpenCV bitemporal change detector fallback for custom uploads in Replay/CPU mode."""
        norm_t1, norm_t2, _ = self.inspector.normalize_illumination_meanshift(t1_rgb, t2_rgb)
        lab1 = cv2.cvtColor(norm_t1, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(norm_t2, cv2.COLOR_RGB2LAB).astype(np.float32)
        delta_e = np.linalg.norm(lab2 - lab1, axis=2)

        g1 = cv2.cvtColor(norm_t1, cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(norm_t2, cv2.COLOR_RGB2GRAY)
        e1 = cv2.magnitude(cv2.Sobel(g1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g1, cv2.CV_32F, 0, 1, ksize=3))
        e2 = cv2.magnitude(cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3))
        edge_diff = np.abs(e2 - e1)

        score = cv2.GaussianBlur(delta_e + 0.12 * edge_diff, (5, 5), 0)
        mean_s, std_s = float(np.mean(score)), float(np.std(score))
        thresh = max(28.0, mean_s + 2.0 * std_s)
        binary = (score > thresh).astype(np.uint8)

        k3 = np.ones((3, 3), np.uint8)
        k5 = np.ones((5, 5), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k3)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k5)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        mask = np.zeros(t1_rgb.shape[:2], dtype=np.uint8)
        for comp_id in range(1, n):
            _x, _y, bw, bh, area = stats[comp_id]
            if int(area) < 28:
                continue
            aspect = max(bw, bh) / max(1, min(bw, bh))
            solidity = area / max(1.0, float(bw * bh))
            if aspect >= 2.6 and solidity < 0.55:
                mask[labels == comp_id] = 1  # elongated road-like corridor
            else:
                mask[labels == comp_id] = 2  # compact building-like footprint

        return mask, self._mask_to_caption(mask)

    @staticmethod
    def _explain_claim_plain(
        obj: Optional[str],
        action: Optional[str],
        quantity: Any,
        decision: Dict[str, Any],
        triggers: List[str],
        mask_summary: Dict[str, Any],
    ) -> Tuple[str, str, str]:
        """Return (display_label, plain_explanation, expected_action) in non-technical language."""
        outcome = str(decision.get("outcome", "defer")).lower()
        route = str(decision.get("route_reason", ""))
        obj_label = (obj or "feature").replace("_", " ").strip()
        act_label = (action or "changed").replace("_", " ").strip()
        cls_px = int(mask_summary.get("class_change_pixels", 0) or 0)
        any_px = int(mask_summary.get("any_change_pixels", 0) or 0)
        cls_m2 = round(cls_px * PX_AREA_M2, 1)
        any_m2 = round(any_px * PX_AREA_M2, 1)

        if outcome == "accept":
            display_label = "Confirmed by AI"
            if act_label == "no change" or obj_label == "scene":
                explanation = (
                    "Confirmed: no road or building construction was detected across the tile "
                    f"({any_px} changed pixels)."
                )
            else:
                explanation = (
                    f"Confirmed: the change detector found clear {obj_label} change "
                    f"({cls_px:,} px / {cls_m2:.1f} m²) supporting this statement."
                )
            expected = "No action required — optionally confirm in the review log."
            return display_label, explanation, expected

        if outcome == "reject":
            display_label = "Flagged as Contradicted"
            if act_label == "no change" or obj_label == "scene":
                explanation = (
                    f"Flagged as likely incorrect: the caption states no change occurred, "
                    f"but the detector found {any_px:,} px ({any_m2:.1f} m²) of road/building change."
                )
            else:
                explanation = (
                    f"Flagged as unsupported: the caption mentions a {obj_label} change, "
                    f"but the detector found no matching {obj_label} footprint in the satellite pair."
                )
            expected = "Inspect the highlighted area and Reject the AI claim or Override if the change is real."
            return display_label, explanation, expected

        # DEFER cases
        display_label = "Needs Human Review"
        if "T_out_of_mask_ontology" in triggers or obj_label not in {"building", "road", "scene"}:
            explanation = (
                f"Human review required: the system only monitors roads and buildings and cannot "
                f"independently verify {obj_label}-related or surrounding land-cover descriptions."
            )
        elif "T_exact_numeric_count" in triggers or quantity is not None:
            explanation = (
                "Human review required: exact object counts (for example, a specific number of buildings) "
                "cannot be guaranteed from a pixel mask alone and must be counted visually."
            )
        elif act_label in {"removed", "demolished"}:
            explanation = (
                f"Human review required: confirming {obj_label} removal/demolition requires checking "
                "direction between the Before and After images directly."
            )
        elif "weak_mask" in route or any_px < SMALL_CHANGE_THRESHOLD_PX:
            explanation = (
                f"Human review required: the detected footprint is small or subtle ({any_px:,} px / {any_m2:.1f} m²), "
                "so visual confirmation on the zoomed Before/After crops is recommended."
            )
        else:
            explanation = (
                "Human review required: visual evidence for this statement is inconclusive and "
                "should be checked directly on the zoomed Before/After crops."
            )
        expected = "Inspect the zoomed crops, then choose Accept Claim, Reject Claim, or Request Further Review."
        return display_label, explanation, expected

    @staticmethod
    def _build_decision_summary(
        overall: str,
        claims_out: List[Dict[str, Any]],
        changed_px: int,
    ) -> Dict[str, Any]:
        """Build a plain-English case-level summary answering the 4 analyst decision questions."""
        accepted = [c for c in claims_out if c["decision"]["outcome"] == "accept"]
        deferred = [c for c in claims_out if c["decision"]["outcome"] == "defer"]
        rejected = [c for c in claims_out if c["decision"]["outcome"] == "reject"]
        area_m2 = round(changed_px * PX_AREA_M2, 1)

        if accepted:
            acc_parts = []
            for c in accepted:
                obj = (c.get("object") or "change").replace("_", " ")
                act = (c.get("action") or "detected").replace("_", " ")
                acc_parts.append(f"{obj} ({act})" if act != "no change" else "no road/building change")
            what_accepted = (
                f"Confirmed {len(accepted)} claim(s): " + ", ".join(acc_parts)
                + (f" ({changed_px:,} px / {area_m2:.1f} m²)." if changed_px > 0 else ".")
            )
        else:
            what_accepted = "No claims were automatically confirmed by the system."

        uncertain_items: List[str] = []
        for c in deferred:
            obj = (c.get("object") or "detail").replace("_", " ")
            uncertain_items.append(f"{obj}: {c.get('plain_explanation', 'needs human review')}")
        for c in rejected:
            obj = (c.get("object") or "detail").replace("_", " ")
            uncertain_items.append(f"{obj} (contradicted): {c.get('plain_explanation', 'contradicted by mask')}")
        what_uncertain = (
            " ".join(uncertain_items)
            if uncertain_items
            else "Nothing remains uncertain — all extracted claims are backed by visual mask evidence."
        )

        if overall == "accept":
            overall_label = "Confirmed — All Claims Verified"
            why_overall = (
                "Every claim in the description matched the detected change mask with high confidence, "
                "so no mandatory human review is needed."
            )
            recommended = "Optional: spot-check the Before/After slider and record a Confirmation in the audit log."
        elif overall == "reject":
            overall_label = "Flagged — Contradiction Detected"
            why_overall = (
                "The overall case is flagged because at least one statement contradicts the detected "
                "road/building change mask (for example, claiming no change when clear construction is present)."
            )
            recommended = "Inspect the highlighted change region and Reject the faulty claim or Override with notes."
        else:
            overall_label = (
                "Partial Confirmation — Human Review Required"
                if accepted
                else "Needs Human Review"
            )
            if accepted and deferred:
                why_overall = (
                    f"Even though {len(accepted)} claim(s) were confirmed automatically, the overall case is marked "
                    f"Needs Human Review (DEFER) because {len(deferred)} claim(s) fall outside automatic verification "
                    "(such as vegetation context or exact object counts) and require human sign-off before final approval."
                )
            else:
                why_overall = (
                    "The overall case is marked Needs Human Review (DEFER) because automatic evidence alone "
                    "cannot confirm every statement in the caption."
                )
            recommended = (
                "Review each deferred claim below using the zoomed Before/After crops, then select "
                "Accept Claim, Reject Claim, or Request Further Review with a brief comment."
            )

        return {
            "overall_outcome": overall,
            "overall_label": overall_label,
            "counts": {
                "accepted": len(accepted),
                "deferred": len(deferred),
                "rejected": len(rejected),
                "total": len(claims_out),
            },
            "what_is_accepted": what_accepted,
            "what_is_uncertain": what_uncertain,
            "why_overall_deferred": why_overall,
            "recommended_action": recommended,
        }

    def _build_advisories(
        self,
        changed_px: int,
        perturbation: str,
        active_mode: str,
        claims_out: List[Dict[str, Any]],
        t1_rgb: Optional[np.ndarray] = None,
        t2_rgb: Optional[np.ndarray] = None,
        pair_id: str = "",
    ) -> List[Dict[str, str]]:
        advisories: List[Dict[str, str]] = [
            {
                "code": "operational_scope",
                "severity": "info",
                "title": "0.5m Road & Building Operational Envelope",
                "message": (
                    "Validated for 0.5m GSD near-nadir urban/suburban road and building monitoring. "
                    "Non-structural land cover (trees, water, bareland) and exact object counts "
                    "automatically defer to a human analyst."
                ),
            }
        ]
        if 0 < changed_px < SMALL_CHANGE_THRESHOLD_PX:
            area_m2 = round(changed_px * PX_AREA_M2, 1)
            advisories.append(
                {
                    "code": "small_change_footprint",
                    "severity": "warning",
                    "title": f"Small-Change Warning ({changed_px} px / {area_m2} m²)",
                    "message": (
                        f"Detected change is below 1.0% of the tile ({SMALL_CHANGE_THRESHOLD_PX} px / "
                        f"163.8 m² at 0.5m GSD), where detector recall drops (48.88% F1). Zoom in on the "
                        "Before/After image to verify minor sheds, extensions, or narrow alleys."
                    ),
                }
            )
        elif changed_px == 0:
            advisories.append(
                {
                    "code": "small_change_zero_reminder",
                    "severity": "info",
                    "title": "Zero Detected Change — Small-Structure Reminder",
                    "message": (
                        "No major road or building construction was detected. Because very small edits "
                        "(<164 m²) have lower sensitivity, visually scan the slider if monitoring small sheds or extensions."
                    ),
                }
            )

        # Live atmospheric haze / low-contrast & optical blur checks on input imagery
        if t1_rgb is not None and t2_rgb is not None:
            g1 = cv2.cvtColor(t1_rgb, cv2.COLOR_RGB2GRAY)
            g2 = cv2.cvtColor(t2_rgb, cv2.COLOR_RGB2GRAY)
            lap1 = float(cv2.Laplacian(g1, cv2.CV_64F).var())
            lap2 = float(cv2.Laplacian(g2, cv2.CV_64F).var())
            min_lap = min(lap1, lap2)
            # Dark-channel proxy: elevated minimum RGB channel + reduced contrast indicates haze/cloud washout
            dc2 = float(np.percentile(np.min(t2_rgb, axis=2), 10))
            std2 = float(np.std(g2))
            if perturbation == "cloud_haze_15pct" or (dc2 > 115.0 and std2 < 42.0):
                advisories.append(
                    {
                        "code": "haze_or_cloud_warning",
                        "severity": "warning",
                        "title": "Haze / Cloud Washout Warning",
                        "message": (
                            "Elevated haze or reduced atmospheric contrast detected in the After image. "
                            "Detector accuracy drops under heavy haze (62.66% mIoU at 15% cloud haze); "
                            "verify obscured areas visually before sign-off."
                        ),
                    }
                )
            if perturbation in {"blur_r1.0", "blur_r2.0", "downscale_0.5x"} or min_lap < 65.0:
                advisories.append(
                    {
                        "code": "low_sharpness_warning",
                        "severity": "warning",
                        "title": f"Low Image Sharpness / Blur Detected (Laplacian={min_lap:.0f})",
                        "message": (
                            "One or both images appear blurry or low-resolution. Fine rooflines and narrow "
                            "roads may be missed; inspect zoomed crops carefully."
                        ),
                    }
                )

        if pair_id.startswith("custom"):
            advisories.append(
                {
                    "code": "unfamiliar_region_caution",
                    "severity": "warning",
                    "title": "Custom Upload — Verify Geography & Resolution",
                    "message": (
                        "TerraWatch was trained on 0.5m GSD Texas urban/suburban imagery (LEVIR-MCI). "
                        "Images from unfamiliar geographic regions, rural/coastal biomes, or non-0.5m resolution "
                        "may show lower recall and should be confirmed visually."
                    ),
                }
            )

        if any("T_out_of_mask_ontology" in (c.get("triggers") or []) for c in claims_out):
            advisories.append(
                {
                    "code": "ontology_guard_triggered",
                    "severity": "warning",
                    "title": "Non-Structural Context Deferred for Human Review",
                    "message": (
                        "Part of the description mentions land cover outside roads and buildings "
                        "(e.g., woods, vegetation, water, or bareland) and was safely deferred to the analyst."
                    ),
                }
            )
        if perturbation and perturbation != "clean":
            advisories.append(
                {
                    "code": "perturbation_active",
                    "severity": "info",
                    "title": f"Stress Test Active: {perturbation}",
                    "message": (
                        "Input imagery has been perturbed live with a Milestone 5 stress transform; "
                        "detection, witness metrics, and verification reflect the degraded observation."
                    ),
                }
            )
        if active_mode == "opencv_fallback_custom":
            advisories.append(
                {
                    "code": "opencv_custom_fallback",
                    "severity": "info",
                    "title": "Lightweight OpenCV Change-Diff + Live Hybrid Verifier",
                    "message": (
                        "Custom upload analyzed without neural checkpoints using illumination-normalized OpenCV "
                        "change detection + live Stage C witness + live Stage D Hybrid Verifier. Download D03 & C06 "
                        "weights via `python scripts/download_checkpoints.py --selected-only` for full neural inference."
                    ),
                }
            )
        return advisories

    def _run_stage_cd_and_assemble(
        self,
        t1_rgb: np.ndarray,
        t2_rgb: np.ndarray,
        pred_mask: np.ndarray,
        caption: str,
        pair_id: str,
        perturbation: str,
        active_mode: str,
        det_ms: float,
        cap_ms: float,
        source_file: Optional[str] = None,
        gt_payload: Optional[Dict[str, Any]] = None,
        stored_vlm_probs_by_idx: Optional[Dict[int, Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        t_c0 = time.perf_counter()
        parsed = [(c, to_contract(c)) for c in extract_claims(caption, pair_id=pair_id, run_id=active_mode)]
        if not parsed:
            fb = {
                "pair_id": pair_id,
                "claim_id": f"{pair_id}:c0",
                "source_span": caption or "the two scenes seem identical",
                "claim": {"object": "scene", "action": "no_change", "location": None, "quantity": None, "quantity_unit": None},
                "parser": {"quantity_kind": None, "quantity_text": None, "hedged": False, "negated": True, "version": "fallback"},
            }
            parsed = [(fb, fb)]

        claims_out: List[Dict[str, Any]] = []
        first_box: Optional[List[int]] = None
        stage_c_total = 0.0
        stage_d_total = 0.0
        vlm_total_ms = 0.0
        vlm_live_calls = 0

        for ci, (c_raw, contract) in enumerate(parsed):
            tc_start = time.perf_counter()
            bbox, localized, mask_summary = candidate_box_and_components(pred_mask, c_raw, min_component_px=16)
            padded_bbox, _ = compute_contextual_bbox(bbox, t1_rgb.shape[:2], padding_fraction=0.25, min_size=32)
            if first_box is None:
                first_box = padded_bbox
            x0, y0, x1, y1 = padded_bbox
            c1 = t1_rgb[y0:y1, x0:x1].copy()
            c2 = t2_rgb[y0:y1, x0:x1].copy()

            wit_raw, wit_enriched = self._inspect_witness_enriched(
                c1,
                c2,
                claimed_object=c_raw["claim"]["object"] or "building",
                claimed_action=c_raw["claim"]["action"] or "added",
            )
            stage_c_total += (time.perf_counter() - tc_start) * 1000.0

            td_start = time.perf_counter()
            triggers = compute_disagreement_triggers(c_raw, localized, mask_summary, wit_raw, mask_alarm_px=50)
            forced_reasons: List[str] = []
            if wit_raw.get("visible_change") is None:
                forced_reasons.append("insufficient_visual_evidence")
            if c_raw.get("parser", {}).get("quantity_kind") == "exact":
                forced_reasons.append("exact_count_without_independent_instance_evidence")
            dec_mask = mask_only_decision(c_raw, localized, mask_summary, alarm_px=50)

            vlm_probs = None
            vlm_meta = None
            if stored_vlm_probs_by_idx and ci in stored_vlm_probs_by_idx and perturbation == "clean":
                vlm_probs = stored_vlm_probs_by_idx[ci]

            decision = route_mask_first_hybrid(
                c_raw,
                dec_mask,
                mask_summary,
                triggers,
                forced_reasons,
                vlm_probs=vlm_probs,
            )
            if decision.get("vlm_triggered") and vlm_probs is None and self.vlm_enabled:
                live_probs, call_vlm_ms, vlm_meta = self._invoke_vlm_referee(contract, t1_rgb, t2_rgb)
                if live_probs is not None:
                    vlm_total_ms += call_vlm_ms
                    vlm_live_calls += 1
                    decision = route_mask_first_hybrid(
                        c_raw,
                        dec_mask,
                        mask_summary,
                        triggers,
                        forced_reasons,
                        vlm_probs=live_probs,
                    )
                    decision["vlm_live_invoked"] = True
                    decision["vlm_metadata"] = vlm_meta
            stage_d_total += (time.perf_counter() - td_start) * 1000.0

            disp_label, plain_exp, exp_action = self._explain_claim_plain(
                contract["claim"].get("object"),
                contract["claim"].get("action"),
                contract["claim"].get("quantity"),
                decision,
                triggers,
                mask_summary,
            )

            claims_out.append(
                {
                    "claim_id": f"{pair_id}:c{ci}",
                    "source_span": contract["source_span"],
                    "object": contract["claim"].get("object"),
                    "action": contract["claim"].get("action"),
                    "location": contract["claim"].get("location"),
                    "quantity": contract["claim"].get("quantity"),
                    "bbox": padded_bbox,
                    "mask_only_decision": dec_mask,
                    "decision": decision,
                    "display_label": disp_label,
                    "plain_explanation": plain_exp,
                    "expected_action": exp_action,
                    "triggers": triggers,
                    "mask_summary": mask_summary,
                    "witness": wit_enriched,
                    "crop_t1_b64": img_to_b64(c1),
                    "crop_t2_b64": img_to_b64(c2),
                }
            )

        hyb_ms = (time.perf_counter() - t_c0) * 1000.0
        total_ms = det_ms + cap_ms + hyb_ms

        road_px = int((pred_mask == 1).sum())
        bldg_px = int((pred_mask == 2).sum())
        changed_px = road_px + bldg_px
        tot_px = max(1, int(pred_mask.size))

        accepted_spans = list(dict.fromkeys(c["source_span"] for c in claims_out if c["decision"]["outcome"] == "accept"))
        outcomes = [c["decision"]["outcome"] for c in claims_out]
        if "reject" in outcomes:
            overall = "reject"
        elif "defer" in outcomes:
            overall = "defer"
        else:
            overall = "accept"

        advisories = self._build_advisories(
            changed_px,
            perturbation,
            active_mode,
            claims_out,
            t1_rgb=t1_rgb,
            t2_rgb=t2_rgb,
            pair_id=pair_id,
        )
        decision_summary = self._build_decision_summary(overall, claims_out, changed_px)

        return {
            "pair_id": pair_id,
            "source_file": source_file,
            "mode": active_mode,
            "perturbation": perturbation,
            "generated_caption": caption,
            "verified_description": (
                "; ".join(accepted_spans)
                if accepted_spans
                else "Human review required — no claim automatically confirmed."
            ),
            "overall_outcome": overall,
            "decision_summary": decision_summary,
            "telemetry": {
                "device": self.hardware.get("selected_backend", "replay"),
                "device_name": self.hardware.get("device_name", "Sample-Replay"),
                "gpu": self.hardware.get("device_name", "Sample-Replay"),
                "kernel_mode": self.live_kernel_mode,
                "stage_a_ms": round(det_ms, 2),
                "stage_b_ms": round(cap_ms, 2),
                "stage_c_ms": round(stage_c_total, 2),
                "stage_d_ms": round(stage_d_total, 2),
                "vlm_ms": round(vlm_total_ms, 2),
                "vlm_live_calls": vlm_live_calls,
                "vlm_enabled": self.vlm_enabled,
                "vlm_model": self.vlm_repo if self.vlm_enabled else None,
                "det_ms": round(det_ms, 2),
                "cap_ms": round(cap_ms, 2),
                "hyb_ms": round(hyb_ms, 2),
                "total_ms": round(total_ms, 2),
                "road_px": road_px,
                "bldg_px": bldg_px,
                "changed_px": changed_px,
                "changed_m2": round(changed_px * PX_AREA_M2, 2),
                "changed_pct": round((changed_px / tot_px) * 100.0, 2),
                "gsd_m": GSD_METERS,
                "det_sha12": self.checkpoint_shas["det_sha12"],
                "cap_sha12": self.checkpoint_shas["cap_sha12"],
            },
            "images": {
                "t1_b64": img_to_b64(t1_rgb),
                "t2_b64": img_to_b64(t2_rgb),
                "mask_b64": img_to_b64(colorize_mask(pred_mask)),
                "overlay_b64": img_to_b64(blend_overlay(t2_rgb, pred_mask, first_box)),
                "overlay_rgba_b64": img_to_b64(make_transparent_overlay(pred_mask, first_box)),
            },
            "claims": claims_out,
            "operational_advisories": advisories,
            "ground_truth": gt_payload,
        }

    def _run_live_neural(self, t1_rgb: np.ndarray, t2_rgb: np.ndarray) -> Tuple[np.ndarray, str, float, float]:
        import torch  # type: ignore

        dev = self.hardware.get("torch_device") or "cpu"
        with self.lock:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                x1 = torch.from_numpy(t1_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(dev) / 127.5 - 1.0
                x2 = torch.from_numpy(t2_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(dev) / 127.5 - 1.0
                pred_mask = self.det_model(x1, x2).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            if dev == "cuda":
                torch.cuda.synchronize()
            det_ms = (time.perf_counter() - t0) * 1000.0

            if self.cap_models is not None and self.cap_proc is not None:
                t1_s = time.perf_counter()
                with torch.inference_mode():
                    im1 = self.cap_proc(Image.fromarray(t1_rgb)).unsqueeze(0).to(dev)
                    im2 = self.cap_proc(Image.fromarray(t2_rgb)).unsqueeze(0).to(dev)
                    f1, f2 = self.cap_models[0](im1, im2)
                    toks = self.cap_models[2].sample(self.cap_models[1](f1, f2), k=1)
                    if hasattr(toks, "tolist"):
                        toks = toks.tolist()
                    while toks and isinstance(toks[0], list):
                        toks = toks[0]
                    caption = " ".join(self.inv_vocab[int(tk)] for tk in toks if int(tk) not in self.skip_toks).strip()
                if dev == "cuda":
                    torch.cuda.synchronize()
                cap_ms = (time.perf_counter() - t1_s) * 1000.0
            else:
                cap_ms = 0.0
                caption = self._mask_to_caption(pred_mask)
        return pred_mask, caption, det_ms, cap_ms

    def analyze_sample_folder(self, folder: Path, perturbation: str = "clean") -> Dict[str, Any]:
        rep = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        t1_clean = np.array(Image.open(folder / "T1.png").convert("RGB"), dtype=np.uint8)
        t2_clean = np.array(Image.open(folder / "T2.png").convert("RGB"), dtype=np.uint8)
        t1_rgb, t2_rgb = apply_perturbation(t1_clean, t2_clean, perturbation)

        pair_id = str(rep.get("pair_id", folder.name))
        stem = pair_id.split("/")[-1]
        source_file = f"{stem}.png" if not stem.endswith(".png") else stem

        # Check optional GT in bundle or mounted LEVIR root
        gt_payload = None
        gt_mask = None
        gt_caps: List[str] = []
        if (folder / "gt_mask.png").is_file():
            gt_mask = decode_mask_png(folder / "gt_mask.png")
        elif self.levir_root and (self.levir_root / "images" / "test" / "label" / source_file).is_file():
            gt_mask = decode_mask_png(self.levir_root / "images" / "test" / "label" / source_file)
            gt_caps = self.levir_gt_captions.get(source_file, [])

        if self.det_model is not None and self.cap_models is not None:
            pred_mask, caption, det_ms, cap_ms = self._run_live_neural(t1_rgb, t2_rgb)
            active_mode = "live_neural"
            stored_vlm = None
        elif self.det_model is not None and perturbation != "clean":
            pred_mask, _, det_ms, _ = self._run_live_neural(t1_rgb, t2_rgb)
            caption = str(rep.get("generated_caption", "the two scenes seem identical"))
            cap_ms = 0.25
            active_mode = "detector_only_hybrid"
            stored_vlm = None
        else:
            t_a0 = time.perf_counter()
            mask_path = folder / "detector_response.mask.png"
            pred_mask = decode_mask_png(mask_path) if mask_path.is_file() else np.zeros(t1_rgb.shape[:2], dtype=np.uint8)
            det_ms = (time.perf_counter() - t_a0) * 1000.0
            caption = str(rep.get("generated_caption", "the two scenes seem identical"))
            cap_ms = 0.25
            active_mode = "sample_replay"
            stored_vlm = {}
            for idx, cl in enumerate(rep.get("claims", [])):
                dq = cl.get("direct_qwen_decision")
                if isinstance(dq, dict) and isinstance(dq.get("probabilities"), dict):
                    stored_vlm[idx] = dq["probabilities"]

        if gt_mask is not None:
            gt_payload = {
                "mask_b64": img_to_b64(colorize_mask(gt_mask)),
                "overlay_b64": img_to_b64(blend_overlay(t2_clean, gt_mask)),
                "metrics": compute_mask_metrics(pred_mask, gt_mask),
                "reference_captions": gt_caps or rep.get("reference_captions", []),
            }

        return self._run_stage_cd_and_assemble(
            t1_rgb=t1_rgb,
            t2_rgb=t2_rgb,
            pred_mask=pred_mask,
            caption=caption,
            pair_id=pair_id,
            perturbation=perturbation,
            active_mode=active_mode,
            det_ms=det_ms,
            cap_ms=cap_ms,
            source_file=source_file,
            gt_payload=gt_payload,
            stored_vlm_probs_by_idx=stored_vlm,
        )

    def analyze_levir_file(self, filename: str, perturbation: str = "clean") -> Dict[str, Any]:
        if self.levir_root is None:
            raise FileNotFoundError(f"Pair not found in sample bundles and no LEVIR root mounted: {filename}")
        p1 = self.levir_root / "images" / "test" / "A" / filename
        p2 = self.levir_root / "images" / "test" / "B" / filename
        if not p1.is_file() or not p2.is_file():
            raise FileNotFoundError(f"Unknown test pair: {filename}")
        t1_clean = np.array(Image.open(p1).convert("RGB"), dtype=np.uint8)
        t2_clean = np.array(Image.open(p2).convert("RGB"), dtype=np.uint8)
        gt_path = self.levir_root / "images" / "test" / "label" / filename
        gt_mask = decode_mask_png(gt_path) if gt_path.is_file() else None
        gt_caps = self.levir_gt_captions.get(filename, [])
        return self.analyze_arrays(
            t1_clean,
            t2_clean,
            pair_id=f"levir_mci/test/{Path(filename).stem}",
            perturbation=perturbation,
            source_file=filename,
            gt_mask=gt_mask,
            gt_captions=gt_caps,
        )

    def analyze_arrays(
        self,
        t1_clean: np.ndarray,
        t2_clean: np.ndarray,
        pair_id: str = "custom_upload",
        perturbation: str = "clean",
        caption_override: Optional[str] = None,
        source_file: Optional[str] = None,
        gt_mask: Optional[np.ndarray] = None,
        gt_captions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        t1_rgb, t2_rgb = apply_perturbation(t1_clean, t2_clean, perturbation)
        if self.det_model is not None:
            pred_mask, caption, det_ms, cap_ms = self._run_live_neural(t1_rgb, t2_rgb)
            active_mode = "live_neural" if self.cap_models is not None else "detector_only_hybrid"
        else:
            t0 = time.perf_counter()
            pred_mask, caption = self._estimate_opencv_change_mask(t1_rgb, t2_rgb)
            det_ms = (time.perf_counter() - t0) * 1000.0
            cap_ms = 0.35
            active_mode = "opencv_fallback_custom"

        if caption_override and caption_override.strip():
            caption = caption_override.strip()

        gt_payload = None
        if gt_mask is not None:
            gt_payload = {
                "mask_b64": img_to_b64(colorize_mask(gt_mask)),
                "overlay_b64": img_to_b64(blend_overlay(t2_clean, gt_mask)),
                "metrics": compute_mask_metrics(pred_mask, gt_mask),
                "reference_captions": gt_captions or [],
            }

        return self._run_stage_cd_and_assemble(
            t1_rgb=t1_rgb,
            t2_rgb=t2_rgb,
            pred_mask=pred_mask,
            caption=caption,
            pair_id=pair_id,
            perturbation=perturbation,
            active_mode=active_mode,
            det_ms=det_ms,
            cap_ms=cap_ms,
            source_file=source_file,
            gt_payload=gt_payload,
        )

    def handle_analyze_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        pert = str(payload.get("perturbation") or "clean").strip()
        valid_perts = {p["id"] for p in PERTURBATIONS}
        if pert not in valid_perts:
            pert = "clean"

        if payload.get("t1_b64") and payload.get("t2_b64"):
            t1 = b64_to_rgb256(str(payload["t1_b64"]))
            t2 = b64_to_rgb256(str(payload["t2_b64"]))
            return self.analyze_arrays(
                t1,
                t2,
                pair_id=str(payload.get("pair_id") or "custom/uploaded_pair"),
                perturbation=pert,
                caption_override=payload.get("caption"),
            )

        if payload.get("random_sample") or payload.get("random_test"):
            if self.levir_test_files and self.det_model is not None:
                fname = random.choice(self.levir_test_files)
                return self.analyze_levir_file(fname, perturbation=pert)
            if self.sample_list:
                chosen = random.choice(self.sample_list)
                return self.analyze_sample_folder(self.sample_index[chosen["pair_id"]], perturbation=pert)
            raise ValueError("No sample bundles available on server.")

        lookup = str(payload.get("pair_id") or payload.get("pair_file") or "").strip()
        if not lookup:
            if self.sample_list:
                lookup = SHOWCASE_PAIRS[0]["file"]
            else:
                raise ValueError("Provide pair_id, pair_file, random_sample=true, or t1_b64 + t2_b64.")

        for candidate_key in [lookup, Path(lookup).name, Path(lookup).stem]:
            if candidate_key in self.sample_index:
                return self.analyze_sample_folder(self.sample_index[candidate_key], perturbation=pert)

        if self.levir_root is not None:
            fname = Path(lookup).name
            if not fname.endswith(".png"):
                fname += ".png"
            return self.analyze_levir_file(fname, perturbation=pert)

        raise FileNotFoundError(f"Unknown sample pair '{lookup}'. Available samples: {[s['file'] for s in self.sample_list]}")

    def get_health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "mode": self.mode,
            "hardware": self.hardware,
        }

    def get_status(self, framework_name: str) -> Dict[str, Any]:
        return {
            "status": "ok",
            "mode": self.mode,
            "framework": framework_name,
            "hardware": self.hardware,
            "loaded_models": self.loaded_models,
            "vlm_enabled": self.vlm_enabled,
            "vlm_loaded": self.vlm_referee is not None,
            "vlm_model": self.vlm_repo if self.vlm_enabled else None,
            "vlm_metadata": getattr(self.vlm_referee, "metadata", None),
            "vlm_load_error": self.vlm_load_error,
            "checkpoint_shas": self.checkpoint_shas,
            "checkpoints_present": self.runtime.get("checkpoints_present", {}),
            "sample_count": len(self.sample_list),
            "levir_test_count": len(self.levir_test_files),
            "samples_source": str(self.samples_dir.relative_to(REPO_ROOT)) if (self.samples_dir and self.samples_dir.is_relative_to(REPO_ROOT)) else (str(self.samples_dir) if self.samples_dir else None),
            "active_capabilities": self.runtime.get("capabilities", []),
            "uptime_sec": round(time.time() - self.started_at, 2),
            "audit_entry_count": self.audit.count(),
            "reason": self.runtime.get("reason", ""),
        }

    def get_meta(self) -> Dict[str, Any]:
        available_showcase = []
        for s in SHOWCASE_PAIRS:
            if s["file"] in self.sample_index or s["pair_id"] in self.sample_index or not self.sample_list:
                available_showcase.append(s)
        if not available_showcase and self.sample_list:
            for s in self.sample_list[:8]:
                available_showcase.append(
                    {
                        "file": s["file"],
                        "pair_id": s["pair_id"],
                        "tag": s.get("category", "Sample"),
                        "outcome_hint": "accept",
                        "title": s.get("caption", s["pair_id"]),
                    }
                )
        return {
            "mode": self.mode,
            "hardware": self.hardware,
            "gpu": self.hardware.get("device_name", "Sample-Replay"),
            "kernel_mode": self.live_kernel_mode,
            "checkpoint_shas": self.checkpoint_shas,
            "det_sha12": self.checkpoint_shas["det_sha12"],
            "cap_sha12": self.checkpoint_shas["cap_sha12"],
            "sample_count": len(self.sample_list),
            "test_pair_count": len(self.levir_test_files) or len(self.sample_list),
            "showcase": available_showcase,
            "perturbations": PERTURBATIONS,
            "operational_scope": OPERATIONAL_SCOPE,
            "hardware_benchmarks": HARDWARE_BENCHMARKS,
        }

    def get_export_bundle(self, framework_name: str) -> Dict[str, Any]:
        return {
            "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            "service": "TerraWatch Deployment Workbench",
            "status": self.get_status(framework_name),
            "operational_scope": OPERATIONAL_SCOPE,
            "audit_entries": self.audit.recent(limit=500),
        }


def _build_openapi_spec() -> Dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "TerraWatch Satellite Change Analysis API",
            "version": "1.0.0",
            "description": (
                "IIT Madras BS DSAI Lab (BSDA4001) Group 7 — Production REST API for "
                "bitemporal change detection (D03 BIT-ResNet18), captioning (C06 RSCaMa), "
                "Stage C OpenCV Visual Witness, and Stage D Calibrated Mask-First Hybrid Verification."
            ),
        },
        "paths": {
            "/health": {"get": {"summary": "Liveness & hardware health check"}},
            "/status": {"get": {"summary": "Detailed runtime status, SHAs, hardware profile & capabilities"}},
            "/api/meta": {"get": {"summary": "Workbench showcase pairs, perturbations & operational scope"}},
            "/analyze": {"post": {"summary": "Run bitemporal analysis on showcase, random sample, or base64 T1/T2"}},
            "/predict": {"post": {"summary": "REST inference endpoint accepting JSON or multipart/form-data (t1, t2)"}},
            "/api/reviews": {"get": {"summary": "List recent human-in-the-loop analyst audit entries"}},
            "/api/review": {"post": {"summary": "Append immutable analyst override / confirmation to SQLite audit log"}},
            "/api/export": {"get": {"summary": "Export complete JSON provenance & audit bundle"}},
        },
    }


FALLBACK_DOCS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>TerraWatch API Reference</title>
<style>
  body { font-family: 'Segoe UI', system-ui, sans-serif; background:#07111a; color:#e6f1f8; margin:0; padding:32px; }
  .wrap { max-width:920px; margin:0 auto; }
  h1 { color:#d9ed85; margin-bottom:6px; }
  p { color:#94aec0; }
  .ep { background:#0e1d2a; border:1px solid #1f394d; border-radius:10px; padding:14px 18px; margin:12px 0; }
  .m { display:inline-block; font-weight:700; font-size:12px; padding:3px 9px; border-radius:6px; margin-right:8px; }
  .get { background:#0e3a4a; color:#38bdf8; }
  .post { background:#133d28; color:#4ade80; }
  code { font-family:Consolas,monospace; color:#d9ed85; }
  a { color:#38bdf8; }
</style>
</head>
<body>
<div class="wrap">
  <h1>TerraWatch REST API Documentation</h1>
  <p>IIT Madras BS DSAI Lab (Group 7) · OpenAPI schema at <a href="/openapi.json">/openapi.json</a> · <a href="/">Back to Workbench UI</a></p>
  <div class="ep"><span class="m get">GET</span><code>/health</code> — Liveness probe returning mode &amp; detected hardware profile.</div>
  <div class="ep"><span class="m get">GET</span><code>/status</code> — Detailed runtime telemetry, loaded models, checkpoint SHA-256 digests, sample count, uptime.</div>
  <div class="ep"><span class="m get">GET</span><code>/api/meta</code> — Curated showcase pairs, 8-condition stress perturbations, operational scope metadata.</div>
  <div class="ep"><span class="m post">POST</span><code>/analyze</code> — JSON payload: <code>{pair_id | pair_file | random_sample | t1_b64+t2_b64, perturbation}</code>.</div>
  <div class="ep"><span class="m post">POST</span><code>/predict</code> — REST alias to <code>/analyze</code> accepting either JSON or <code>multipart/form-data</code> (<code>t1</code>, <code>t2</code> files + optional <code>perturbation</code>).</div>
  <div class="ep"><span class="m get">GET</span><code>/api/reviews</code> — Recent entries from the append-only SQLite analyst audit store.</div>
  <div class="ep"><span class="m post">POST</span><code>/api/review</code> — Append analyst review: <code>{pair_id, reviewer, model_verdict, human_action, notes}</code>.</div>
  <div class="ep"><span class="m get">GET</span><code>/api/export</code> — Download complete JSON provenance &amp; audit bundle.</div>
</div>
</body>
</html>"""


def create_app(service: Optional[TerraWatchService] = None):
    """Create and configure the ASGI application (FastAPI primary, Starlette fallback)."""
    svc = service or TerraWatchService()

    try:
        from fastapi import FastAPI, HTTPException  # type: ignore
        from fastapi.middleware.cors import CORSMiddleware  # type: ignore
        from fastapi.responses import FileResponse, JSONResponse  # type: ignore
        from fastapi.staticfiles import StaticFiles  # type: ignore

        framework_name = "fastapi"
        application = FastAPI(
            title="TerraWatch Satellite Change Analysis API",
            version="1.0.0",
            description=(
                "Production REST API & Geospatial Workbench for TerraWatch "
                "(D03 BIT-ResNet18 + C06 RSCaMa + Stage C OpenCV Witness + Stage D Calibrated Mask-First Hybrid Verifier)."
            ),
        )
        application.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
        if APP_DIR.is_dir():
            next_static = APP_DIR / "_next"
            if next_static.is_dir():
                application.mount("/_next", StaticFiles(directory=str(next_static)), name="next_static")
            application.mount("/static", StaticFiles(directory=str(APP_DIR)), name="static")

        def _serve_html(rel_path: str):
            target = APP_DIR / rel_path
            if not target.is_file():
                target = APP_DIR / "index.html"
            if not target.is_file():
                raise HTTPException(status_code=404, detail="Workbench UI not found.")
            return FileResponse(target, media_type="text/html")

        def _serve_text(rel_path: str):
            target = APP_DIR / rel_path
            if not target.is_file():
                raise HTTPException(status_code=404, detail="RSC payload not found.")
            return FileResponse(target, media_type="text/x-component; charset=utf-8")

        @application.get("/", include_in_schema=False)
        def serve_index():
            return _serve_html("index.html")

        @application.get("/index.txt", include_in_schema=False)
        def serve_index_rsc():
            return _serve_text("index.txt")

        @application.get("/analytics", include_in_schema=False)
        @application.get("/analytics/", include_in_schema=False)
        def serve_analytics():
            return _serve_html("analytics/index.html")

        @application.get("/analytics/index.txt", include_in_schema=False)
        def serve_analytics_rsc():
            return _serve_text("analytics/index.txt")

        @application.get("/provenance", include_in_schema=False)
        @application.get("/provenance/", include_in_schema=False)
        def serve_provenance():
            return _serve_html("provenance/index.html")

        @application.get("/provenance/index.txt", include_in_schema=False)
        def serve_provenance_rsc():
            return _serve_text("provenance/index.txt")

        @application.get("/health")
        def health():
            return svc.get_health()

        @application.get("/status")
        def status():
            return svc.get_status(framework_name)

        @application.get("/api/meta")
        def meta():
            return svc.get_meta()

        @application.post("/analyze")
        @application.post("/api/analyze", include_in_schema=False)
        async def analyze(request: Request):
            try:
                body = await request.json()
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object.")
                return svc.handle_analyze_request(body)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc))

        @application.post("/predict")
        async def predict(request: Request):
            ctype = (request.headers.get("content-type") or "").lower()
            try:
                if "multipart/form-data" in ctype:
                    form = await request.form()
                    f1 = form.get("t1")
                    f2 = form.get("t2")
                    pert = str(form.get("perturbation") or "clean")
                    pair_id = str(form.get("pair_id") or "custom/multipart_upload")
                    cap_override = form.get("caption")
                    if f1 is not None and f2 is not None and hasattr(f1, "read") and hasattr(f2, "read"):
                        t1 = bytes_to_rgb256(await f1.read())
                        t2 = bytes_to_rgb256(await f2.read())
                        return svc.analyze_arrays(
                            t1,
                            t2,
                            pair_id=pair_id,
                            perturbation=pert,
                            caption_override=str(cap_override) if cap_override else None,
                        )
                    payload = {k: str(v) for k, v in form.items()}
                    return svc.handle_analyze_request(payload)
                body = await request.json()
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object.")
                return svc.handle_analyze_request(body)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                raise HTTPException(status_code=500, detail=str(exc))

        @application.get("/api/reviews")
        @application.get("/reviews", include_in_schema=False)
        def list_reviews(limit: int = 50):
            return svc.audit.recent(limit=max(1, min(limit, 500)))

        @application.post("/api/review", status_code=201)
        @application.post("/reviews", status_code=201, include_in_schema=False)
        async def create_review(request: Request):
            try:
                data = await request.json()
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object.")
                entry = svc.audit.add(
                    pair_id=str(data.get("pair_id", "unknown")),
                    reviewer=str(data.get("reviewer", "Analyst")),
                    model_verdict=str(data.get("model_verdict", "unknown")),
                    human_action=str(data.get("human_action", "confirm_model")),
                    notes=str(data.get("notes", "")),
                    mode=str(data.get("mode", svc.mode)),
                    perturbation=str(data.get("perturbation", "clean")),
                    claim_id=str(data.get("claim_id", "")),
                    claim_text=str(data.get("claim_text", "")),
                )
                return JSONResponse(status_code=201, content=entry)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))

        @application.get("/api/export")
        def export_bundle():
            return JSONResponse(
                content=svc.get_export_bundle(framework_name),
                headers={"Content-Disposition": 'attachment; filename="terrawatch_audit_bundle.json"'},
            )

        application.state.service = svc
        return application

    except ImportError:
        from starlette.applications import Starlette  # type: ignore
        from starlette.middleware.cors import CORSMiddleware  # type: ignore
        from starlette.responses import FileResponse, HTMLResponse, JSONResponse  # type: ignore
        from starlette.routing import Mount, Route  # type: ignore
        from starlette.staticfiles import StaticFiles  # type: ignore

        framework_name = "starlette-asgi"

        async def _serve_html_starlette(rel_path: str):
            target = APP_DIR / rel_path
            if not target.is_file():
                target = APP_DIR / "index.html"
            if not target.is_file():
                return JSONResponse({"detail": "Workbench UI not found."}, status_code=404)
            return FileResponse(target, media_type="text/html")

        async def _serve_text_starlette(rel_path: str):
            target = APP_DIR / rel_path
            if not target.is_file():
                return JSONResponse({"detail": "RSC payload not found."}, status_code=404)
            return FileResponse(target, media_type="text/x-component; charset=utf-8")

        async def serve_index(_request: Request):
            return await _serve_html_starlette("index.html")

        async def serve_index_rsc(_request: Request):
            return await _serve_text_starlette("index.txt")

        async def serve_analytics(_request: Request):
            return await _serve_html_starlette("analytics/index.html")

        async def serve_analytics_rsc(_request: Request):
            return await _serve_text_starlette("analytics/index.txt")

        async def serve_provenance(_request: Request):
            return await _serve_html_starlette("provenance/index.html")

        async def serve_provenance_rsc(_request: Request):
            return await _serve_text_starlette("provenance/index.txt")

        async def health(_request: Request):
            return JSONResponse(svc.get_health())

        async def status(_request: Request):
            return JSONResponse(svc.get_status(framework_name))

        async def meta(_request: Request):
            return JSONResponse(svc.get_meta())

        async def openapi(_request: Request):
            return JSONResponse(_build_openapi_spec())

        async def docs(_request: Request):
            return HTMLResponse(FALLBACK_DOCS_HTML)

        async def analyze(request: Request):
            try:
                body = await request.json()
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object.")
                return JSONResponse(svc.handle_analyze_request(body))
            except FileNotFoundError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=404)
            except ValueError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=400)
            except Exception as exc:
                return JSONResponse({"detail": str(exc)}, status_code=500)

        async def predict(request: Request):
            ctype = (request.headers.get("content-type") or "").lower()
            try:
                if "multipart/form-data" in ctype:
                    form = await request.form()
                    f1 = form.get("t1")
                    f2 = form.get("t2")
                    pert = str(form.get("perturbation") or "clean")
                    pair_id = str(form.get("pair_id") or "custom/multipart_upload")
                    cap_override = form.get("caption")
                    if f1 is not None and f2 is not None and hasattr(f1, "read") and hasattr(f2, "read"):
                        t1 = bytes_to_rgb256(await f1.read())
                        t2 = bytes_to_rgb256(await f2.read())
                        return JSONResponse(
                            svc.analyze_arrays(
                                t1,
                                t2,
                                pair_id=pair_id,
                                perturbation=pert,
                                caption_override=str(cap_override) if cap_override else None,
                            )
                        )
                    payload = {k: str(v) for k, v in form.items()}
                    return JSONResponse(svc.handle_analyze_request(payload))
                body = await request.json()
                if not isinstance(body, dict):
                    raise ValueError("Request body must be a JSON object.")
                return JSONResponse(svc.handle_analyze_request(body))
            except FileNotFoundError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=404)
            except ValueError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=400)
            except Exception as exc:
                return JSONResponse({"detail": str(exc)}, status_code=500)

        async def list_reviews(request: Request):
            try:
                limit = int(request.query_params.get("limit", "50"))
            except ValueError:
                limit = 50
            return JSONResponse(svc.audit.recent(limit=max(1, min(limit, 500))))

        async def create_review(request: Request):
            try:
                data = await request.json()
                if not isinstance(data, dict):
                    raise ValueError("Expected JSON object.")
                entry = svc.audit.add(
                    pair_id=str(data.get("pair_id", "unknown")),
                    reviewer=str(data.get("reviewer", "Analyst")),
                    model_verdict=str(data.get("model_verdict", "unknown")),
                    human_action=str(data.get("human_action", "confirm_model")),
                    notes=str(data.get("notes", "")),
                    mode=str(data.get("mode", svc.mode)),
                    perturbation=str(data.get("perturbation", "clean")),
                    claim_id=str(data.get("claim_id", "")),
                    claim_text=str(data.get("claim_text", "")),
                )
                return JSONResponse(entry, status_code=201)
            except ValueError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=400)

        async def export_bundle(_request: Request):
            return JSONResponse(
                svc.get_export_bundle(framework_name),
                headers={"Content-Disposition": 'attachment; filename="terrawatch_audit_bundle.json"'},
            )

        routes = [
            Route("/", serve_index, methods=["GET"]),
            Route("/index.txt", serve_index_rsc, methods=["GET"]),
            Route("/analytics", serve_analytics, methods=["GET"]),
            Route("/analytics/", serve_analytics, methods=["GET"]),
            Route("/analytics/index.txt", serve_analytics_rsc, methods=["GET"]),
            Route("/provenance", serve_provenance, methods=["GET"]),
            Route("/provenance/", serve_provenance, methods=["GET"]),
            Route("/provenance/index.txt", serve_provenance_rsc, methods=["GET"]),
            Route("/health", health, methods=["GET"]),
            Route("/status", status, methods=["GET"]),
            Route("/api/meta", meta, methods=["GET"]),
            Route("/openapi.json", openapi, methods=["GET"]),
            Route("/docs", docs, methods=["GET"]),
            Route("/analyze", analyze, methods=["POST"]),
            Route("/api/analyze", analyze, methods=["POST"]),
            Route("/predict", predict, methods=["POST"]),
            Route("/api/reviews", list_reviews, methods=["GET"]),
            Route("/reviews", list_reviews, methods=["GET"]),
            Route("/api/review", create_review, methods=["POST"]),
            Route("/reviews", create_review, methods=["POST"]),
            Route("/api/export", export_bundle, methods=["GET"]),
        ]
        if APP_DIR.is_dir():
            next_static = APP_DIR / "_next"
            if next_static.is_dir():
                routes.append(Mount("/_next", app=StaticFiles(directory=str(next_static)), name="next_static"))
            routes.append(Mount("/static", app=StaticFiles(directory=str(APP_DIR)), name="static"))

        application = Starlette(routes=routes)
        application.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
        application.state.service = svc
        return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("TERRAWATCH_HOST", "0.0.0.0")
    port = int(os.getenv("PORT", os.getenv("TERRAWATCH_PORT", "8000")))
    uvicorn.run("api.main:app", host=host, port=port, reload=False)

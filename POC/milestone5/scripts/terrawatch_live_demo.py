"""TerraWatch Live Interactive GPU Demo Workbench (Milestones 4 & 5).

Runs real-time end-to-end inference on an NVIDIA GPU (RTX 4060 / T4) using:
  - Stage A: Frozen D03_bit_lr3e4 (BIT-ResNet18) change detector (~8 ms P50)
  - Stage B: Frozen C06_rscama_frozen_clip (RSCaMa + exact Triton fused scan) (~23 ms P50)
  - Stage C: Parameter-free OpenCV VisualEvidenceInspector (crops, PMR, rectilinearity, Lab)
  - Stage D: Val-locked M5 Calibrated Mask-First Hybrid Verifier + SQLite Human Audit Log

Supports:
  1. 8 curated iconic held-out LEVIR-MCI Test cases (Accept, Reject Hallucination, Defer, Mixed)
  2. Random unseen held-out LEVIR-MCI Test pair sampling across all 1,858 Test pairs
  3. Custom T1 / T2 satellite image upload (drag-and-drop / file picker)
  4. Live Milestone 5 stress perturbations (blur, downscale, noise, haze, shift, darkening)
  5. Optional post-prediction Ground-Truth mask & reference caption reveal (zero leakage)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import sqlite3
import sys
import threading
import time
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageFilter


SHOWCASE_PAIRS = [
    {"file": "test_000032.png", "tag": "Accept + Defer", "title": "Building in Woods (Accepted + Out-of-Ontology Defer)"},
    {"file": "test_000789.png", "tag": "Accept Road", "title": "Road Construction on Bareland"},
    {"file": "test_000175.png", "tag": "Caught Hallucination", "title": "Missed-Change Hallucination Rejected by Mask"},
    {"file": "test_000381.png", "tag": "Ontology Defer", "title": "Villa Accepted, 'Woods' Deterministically Deferred"},
    {"file": "test_000389.png", "tag": "Exact-Count Defer", "title": "Numeric Count ('Two Houses') Safely Deferred"},
    {"file": "test_000013.png", "tag": "Unchanged", "title": "Zero-Change Scene Cleanly Accepted"},
    {"file": "test_000050.png", "tag": "Small (<1%)", "title": "Small Localized Corner Building Change"},
    {"file": "test_000123.png", "tag": "Multi-Claim", "title": "Compound Road + Houses Scene"},
]

PERTURBATIONS = [
    {"id": "clean", "label": "Clean (No Perturbation)"},
    {"id": "blur_r1.0", "label": "Optical Blur (r=1.0)"},
    {"id": "blur_r2.0", "label": "Heavy Defocus Blur (r=2.0)"},
    {"id": "downscale_0.5x", "label": "0.5x Spatial Downscale"},
    {"id": "noise_sigma15", "label": "Sensor Noise (sigma=15)"},
    {"id": "brightness_0.75x", "label": "T2 Darkening (0.75x)"},
    {"id": "shift_4px", "label": "T2 Misregistration (4px Shift)"},
    {"id": "cloud_haze_15pct", "label": "Localized Cloud Haze (15%)"},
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


def b64_to_rgb256(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.Resampling.BILINEAR)
    return np.array(im, dtype=np.uint8)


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
        a = np.array(Image.fromarray(a).resize((w // 2, h // 2), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR))
        b = np.array(Image.fromarray(b).resize((w // 2, h // 2), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR))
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
    """0=bg (dark slate), 1=road (cyan), 2=building (coral red)."""
    out = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    out[:, :] = [15, 29, 38]
    out[mask == 1] = [56, 189, 248]   # road = sky cyan
    out[mask == 2] = [248, 113, 113]  # building = coral red
    return out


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


def decode_levir_label(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    out = np.zeros_like(arr, dtype=np.uint8)
    out[(arr >= 64) & (arr < 192)] = 1   # road (128)
    out[arr >= 192] = 2                   # building (255)
    return out


def compute_mask_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    res: Dict[str, float] = {}
    ious = []
    for cls, name in [(1, "road_iou"), (2, "bldg_iou")]:
        inter = int(((pred == cls) & (gt == cls)).sum())
        union = int(((pred == cls) | (gt == cls)).sum())
        if union > 0:
            val = inter / union
            res[name] = round(val * 100.0, 2)
            ious.append(val)
        else:
            res[name] = None  # type: ignore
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
    def __init__(self, db_path: Path):
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db_path)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS demo_reviews ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts TEXT NOT NULL, "
                "pair_id TEXT NOT NULL, "
                "reviewer TEXT NOT NULL, "
                "model_verdict TEXT NOT NULL, "
                "human_action TEXT NOT NULL, "
                "notes TEXT NOT NULL)"
            )

    def add(self, pair_id: str, reviewer: str, model_verdict: str, human_action: str, notes: str) -> dict:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            cur = conn.execute(
                "INSERT INTO demo_reviews(ts, pair_id, reviewer, model_verdict, human_action, notes) VALUES (?,?,?,?,?,?)",
                (ts, pair_id, reviewer.strip()[:80], model_verdict, human_action, notes.strip()[:500]),
            )
            rid = cur.lastrowid
        return {"id": rid, "ts": ts, "pair_id": pair_id, "reviewer": reviewer.strip(), "model_verdict": model_verdict, "human_action": human_action, "notes": notes.strip()}

    def recent(self, limit: int = 20) -> List[dict]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(
                "SELECT id, ts, pair_id, reviewer, model_verdict, human_action, notes FROM demo_reviews ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": r[0], "ts": r[1], "pair_id": r[2], "reviewer": r[3], "model_verdict": r[4], "human_action": r[5], "notes": r[6]}
            for r in rows
        ]


class TerraWatchEngine:
    def __init__(
        self,
        repo_root: Path,
        det_ckpt: Path,
        cap_ckpt: Path,
        bit_src: Path,
        rscama_src: Path,
        levir_root: Path,
        device: str = "cuda",
    ):
        import torch
        from src.models.detector_architectures import build_model
        from scripts.train_captioner_full import build_rscama_components
        from src.evidence.visual_inspector import VisualEvidenceInspector
        from src.inference.verification_pipeline import (
            candidate_box_and_components,
            compute_contextual_bbox,
            compute_disagreement_triggers,
            mask_only_decision,
        )
        from src.models.claims import extract_claims, to_contract
        from POC.milestone5.scripts.run_terrawatch_inference import route_mask_first_hybrid

        self.torch = torch
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.gpu_name = torch.cuda.get_device_name(0) if self.device == "cuda" else "CPU"
        self.lock = threading.Lock()
        self.levir_root = levir_root

        self.inspector = VisualEvidenceInspector(min_crop_size=24)
        self.candidate_box_and_components = candidate_box_and_components
        self.compute_contextual_bbox = compute_contextual_bbox
        self.compute_disagreement_triggers = compute_disagreement_triggers
        self.mask_only_decision = mask_only_decision
        self.extract_claims = extract_claims
        self.to_contract = to_contract
        self.route_mask_first_hybrid = route_mask_first_hybrid

        print(f"[Engine] Loading D03 detector from {det_ckpt} on {self.device}...", flush=True)
        self.det_sha = sha256_file(det_ckpt)
        self.det_model, _, _, _ = build_model("bit_resnet18", self.device, str(bit_src), None)
        self.det_model.load_state_dict(torch.load(det_ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
        self.det_model.to(self.device).eval()

        print(f"[Engine] Loading C06 RSCaMa captioner from {cap_ckpt} on {self.device}...", flush=True)
        self.cap_sha = sha256_file(cap_ckpt)
        c_state = torch.load(cap_ckpt, map_location="cpu", weights_only=False)
        self.vocab = c_state["vocab"]
        self.inv_vocab = {int(v): w for w, v in self.vocab.items()}
        self.skip_toks = {self.vocab[w] for w in ("<START>", "<END>", "<NULL>") if w in self.vocab}
        self.cap_models, self.cap_proc, self.kernel_mode = build_rscama_components(rscama_src, self.vocab, self.device)
        for m, k in zip(self.cap_models, ["encoder_dict", "encoder_trans_dict", "decoder_dict"]):
            m.load_state_dict(c_state[k], strict=True)
            m.to(self.device).eval()

        # Index held-out LEVIR-MCI Test split + captions
        self.test_a_dir = levir_root / "images/test/A"
        self.test_b_dir = levir_root / "images/test/B"
        self.test_l_dir = levir_root / "images/test/label"
        self.test_files = sorted(p.name for p in self.test_a_dir.glob("*.png")) if self.test_a_dir.is_dir() else []
        self.gt_captions: Dict[str, List[str]] = {}
        cap_json = levir_root / "LevirCCcaptions.json"
        if cap_json.is_file():
            raw_caps = json.loads(cap_json.read_text(encoding="utf-8"))
            for item in raw_caps.get("images", []):
                if item.get("split") == "test":
                    self.gt_captions[item["filename"]] = [s["raw"].strip() for s in item.get("sentences", [])]

        # Warm up both CUDA models (compiles Triton scan kernel once at boot)
        print("[Engine] Running CUDA + Triton warmup pass...", flush=True)
        dummy = np.zeros((256, 256, 3), dtype=np.uint8)
        self.analyze_arrays(dummy, dummy, pair_id="warmup", perturbation="clean")
        vram_mb = (torch.cuda.memory_allocated() / (1024 ** 2)) if self.device == "cuda" else 0.0
        print(f"[Engine] READY on {self.gpu_name} | kernel={self.kernel_mode} | resident VRAM={vram_mb:.0f} MB | test_pairs={len(self.test_files)}", flush=True)

    def _sync(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def analyze_test_file(self, filename: str, perturbation: str = "clean") -> dict:
        p1 = self.test_a_dir / filename
        p2 = self.test_b_dir / filename
        if not p1.is_file() or not p2.is_file():
            raise FileNotFoundError(f"Unknown test pair: {filename}")
        t1 = np.array(Image.open(p1).convert("RGB"), dtype=np.uint8)
        t2 = np.array(Image.open(p2).convert("RGB"), dtype=np.uint8)
        gt_path = self.test_l_dir / filename
        gt_mask = decode_levir_label(gt_path) if gt_path.is_file() else None
        gt_caps = self.gt_captions.get(filename, [])
        return self.analyze_arrays(t1, t2, pair_id=f"levir_mci/test/{filename[:-4]}", perturbation=perturbation, gt_mask=gt_mask, gt_captions=gt_caps, source_file=filename)

    def analyze_arrays(
        self,
        t1_clean: np.ndarray,
        t2_clean: np.ndarray,
        pair_id: str,
        perturbation: str = "clean",
        gt_mask: Optional[np.ndarray] = None,
        gt_captions: Optional[List[str]] = None,
        source_file: Optional[str] = None,
    ) -> dict:
        t1_rgb, t2_rgb = apply_perturbation(t1_clean, t2_clean, perturbation)
        torch = self.torch

        with self.lock:
            # Stage A: BIT-ResNet18
            self._sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                x1 = torch.from_numpy(t1_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(self.device) / 127.5 - 1.0
                x2 = torch.from_numpy(t2_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(self.device) / 127.5 - 1.0
                logits = self.det_model(x1, x2)
                pred_mask = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            self._sync()
            det_ms = (time.perf_counter() - t0) * 1000.0

            # Stage B: RSCaMa + Triton Fused Scan
            self._sync()
            t1_start = time.perf_counter()
            with torch.inference_mode():
                im1 = self.cap_proc(Image.fromarray(t1_rgb)).unsqueeze(0).to(self.device)
                im2 = self.cap_proc(Image.fromarray(t2_rgb)).unsqueeze(0).to(self.device)
                f1, f2 = self.cap_models[0](im1, im2)
                toks = self.cap_models[2].sample(self.cap_models[1](f1, f2), k=1)
                if hasattr(toks, "tolist"):
                    toks = toks.tolist()
                while toks and isinstance(toks[0], list):
                    toks = toks[0]
                caption = " ".join(self.inv_vocab[int(tk)] for tk in toks if int(tk) not in self.skip_toks).strip()
            self._sync()
            cap_ms = (time.perf_counter() - t1_start) * 1000.0

        # Stage C & D: Claim Decomposition + OpenCV Witness + Calibrated Mask-First Hybrid
        t2_start = time.perf_counter()
        parsed = [(c, self.to_contract(c)) for c in self.extract_claims(caption, pair_id=pair_id, run_id="live_demo")]
        if not parsed:
            fb = {
                "pair_id": pair_id,
                "claim_id": f"{pair_id}:c0",
                "source_span": caption or "the two scenes seem identical",
                "claim": {"object": "scene", "action": "no_change", "location": None, "quantity": None, "quantity_unit": None},
                "parser": {"quantity_kind": None, "quantity_text": None, "hedged": False, "negated": True, "version": "fallback"},
            }
            parsed = [(fb, fb)]

        claims_out = []
        first_box = None
        for ci, (c_raw, contract) in enumerate(parsed):
            bbox, localized, mask_summary = self.candidate_box_and_components(pred_mask, c_raw, min_component_px=16)
            padded_bbox, _ = self.compute_contextual_bbox(bbox, t1_rgb.shape[:2], padding_fraction=0.25, min_size=32)
            if first_box is None:
                first_box = padded_bbox
            x0, y0, x1, y1 = padded_bbox
            c1 = t1_rgb[y0:y1, x0:x1].copy()
            c2 = t2_rgb[y0:y1, x0:x1].copy()
            wit_dict = self.inspector.inspect_crop_pair(
                c1, c2,
                claimed_object=c_raw["claim"]["object"] or "building",
                claimed_action=c_raw["claim"]["action"] or "added",
            )
            triggers = self.compute_disagreement_triggers(c_raw, localized, mask_summary, wit_dict, mask_alarm_px=50)
            forced_reasons = []
            if wit_dict.get("visible_change") is None:
                forced_reasons.append("insufficient_visual_evidence")
            if c_raw.get("parser", {}).get("quantity_kind") == "exact":
                forced_reasons.append("exact_count_without_independent_instance_evidence")
            dec_mask = self.mask_only_decision(c_raw, localized, mask_summary, alarm_px=50)
            decision = self.route_mask_first_hybrid(c_raw, dec_mask, mask_summary, triggers, forced_reasons, vlm_probs=None)

            claims_out.append({
                "claim_id": f"{pair_id}:c{ci}",
                "source_span": contract["source_span"],
                "object": contract["claim"].get("object"),
                "action": contract["claim"].get("action"),
                "location": contract["claim"].get("location"),
                "quantity": contract["claim"].get("quantity"),
                "bbox": padded_bbox,
                "mask_only_decision": dec_mask,
                "decision": decision,
                "triggers": triggers,
                "mask_summary": mask_summary,
                "witness": {
                    "visible_change": wit_dict.get("visible_change"),
                    "quality_flags": wit_dict.get("quality_flags", []),
                    "pmr": round(float(wit_dict.get("peak_to_mean_ratio", 0.0) or 0.0), 2),
                    "lab_delta": round(float(wit_dict.get("mean_lab_delta", 0.0) or 0.0), 2),
                    "rectilinearity": round(float(wit_dict.get("rectilinearity_score", 0.0) or 0.0), 3),
                },
                "crop_t1_b64": img_to_b64(c1),
                "crop_t2_b64": img_to_b64(c2),
            })

        hyb_ms = (time.perf_counter() - t2_start) * 1000.0
        total_ms = det_ms + cap_ms + hyb_ms

        road_px = int((pred_mask == 1).sum())
        bldg_px = int((pred_mask == 2).sum())
        tot_px = int(pred_mask.size)
        accepted_spans = list(dict.fromkeys(c["source_span"] for c in claims_out if c["decision"]["outcome"] == "accept"))
        outcomes = [c["decision"]["outcome"] for c in claims_out]
        if "reject" in outcomes:
            overall = "reject"
        elif "defer" in outcomes:
            overall = "defer"
        else:
            overall = "accept"

        gt_payload = None
        if gt_mask is not None:
            gt_payload = {
                "mask_b64": img_to_b64(colorize_mask(gt_mask)),
                "overlay_b64": img_to_b64(blend_overlay(t2_clean, gt_mask)),
                "metrics": compute_mask_metrics(pred_mask, gt_mask),
                "reference_captions": gt_captions or [],
            }

        return {
            "pair_id": pair_id,
            "source_file": source_file,
            "perturbation": perturbation,
            "generated_caption": caption,
            "verified_description": "; ".join(accepted_spans) if accepted_spans else "Human review required — no claim automatically confirmed.",
            "overall_outcome": overall,
            "telemetry": {
                "gpu": self.gpu_name,
                "kernel_mode": self.kernel_mode,
                "det_ms": round(det_ms, 2),
                "cap_ms": round(cap_ms, 2),
                "hyb_ms": round(hyb_ms, 2),
                "total_ms": round(total_ms, 2),
                "road_px": road_px,
                "bldg_px": bldg_px,
                "changed_pct": round(((road_px + bldg_px) / tot_px) * 100.0, 2),
                "det_sha12": self.det_sha[:12],
                "cap_sha12": self.cap_sha[:12],
            },
            "images": {
                "t1_b64": img_to_b64(t1_rgb),
                "t2_b64": img_to_b64(t2_rgb),
                "mask_b64": img_to_b64(colorize_mask(pred_mask)),
                "overlay_b64": img_to_b64(blend_overlay(t2_rgb, pred_mask, first_box)),
            },
            "claims": claims_out,
            "ground_truth": gt_payload,
        }


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>TerraWatch Live GPU Workbench — IIT Madras Group 7</title>
<style>
  :root {
    --bg:#09151d; --panel:#10232f; --panel2:#152c3b; --border:#213d4f;
    --ink:#e8f1f5; --muted:#8aa4b3; --teal:#22a3ad; --lime:#d9ed85;
    --green:#22c55e; --red:#ef4444; --amber:#f59e0b; --cyan:#38bdf8;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:'Segoe UI',system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--ink); }
  header {
    background:linear-gradient(90deg,#0c1f29 0%,#123140 100%);
    border-bottom:1px solid var(--border); padding:14px 24px;
    display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px;
  }
  .brand h1 { margin:0; font-size:21px; letter-spacing:0.3px; display:flex; align-items:center; gap:10px; }
  .brand h1 span.accent { color:var(--lime); }
  .brand .sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .badges { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  .badge {
    font-size:11.5px; padding:4px 10px; border-radius:999px;
    background:#0d2c36; border:1px solid #245768; color:var(--lime); font-weight:600;
  }
  .badge.live::before { content:"● "; color:var(--green); }
  .wrap { max-width:1440px; margin:0 auto; padding:18px 22px 44px; }
  .controls {
    background:var(--panel); border:1px solid var(--border); border-radius:12px;
    padding:14px 16px; margin-bottom:16px; display:flex; flex-direction:column; gap:12px;
  }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  .lbl { font-size:11.5px; text-transform:uppercase; letter-spacing:0.7px; color:var(--muted); font-weight:700; margin-right:4px; }
  button, select {
    background:var(--panel2); color:var(--ink); border:1px solid var(--border);
    border-radius:8px; padding:7px 12px; font-size:12.5px; cursor:pointer; transition:all .15s;
  }
  button:hover { border-color:var(--teal); background:#19384a; }
  button.primary { background:var(--teal); color:#05141a; border-color:var(--teal); font-weight:700; }
  button.primary:hover { background:#2cc0cc; }
  button.preset.active { border-color:var(--lime); background:#1b3b42; color:var(--lime); font-weight:600; }
  .tag-mini { font-size:10px; opacity:.8; margin-left:4px; padding:1px 5px; border-radius:4px; background:rgba(0,0,0,.3); }
  .telemetry {
    display:grid; grid-template-columns:repeat(auto-fit,minmax(148px,1fr)); gap:10px; margin-bottom:16px;
  }
  .kpi {
    background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px 13px;
  }
  .kpi .k { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.5px; }
  .kpi .v { font-size:20px; font-weight:700; margin-top:3px; color:var(--lime); }
  .kpi .s { font-size:11px; color:var(--muted); margin-top:2px; }
  .main-grid { display:grid; grid-template-columns:1.25fr 1fr; gap:16px; align-items:start; }
  @media (max-width:1050px) { .main-grid { grid-template-columns:1fr; } }
  .card {
    background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:15px; margin-bottom:16px;
  }
  .card h2 {
    margin:0 0 10px; font-size:14.5px; color:var(--lime); display:flex; align-items:center; justify-content:space-between;
  }
  .compare-box {
    position:relative; width:100%; max-width:440px; aspect-ratio:1/1; margin:0 auto;
    border-radius:10px; overflow:hidden; border:1px solid var(--border); background:#000; user-select:none;
  }
  .compare-box img { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; image-rendering:auto; }
  .compare-after { clip-path:inset(0 0 0 50%); }
  .compare-line { position:absolute; top:0; bottom:0; left:50%; width:2px; background:var(--lime); pointer-events:none; box-shadow:0 0 8px #000; }
  .compare-tag { position:absolute; top:8px; padding:3px 8px; border-radius:6px; font-size:11px; font-weight:700; background:rgba(9,21,29,.82); }
  .compare-tag.l { left:8px; color:var(--cyan); }
  .compare-tag.r { right:8px; color:var(--lime); }
  .slider-row { max-width:440px; margin:10px auto 0; display:flex; align-items:center; gap:10px; font-size:12px; color:var(--muted); }
  .slider-row input[type=range] { flex:1; accent-color:var(--lime); }
  .strip { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-top:14px; }
  .strip figure { margin:0; text-align:center; }
  .strip img { width:100%; aspect-ratio:1/1; object-fit:cover; border-radius:8px; border:1px solid var(--border); }
  .strip figcaption { font-size:11px; color:var(--muted); margin-top:4px; }
  .legend { display:flex; gap:14px; font-size:11.5px; color:var(--muted); margin-top:8px; justify-content:center; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; vertical-align:middle; }
  .cap-box {
    background:#0c1c26; border-left:3px solid var(--teal); padding:10px 12px; border-radius:6px; margin-bottom:10px;
  }
  .cap-box .clbl { font-size:10.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.6px; }
  .cap-box .ctxt { font-size:15px; font-weight:600; margin-top:3px; color:#fff; }
  .claim-card {
    background:#0d1e28; border:1px solid var(--border); border-radius:10px; padding:11px 12px; margin-bottom:10px;
  }
  .claim-top { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:6px; }
  .pill {
    font-size:11px; font-weight:800; padding:3px 9px; border-radius:999px; text-transform:uppercase; letter-spacing:.5px;
  }
  .pill.accept { background:rgba(34,197,94,.18); color:#4ade80; border:1px solid rgba(34,197,94,.45); }
  .pill.reject { background:rgba(239,68,68,.18); color:#f87171; border:1px solid rgba(239,68,68,.45); }
  .pill.defer  { background:rgba(245,158,11,.18); color:#fbbf24; border:1px solid rgba(245,158,11,.45); }
  .meta-line { font-size:11.5px; color:var(--muted); margin:4px 0; font-family:Consolas,monospace; }
  .prob-bars { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:7px; }
  .pbar { background:#08131a; border-radius:5px; padding:4px 6px; font-size:10.5px; }
  .pbar .fill { height:4px; border-radius:3px; margin-top:3px; }
  .crops { display:flex; gap:8px; margin-top:8px; align-items:center; }
  .crops img { width:72px; height:72px; border-radius:6px; border:1px solid var(--border); object-fit:cover; }
  .upload-panel {
    display:none; background:#0c1c26; border:1px dashed var(--teal); border-radius:10px;
    padding:12px; margin-top:4px; gap:12px; flex-wrap:wrap; align-items:center;
  }
  .upload-panel.open { display:flex; }
  .gt-box { display:none; margin-top:10px; padding-top:10px; border-top:1px solid var(--border); }
  .gt-box.open { display:block; }
  .review-form { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
  .review-form input, .review-form select {
    background:#0c1c26; color:var(--ink); border:1px solid var(--border); border-radius:7px; padding:7px 9px; font-size:12px;
  }
  .audit-list { margin-top:10px; max-height:170px; overflow:auto; font-size:11.5px; }
  .audit-item { padding:6px 8px; border-bottom:1px solid #173040; display:flex; justify-content:space-between; gap:8px; }
  #spinner { display:none; font-size:12px; color:var(--lime); font-weight:600; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1><span class="accent">TerraWatch</span> Live GPU Workbench</h1>
    <div class="sub">IIT Madras BS DSAI Lab (BSDA4001) • Group 7 • Frozen D03 BIT-ResNet18 + C06 RSCaMa (Triton) + M5 Calibrated Mask-First Hybrid Verifier</div>
  </div>
  <div class="badges">
    <span class="badge live" id="gpuBadge">Connecting to RTX 4060...</span>
    <span class="badge" id="shaBadge">SHA-256 Verified</span>
  </div>
</header>

<div class="wrap">
  <div class="controls">
    <div class="row" id="presetRow">
      <span class="lbl">Held-Out Test Showcase:</span>
    </div>
    <div class="row">
      <span class="lbl">Actions:</span>
      <button class="primary" onclick="runRandom()">🎲 Random Held-Out Test Pair (1,858)</button>
      <button onclick="toggleUpload()">📤 Upload Custom T1 / T2</button>
      <span class="lbl" style="margin-left:10px;">Live M5 Stress Perturbation:</span>
      <select id="pertSelect" onchange="rerunCurrent()"></select>
      <span id="spinner">⏳ Running live GPU inference...</span>
    </div>
    <div class="upload-panel" id="uploadPanel">
      <div><label class="lbl">T1 (Before):</label><input type="file" id="fileT1" accept="image/*" /></div>
      <div><label class="lbl">T2 (After):</label><input type="file" id="fileT2" accept="image/*" /></div>
      <button class="primary" onclick="runCustomUpload()">▶ Run Live Inference on Uploaded Pair</button>
    </div>
  </div>

  <div class="telemetry">
    <div class="kpi"><div class="k">Stage A · D03 BIT</div><div class="v" id="kDet">—</div><div class="s">Change Detection (CUDA)</div></div>
    <div class="kpi"><div class="k">Stage B · C06 RSCaMa</div><div class="v" id="kCap">—</div><div class="s" id="kKernel">Triton Fused Scan</div></div>
    <div class="kpi"><div class="k">Stage C+D · Hybrid</div><div class="v" id="kHyb">—</div><div class="s">Witness + Mask-First Gate</div></div>
    <div class="kpi"><div class="k">Total Pipeline</div><div class="v" id="kTot">—</div><div class="s">End-to-End Wall Time</div></div>
    <div class="kpi"><div class="k">Detected Change</div><div class="v" id="kArea">—</div><div class="s" id="kPx">Bldg / Road px</div></div>
    <div class="kpi"><div class="k">System Verdict</div><div class="v" id="kVerd">—</div><div class="s" id="kPair">Pair ID</div></div>
  </div>

  <div class="main-grid">
    <div>
      <div class="card">
        <h2>
          <span>Interactive Bitemporal Inspector (Drag Slider)</span>
          <label style="font-size:11.5px;color:var(--muted);font-weight:500;cursor:pointer;">
            <input type="checkbox" id="chkOverlay" checked onchange="updateCompareRight()" /> Show D03 Change Mask Overlay
          </label>
        </h2>
        <div class="compare-box">
          <img id="cmpLeft" alt="T1 Before" />
          <img id="cmpRight" class="compare-after" alt="T2 After" />
          <div class="compare-line" id="cmpLine"></div>
          <span class="compare-tag l">T1 (Before)</span>
          <span class="compare-tag r" id="cmpRightTag">T2 + D03 Mask</span>
        </div>
        <div class="slider-row">
          <span>T1</span>
          <input type="range" id="wipeSlider" min="0" max="100" value="50" oninput="setWipe(this.value)" />
          <span>T2</span>
        </div>
        <div class="legend">
          <span><span class="dot" style="background:#f87171;"></span>Building Change (Class 2)</span>
          <span><span class="dot" style="background:#38bdf8;"></span>Road Change (Class 1)</span>
          <span><span class="dot" style="background:#d9ed85;"></span>Stage C Candidate Box</span>
        </div>
        <div class="strip">
          <figure><img id="imgT1" /><figcaption>T1 (Before)</figcaption></figure>
          <figure><img id="imgT2" /><figcaption>T2 (After)</figcaption></figure>
          <figure><img id="imgOverlay" /><figcaption>T2 + D03 Overlay</figcaption></figure>
          <figure><img id="imgMask" /><figcaption>3-Class Mask</figcaption></figure>
        </div>
      </div>

      <div class="card" id="gtCard" style="display:none;">
        <h2>
          <span>Held-Out Ground Truth Verification (Post-Prediction Only)</span>
          <button onclick="toggleGT()" id="gtBtn">👁 Reveal Ground Truth</button>
        </h2>
        <div class="gt-box" id="gtBox">
          <div class="strip" style="grid-template-columns:1fr 1fr 1.6fr;align-items:start;">
            <figure><img id="gtMaskImg" /><figcaption>Official LEVIR-MCI GT Mask</figcaption></figure>
            <figure><img id="gtOverImg" /><figcaption>T2 + Official GT Overlay</figcaption></figure>
            <div style="font-size:12px;">
              <div style="color:var(--lime);font-weight:700;margin-bottom:4px;">Live Pair Metrics vs GT:</div>
              <div id="gtMetrics" class="meta-line"></div>
              <div style="color:var(--lime);font-weight:700;margin:8px 0 4px;">5 Human Reference Captions:</div>
              <ul id="gtCaps" style="margin:0;padding-left:16px;color:var(--ink);line-height:1.45;"></ul>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <h2><span>Stage B Caption &amp; Stage D Verified Output</span></h2>
        <div class="cap-box">
          <div class="clbl">Generated RSCaMa Caption (C06 Frozen-CLIP)</div>
          <div class="ctxt" id="genCap">—</div>
        </div>
        <div class="cap-box" style="border-left-color:var(--lime);">
          <div class="clbl">M5 Calibrated Mask-First Hybrid Verified Description</div>
          <div class="ctxt" id="verDesc">—</div>
        </div>
      </div>

      <div class="card">
        <h2><span>Atomic Claim Verification &amp; Stage C Visual Witness</span><span id="claimCount" style="font-size:12px;color:var(--muted);"></span></h2>
        <div id="claimsContainer"></div>
      </div>

      <div class="card">
        <h2><span>Human-in-the-Loop Analyst Override (Append-Only SQLite Log)</span></h2>
        <div class="review-form">
          <input id="revName" placeholder="Reviewer (e.g. SSSM / TA)" value="Shoaib (SSSM)" style="width:150px;" />
          <select id="revAction">
            <option value="confirm_model">Confirm Model Verdict</option>
            <option value="override_accept">Override → Accept</option>
            <option value="override_reject">Override → Reject</option>
            <option value="flag_review">Flag for Escalation</option>
          </select>
          <input id="revNotes" placeholder="Optional analyst note..." style="flex:1;min-width:160px;" />
          <button class="primary" onclick="submitReview()">Save Audit Entry</button>
        </div>
        <div class="audit-list" id="auditList"></div>
      </div>
    </div>
  </div>
</div>

<script>
let LAST_REQ = {pair_file: "test_000032.png"};
let LAST_DATA = null;

async function init() {
  const meta = await (await fetch('/api/meta')).json();
  document.getElementById('gpuBadge').textContent = `LIVE · ${meta.gpu} · ${meta.kernel_mode}`;
  document.getElementById('shaBadge').textContent = `D03 ${meta.det_sha12} · C06 ${meta.cap_sha12}`;

  const pr = document.getElementById('presetRow');
  meta.showcase.forEach((s, idx) => {
    const b = document.createElement('button');
    b.className = 'preset' + (idx === 0 ? ' active' : '');
    b.dataset.file = s.file;
    b.title = s.title;
    b.innerHTML = `${s.file.replace('.png','')} <span class="tag-mini">${s.tag}</span>`;
    b.onclick = () => {
      document.querySelectorAll('button.preset').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      LAST_REQ = {pair_file: s.file};
      runAnalyze();
    };
    pr.appendChild(b);
  });

  const sel = document.getElementById('pertSelect');
  meta.perturbations.forEach(p => {
    const opt = document.createElement('option');
    opt.value = p.id; opt.textContent = p.label;
    sel.appendChild(opt);
  });

  await loadReviews();
  await runAnalyze();
}

function setWipe(val) {
  document.getElementById('cmpRight').style.clipPath = `inset(0 0 0 ${val}%)`;
  document.getElementById('cmpLine').style.left = `${val}%`;
}

function updateCompareRight() {
  if (!LAST_DATA) return;
  const ov = document.getElementById('chkOverlay').checked;
  document.getElementById('cmpRight').src = ov ? LAST_DATA.images.overlay_b64 : LAST_DATA.images.t2_b64;
  document.getElementById('cmpRightTag').textContent = ov ? 'T2 + D03 Mask' : 'T2 (After)';
}

function toggleUpload() {
  document.getElementById('uploadPanel').classList.toggle('open');
}

function toggleGT() {
  const box = document.getElementById('gtBox');
  const open = box.classList.toggle('open');
  document.getElementById('gtBtn').textContent = open ? '🙈 Hide Ground Truth' : '👁 Reveal Ground Truth';
}

function runRandom() {
  document.querySelectorAll('button.preset').forEach(x => x.classList.remove('active'));
  LAST_REQ = {random_test: true};
  runAnalyze();
}

function rerunCurrent() {
  if (LAST_REQ.random_test && LAST_DATA && LAST_DATA.source_file) {
    LAST_REQ = {pair_file: LAST_DATA.source_file};
  }
  runAnalyze();
}

function fileToB64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}

async function runCustomUpload() {
  const f1 = document.getElementById('fileT1').files[0];
  const f2 = document.getElementById('fileT2').files[0];
  if (!f1 || !f2) { alert('Please select both T1 (Before) and T2 (After) images.'); return; }
  const [b1, b2] = await Promise.all([fileToB64(f1), fileToB64(f2)]);
  document.querySelectorAll('button.preset').forEach(x => x.classList.remove('active'));
  LAST_REQ = {t1_b64: b1, t2_b64: b2, pair_id: `custom/${f1.name}_vs_${f2.name}`};
  runAnalyze();
}

async function runAnalyze() {
  const sp = document.getElementById('spinner');
  sp.style.display = 'inline';
  try {
    const payload = {...LAST_REQ, perturbation: document.getElementById('pertSelect').value};
    const resp = await fetch('/api/analyze', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
    });
    const data = await resp.json();
    if (!resp.ok) { alert(data.error || 'Inference error'); return; }
    LAST_DATA = data;
    renderResult(data);
  } finally {
    sp.style.display = 'none';
  }
}

function renderResult(d) {
  document.getElementById('kDet').textContent = `${d.telemetry.det_ms} ms`;
  document.getElementById('kCap').textContent = `${d.telemetry.cap_ms} ms`;
  document.getElementById('kKernel').textContent = d.telemetry.kernel_mode;
  document.getElementById('kHyb').textContent = `${d.telemetry.hyb_ms} ms`;
  document.getElementById('kTot').textContent = `${d.telemetry.total_ms} ms`;
  document.getElementById('kArea').textContent = `${d.telemetry.changed_pct}%`;
  document.getElementById('kPx').textContent = `Bldg ${d.telemetry.bldg_px} px · Road ${d.telemetry.road_px} px`;
  const kv = document.getElementById('kVerd');
  kv.textContent = d.overall_outcome.toUpperCase();
  kv.style.color = d.overall_outcome === 'accept' ? '#4ade80' : (d.overall_outcome === 'reject' ? '#f87171' : '#fbbf24');
  document.getElementById('kPair').textContent = `${d.pair_id} (${d.perturbation})`;

  document.getElementById('cmpLeft').src = d.images.t1_b64;
  updateCompareRight();
  document.getElementById('imgT1').src = d.images.t1_b64;
  document.getElementById('imgT2').src = d.images.t2_b64;
  document.getElementById('imgOverlay').src = d.images.overlay_b64;
  document.getElementById('imgMask').src = d.images.mask_b64;

  document.getElementById('genCap').textContent = `"${d.generated_caption}"`;
  document.getElementById('verDesc').textContent = d.verified_description;

  const cc = document.getElementById('claimsContainer');
  cc.innerHTML = '';
  document.getElementById('claimCount').textContent = `${d.claims.length} atomic claim(s)`;
  d.claims.forEach((c, i) => {
    const out = c.decision.outcome;
    const p = c.decision.probabilities || {};
    const div = document.createElement('div');
    div.className = 'claim-card';
    div.innerHTML = `
      <div class="claim-top">
        <strong>Claim ${i+1}: "${c.source_span}"</strong>
        <span class="pill ${out}">${out}</span>
      </div>
      <div class="meta-line">
        obj=<b>${c.object}</b> · act=<b>${c.action}</b>${c.location ? ` · loc=${c.location}` : ''}${c.quantity ? ` · qty=${c.quantity}` : ''} · route=<b>${c.decision.route_reason}</b>
      </div>
      <div class="meta-line">
        mask_only=${c.mask_only_decision} · class_px=${c.mask_summary.class_change_pixels ?? 0} · any_px=${c.mask_summary.any_change_pixels ?? 0} · vlm_escalated=${c.decision.vlm_triggered}
      </div>
      <div class="meta-line">
        Stage C Witness: visible=${c.witness.visible_change} · PMR=${c.witness.pmr} · ΔLab=${c.witness.lab_delta} · rect=${c.witness.rectilinearity} · flags=[${(c.witness.quality_flags||[]).join(', ')}]
      </div>
      <div class="prob-bars">
        <div class="pbar">P(Accept): ${(100*(p.accept||0)).toFixed(1)}%<div class="fill" style="width:${100*(p.accept||0)}%;background:#22c55e;"></div></div>
        <div class="pbar">P(Defer): ${(100*(p.defer||0)).toFixed(1)}%<div class="fill" style="width:${100*(p.defer||0)}%;background:#f59e0b;"></div></div>
        <div class="pbar">P(Reject): ${(100*(p.reject||0)).toFixed(1)}%<div class="fill" style="width:${100*(p.reject||0)}%;background:#ef4444;"></div></div>
      </div>
      <div class="crops">
        <img src="${c.crop_t1_b64}" title="Stage C Crop T1" />
        <img src="${c.crop_t2_b64}" title="Stage C Crop T2" />
        <div class="meta-line">Stage C contextual crops (T1 vs T2)<br/>bbox=[${c.bbox.join(', ')}]<br/>triggers=[${(c.triggers||[]).join(', ') || 'none'}]</div>
      </div>
    `;
    cc.appendChild(div);
  });

  const gtCard = document.getElementById('gtCard');
  const gtBox = document.getElementById('gtBox');
  gtBox.classList.remove('open');
  document.getElementById('gtBtn').textContent = '👁 Reveal Ground Truth';
  if (d.ground_truth) {
    gtCard.style.display = 'block';
    document.getElementById('gtMaskImg').src = d.ground_truth.mask_b64;
    document.getElementById('gtOverImg').src = d.ground_truth.overlay_b64;
    const m = d.ground_truth.metrics;
    document.getElementById('gtMetrics').innerHTML =
      `Change mIoU: <b>${m.change_miou}%</b> · Binary F1: <b>${m.binary_f1}%</b><br/>` +
      `Road IoU: ${m.road_iou ?? 'n/a'}% · Bldg IoU: ${m.bldg_iou ?? 'n/a'}%<br/>` +
      `GT Pixels: Bldg ${m.gt_bldg_px} px · Road ${m.gt_road_px} px`;
    const ul = document.getElementById('gtCaps');
    ul.innerHTML = '';
    (d.ground_truth.reference_captions || []).forEach(rc => {
      const li = document.createElement('li'); li.textContent = rc; ul.appendChild(li);
    });
  } else {
    gtCard.style.display = 'none';
  }
}

async function submitReview() {
  if (!LAST_DATA) return;
  const payload = {
    pair_id: LAST_DATA.pair_id,
    reviewer: document.getElementById('revName').value || 'Analyst',
    model_verdict: LAST_DATA.overall_outcome,
    human_action: document.getElementById('revAction').value,
    notes: document.getElementById('revNotes').value || '',
  };
  await fetch('/api/review', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  document.getElementById('revNotes').value = '';
  await loadReviews();
}

async function loadReviews() {
  const rows = await (await fetch('/api/reviews')).json();
  const box = document.getElementById('auditList');
  if (!rows.length) { box.innerHTML = '<div class="meta-line">No analyst overrides recorded yet.</div>'; return; }
  box.innerHTML = rows.map(r =>
    `<div class="audit-item"><span><b>${r.reviewer}</b> · <code>${r.pair_id}</code> · model=${r.model_verdict} → <b>${r.human_action}</b>${r.notes ? ' — ' + r.notes : ''}</span><span style="color:var(--muted);">${r.ts}</span></div>`
  ).join('');
}

init();
</script>
</body>
</html>
"""


def make_demo_server(engine: TerraWatchEngine, store: AuditStore, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, mime: str):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: Any):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/" or path == "/index.html":
                self._send(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/api/meta":
                self._json(200, {
                    "gpu": engine.gpu_name,
                    "kernel_mode": engine.kernel_mode,
                    "det_sha12": engine.det_sha[:12],
                    "cap_sha12": engine.cap_sha[:12],
                    "test_pair_count": len(engine.test_files),
                    "showcase": SHOWCASE_PAIRS,
                    "perturbations": PERTURBATIONS,
                })
            elif path == "/api/reviews":
                self._json(200, store.recent(25))
            elif path == "/health":
                self._json(200, {"status": "ok", "gpu": engine.gpu_name, "kernel_mode": engine.kernel_mode})
            else:
                self._json(404, {"error": "Not found"})

        def do_POST(self):
            path = urlsplit(self.path).path
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 20 * 1024 * 1024:
                    raise ValueError("Payload size out of bounds (max 20 MB)")
                data = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._json(400, {"error": f"Invalid JSON request: {exc}"})
                return

            if path == "/api/analyze":
                try:
                    pert = str(data.get("perturbation", "clean"))
                    if data.get("random_test"):
                        if not engine.test_files:
                            raise ValueError("No LEVIR-MCI test pairs found on server")
                        fname = random.choice(engine.test_files)
                        res = engine.analyze_test_file(fname, perturbation=pert)
                    elif data.get("pair_file"):
                        res = engine.analyze_test_file(Path(str(data["pair_file"])).name, perturbation=pert)
                    elif data.get("t1_b64") and data.get("t2_b64"):
                        t1 = b64_to_rgb256(str(data["t1_b64"]))
                        t2 = b64_to_rgb256(str(data["t2_b64"]))
                        res = engine.analyze_arrays(t1, t2, pair_id=str(data.get("pair_id", "custom_upload")), perturbation=pert)
                    else:
                        raise ValueError("Specify pair_file, random_test=true, or t1_b64 + t2_b64")
                    self._json(200, res)
                except Exception as exc:
                    self._json(500, {"error": str(exc)})
            elif path == "/api/review":
                try:
                    ev = store.add(
                        pair_id=str(data.get("pair_id", "unknown")),
                        reviewer=str(data.get("reviewer", "Analyst")),
                        model_verdict=str(data.get("model_verdict", "unknown")),
                        human_action=str(data.get("human_action", "confirm_model")),
                        notes=str(data.get("notes", "")),
                    )
                    self._json(201, ev)
                except Exception as exc:
                    self._json(400, {"error": str(exc)})
            else:
                self._json(404, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description="TerraWatch Live Interactive GPU Demo Workbench")
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--det-ckpt", type=Path, required=True)
    ap.add_argument("--cap-ckpt", type=Path, required=True)
    ap.add_argument("--bit-src", type=Path, required=True)
    ap.add_argument("--rscama-src", type=Path, required=True)
    ap.add_argument("--levir-root", type=Path, required=True)
    ap.add_argument("--tf439-site", type=Path, default=None)
    ap.add_argument("--db", type=Path, default=Path("demo_audit.sqlite3"))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.tf439_site and args.tf439_site.is_dir():
        sys.path.insert(0, str(args.tf439_site))
    sys.path.insert(0, str(args.repo_root))

    engine = TerraWatchEngine(
        repo_root=args.repo_root,
        det_ckpt=args.det_ckpt,
        cap_ckpt=args.cap_ckpt,
        bit_src=args.bit_src,
        rscama_src=args.rscama_src,
        levir_root=args.levir_root,
        device=args.device,
    )
    store = AuditStore(args.db)
    srv = make_demo_server(engine, store, args.host, args.port)
    print(f"TERRAWATCH_LIVE_DEMO_READY: http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()

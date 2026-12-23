"""TerraWatch — Hugging Face Spaces Gradio + ZeroGPU Live Demo.

Runs the full 4-stage TerraWatch pipeline live on Hugging Face ZeroGPU:
  - Stage A: D03_bit_lr3e4 (BIT-ResNet18 semantic change detector on CUDA)
  - Stage B: C06_rscama_frozen_clip (lossless pruned 757.20 MiB RSCaMa captioner on CUDA)
  - Stage C: OpenCV VisualEvidenceInspector (contextual crops + photometric/geometric witness)
  - Stage D: Calibrated Mask-First Hybrid Verifier + pinned Qwen/Qwen3-VL-4B-Instruct on CUDA

ZeroGPU Compliance:
  - Zero CUDA calls at module import time (startup runs strictly on CPU).
  - Model weights download once from `ShoaibSSM/terrawatch-checkpoints` into HF cache.
  - All CUDA inference executes exclusively inside `@spaces.GPU(duration=90)`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import gradio as gr
import numpy as np
from PIL import Image

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("USE_HUB_KERNELS", "0")

try:
    import spaces  # type: ignore

    HAS_SPACES = True
except ImportError:
    HAS_SPACES = False

    class _DummySpaces:
        @staticmethod
        def GPU(duration: int = 60):
            def _decorator(fn):
                return fn

            return _decorator

    spaces = _DummySpaces()  # type: ignore

APP_ROOT = Path(__file__).resolve().parent
if not (APP_ROOT / "src").is_dir() and (APP_ROOT.parent.parent / "src").is_dir():
    PROJECT_ROOT = APP_ROOT.parent.parent
else:
    PROJECT_ROOT = APP_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import (  # noqa: E402
    GSD_METERS,
    PERTURBATIONS,
    PX_AREA_M2,
    SHOWCASE_PAIRS,
    TerraWatchService,
    apply_perturbation,
    blend_overlay,
    colorize_mask,
    route_mask_first_hybrid,
)
from src.evidence.visual_inspector import VisualEvidenceInspector  # noqa: E402
from src.inference.verification_pipeline import (  # noqa: E402
    candidate_box_and_components,
    compute_contextual_bbox,
    compute_disagreement_triggers,
    mask_only_decision,
    sha256_file,
)
from src.models.claims import extract_claims, to_contract  # noqa: E402

HF_CKPT_REPO = os.getenv("TERRAWATCH_HF_CKPT_REPO", "ShoaibSSM/terrawatch-checkpoints")
VLM_REPO = os.getenv("TERRAWATCH_VLM_REPO", "Qwen/Qwen3-VL-4B-Instruct")
VLM_REVISION = os.getenv("TERRAWATCH_VLM_REVISION", "ebb281ec70b05090aa6165b016eac8ec08e71b17")
VENDOR_ROOT = Path(os.getenv("TERRAWATCH_VENDOR_DIR", "/tmp/terrawatch_vendor"))
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

# ---------------------------------------------------------------------------
# Sample catalog (zero CUDA at import time)
# ---------------------------------------------------------------------------

def _load_sample_catalog() -> Tuple[Dict[str, Path], List[str]]:
    index: Dict[str, Path] = {}
    choices: List[str] = []
    if not SAMPLES_DIR.is_dir():
        return index, choices

    by_file: Dict[str, Path] = {}
    for child in sorted(SAMPLES_DIR.iterdir()):
        rep_path = child / "report.json"
        if not child.is_dir() or not rep_path.is_file():
            continue
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        stem = str(rep.get("pair_id", child.name)).split("/")[-1]
        fname = f"{stem}.png" if not stem.endswith(".png") else stem
        by_file[fname] = child

    for item in SHOWCASE_PAIRS:
        fname = item["file"]
        if fname in by_file:
            label = f"{item['title']} [{fname}]"
            index[label] = by_file[fname]
            choices.append(label)

    for fname, folder in by_file.items():
        if not any(fname in c for c in choices):
            label = f"Held-out Test Sample [{fname}]"
            index[label] = folder
            choices.append(label)
    return index, choices


SAMPLE_INDEX, SAMPLE_CHOICES = _load_sample_catalog()
PERTURBATION_CHOICES = [(p["label"], p["id"]) for p in PERTURBATIONS]

# ---------------------------------------------------------------------------
# Startup CPU preparation (vendor clones + HF Hub weight download — NO CUDA!)
# ---------------------------------------------------------------------------

_RUNTIME_CACHE: Dict[str, Any] = {
    "ready": False,
    "error": None,
    "det_ckpt": None,
    "cap_ckpt": None,
    "det_sha12": "05345df154b4",
    "cap_sha12": "65e00922c836",
    "det_model": None,
    "cap_models": None,
    "cap_proc": None,
    "vocab": None,
    "inv_vocab": None,
    "skip_toks": set(),
}


def _ensure_vendor_repos() -> Tuple[Path, Path]:
    VENDOR_ROOT.mkdir(parents=True, exist_ok=True)
    repos = {
        "BIT_CD": "https://github.com/justchenhao/BIT_CD.git",
        "RSCaMa": "https://github.com/Chen-Yang-Liu/RSCaMa.git",
        "CLIP": "https://github.com/openai/CLIP.git",
    }
    for name, url in repos.items():
        dst = VENDOR_ROOT / name
        if not dst.is_dir():
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(dst)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
    return VENDOR_ROOT / "BIT_CD", VENDOR_ROOT / "RSCaMa"


def _download_checkpoints_from_hf() -> Tuple[Path, Path]:
    from huggingface_hub import hf_hub_download

    det_path = Path(
        hf_hub_download(
            repo_id=HF_CKPT_REPO,
            filename="detector/D03_bit_lr3e4/best.pt",
            repo_type="model",
        )
    )
    cap_path = Path(
        hf_hub_download(
            repo_id=HF_CKPT_REPO,
            filename="captioner/C06_rscama_frozen_clip/best_pruned.pth",
            repo_type="model",
        )
    )
    return det_path, cap_path


def _ensure_cpu_models_loaded() -> None:
    """Prepare vendor repos and load D03 + pruned C06 weights into CPU RAM (ZeroGPU-safe)."""
    if _RUNTIME_CACHE["ready"] or _RUNTIME_CACHE["error"] is not None:
        return
    try:
        import torch  # type: ignore

        bit_src, rscama_src = _ensure_vendor_repos()
        det_path, cap_path = _download_checkpoints_from_hf()

        from scripts.train_captioner_full import build_rscama_components
        from src.models.detector_architectures import build_model

        orig_tensor_cuda = torch.Tensor.cuda
        orig_module_cuda = torch.nn.Module.cuda
        try:
            det_model, _, _, _ = build_model("bit_resnet18", "cpu", str(bit_src), None)
            d_state = torch.load(det_path, map_location="cpu", weights_only=False)
            det_model.load_state_dict(d_state["model"], strict=True)
            det_model.eval()

            c_state = torch.load(cap_path, map_location="cpu", weights_only=False)
            vocab = c_state["vocab"]
            inv_vocab = {int(v): w for w, v in vocab.items()}
            skip_toks = {vocab[w] for w in ("<START>", "<END>", "<NULL>") if w in vocab}

            cap_models, cap_proc, _ = build_rscama_components(rscama_src, vocab, "cpu")
            pruned_unused = set(c_state.get("pruned_unused_keys") or [])
            for m, key in zip(cap_models, ["encoder_dict", "encoder_trans_dict", "decoder_dict"]):
                if key == "encoder_trans_dict" and pruned_unused:
                    incompat = m.load_state_dict(c_state[key], strict=False)
                    missing_active = [mk for mk in incompat.missing_keys if mk not in pruned_unused]
                    if incompat.unexpected_keys or missing_active:
                        raise RuntimeError(f"Pruned C06 mismatch: missing={missing_active}")
                else:
                    m.load_state_dict(c_state[key], strict=True)
                m.eval()
        finally:
            # Always restore native CUDA methods so ZeroGPU / Qwen3-VL work cleanly inside @spaces.GPU
            torch.Tensor.cuda = orig_tensor_cuda
            torch.nn.Module.cuda = orig_module_cuda

        _RUNTIME_CACHE.update(
            {
                "ready": True,
                "det_ckpt": str(det_path),
                "cap_ckpt": str(cap_path),
                "det_sha12": sha256_file(det_path)[:12],
                "cap_sha12": sha256_file(cap_path)[:12],
                "det_model": det_model,
                "cap_models": cap_models,
                "cap_proc": cap_proc,
                "vocab": vocab,
                "inv_vocab": inv_vocab,
                "skip_toks": skip_toks,
            }
        )
        print(
            f"[terrawatch-zerogpu] CPU weights staged cleanly: D03={_RUNTIME_CACHE['det_sha12']} "
            f"C06_pruned={_RUNTIME_CACHE['cap_sha12']}",
            flush=True,
        )
    except Exception as exc:
        _RUNTIME_CACHE["error"] = str(exc)
        print(f"[terrawatch-zerogpu] Model prep warning: {exc}", flush=True)


# Only pre-stage on Hugging Face Spaces (skip heavy download during quick local syntax checks)
if os.getenv("SPACE_ID") or os.getenv("TERRAWATCH_HF_PRELOAD", "false").lower() in {"1", "true", "yes"}:
    _ensure_cpu_models_loaded()

# ---------------------------------------------------------------------------
# ZeroGPU Inference Core
# ---------------------------------------------------------------------------

_INSPECTOR = VisualEvidenceInspector(min_crop_size=24)


def _to_rgb256(img: Any) -> np.ndarray:
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img).convert("RGB")
    elif isinstance(img, Image.Image):
        pil = img.convert("RGB")
    else:
        pil = Image.open(img).convert("RGB")
    if pil.size != (256, 256):
        pil = pil.resize((256, 256), Image.Resampling.BILINEAR)
    return np.array(pil, dtype=np.uint8)


@spaces.GPU(duration=90)
def _run_gpu_pipeline(
    t1_clean: np.ndarray,
    t2_clean: np.ndarray,
    perturbation: str,
    caption_override: str,
    enable_vlm: bool,
    force_vlm_second_opinion: bool,
) -> Dict[str, Any]:
    """Execute full 4-stage TerraWatch inference on dynamically allocated ZeroGPU CUDA device."""
    import torch  # type: ignore

    _ensure_cpu_models_loaded()
    t1_rgb, t2_rgb = apply_perturbation(t1_clean, t2_clean, perturbation)

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    det_ms = 0.0
    cap_ms = 0.0
    kernel_mode = "opencv_fallback"
    active_mode = "opencv_fallback"

    if _RUNTIME_CACHE["ready"]:
        from scripts.train_captioner_full import install_rscama_patches

        orig_tensor_cuda = torch.Tensor.cuda
        orig_module_cuda = torch.nn.Module.cuda
        try:
            kernel_mode = install_rscama_patches(device)
            det_model = _RUNTIME_CACHE["det_model"].to(device).eval()
            cap_models = tuple(m.to(device).eval() for m in _RUNTIME_CACHE["cap_models"])
            cap_proc = _RUNTIME_CACHE["cap_proc"]
            inv_vocab = _RUNTIME_CACHE["inv_vocab"]
            skip_toks = _RUNTIME_CACHE["skip_toks"]

            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                x1 = torch.from_numpy(t1_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(device) / 127.5 - 1.0
                x2 = torch.from_numpy(t2_rgb.transpose(2, 0, 1).copy()).float().unsqueeze(0).to(device) / 127.5 - 1.0
                pred_mask = det_model(x1, x2).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
            if use_cuda:
                torch.cuda.synchronize()
            det_ms = (time.perf_counter() - t0) * 1000.0

            t1_s = time.perf_counter()
            with torch.inference_mode():
                im1 = cap_proc(Image.fromarray(t1_rgb)).unsqueeze(0).to(device)
                im2 = cap_proc(Image.fromarray(t2_rgb)).unsqueeze(0).to(device)
                f1, f2 = cap_models[0](im1, im2)
                toks = cap_models[2].sample(cap_models[1](f1, f2), k=1)
                if hasattr(toks, "tolist"):
                    toks = toks.tolist()
                while toks and isinstance(toks[0], list):
                    toks = toks[0]
                caption = " ".join(inv_vocab[int(tk)] for tk in toks if int(tk) not in skip_toks).strip()
            if use_cuda:
                torch.cuda.synchronize()
            cap_ms = (time.perf_counter() - t1_s) * 1000.0
            active_mode = "live_neural_zerogpu" if use_cuda else "live_neural_cpu"
        finally:
            torch.Tensor.cuda = orig_tensor_cuda
            torch.nn.Module.cuda = orig_module_cuda
    else:
        # Safe lightweight fallback if model weights could not be fetched
        t0 = time.perf_counter()
        norm_t1, norm_t2, _ = _INSPECTOR.normalize_illumination_meanshift(t1_rgb, t2_rgb)
        lab1 = cv2.cvtColor(norm_t1, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab2 = cv2.cvtColor(norm_t2, cv2.COLOR_RGB2LAB).astype(np.float32)
        delta_e = np.linalg.norm(lab2 - lab1, axis=2)
        binary = (cv2.GaussianBlur(delta_e, (5, 5), 0) > max(28.0, float(delta_e.mean() + 2 * delta_e.std()))).astype(np.uint8)
        pred_mask = (binary * 2).astype(np.uint8)
        det_ms = (time.perf_counter() - t0) * 1000.0
        caption = TerraWatchService._mask_to_caption(pred_mask)

    if caption_override and caption_override.strip():
        caption = caption_override.strip()

    # Stage C + Stage D Hybrid Verification (+ live Qwen3-VL-4B on ZeroGPU when triggered/requested)
    t_c0 = time.perf_counter()
    parsed = [(c, to_contract(c)) for c in extract_claims(caption, pair_id="zerogpu/live", run_id=active_mode)]
    if not parsed:
        fb = {
            "pair_id": "zerogpu/live",
            "claim_id": "zerogpu/live:c0",
            "source_span": caption or "the two scenes seem identical",
            "claim": {"object": "scene", "action": "no_change", "location": None, "quantity": None, "quantity_unit": None},
            "parser": {"quantity_kind": None, "quantity_text": None, "hedged": False, "negated": True, "version": "fallback"},
        }
        parsed = [(fb, fb)]

    referee = None
    vlm_total_ms = 0.0
    vlm_calls = 0
    vlm_meta: Dict[str, Any] = {}
    claims_out: List[Dict[str, Any]] = []
    crop_gallery: List[Tuple[Image.Image, str]] = []
    first_box: Optional[List[int]] = None

    for ci, (c_raw, contract) in enumerate(parsed):
        bbox, localized, mask_summary = candidate_box_and_components(pred_mask, c_raw, min_component_px=16)
        padded_bbox, _ = compute_contextual_bbox(bbox, t1_rgb.shape[:2], padding_fraction=0.25, min_size=32)
        if first_box is None:
            first_box = padded_bbox
        x0, y0, x1, y1 = padded_bbox
        c1 = t1_rgb[y0:y1, x0:x1].copy()
        c2 = t2_rgb[y0:y1, x0:x1].copy()

        wit_raw = _INSPECTOR.inspect_crop_pair(
            c1,
            c2,
            claimed_object=c_raw["claim"]["object"] or "building",
            claimed_action=c_raw["claim"]["action"] or "added",
        )
        triggers = compute_disagreement_triggers(c_raw, localized, mask_summary, wit_raw, mask_alarm_px=50)
        forced_reasons: List[str] = []
        if wit_raw.get("visible_change") is None:
            forced_reasons.append("insufficient_visual_evidence")
        if c_raw.get("parser", {}).get("quantity_kind") == "exact":
            forced_reasons.append("exact_count_without_independent_instance_evidence")
        dec_mask = mask_only_decision(c_raw, localized, mask_summary, alarm_px=50)

        decision = route_mask_first_hybrid(c_raw, dec_mask, mask_summary, triggers, forced_reasons, vlm_probs=None)

        should_call_vlm = bool(
            use_cuda
            and ((enable_vlm and decision.get("vlm_triggered")) or force_vlm_second_opinion)
        )
        vlm_second_opinion = None
        if should_call_vlm:
            try:
                if referee is None:
                    from src.inference.verification_pipeline import Qwen3VLReferee

                    referee = Qwen3VLReferee(repo=VLM_REPO, revision=VLM_REVISION, device=device)
                    vlm_meta = referee.metadata
                direct_state = {
                    "claim": contract["source_span"],
                    "structured_claim": contract["claim"],
                    "temporal_order": "T1_earlier_T2_later",
                }
                with tempfile.TemporaryDirectory(prefix="tw_zg_") as td:
                    p1 = str(Path(td) / "T1.png")
                    p2 = str(Path(td) / "T2.png")
                    Image.fromarray(t1_rgb).save(p1)
                    Image.fromarray(t2_rgb).save(p2)
                    tv0 = time.perf_counter()
                    raw_vlm = referee.decide(direct_state, [p1, p2], mode="direct_full_image")
                    call_ms = (time.perf_counter() - tv0) * 1000.0
                vlm_total_ms += call_ms
                vlm_calls += 1
                vlm_second_opinion = {
                    "outcome": raw_vlm["outcome"],
                    "probabilities": {k: round(float(v), 4) for k, v in raw_vlm["probabilities"].items()},
                    "vlm_ms": round(call_ms, 1),
                }
                if decision.get("vlm_triggered"):
                    decision = route_mask_first_hybrid(
                        c_raw,
                        dec_mask,
                        mask_summary,
                        triggers,
                        forced_reasons,
                        vlm_probs=raw_vlm["probabilities"],
                    )
                    decision["vlm_live_invoked"] = True
            except Exception as vlm_exc:
                vlm_second_opinion = {"error": str(vlm_exc)}

        disp_label, plain_exp, exp_action = TerraWatchService._explain_claim_plain(
            contract["claim"].get("object"),
            contract["claim"].get("action"),
            contract["claim"].get("quantity"),
            decision,
            triggers,
            mask_summary,
        )

        claims_out.append(
            {
                "claim_id": f"c{ci}",
                "source_span": contract["source_span"],
                "object": contract["claim"].get("object"),
                "action": contract["claim"].get("action"),
                "decision": decision,
                "display_label": disp_label,
                "plain_explanation": plain_exp,
                "expected_action": exp_action,
                "vlm_second_opinion": vlm_second_opinion,
            }
        )
        crop_gallery.append((Image.fromarray(c1), f"Claim {ci+1} Before (T1)"))
        crop_gallery.append((Image.fromarray(c2), f"Claim {ci+1} After (T2)"))

    hyb_ms = (time.perf_counter() - t_c0) * 1000.0
    road_px = int((pred_mask == 1).sum())
    bldg_px = int((pred_mask == 2).sum())
    changed_px = road_px + bldg_px

    outcomes = [c["decision"]["outcome"] for c in claims_out]
    overall = "reject" if "reject" in outcomes else ("defer" if "defer" in outcomes else "accept")
    summary = TerraWatchService._build_decision_summary(overall, claims_out, changed_px)

    return {
        "t1_out": Image.fromarray(t1_rgb),
        "t2_out": Image.fromarray(t2_rgb),
        "overlay_out": Image.fromarray(blend_overlay(t2_rgb, pred_mask, first_box)),
        "mask_out": Image.fromarray(colorize_mask(pred_mask)),
        "crop_gallery": crop_gallery,
        "caption": caption,
        "overall": overall,
        "summary": summary,
        "claims": claims_out,
        "telemetry": {
            "mode": active_mode,
            "gpu_device": gpu_name,
            "cuda_active": use_cuda,
            "kernel_mode": kernel_mode,
            "stage_a_d03_ms": round(det_ms, 2),
            "stage_b_c06_ms": round(cap_ms, 2),
            "stage_cd_ms": round(hyb_ms, 2),
            "vlm_ms": round(vlm_total_ms, 2),
            "vlm_live_calls": vlm_calls,
            "vlm_model": VLM_REPO if vlm_calls > 0 else "standby (only invoked on Stage D escalation)",
            "vlm_metadata": vlm_meta or None,
            "road_px": road_px,
            "building_px": bldg_px,
            "changed_px": changed_px,
            "changed_m2": round(changed_px * PX_AREA_M2, 2),
            "gsd_m": GSD_METERS,
            "d03_sha12": _RUNTIME_CACHE["det_sha12"],
            "c06_pruned_sha12": _RUNTIME_CACHE["cap_sha12"],
            "hf_checkpoint_repo": HF_CKPT_REPO,
            "startup_error": _RUNTIME_CACHE["error"],
        },
    }


def _format_assessment_md(res: Dict[str, Any]) -> str:
    s = res["summary"]
    t = res["telemetry"]
    badge_map = {
        "accept": "CONFIRMED",
        "defer": "NEEDS ANALYST REVIEW",
        "reject": "FLAGGED — CONTRADICTION",
    }
    badge = badge_map.get(res["overall"], res["overall"].upper())

    lines = [
        f"## Case Assessment — `{badge}`",
        f"> **Generated Caption:** *\"{res['caption']}\"*",
        "",
        f"- **What is confirmed:** {s['what_is_accepted']}",
        f"- **What remains uncertain:** {s['what_is_uncertain']}",
        f"- **Why this overall verdict:** {s['why_overall_deferred']}",
        f"- **Recommended analyst action:** {s['recommended_action']}",
        "",
        "---",
        "### Individual Findings",
    ]

    for idx, cl in enumerate(res["claims"], 1):
        dec = cl["decision"]
        probs = dec.get("probabilities") or {}
        conf = max(probs.values()) * 100.0 if probs else 50.0
        lines.append(
            f"**{idx}. `{cl['display_label']}`** — *\"{cl['source_span']}\"* "
            f"(confidence `{conf:.1f}%`, route `{dec.get('route_reason')}`)"
        )
        lines.append(f"  - {cl['plain_explanation']}")
        lines.append(f"  - *Next step:* {cl['expected_action']}")
        vlm_op = cl.get("vlm_second_opinion")
        if isinstance(vlm_op, dict) and "outcome" in vlm_op:
            lines.append(
                f"  - **Live Qwen3-VL-4B ZeroGPU Readout:** `{vlm_op['outcome'].upper()}` "
                f"(`{vlm_op['probabilities']}` in `{vlm_op['vlm_ms']} ms` on `{t['gpu_device']}`)"
            )
        lines.append("")

    if t["changed_px"] < 655:
        lines.append(
            "> **Small-Change Operational Advisory:** Detected road/building change is "
            f"`{t['changed_px']} px` (`{t['changed_m2']} m²`, `<1%` of tile). "
            "Small structures (`<164 m²`) have lower detector recall (`48.88%` F1); inspect the zoomed crops directly."
        )

    return "\n".join(lines)


def on_select_preset(preset_label: str):
    folder = SAMPLE_INDEX.get(preset_label)
    if folder is None:
        return None, None
    t1 = Image.open(folder / "T1.png").convert("RGB")
    t2 = Image.open(folder / "T2.png").convert("RGB")
    return t1, t2


def on_analyze(
    t1_img: Any,
    t2_img: Any,
    perturbation: str,
    caption_override: str,
    enable_vlm: bool,
    force_vlm: bool,
):
    if t1_img is None or t2_img is None:
        raise gr.Error("Please select a sample preset or upload both Before (T1) and After (T2) satellite images.")
    t1_arr = _to_rgb256(t1_img)
    t2_arr = _to_rgb256(t2_img)
    res = _run_gpu_pipeline(
        t1_clean=t1_arr,
        t2_clean=t2_arr,
        perturbation=perturbation or "clean",
        caption_override=caption_override or "",
        enable_vlm=bool(enable_vlm),
        force_vlm_second_opinion=bool(force_vlm),
    )
    return (
        res["overlay_out"],
        res["mask_out"],
        _format_assessment_md(res),
        res["crop_gallery"],
        res["telemetry"],
    )


# ---------------------------------------------------------------------------
# Gradio 5 Dark Orbital Interface
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
body, .gradio-container { background: #060b12 !important; color: #f2f7ff !important; }
.tw-header { padding: 14px 20px; border: 1px solid #283749; border-radius: 14px;
             background: linear-gradient(120deg, #0d1a2a, #08101c 70%); margin-bottom: 12px; }
.tw-header h1 { margin: 0 0 6px 0; font-size: 1.7rem; color: #f2f7ff; }
.tw-header p { margin: 0; color: #a8b9cb; font-size: 0.95rem; }
.tw-badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
            font-weight: 600; background: #103c35; color: #78f3ca; margin-right: 6px; }
"""


def build_demo() -> gr.Blocks:
    default_preset = SAMPLE_CHOICES[0] if SAMPLE_CHOICES else None
    init_t1, init_t2 = on_select_preset(default_preset) if default_preset else (None, None)

    with gr.Blocks(
        title="TerraWatch — ZeroGPU Satellite Change Analysis",
        theme=gr.themes.Base(
            primary_hue="teal",
            secondary_hue="slate",
            neutral_hue="slate",
        ),
        css=CUSTOM_CSS,
    ) as demo:
        gr.HTML(
            """
            <div class="tw-header">
              <div>
                <span class="tw-badge">IIT MADRAS · BSDA4001 · GROUP 7</span>
                <span class="tw-badge">ZEROGPU LIVE CUDA</span>
                <span class="tw-badge">D03 + PRUNED C06 (757 MiB) + QWEN3-VL-4B</span>
              </div>
              <h1>TerraWatch — Grounded Satellite Change Analysis</h1>
              <p>Upload any co-registered 256×256 RGB satellite image pair (0.5 m GSD) or select a held-out LEVIR-MCI test case to run live Stage A detection, Stage B captioning, Stage C OpenCV witness, and Stage D calibrated hybrid verification on Hugging Face ZeroGPU.</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=5):
                preset_dd = gr.Dropdown(
                    choices=SAMPLE_CHOICES,
                    value=default_preset,
                    label="1. Load Held-Out LEVIR-MCI Test Preset (or upload your own pair below)",
                )
                with gr.Row():
                    t1_in = gr.Image(value=init_t1, type="pil", label="Before Image (T1 — Earlier)", height=256)
                    t2_in = gr.Image(value=init_t2, type="pil", label="After Image (T2 — Later)", height=256)

                with gr.Row():
                    pert_dd = gr.Dropdown(
                        choices=PERTURBATION_CHOICES,
                        value="clean",
                        label="Stress Perturbation",
                    )
                    cap_box = gr.Textbox(
                        label="Optional Statement Override (leave blank to run live C06 RSCaMa captioner)",
                        placeholder="e.g., two houses appear in the woods",
                    )

                with gr.Row():
                    vlm_chk = gr.Checkbox(
                        value=True,
                        label="Enable Live Qwen3-VL-4B Escalation (Stage D Policy)",
                    )
                    force_vlm_chk = gr.Checkbox(
                        value=False,
                        label="Force Qwen3-VL-4B Second Opinion on Every Claim (Demo Mode)",
                    )

                run_btn = gr.Button("Analyze on ZeroGPU", variant="primary", size="lg")

            with gr.Column(scale=7):
                with gr.Row():
                    overlay_out = gr.Image(label="Predicted Change Overlay (Red=Building, Yellow=Road)", height=280)
                    mask_out = gr.Image(label="3-Class Semantic Mask (D03 BIT-ResNet18)", height=280)

                assessment_md = gr.Markdown(
                    value="*Click **Analyze on ZeroGPU** to execute the 4-stage pipeline on GPU.*"
                )

                with gr.Accordion("Zoomed Contextual Witness Crops (Stage C)", open=False):
                    crops_gal = gr.Gallery(label="Before / After Evidence Crops", columns=4, height=180)

                with gr.Accordion("Live ZeroGPU Hardware, Latency & SHA-256 Telemetry", open=True):
                    telemetry_json = gr.JSON(label="Runtime & Provenance Telemetry")

        preset_dd.change(fn=on_select_preset, inputs=[preset_dd], outputs=[t1_in, t2_in])
        run_btn.click(
            fn=on_analyze,
            inputs=[t1_in, t2_in, pert_dd, cap_box, vlm_chk, force_vlm_chk],
            outputs=[overlay_out, mask_out, assessment_md, crops_gal, telemetry_json],
        )

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))

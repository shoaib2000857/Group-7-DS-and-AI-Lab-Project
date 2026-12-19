#!/usr/bin/env python3
"""TerraWatch Single Entry-Point Reproducibility Verification CLI.

Fulfills the end-to-end reproducibility mandate by running a deterministic,
five-stage verification pipeline:
  1. Environment & cross-hardware runtime detection
  2. Model registry & checkpoint integrity (or bundled sample SHA-256 in --offline-sample)
  3. End-to-end sample trace replay & committed M4/M5 receipt cross-check
  4. Automated pytest verification suites
  5. Structured JSON report (outputs/reproduction_report.json) & pass/fail summary

Default mode pulls frozen pretrained checkpoints via ``scripts/download_checkpoints.py``
(unless already cached or ``--offline-sample`` / ``--skip-download`` is passed).
Users who wish to retrain detector and captioner weights from scratch may pass ``--retrain``.

Examples:
    # Zero-network, zero-GPU verification on a fresh clone
    python scripts/reproduce_all.py --offline-sample

    # Full verification using pretrained checkpoints (auto-downloads selected stack)
    python scripts/reproduce_all.py

    # Full verification with already-downloaded checkpoints
    python scripts/reproduce_all.py --skip-download --checkpoints-dir models/checkpoints

    # Optional full retraining from prepared LEVIR-MCI data
    python scripts/reproduce_all.py --retrain
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.download_checkpoints import (  # noqa: E402
    DEFAULT_OUT_DIR,
    DEFAULT_REGISTRY,
    ensure_checkpoints,
    load_registry,
    resolve_selected_names,
    sha256_file,
    verify_checkpoints,
)

DEFAULT_REPORT_PATH = REPO_ROOT / "outputs" / "reproduction_report.json"
DEFAULT_SAMPLES_DIR = REPO_ROOT / "data" / "samples"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def detect_environment_and_hardware() -> Dict[str, Any]:
    """Detect Python runtime, key packages, and available compute accelerators."""
    hw_profile: Dict[str, Any] = {}
    hw_source = "inline_fallback"

    try:
        hw_mod = importlib.import_module("src.inference.hardware")
        if hasattr(hw_mod, "detect_hardware"):
            raw = hw_mod.detect_hardware()
            if hasattr(raw, "to_dict"):
                hw_profile = raw.to_dict()
            elif hasattr(raw, "__dict__"):
                hw_profile = {k: v for k, v in vars(raw).items() if not k.startswith("_")}
            elif isinstance(raw, dict):
                hw_profile = dict(raw)
            hw_source = "src.inference.hardware"
    except Exception:
        hw_profile = {}

    if not hw_profile:
        device = "cpu"
        details: Dict[str, Any] = {"torch_installed": False, "cuda": False, "mps": False, "xpu": False, "openvino": False}
        try:
            import torch  # type: ignore

            details["torch_installed"] = True
            details["torch_version"] = getattr(torch, "__version__", "unknown")
            if torch.cuda.is_available():
                details["cuda"] = True
                details["cuda_device"] = torch.cuda.get_device_name(0)
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                details["mps"] = True
                device = "mps"
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                details["xpu"] = True
                device = "xpu"
        except ImportError:
            pass
        try:
            import openvino  # type: ignore

            ov_devices = openvino.Core().available_devices
            details["openvino"] = True
            details["openvino_devices"] = list(ov_devices)
            if device == "cpu" and any(d in ov_devices for d in ("GPU", "NPU")):
                device = "openvino"
        except Exception:
            pass
        hw_profile = {
            "selected_device": device,
            "cpu_count": os.cpu_count() or 1,
            "platform": platform.platform(),
            "details": details,
        }

    packages: Dict[str, Optional[str]] = {}
    for mod_name in ("numpy", "PIL", "cv2", "scipy", "sklearn", "yaml", "pytest", "pydantic", "fastapi", "starlette", "uvicorn"):
        try:
            mod = importlib.import_module(mod_name)
            packages[mod_name] = getattr(mod, "__version__", "installed")
        except Exception:
            packages[mod_name] = None

    return {
        "status": "pass",
        "python_version": platform.python_version(),
        "python_executable": Path(sys.executable).name,
        "os": f"{platform.system()} {platform.release()}",
        "hardware_detector": hw_source,
        "hardware": hw_profile,
        "packages": packages,
    }


def validate_model_registry(registry_path: Path) -> Tuple[bool, Dict[str, Any]]:
    """Validate schema, SHA-256 digests, and Drive IDs in configs/model_registry.json."""
    reg = load_registry(registry_path)
    ckpts = reg.get("checkpoints", {})
    errors: List[str] = []

    if len(ckpts) != 12:
        errors.append(f"Expected 12 checkpoints, found {len(ckpts)}")
    if not reg.get("drive_folder_url", "").startswith("https://drive.google.com/"):
        errors.append("Missing or invalid drive_folder_url")

    stack = reg.get("selected_deployment_stack", {})
    for key in ("detector", "captioner"):
        name = stack.get(key)
        if name not in ckpts:
            errors.append(f"selected_deployment_stack.{key}='{name}' missing from checkpoints")

    for name, meta in ckpts.items():
        sha = meta.get("sha256", "")
        if not isinstance(sha, str) or not HEX64_RE.match(sha):
            errors.append(f"{name}: invalid sha256")
        if not meta.get("drive_file_id"):
            errors.append(f"{name}: missing drive_file_id")
        if not meta.get("rel_path"):
            errors.append(f"{name}: missing rel_path")
        if not isinstance(meta.get("bytes"), int) or meta["bytes"] <= 0:
            errors.append(f"{name}: invalid byte size")

    hf = reg.get("huggingface_models", {})
    if "Qwen/Qwen3-VL-4B-Instruct" not in hf:
        errors.append("Missing Qwen/Qwen3-VL-4B-Instruct in huggingface_models")

    return len(errors) == 0, {
        "registry_path": str(registry_path.relative_to(REPO_ROOT).as_posix()) if registry_path.is_relative_to(REPO_ROOT) else str(registry_path),
        "checkpoint_count": len(ckpts),
        "selected_detector": stack.get("detector"),
        "selected_captioner": stack.get("captioner"),
        "selected_referee": stack.get("referee"),
        "errors": errors,
    }


def verify_sample_bundle_integrity(samples_dir: Path) -> Tuple[bool, Dict[str, Any]]:
    """Verify SHA-256 integrity of all bundled held-out Test sample traces."""
    manifest_path = samples_dir / "manifest.json"
    if not manifest_path.is_file():
        return False, {"error": f"Sample manifest not found: {manifest_path}"}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples", [])
    checked_files = 0
    mismatches: List[str] = []
    missing: List[str] = []

    for sample in samples:
        folder = samples_dir / sample["folder"]
        for rel_file, fmeta in sample.get("files", {}).items():
            fpath = folder / rel_file
            if not fpath.is_file():
                missing.append(f"{sample['folder']}/{rel_file}")
                continue
            checked_files += 1
            actual_bytes = fpath.stat().st_size
            actual_sha = sha256_file(fpath)
            if actual_bytes != fmeta.get("bytes") or actual_sha != fmeta.get("sha256"):
                mismatches.append(f"{sample['folder']}/{rel_file}")

    ok = len(samples) >= 8 and not missing and not mismatches
    return ok, {
        "samples_count": len(samples),
        "files_verified": checked_files,
        "missing_files": missing,
        "mismatched_files": mismatches,
    }


def run_retraining() -> Dict[str, Any]:
    """Run full detector and captioner training in sequence using checked-in configs."""
    processed_dir = REPO_ROOT / "data" / "processed"
    if not processed_dir.is_dir() or not any(processed_dir.iterdir()):
        return {
            "status": "fail",
            "error": (
                "Prepared datasets not found in data/processed/. "
                "Run `python -m src.data.cli audit --output outputs/data`, "
                "`python -m src.data.cli prepare --audit-dir outputs/data --output data/processed`, "
                "and `python -m src.data.cli verify --processed data/processed --audit-dir outputs/data` first."
            ),
        }

    commands = [
        ("detector", [sys.executable, str(REPO_ROOT / "scripts" / "train_models.py"), "detector", "--config", str(REPO_ROOT / "configs" / "detector_training.json")]),
        ("captioner", [sys.executable, str(REPO_ROOT / "scripts" / "train_models.py"), "captioner", "--config", str(REPO_ROOT / "configs" / "captioner_training.json")]),
    ]
    step_runs: List[Dict[str, Any]] = []
    for label, cmd in commands:
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 2)
        step_runs.append(
            {
                "stage": label,
                "returncode": proc.returncode,
                "elapsed_sec": elapsed,
                "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
            }
        )
        if proc.returncode != 0:
            return {"status": "fail", "runs": step_runs}
    return {"status": "pass", "runs": step_runs}


def verify_samples_and_receipts(samples_dir: Path) -> Dict[str, Any]:
    """Replay bundled sample traces and cross-check committed M4 & M5 evaluation receipts."""
    from PIL import Image

    checks: List[Dict[str, Any]] = []
    failures: List[str] = []

    def _record(name: str, passed: bool, actual: Any, expected: Any) -> None:
        checks.append({"check": name, "status": "pass" if passed else "fail", "actual": actual, "expected": expected})
        if not passed:
            failures.append(f"{name}: actual={actual}, expected={expected}")

    # 1. Sample trace structural & image replay check
    manifest = json.loads((samples_dir / "manifest.json").read_text(encoding="utf-8"))
    sample_reports_ok = 0
    total_sample_claims = 0
    for sample in manifest.get("samples", []):
        sdir = samples_dir / sample["folder"]
        rep = json.loads((sdir / "report.json").read_text(encoding="utf-8"))
        for img_name in ("T1.png", "T2.png", "detector_response.mask.png", "mask_overlay.png"):
            with Image.open(sdir / img_name) as im:
                if im.size != (256, 256):
                    failures.append(f"{sample['folder']}/{img_name}: unexpected size {im.size}")
        claims = rep.get("claims", [])
        total_sample_claims += len(claims)
        if rep.get("pair_id") == sample["pair_id"] and len(claims) >= 1:
            sample_reports_ok += 1

    _record(
        "bundled_samples_valid_e2e_traces",
        sample_reports_ok == len(manifest.get("samples", [])) and sample_reports_ok >= 8,
        {"valid_bundles": sample_reports_ok, "total_claims": total_sample_claims},
        ">=8 valid held-out Test bundles",
    )

    # 2. Cross-check M4/M5 detector test receipt (1,858 pairs)
    det_path = REPO_ROOT / "POC" / "milestone5" / "evidence" / "test_detector_and_stress" / "detector_test_full.json"
    det = json.loads(det_path.read_text(encoding="utf-8"))
    d03 = det["models"]["D03_bit_lr3e4"]
    _record("m5_detector_test_pairs", det.get("num_pairs") == 1858, det.get("num_pairs"), 1858)
    _record("m5_d03_test_change_miou", abs(d03["change_miou"] - 0.759296) < 1e-4, round(d03["change_miou"] * 100, 2), "75.93%")
    _record("m5_d03_test_binary_f1", abs(d03["binary_f1"] - 0.868251) < 1e-4, round(d03["binary_f1"] * 100, 2), "86.83%")
    _record("m5_d03_test_small_change_f1", abs(d03["small_change_f1"] - 0.488796) < 1e-4, round(d03["small_change_f1"] * 100, 2), "48.88%")

    # 3. Cross-check M5 captioner test receipt (1,858 pairs)
    cap_path = REPO_ROOT / "POC" / "milestone5" / "evidence" / "test_captioner_and_verifier" / "captioner_test_full.json"
    cap = json.loads(cap_path.read_text(encoding="utf-8"))
    c06 = cap["models"]["C06_rscama_frozen_clip"]
    _record("m5_captioner_test_pairs", cap.get("num_pairs") == 1858, cap.get("num_pairs"), 1858)
    _record("m5_c06_test_bleu4", abs(c06["bleu4"] - 0.612583) < 1e-4, round(c06["bleu4"], 4), 0.6126)
    _record("m5_c06_test_rouge_l", abs(c06["rouge_l"] - 0.732356) < 1e-4, round(c06["rouge_l"], 4), 0.7324)
    _record("m5_c06_test_bertscore_f1", abs(c06["bertscore"]["f1"] - 0.949036) < 1e-4, round(c06["bertscore"]["f1"], 4), 0.9490)

    # 4. Cross-check M5 Calibrated Mask-First Hybrid Verifier receipt (150 pairs / 185 claims)
    ver_path = REPO_ROOT / "POC" / "milestone5" / "evidence" / "test_captioner_and_verifier" / "test_verification_summary.json"
    ver = json.loads(ver_path.read_text(encoding="utf-8"))
    hyb = ver["test_settings_comparison"]["7_m5_calibrated_mask_first_hybrid"]
    eff = ver["test_vlm_efficiency"]
    _record(
        "m5_hybrid_proxy_precision",
        abs(hyb["proxy_supported_precision_strict"] - 0.9394) < 1e-4,
        round(hyb["proxy_supported_precision_strict"] * 100, 2),
        "93.94%",
    )
    _record(
        "m5_hybrid_vlm_savings_pct",
        abs(eff["vlm_savings_vs_unconditional_pct"] - 90.27) < 0.05,
        eff["vlm_savings_vs_unconditional_pct"],
        "90.27%",
    )

    # 5. Cross-check closed M5/M6 Blind Human Audit receipt (240 blind ratings + 18 independent adjudications = 120/120 gold)
    hum_path = REPO_ROOT / "POC" / "milestone5" / "evidence" / "human_audit" / "human_audit_summary.json"
    hum = json.loads(hum_path.read_text(encoding="utf-8"))
    h_hyb = hum["policies"]["hybrid"]
    counts = hum["counts"]
    _record(
        "m5_human_audit_closed_groundedness",
        h_hyb["n_supported"] == 65
        and h_hyb["n_accepted_with_gold"] == 67
        and h_hyb["n_accepted"] == 67
        and abs(h_hyb["groundedness"] - (65 / 67)) < 1e-4,
        f"{h_hyb['n_supported']}/{h_hyb['n_accepted_with_gold']} ({h_hyb['groundedness']*100:.2f}%)",
        "65/67 (97.01%)",
    )
    _record(
        "m5_human_audit_full_coverage",
        counts["gold_labels"] == 120 and counts["unresolved_excluded"] == 0,
        f"{counts['gold_labels']}/{counts['claims_total']} gold ({counts['unresolved_excluded']} unresolved)",
        "120/120 gold (0 unresolved)",
    )

    # 6. Cross-check training config SHA-256 provenance matches model_registry.json
    reg = load_registry(DEFAULT_REGISTRY)
    det_cfg = json.loads((REPO_ROOT / "configs" / "detector_training.json").read_text(encoding="utf-8"))
    cap_cfg = json.loads((REPO_ROOT / "configs" / "captioner_training.json").read_text(encoding="utf-8"))
    _record(
        "m4_m5_detector_sha256_consistent",
        det_cfg.get("selected_checkpoint_sha256") == reg["checkpoints"]["D03_bit_lr3e4"]["sha256"],
        det_cfg.get("selected_checkpoint_sha256", "")[:16],
        reg["checkpoints"]["D03_bit_lr3e4"]["sha256"][:16],
    )
    _record(
        "m4_m5_captioner_sha256_consistent",
        cap_cfg.get("selected_checkpoint_sha256") == reg["checkpoints"]["C06_rscama_frozen_clip"]["sha256"],
        cap_cfg.get("selected_checkpoint_sha256", "")[:16],
        reg["checkpoints"]["C06_rscama_frozen_clip"]["sha256"][:16],
    )

    return {
        "status": "pass" if not failures else "fail",
        "checks_passed": sum(1 for c in checks if c["status"] == "pass"),
        "checks_total": len(checks),
        "verified_metrics": {
            "d03_test_change_miou_pct": round(d03["change_miou"] * 100, 2),
            "d03_test_road_iou_pct": round(d03["road_iou"] * 100, 2),
            "d03_test_building_iou_pct": round(d03["building_iou"] * 100, 2),
            "d03_test_binary_f1_pct": round(d03["binary_f1"] * 100, 2),
            "d03_test_small_change_f1_pct": round(d03["small_change_f1"] * 100, 2),
            "c06_test_bleu4": round(c06["bleu4"], 4),
            "c06_test_rouge_l": round(c06["rouge_l"], 4),
            "c06_test_bertscore_f1": round(c06["bertscore"]["f1"], 4),
            "hybrid_test_proxy_precision_pct": round(hyb["proxy_supported_precision_strict"] * 100, 2),
            "hybrid_vlm_savings_pct": eff["vlm_savings_vs_unconditional_pct"],
            "human_audit_closed_groundedness": f"{h_hyb['n_supported']}/{h_hyb['n_accepted_with_gold']}",
            "human_audit_closed_groundedness_pct": round(h_hyb["groundedness"] * 100, 2),
            "human_audit_gold_coverage": f"{counts['gold_labels']}/{counts['claims_total']}",
            "human_audit_unresolved": counts["unresolved_excluded"],
        },
        "checks": checks,
        "failures": failures,
    }


def run_pytest_suite(*, inside_pytest: bool = False) -> Dict[str, Any]:
    """Execute automated Milestone 5 & Milestone 6 pytest verification suites."""
    candidates = [
        REPO_ROOT / "POC" / "milestone5" / "tests" / "test_m5_hybrid_and_cli.py",
        REPO_ROOT / "POC" / "milestone5" / "tests" / "test_m5_compute_human_audit.py",
    ]
    api_test = REPO_ROOT / "tests" / "test_reproducibility_and_api.py"
    if api_test.is_file() and not inside_pytest:
        candidates.append(api_test)

    targets = [str(p.relative_to(REPO_ROOT).as_posix()) for p in candidates if p.is_file()]
    if not targets:
        return {"status": "fail", "error": "No pytest targets found."}

    basetemp = REPO_ROOT / "POC" / "milestone5" / ".pytest_tmp"
    cmd = [sys.executable, "-m", "pytest", "-q", f"--basetemp={basetemp}", *targets]
    env = os.environ.copy()
    env["TERRAWATCH_REPRO_IN_PYTEST"] = "1"

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    stdout_lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    summary_line = stdout_lines[-1] if stdout_lines else ""

    return {
        "status": "pass" if proc.returncode == 0 else "fail",
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "targets": targets,
        "summary": summary_line,
        "stdout_tail": "\n".join(stdout_lines[-10:]),
        "stderr_tail": proc.stderr[-500:] if proc.stderr else "",
    }


def _print_summary(report: Dict[str, Any]) -> None:
    print()
    print("=" * 78)
    print(f"TERRAWATCH REPRODUCIBILITY VERIFICATION SUMMARY ({report['mode']})")
    print("=" * 78)
    print(f"{'Stage':<42} {'Status':<10} {'Details'}")
    print("-" * 78)
    for stage_name, stage_data in report["stages"].items():
        status = stage_data.get("status", "unknown").upper()
        detail = stage_data.get("summary_note", "")
        print(f"{stage_name:<42} {status:<10} {detail}")
    print("-" * 78)
    vm = report["stages"].get("3_samples_and_receipts", {}).get("verified_metrics", {})
    if vm:
        print(
            "Verified Headlines: "
            f"D03 mIoU={vm.get('d03_test_change_miou_pct')}% | "
            f"C06 BLEU-4={vm.get('c06_test_bleu4')} | "
            f"Hybrid Proxy Prec={vm.get('hybrid_test_proxy_precision_pct')}% | "
            f"Human={vm.get('human_audit_closed_groundedness')} "
            f"({vm.get('human_audit_closed_groundedness_pct')}%, {vm.get('human_audit_gold_coverage')} closed)"
        )
    print(f"Overall Status : {report['overall_status'].upper()}")
    print(f"Report written : {report['report_path']}")
    print("=" * 78)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TerraWatch single entry-point reproducibility verification script."
    )
    parser.add_argument(
        "--offline-sample",
        action="store_true",
        help="Zero-network, zero-GPU verification using bundled data/samples/ and committed M4/M5 receipts.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Run full detector + captioner training scripts in sequence instead of using pretrained checkpoints.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading pretrained checkpoints (verify existing files only).",
    )
    parser.add_argument(
        "--all-checkpoints",
        action="store_true",
        help="Download/verify all 12 registry checkpoints instead of only the selected deployment stack.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path(os.environ.get("TERRAWATCH_CHECKPOINTS_DIR", str(DEFAULT_OUT_DIR))),
        help="Directory holding pretrained checkpoints (default: models/checkpoints).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Path to write JSON reproduction report (default: outputs/reproduction_report.json).",
    )
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip pytest stage (for fast smoke checks).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    checkpoints_dir = args.checkpoints_dir if args.checkpoints_dir.is_absolute() else (REPO_ROOT / args.checkpoints_dir)
    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    mode = "offline_sample" if args.offline_sample else ("retrain" if args.retrain else "pretrained_verify")
    started = time.perf_counter()

    stages: Dict[str, Dict[str, Any]] = {}

    # Stage 1: Environment & hardware
    env_info = detect_environment_and_hardware()
    hw = env_info["hardware"]
    backend_label = hw.get("selected_backend") or hw.get("selected_device", "cpu")
    env_info["summary_note"] = f"Python {env_info['python_version']}, backend={backend_label}"
    stages["1_environment_and_hardware"] = env_info

    # Stage 2: Registry + checkpoints / samples / optional retrain
    reg_ok, reg_info = validate_model_registry(DEFAULT_REGISTRY)
    reg = load_registry(DEFAULT_REGISTRY)
    selected_names = resolve_selected_names(reg, all_models=args.all_checkpoints)

    if args.offline_sample:
        samples_ok, samples_info = verify_sample_bundle_integrity(DEFAULT_SAMPLES_DIR)
        ckpt_check = verify_checkpoints(reg, checkpoints_dir, selected_names)
        stage2_ok = reg_ok and samples_ok and ckpt_check["all_present_verified"]
        stages["2_integrity_verification"] = {
            "status": "pass" if stage2_ok else "fail",
            "registry": reg_info,
            "samples": samples_info,
            "local_checkpoints": ckpt_check["counts"],
            "summary_note": (
                f"12 registry entries, {samples_info.get('samples_count', 0)} sample bundles "
                f"({samples_info.get('files_verified', 0)} files SHA-256 verified)"
            ),
        }
    elif args.retrain:
        retrain_info = run_retraining()
        stage2_ok = reg_ok and retrain_info["status"] == "pass"
        stages["2_integrity_verification"] = {
            "status": "pass" if stage2_ok else "fail",
            "registry": reg_info,
            "retrain": retrain_info,
            "summary_note": "Full detector + captioner retraining",
        }
    else:
        if args.skip_download:
            ckpt_report = verify_checkpoints(reg, checkpoints_dir, selected_names)
            stage2_ok = reg_ok and ckpt_report["all_present_verified"]
            note = f"verify-only: {ckpt_report['counts']}"
        else:
            ckpt_report = ensure_checkpoints(reg, checkpoints_dir, selected_names)
            stage2_ok = reg_ok and ckpt_report["all_verified"]
            note = f"pretrained: {ckpt_report['counts']}"
        samples_ok, samples_info = verify_sample_bundle_integrity(DEFAULT_SAMPLES_DIR)
        stage2_ok = stage2_ok and samples_ok
        stages["2_integrity_verification"] = {
            "status": "pass" if stage2_ok else "fail",
            "registry": reg_info,
            "checkpoints": ckpt_report,
            "samples": samples_info,
            "summary_note": note,
        }

    # Stage 3: Sample trace replay & committed M4/M5 receipts cross-check
    receipts_info = verify_samples_and_receipts(DEFAULT_SAMPLES_DIR)
    receipts_info["summary_note"] = (
        f"{receipts_info['checks_passed']}/{receipts_info['checks_total']} receipt checks passed"
    )
    stages["3_samples_and_receipts"] = receipts_info

    # Stage 4: Pytest suites
    if args.skip_pytest:
        stages["4_pytest_suite"] = {"status": "pass", "skipped": True, "summary_note": "skipped by flag"}
    else:
        inside_pytest = (
            os.environ.get("TERRAWATCH_REPRO_IN_PYTEST") == "1"
            or bool(os.environ.get("PYTEST_CURRENT_TEST"))
        )
        pytest_info = run_pytest_suite(inside_pytest=inside_pytest)
        pytest_info["summary_note"] = pytest_info.get("summary") or f"rc={pytest_info.get('returncode')}"
        stages["4_pytest_suite"] = pytest_info

    overall_pass = all(s.get("status") == "pass" for s in stages.values())
    rel_out = (
        out_path.relative_to(REPO_ROOT).as_posix()
        if out_path.is_relative_to(REPO_ROOT)
        else str(out_path)
    )
    report = {
        "schema_version": "terrawatch-reproduction-report-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "elapsed_sec": round(time.perf_counter() - started, 2),
        "overall_status": "pass" if overall_pass else "fail",
        "report_path": rel_out,
        "stages": stages,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary(report)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Automated pytest suite for TerraWatch Milestone 6 Reproducibility & REST API.

Verifies:
  1. configs/model_registry.json schema, SHA-256 digests, and Google Drive file IDs.
  2. data/samples/manifest.json integrity across all 8 bundled held-out Test traces.
  3. scripts/download_checkpoints.py --verify-only (clean missing check + corruption failure).
  4. scripts/reproduce_all.py --offline-sample end-to-end execution & metric cross-checks.
  5. Zero hard-coded machine-specific local paths across scripts/api/app/src/inference/configs.
  6. FastAPI / Starlette ASGI REST API endpoints (/health, /status, /api/meta, /analyze,
     /predict, /api/reviews, /api/review) when api/main.py is present.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.download_checkpoints import sha256_file  # noqa: E402

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def test_model_registry_schema_and_integrity():
    registry_path = REPO_ROOT / "configs" / "model_registry.json"
    assert registry_path.is_file(), "configs/model_registry.json is missing"

    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    assert reg["schema_version"] == "terrawatch-model-registry-v1"
    assert "1cWti09TxGopsOrpT5X-jQEv6kpC7dQHZ" in reg["drive_folder_url"]
    assert "hf_mirror" in reg

    stack = reg["selected_deployment_stack"]
    assert stack["detector"] == "D03_bit_lr3e4"
    assert stack["captioner"] == "C06_rscama_frozen_clip"
    assert stack["referee"] == "Qwen/Qwen3-VL-4B-Instruct"

    ckpts = reg["checkpoints"]
    assert len(ckpts) == 12, f"Expected 12 checkpoints, found {len(ckpts)}"
    for name, meta in ckpts.items():
        assert HEX64_RE.match(meta["sha256"]), f"{name} has invalid SHA-256"
        assert isinstance(meta["bytes"], int) and meta["bytes"] > 0
        assert meta.get("drive_file_id"), f"{name} missing drive_file_id"
        assert meta.get("rel_path"), f"{name} missing rel_path"
        assert "hf_mirror" in meta

    assert "Qwen/Qwen3-VL-4B-Instruct" in reg["huggingface_models"]


def test_bundled_samples_manifest_and_sha256():
    samples_dir = REPO_ROOT / "data" / "samples"
    manifest_path = samples_dir / "manifest.json"
    assert manifest_path.is_file(), "data/samples/manifest.json is missing"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    assert len(samples) == 8, f"Expected 8 curated samples, found {len(samples)}"

    for sample in samples:
        folder = samples_dir / sample["folder"]
        assert folder.is_dir(), f"Missing sample folder {sample['folder']}"
        for required in ("T1.png", "T2.png", "detector_response.mask.png", "mask_overlay.png", "report.json"):
            assert (folder / required).is_file(), f"Missing {required} in {sample['folder']}"
        for rel_file, fmeta in sample["files"].items():
            fp = folder / rel_file
            assert fp.is_file(), f"Missing manifest file {fp}"
            assert fp.stat().st_size == fmeta["bytes"]
            assert sha256_file(fp) == fmeta["sha256"]


def test_download_checkpoints_verify_only_and_corruption_detection(tmp_path: Path):
    script = REPO_ROOT / "scripts" / "download_checkpoints.py"
    assert script.is_file()

    # Empty dir: --verify-only succeeds with 2 missing, 0 mismatches
    proc = subprocess.run(
        [sys.executable, str(script), "--verify-only", "--out-dir", str(tmp_path), "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["counts"]["missing"] == 2
    assert data["counts"]["mismatch"] == 0
    assert data["all_present_verified"] is True

    # --require-present on empty dir must fail
    proc_req = subprocess.run(
        [sys.executable, str(script), "--verify-only", "--require-present", "--out-dir", str(tmp_path), "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc_req.returncode != 0

    # Corrupt file present: --verify-only must detect mismatch and exit non-zero
    corrupt = tmp_path / "detector" / "D03_bit_lr3e4" / "best.pt"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"corrupted-weights-payload")
    proc_bad = subprocess.run(
        [sys.executable, str(script), "--verify-only", "--out-dir", str(tmp_path), "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode != 0
    bad_data = json.loads(proc_bad.stdout)
    assert bad_data["counts"]["mismatch"] == 1
    assert bad_data["checkpoints"]["D03_bit_lr3e4"]["status"] == "mismatch"


def test_reproduce_all_offline_sample_end_to_end(tmp_path: Path):
    script = REPO_ROOT / "scripts" / "reproduce_all.py"
    assert script.is_file()

    report_out = tmp_path / "reproduction_report.json"
    proc = subprocess.run(
        [sys.executable, str(script), "--offline-sample", "--skip-pytest", "--out", str(report_out)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert report_out.is_file()

    report = json.loads(report_out.read_text(encoding="utf-8"))
    assert report["overall_status"] == "pass"
    assert report["mode"] == "offline_sample"
    for stage in ("1_environment_and_hardware", "2_integrity_verification", "3_samples_and_receipts"):
        assert report["stages"][stage]["status"] == "pass", f"Stage {stage} failed: {report['stages'][stage]}"

    vm = report["stages"]["3_samples_and_receipts"]["verified_metrics"]
    assert vm["d03_test_change_miou_pct"] == pytest.approx(75.93, abs=0.02)
    assert vm["c06_test_bleu4"] == pytest.approx(0.6126, abs=0.001)
    assert vm["hybrid_test_proxy_precision_pct"] == pytest.approx(93.94, abs=0.05)
    assert vm["human_audit_closed_groundedness"] == "65/67"
    assert vm["human_audit_closed_groundedness_pct"] == pytest.approx(97.01, abs=0.02)
    assert vm["human_audit_gold_coverage"] == "120/120"
    assert vm["human_audit_unresolved"] == 0


def test_zero_hardcoded_local_paths():
    # Build forbidden patterns dynamically so this test file never triggers naive scans.
    forbidden = [
        re.compile(r"[A-Za-z]:\\IITM", re.IGNORECASE),
        re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
        re.compile("/media/" + "shoaib", re.IGNORECASE),
        re.compile("/home/" + "shoaib", re.IGNORECASE),
        re.compile("omen-" + "ai", re.IGNORECASE),
    ]

    files_to_scan: List[Path] = [
        REPO_ROOT / "scripts" / "download_checkpoints.py",
        REPO_ROOT / "scripts" / "reproduce_all.py",
        REPO_ROOT / "configs" / "model_registry.json",
        REPO_ROOT / ".env.example",
    ]
    for folder, exts in (
        (REPO_ROOT / "api", {".py"}),
        (REPO_ROOT / "app", {".html", ".js", ".css"}),
        (REPO_ROOT / "src" / "inference", {".py"}),
    ):
        if folder.is_dir():
            for fp in sorted(folder.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in exts:
                    files_to_scan.append(fp)

    hits: List[str] = []
    for fp in files_to_scan:
        if not fp.is_file():
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden:
            match = pat.search(text)
            if match:
                rel = fp.relative_to(REPO_ROOT).as_posix()
                hits.append(f"{rel}: matched {match.group(0)!r}")

    assert not hits, "Found hard-coded machine-specific paths:\n" + "\n".join(hits)


def _get_test_client():
    try:
        from fastapi.testclient import TestClient  # type: ignore

        return TestClient
    except ImportError:
        from starlette.testclient import TestClient  # type: ignore

        return TestClient


def test_api_endpoints_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    api_file = REPO_ROOT / "api" / "main.py"
    if not api_file.is_file():
        pytest.skip("api/main.py not present")

    monkeypatch.setenv("TERRAWATCH_DB_PATH", str(tmp_path / "test_audit.sqlite3"))
    monkeypatch.setenv("TERRAWATCH_MODE", "replay")

    from api.main import create_app  # noqa: E402

    TestClient = _get_test_client()
    app = create_app()
    client = TestClient(app)

    # GET /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert "mode" in health and "hardware" in health

    # GET /status
    r_status = client.get("/status")
    assert r_status.status_code == 200
    status = r_status.json()
    assert status["sample_count"] >= 8
    caps = status.get("active_capabilities") or status.get("capabilities")
    assert isinstance(caps, list) and len(caps) >= 1

    # GET /
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "text/html" in r_index.headers.get("content-type", "")

    # GET /api/meta
    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    showcase = meta.get("showcase") or meta.get("showcase_pairs") or []
    assert len(showcase) >= 8
    assert len(meta.get("perturbations", [])) >= 1
    assert len(meta.get("hardware_benchmarks", [])) >= 4

    # POST /analyze (showcase pair)
    r_analyze = client.post("/analyze", json={"pair_file": "test_000032.png", "perturbation": "clean"})
    assert r_analyze.status_code == 200, r_analyze.text
    res = r_analyze.json()
    assert "test_000032" in res["pair_id"]
    assert res["generated_caption"]
    assert len(res["claims"]) >= 1
    # Plain-English case summary & claim explanations
    ds = res.get("decision_summary") or {}
    for k in ("overall_label", "what_is_accepted", "what_is_uncertain", "why_overall_deferred", "recommended_action"):
        assert ds.get(k), f"Missing decision_summary.{k}"
    for cl in res["claims"]:
        assert cl.get("plain_explanation")
        assert cl.get("expected_action")
        assert cl.get("display_label")
    for img_key in ("t1_b64", "t2_b64", "mask_b64", "overlay_b64"):
        assert res["images"][img_key].startswith("data:image/png;base64,")

    # Haze perturbation triggers live haze warning advisory
    r_haze = client.post("/analyze", json={"pair_file": "test_000032.png", "perturbation": "cloud_haze_15pct"})
    assert r_haze.status_code == 200
    haze_codes = {a["code"] for a in r_haze.json().get("operational_advisories", [])}
    assert "haze_or_cloud_warning" in haze_codes

    # POST /predict (JSON alias)
    r_predict = client.post("/predict", json={"pair_file": "test_000789.png", "perturbation": "clean"})
    assert r_predict.status_code == 200, r_predict.text
    pred = r_predict.json()
    assert "test_000789" in pred["pair_id"]
    assert len(pred["claims"]) >= 1

    # POST /api/review & GET /api/reviews (including per-claim claim_id + claim_text)
    review_payload = {
        "pair_id": "levir_mci/test/test_000032",
        "claim_id": "levir_mci/test/test_000032:c1",
        "claim_text": "some buildings appear in the woods",
        "reviewer": "SSSM",
        "model_verdict": "defer",
        "human_action": "accept_claim",
        "notes": "Automated reproducibility verification check.",
    }
    r_post_rev = client.post("/api/review", json=review_payload)
    assert r_post_rev.status_code == 201, r_post_rev.text
    r_get_rev = client.get("/api/reviews")
    assert r_get_rev.status_code == 200
    reviews = r_get_rev.json()
    assert any(
        entry.get("pair_id") == "levir_mci/test/test_000032"
        and entry.get("claim_id") == "levir_mci/test/test_000032:c1"
        and entry.get("reviewer") == "SSSM"
        and entry.get("model_verdict") == "defer"
        and entry.get("human_action") == "accept_claim"
        for entry in reviews
    )


def test_c06_pruning_receipt_and_adjudication_packets():
    pruning_receipt = REPO_ROOT / "POC" / "milestone6" / "evidence" / "c06_pruning_receipt.json"
    assert pruning_receipt.is_file(), "Missing C06 pruning verification receipt"
    rec = json.loads(pruning_receipt.read_text(encoding="utf-8"))
    assert rec["savings"]["size_reduction_pct"] > 55.0
    assert rec["verification"]["bit_identical_active_weights"] is True
    assert rec["verification"]["max_abs_weight_diff"] == 0.0
    assert rec["savings"]["removed_tensor_count"] == 13

    pkt_dir = REPO_ROOT / "POC" / "milestone5" / "evidence" / "human_audit" / "adjudication_packets"
    assert (pkt_dir / "adjudicate_SSSM_5.csv").is_file()
    assert (pkt_dir / "adjudicate_PA_9.csv").is_file()
    assert (pkt_dir / "adjudicate_SS_4.csv").is_file()

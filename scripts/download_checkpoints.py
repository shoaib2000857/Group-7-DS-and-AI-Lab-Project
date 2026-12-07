#!/usr/bin/env python3
"""TerraWatch Pretrained Checkpoint Downloader & SHA-256 Integrity Verifier.

Downloads frozen Milestone 4/5 checkpoints listed in ``configs/model_registry.json``
from Google Drive (using ``gdown`` when available, or a stdlib ``urllib``/``requests``
fallback) or an optional Hugging Face Hub mirror, and verifies byte size and
SHA-256 digests before moving weights into place.

Examples:
    # Download the selected deployment stack (D03_bit_lr3e4 + C06_rscama_frozen_clip)
    python scripts/download_checkpoints.py --selected-only

    # Download all 12 frozen checkpoints
    python scripts/download_checkpoints.py --all --out-dir models/checkpoints

    # Download from an optional Hugging Face mirror
    python scripts/download_checkpoints.py --selected-only --hf-repo <org/repo>

    # Verify local checkpoints against SHA-256 without network access
    python scripts/download_checkpoints.py --verify-only --out-dir models/checkpoints
"""
from __future__ import annotations

import argparse
import hashlib
import http.cookiejar
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "configs" / "model_registry.json"
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "checkpoints"
CHUNK_SIZE = 1 << 20  # 1 MiB


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest for a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_registry(registry_path: Path = DEFAULT_REGISTRY) -> Dict[str, Any]:
    """Load and validate the TerraWatch model registry JSON."""
    if not registry_path.is_file():
        raise FileNotFoundError(f"Model registry not found: {registry_path}")
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    if "checkpoints" not in data or not isinstance(data["checkpoints"], dict):
        raise ValueError(f"Invalid model registry schema in {registry_path}")
    return data


def resolve_selected_names(
    registry: Dict[str, Any],
    *,
    all_models: bool = False,
    models: Optional[Sequence[str]] = None,
) -> List[str]:
    """Resolve which checkpoint keys should be downloaded or verified."""
    checkpoints = registry.get("checkpoints", {})
    if models:
        requested: List[str] = []
        for item in models:
            for name in item.split(","):
                name = name.strip()
                if not name:
                    continue
                if name not in checkpoints:
                    valid = ", ".join(sorted(checkpoints))
                    raise ValueError(f"Unknown checkpoint '{name}'. Valid options: {valid}")
                if name not in requested:
                    requested.append(name)
        return requested
    if all_models:
        return list(checkpoints.keys())

    stack = registry.get("selected_deployment_stack", {})
    selected: List[str] = []
    for role_key in ("detector", "captioner"):
        ckpt_name = stack.get(role_key)
        if ckpt_name and ckpt_name in checkpoints and ckpt_name not in selected:
            selected.append(ckpt_name)
    if not selected:
        selected = ["D03_bit_lr3e4", "C06_rscama_frozen_clip"]
    return selected


def verify_single_checkpoint(
    name: str,
    meta: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, Any]:
    """Verify byte size and SHA-256 for a single checkpoint on disk."""
    target = out_dir / meta["rel_path"]
    expected_bytes = meta.get("bytes")
    expected_sha = meta.get("sha256")

    if not target.is_file():
        return {
            "name": name,
            "status": "missing",
            "path": str(target),
            "expected_bytes": expected_bytes,
            "expected_sha256": expected_sha,
        }

    actual_bytes = target.stat().st_size
    size_ok = expected_bytes is None or actual_bytes == int(expected_bytes)
    actual_sha = sha256_file(target) if expected_sha else None
    sha_ok = expected_sha is None or actual_sha == expected_sha
    ok = size_ok and sha_ok

    return {
        "name": name,
        "status": "ok" if ok else "mismatch",
        "path": str(target),
        "bytes": actual_bytes,
        "expected_bytes": expected_bytes,
        "size_match": size_ok,
        "sha256_match": sha_ok,
        "sha256": actual_sha,
        "expected_sha256": expected_sha,
    }


def verify_checkpoints(
    registry: Dict[str, Any],
    out_dir: Path,
    names: Iterable[str],
) -> Dict[str, Any]:
    """Verify a collection of checkpoints against the registry."""
    checkpoints = registry["checkpoints"]
    results: Dict[str, Dict[str, Any]] = {}
    counts = {"ok": 0, "missing": 0, "mismatch": 0}
    for name in names:
        info = verify_single_checkpoint(name, checkpoints[name], out_dir)
        results[name] = info
        counts[info["status"]] += 1

    return {
        "out_dir": str(out_dir),
        "counts": counts,
        "all_present_verified": counts["mismatch"] == 0,
        "all_requested_verified": counts["missing"] == 0 and counts["mismatch"] == 0,
        "checkpoints": results,
    }


def _stream_response_to_file(response: Any, part_path: Path) -> int:
    total = 0
    with part_path.open("wb") as handle:
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            handle.write(chunk)
            total += len(chunk)
    return total


def _download_gdrive_urllib(file_id: str, part_path: Path) -> None:
    """Download a Google Drive file using Python stdlib urllib + cookie handling."""
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    headers = {"User-Agent": "TerraWatch-CheckpointDownloader/1.0"}

    direct_url = (
        "https://drive.usercontent.google.com/download"
        f"?id={urllib.parse.quote(file_id)}&export=download&confirm=t"
    )
    req = urllib.request.Request(direct_url, headers=headers)
    with opener.open(req, timeout=120) as resp:
        content_type = resp.headers.get("Content-Type", "")
        if "text/html" not in content_type.lower():
            _stream_response_to_file(resp, part_path)
            return
        html = resp.read().decode("utf-8", errors="ignore")

    # Parse Google Drive virus-scan confirmation form if HTML was returned.
    action_match = re.search(r'action="([^"]+)"', html)
    action_url = action_match.group(1) if action_match else "https://drive.usercontent.google.com/download"
    params = dict(re.findall(r'<input[^>]+type="hidden"[^>]+name="([^"]+)"[^>]+value="([^"]*)"', html))
    if "id" not in params:
        params["id"] = file_id
    if "export" not in params:
        params["export"] = "download"
    if "confirm" not in params:
        params["confirm"] = "t"

    confirm_url = f"{action_url}?{urllib.parse.urlencode(params)}"
    req2 = urllib.request.Request(confirm_url, headers=headers)
    with opener.open(req2, timeout=180) as resp2:
        content_type2 = resp2.headers.get("Content-Type", "")
        if "text/html" in content_type2.lower():
            raise RuntimeError(
                f"Google Drive returned an HTML page instead of weights for file_id={file_id}. "
                "Install gdown (`pip install gdown`) or download manually from the Drive folder."
            )
        _stream_response_to_file(resp2, part_path)


def download_from_gdrive(file_id: str, dest: Path) -> None:
    """Download a checkpoint from Google Drive into a temporary ``.part`` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    if part_path.exists():
        part_path.unlink()

    try:
        import gdown  # type: ignore

        url = f"https://drive.google.com/uc?id={file_id}"
        output = gdown.download(url=url, output=str(part_path), quiet=False, fuzzy=True)
        if not output or not part_path.is_file():
            raise RuntimeError(f"gdown did not produce expected file for file_id={file_id}")
    except ImportError:
        _download_gdrive_urllib(file_id, part_path)

    return None


def download_from_hf(
    repo_id: str,
    rel_path: str,
    dest: Path,
    *,
    revision: str = "main",
    token: Optional[str] = None,
) -> None:
    """Download a checkpoint from an optional Hugging Face Hub mirror."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    if part_path.exists():
        part_path.unlink()

    hf_token = token or os.environ.get("HF_TOKEN") or None
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
        import shutil

        cached = hf_hub_download(
            repo_id=repo_id,
            filename=rel_path,
            revision=revision,
            token=hf_token,
        )
        shutil.copy2(cached, part_path)
        return
    except ImportError:
        pass

    encoded_path = urllib.parse.quote(rel_path, safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{encoded_path}"
    headers = {"User-Agent": "TerraWatch-CheckpointDownloader/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        _stream_response_to_file(resp, part_path)


def ensure_checkpoints(
    registry: Dict[str, Any],
    out_dir: Path,
    names: Sequence[str],
    *,
    hf_repo: Optional[str] = None,
    hf_revision: str = "main",
    force: bool = False,
) -> Dict[str, Any]:
    """Ensure requested checkpoints exist locally and match registry SHA-256."""
    checkpoints = registry["checkpoints"]
    results: Dict[str, Dict[str, Any]] = {}
    counts = {"ok": 0, "downloaded": 0, "failed": 0}

    mirror_repo = hf_repo or os.environ.get("TERRAWATCH_HF_CHECKPOINTS_REPO") or (
        (registry.get("hf_mirror") or {}).get("repo_id")
    )

    for name in names:
        meta = checkpoints[name]
        dest = out_dir / meta["rel_path"]

        if not force and dest.is_file():
            existing = verify_single_checkpoint(name, meta, out_dir)
            if existing["status"] == "ok":
                results[name] = {**existing, "action": "cached"}
                counts["ok"] += 1
                continue

        part_path = dest.with_name(dest.name + ".part")
        try:
            if mirror_repo:
                hf_path = meta.get("hf_mirror") or meta["rel_path"]
                download_from_hf(mirror_repo, hf_path, dest, revision=hf_revision)
            else:
                file_id = meta.get("drive_file_id")
                if not file_id:
                    raise ValueError(f"Checkpoint '{name}' has no drive_file_id in registry")
                download_from_gdrive(file_id, dest)

            actual_bytes = part_path.stat().st_size
            expected_bytes = meta.get("bytes")
            actual_sha = sha256_file(part_path)
            expected_sha = meta.get("sha256")
            size_ok = expected_bytes is None or actual_bytes == int(expected_bytes)
            sha_ok = expected_sha is None or actual_sha == expected_sha
            if not (size_ok and sha_ok):
                part_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Integrity verification failed for {name}: "
                    f"bytes={actual_bytes} (expected {expected_bytes}), "
                    f"sha256={actual_sha} (expected {expected_sha})"
                )
            part_path.replace(dest)
            results[name] = {
                "name": name,
                "status": "ok",
                "action": "downloaded",
                "path": str(dest),
                "bytes": actual_bytes,
                "expected_bytes": expected_bytes,
                "sha256": actual_sha,
                "sha256_match": True,
            }
            counts["downloaded"] += 1
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            results[name] = {
                "name": name,
                "status": "failed",
                "action": "download_failed",
                "path": str(dest),
                "error": str(exc),
            }
            counts["failed"] += 1

    return {
        "out_dir": str(out_dir),
        "counts": counts,
        "all_verified": counts["failed"] == 0,
        "checkpoints": results,
    }


def _print_table(report: Dict[str, Any], *, verify_only: bool) -> None:
    print(f"TerraWatch Checkpoint {'Verification' if verify_only else 'Download'} Report")
    print(f"Target directory : {report['out_dir']}")
    print("-" * 88)
    print(f"{'Checkpoint':<28} {'Status':<10} {'Size (MB)':>10}  {'SHA-256 (prefix)':<18}")
    print("-" * 88)
    for name, info in report["checkpoints"].items():
        status = info.get("status", "unknown").upper()
        nbytes = info.get("bytes") or info.get("expected_bytes") or 0
        mb = nbytes / (1024 * 1024)
        sha = (info.get("sha256") or info.get("expected_sha256") or "-")[:16]
        print(f"{name:<28} {status:<10} {mb:>10.2f}  {sha:<18}")
    print("-" * 88)
    counts = report.get("counts", {})
    summary = ", ".join(f"{k}={v}" for k, v in counts.items())
    print(f"Summary: {summary}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify TerraWatch pretrained checkpoints."
    )
    parser.add_argument(
        "--registry",
        type=Path,
        default=DEFAULT_REGISTRY,
        help="Path to model_registry.json (default: configs/model_registry.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("TERRAWATCH_CHECKPOINTS_DIR", str(DEFAULT_OUT_DIR))),
        help="Destination checkpoint directory (default: models/checkpoints).",
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument(
        "--selected-only",
        action="store_true",
        help="Download/verify only the selected deployment stack (D03_bit_lr3e4 + C06_rscama_frozen_clip). Default.",
    )
    scope.add_argument(
        "--all",
        action="store_true",
        help="Download/verify all 12 checkpoints in configs/model_registry.json.",
    )
    scope.add_argument(
        "--models",
        nargs="+",
        help="Specific checkpoint names (space- or comma-separated).",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional Hugging Face Hub mirror repo ID (e.g. org/terrawatch-checkpoints).",
    )
    parser.add_argument(
        "--hf-revision",
        type=str,
        default="main",
        help="Optional Hugging Face Hub revision (default: main).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify local checkpoints against SHA-256 without downloading.",
    )
    parser.add_argument(
        "--require-present",
        action="store_true",
        help="With --verify-only, exit non-zero if any requested checkpoint is missing.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download checkpoints even if an existing file already matches SHA-256.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON summary instead of a table.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    registry_path = args.registry if args.registry.is_absolute() else (REPO_ROOT / args.registry)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (REPO_ROOT / args.out_dir)

    registry = load_registry(registry_path)
    names = resolve_selected_names(registry, all_models=args.all, models=args.models)

    if args.verify_only:
        report = verify_checkpoints(registry, out_dir, names)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            _print_table(report, verify_only=True)
        if not report["all_present_verified"]:
            return 1
        if args.require_present and not report["all_requested_verified"]:
            return 1
        return 0

    report = ensure_checkpoints(
        registry,
        out_dir,
        names,
        hf_repo=args.hf_repo,
        hf_revision=args.hf_revision,
        force=args.force,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report, verify_only=False)
    return 0 if report["all_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

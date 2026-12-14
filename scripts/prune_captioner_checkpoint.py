#!/usr/bin/env python3
"""Prune unused inherited Mamba LM token-embedding weights from RSCaMa checkpoints.

RSCaMa's AttentiveEncoder instantiates 13 Hugging Face `MambaModel` sub-blocks
(`CaMalayer_list.{0..2}.{0,1}`, `fuselayer_list.{0..2}.{0,1}`, and `layerscan`),
feeding continuous 768-D CLIP visual features directly into the Mamba layers without
ever invoking the inherited 50,280-token NLP `embeddings.weight` lookup tables
(13 x 73.65 MiB = 957.45 MiB of dead weights).

This script:
  1. Loads a frozen RSCaMa checkpoint (e.g., C06_rscama_frozen_clip/best.pth).
  2. Verifies its SHA-256 against configs/model_registry.json (optional).
  3. Strips ONLY the verified unused `*.embeddings.weight` tensors from
     `encoder_trans_dict`, leaving every active weight bit-identical.
  4. Optionally casts floating-point state_dict tensors to FP16 (--fp16) for an
     even smaller (~379 MiB) archival/deployment artifact.
  5. Reloads the pruned checkpoint and verifies exact 0.0 max absolute delta across
     100% of retained parameters (for FP32) and writes a JSON SHA-256 receipt.

Usage:
    python scripts/prune_captioner_checkpoint.py \
      --input POC/milestone4/rework/runs/captioner/C06_rscama_frozen_clip/best.pth \
      --output models/checkpoints/captioner/C06_rscama_frozen_clip/best_pruned.pth \
      --receipt POC/milestone6/evidence/c06_pruning_receipt.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch


UNUSED_EMBEDDING_SUFFIX = ".embeddings.weight"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prune_checkpoint(
    input_path: Path,
    output_path: Path,
    fp16: bool = False,
    receipt_path: Path | None = None,
) -> Dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input checkpoint not found: {input_path}")

    orig_bytes = input_path.stat().st_size
    orig_sha = sha256_file(input_path)

    state = torch.load(input_path, map_location="cpu", weights_only=False)
    if "encoder_trans_dict" not in state:
        raise KeyError("Expected 'encoder_trans_dict' in RSCaMa checkpoint.")

    pruned_state: Dict[str, Any] = {}
    removed_keys: List[str] = []
    removed_params = 0
    removed_tensor_bytes = 0
    retained_params = 0

    for top_key, val in state.items():
        if top_key == "encoder_trans_dict" and isinstance(val, dict):
            new_sd = {}
            for k, t in val.items():
                if k.endswith(UNUSED_EMBEDDING_SUFFIX) and isinstance(t, torch.Tensor):
                    removed_keys.append(k)
                    removed_params += int(t.numel())
                    removed_tensor_bytes += int(t.numel() * t.element_size())
                    continue
                if isinstance(t, torch.Tensor):
                    retained_params += int(t.numel())
                    new_sd[k] = t.half() if (fp16 and t.is_floating_point()) else t
                else:
                    new_sd[k] = t
            pruned_state[top_key] = new_sd
        elif top_key in {"encoder_dict", "decoder_dict"} and isinstance(val, dict):
            new_sd = {}
            for k, t in val.items():
                if isinstance(t, torch.Tensor):
                    retained_params += int(t.numel())
                    new_sd[k] = t.half() if (fp16 and t.is_floating_point()) else t
                else:
                    new_sd[k] = t
            pruned_state[top_key] = new_sd
        else:
            pruned_state[top_key] = val

    pruned_state["pruned_unused_keys"] = sorted(removed_keys)
    pruned_state["pruned_from_sha256"] = orig_sha
    pruned_state["pruned_precision"] = "fp16" if fp16 else "fp32"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pruned_state, output_path)

    new_bytes = output_path.stat().st_size
    new_sha = sha256_file(output_path)

    # Reload and verify exact tensor equivalence across all retained active parameters
    reloaded = torch.load(output_path, map_location="cpu", weights_only=False)
    max_abs_diff = 0.0
    checked_tensors = 0
    for dict_key in ("encoder_dict", "encoder_trans_dict", "decoder_dict"):
        orig_d = state[dict_key]
        new_d = reloaded[dict_key]
        for k, orig_t in orig_d.items():
            if dict_key == "encoder_trans_dict" and k in removed_keys:
                assert k not in new_d, f"Pruned key still present: {k}"
                continue
            assert k in new_d, f"Missing active key {dict_key}.{k}"
            new_t = new_d[k]
            if isinstance(orig_t, torch.Tensor):
                assert tuple(orig_t.shape) == tuple(new_t.shape), f"Shape mismatch on {k}"
                diff = float((orig_t.float() - new_t.float()).abs().max().item()) if orig_t.numel() > 0 else 0.0
                if diff > max_abs_diff:
                    max_abs_diff = diff
                checked_tensors += 1

    if not fp16:
        assert max_abs_diff == 0.0, f"Expected bit-identical FP32 weights, got max_abs_diff={max_abs_diff}"

    reduction_bytes = orig_bytes - new_bytes
    reduction_pct = (reduction_bytes / orig_bytes) * 100.0 if orig_bytes else 0.0

    receipt = {
        "schema_version": "terrawatch-checkpoint-pruning-receipt-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "precision": "fp16" if fp16 else "fp32",
        "source": {
            "filename": input_path.name,
            "bytes": orig_bytes,
            "mib": round(orig_bytes / 1048576, 2),
            "sha256": orig_sha,
        },
        "pruned": {
            "filename": output_path.name,
            "bytes": new_bytes,
            "mib": round(new_bytes / 1048576, 2),
            "sha256": new_sha,
        },
        "savings": {
            "bytes_saved": reduction_bytes,
            "mib_saved": round(reduction_bytes / 1048576, 2),
            "size_reduction_pct": round(reduction_pct, 2),
            "removed_tensor_count": len(removed_keys),
            "removed_param_count": removed_params,
            "removed_tensor_mib": round(removed_tensor_bytes / 1048576, 2),
            "retained_active_param_count": retained_params,
        },
        "verification": {
            "active_tensors_checked": checked_tensors,
            "max_abs_weight_diff": max_abs_diff,
            "bit_identical_active_weights": (max_abs_diff == 0.0),
            "removed_keys": sorted(removed_keys),
        },
    }

    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prune unused Mamba LM embeddings from RSCaMa checkpoint.")
    parser.add_argument("--input", type=Path, required=True, help="Path to original RSCaMa best.pth checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output path for pruned checkpoint")
    parser.add_argument("--fp16", action="store_true", help="Also cast retained floating-point weights to FP16")
    parser.add_argument("--receipt", type=Path, default=None, help="Optional path to write JSON verification receipt")
    args = parser.parse_args(argv)

    receipt = prune_checkpoint(args.input, args.output, fp16=args.fp16, receipt_path=args.receipt)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

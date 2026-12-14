#!/usr/bin/env python3
"""Prepare blind third-party adjudication packets for the 18 open M5 human-audit
disagreements and merge signed packets to close all 120/120 gold labels.

Design guarantees:
  - Strict blindness: adjudication CSVs contain ONLY claim text, pair_id, stratum,
    object/action/location/quantity, and blank adjudicated_label/error_category/notes
    (zero model decisions, zero proxy labels, zero original rater labels).
  - Zero self-adjudication: each disagreement is assigned to a team member who did
    NOT rate that slice (031-060 -> SSSM [5], 061-090 -> PA [9], 091-120 -> SS [4]).
  - One-command closure: `close` validates all 18 rows, writes combined
    `adjudications.csv`, and invokes `m5_compute_human_audit.run(...)` to regenerate
    120/120 `human_audit_summary.json` and `gold_labels.csv`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
HUMAN_AUDIT_DIR = REPO_ROOT / "POC" / "milestone5" / "evidence" / "human_audit"
PACKETS_DIR = HUMAN_AUDIT_DIR / "adjudication_packets"
M5_SCRIPTS_DIR = Path(__file__).resolve().parent

if str(M5_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(M5_SCRIPTS_DIR))

import m5_compute_human_audit as audit_mod  # noqa: E402


ADJUDICATOR_NAMES = {
    "SSSM": "Shoaib Sadiq Salehmohamed",
    "PA": "Priyanshu Agarwal",
    "SS": "Sarthak Saini",
    "SRP": "Sujal Raj Pradhan",
}

PACKET_FIELDS = [
    "claim_id",
    "audit_id",
    "slice",
    "adjudicator",
    "pair_id",
    "stratum",
    "caption",
    "claim_span",
    "object",
    "action",
    "location",
    "quantity",
    "adjudicated_label",
    "error_category",
    "adjudicator_notes",
]


def prepare_packets(audit_dir: Path = HUMAN_AUDIT_DIR, out_dir: Path = PACKETS_DIR) -> Dict[str, int]:
    dis_path = audit_dir / "disagreements.csv"
    blind_path = audit_dir / "full_blind_120.csv"
    if not dis_path.is_file() or not blind_path.is_file():
        raise FileNotFoundError(f"Expected disagreements.csv and full_blind_120.csv in {audit_dir}")

    _, dis_rows = audit_mod.read_csv(dis_path)
    _, blind_rows = audit_mod.read_csv(blind_path)
    blind_by_id = {audit_mod.parse_id(r["audit_id"], "full_blind_120.csv"): r for r in blind_rows}

    by_adj: Dict[str, List[dict]] = {}
    for d in dis_rows:
        cid = int(d["claim_id"])
        adj = d["adjudicator"].strip()
        sl = d["slice"].strip()
        # Strict check: adjudicator must NOT be either original rater
        assert adj not in {d["rater_a"].strip(), d["rater_b"].strip()}, (
            f"Self-adjudication violation on claim {cid}: {adj}"
        )
        b = blind_by_id[cid]
        by_adj.setdefault(adj, []).append(
            {
                "claim_id": cid,
                "audit_id": b["audit_id"],
                "slice": sl,
                "adjudicator": adj,
                "pair_id": b["pair_id"],
                "stratum": b["stratum"],
                "caption": b["caption"],
                "claim_span": b["claim_span"],
                "object": b["object"],
                "action": b["action"],
                "location": b["location"],
                "quantity": b["quantity"],
                "adjudicated_label": "",
                "error_category": "",
                "adjudicator_notes": "",
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {}
    for adj, rows in sorted(by_adj.items()):
        rows.sort(key=lambda r: int(r["claim_id"]))
        out_csv = out_dir / f"adjudicate_{adj}_{len(rows)}.csv"
        audit_mod.write_csv(out_csv, PACKET_FIELDS, rows)
        counts[adj] = len(rows)

    readme_lines = [
        "# Milestone 5 — Blind Third-Party Adjudication Packets (18 Open Disagreements)",
        "",
        "These packets resolve the **18 inter-rater disagreements** from the 120-claim blind human audit",
        "(slices `031-060`, `061-090`, and `091-120`; slice `001-030` had 30/30 agreement).",
        "Each packet is strictly blind to model predictions, proxy labels, and the two original raters' labels,",
        "and is assigned exclusively to a third team member who did not rate that slice:",
        "",
        "| Packet File | Assigned Adjudicator | Slice | Open Claims | Claim IDs |",
        "|---|---|---|---:|---|",
    ]
    for adj, rows in sorted(by_adj.items()):
        cids = ", ".join(str(r["claim_id"]) for r in rows)
        sl = rows[0]["slice"]
        readme_lines.append(
            f"| `adjudicate_{adj}_{len(rows)}.csv` | **{ADJUDICATOR_NAMES.get(adj, adj)} (`{adj}`)** | `{sl}` | {len(rows)} | `{cids}` |"
        )
    readme_lines += [
        "",
        "## Instructions (3–5 Minutes per Adjudicator)",
        "1. Open your assigned CSV above and visually inspect the `T1`/`T2` pair for each `pair_id`.",
        "2. Fill `adjudicated_label` with one of: `supported`, `contradicted`, or `unverifiable`.",
        "3. Fill `error_category` (`none` if `supported`; otherwise one of `hallucinated_object`, `missed_change`, `wrong_class_road_vs_bldg`, `wrong_count`, `wrong_location`, `shadow_or_seasonal`, `tiny_or_occluded`) and add a brief rationale in `adjudicator_notes`.",
        "4. Once all 3 files are signed, close all 120/120 gold labels in one command:",
        "",
        "```bash",
        "python POC/milestone5/scripts/prepare_and_close_adjudication.py close",
        "```",
        "",
        "This validates 18/18 non-empty blind adjudications with zero self-adjudication, writes `adjudications.csv`,",
        "and recomputes `human_audit_summary.json`, `gold_labels.csv`, and `m5_human_audit_agreement.png` at full 120/120 coverage.",
    ]
    (out_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    return counts


def close_adjudication(
    audit_dir: Path = HUMAN_AUDIT_DIR,
    packets_dir: Path = PACKETS_DIR,
    out_dir: Path | None = None,
) -> dict:
    packet_files = sorted(packets_dir.glob("adjudicate_*.csv"))
    if not packet_files:
        raise FileNotFoundError(f"No adjudicate_*.csv files found in {packets_dir}. Run `prepare` first.")

    merged: List[dict] = []
    missing: List[str] = []
    for pf in packet_files:
        _, rows = audit_mod.read_csv(pf)
        for r in rows:
            cid = r["claim_id"].strip()
            lab = r.get("adjudicated_label", "").strip().lower()
            if not lab:
                missing.append(f"{pf.name}:claim_{cid}")
                continue
            if lab not in audit_mod.LABELS:
                raise ValueError(f"{pf.name} claim {cid}: invalid adjudicated_label {lab!r}; expected {audit_mod.LABELS}")
            merged.append(
                {
                    "claim_id": cid,
                    "slice": r.get("slice", ""),
                    "adjudicator": r.get("adjudicator", ""),
                    "adjudicated_label": lab,
                    "error_category": r.get("error_category", "").strip().lower() or "none",
                    "adjudicator_notes": r.get("adjudicator_notes", "").strip(),
                }
            )

    if missing:
        raise ValueError(
            f"Cannot close adjudication: {len(missing)} row(s) still blank ({', '.join(missing[:8])}{'...' if len(missing) > 8 else ''})."
        )

    merged.sort(key=lambda r: int(r["claim_id"]))
    adj_csv = audit_dir / "adjudications.csv"
    audit_mod.write_csv(
        adj_csv,
        ["claim_id", "slice", "adjudicator", "adjudicated_label", "error_category", "adjudicator_notes"],
        merged,
    )

    target_out = out_dir or audit_dir
    summary = audit_mod.run(
        raters_dir=audit_dir,
        out=target_out,
        adjudication=adj_csv,
        master_key=audit_dir / "test_audit_master_key.csv",
    )
    assert summary["counts"]["unresolved_excluded"] == 0, "Expected 0 unresolved claims after closure"
    assert summary["counts"]["gold_labels"] == 120, f"Expected 120 gold labels, got {summary['counts']['gold_labels']}"
    return summary


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare or close M5 blind third-party human-audit adjudication.")
    ap.add_argument("action", choices=["prepare", "close"])
    ap.add_argument("--audit-dir", type=Path, default=HUMAN_AUDIT_DIR)
    ap.add_argument("--packets-dir", type=Path, default=PACKETS_DIR)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.action == "prepare":
        counts = prepare_packets(args.audit_dir, args.packets_dir)
        print(json.dumps({"action": "prepare", "packets_dir": str(args.packets_dir), "counts_by_adjudicator": counts, "total_disagreements": sum(counts.values())}, indent=2))
        return 0

    summary = close_adjudication(args.audit_dir, args.packets_dir, args.out_dir)
    print(json.dumps({"action": "close", "counts": summary["counts"], "hybrid_policy": summary.get("policies", {}).get("hybrid")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

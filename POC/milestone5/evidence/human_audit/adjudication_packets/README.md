# Milestone 5 — Blind Third-Party Adjudication Packets (18 Open Disagreements)

These packets resolve the **18 inter-rater disagreements** from the 120-claim blind human audit
(slices `031-060`, `061-090`, and `091-120`; slice `001-030` had 30/30 agreement).
Each packet is strictly blind to model predictions, proxy labels, and the two original raters' labels,
and is assigned exclusively to a third team member who did not rate that slice:

| Packet File | Assigned Adjudicator | Slice | Open Claims | Claim IDs |
|---|---|---|---:|---|
| `adjudicate_PA_9.csv` | **Priyanshu Agarwal (`PA`)** | `061-090` | 9 | `62, 64, 68, 69, 72, 73, 75, 81, 85` |
| `adjudicate_SS_4.csv` | **Sarthak Saini (`SS`)** | `091-120` | 4 | `96, 103, 104, 118` |
| `adjudicate_SSSM_5.csv` | **Shoaib Sadiq Salehmohamed (`SSSM`)** | `031-060` | 5 | `33, 46, 48, 50, 60` |

## Instructions (3–5 Minutes per Adjudicator)
1. Open your assigned CSV above and visually inspect the `T1`/`T2` pair for each `pair_id`.
2. Fill `adjudicated_label` with one of: `supported`, `contradicted`, or `unverifiable`.
3. Fill `error_category` (`none` if `supported`; otherwise one of `hallucinated_object`, `missed_change`, `wrong_class_road_vs_bldg`, `wrong_count`, `wrong_location`, `shadow_or_seasonal`, `tiny_or_occluded`) and add a brief rationale in `adjudicator_notes`.
4. Once all 3 files are signed, close all 120/120 gold labels in one command:

```bash
python POC/milestone5/scripts/prepare_and_close_adjudication.py close
```

This validates 18/18 non-empty blind adjudications with zero self-adjudication, writes `adjudications.csv`,
and recomputes `human_audit_summary.json`, `gold_labels.csv`, and `m5_human_audit_agreement.png` at full 120/120 coverage.

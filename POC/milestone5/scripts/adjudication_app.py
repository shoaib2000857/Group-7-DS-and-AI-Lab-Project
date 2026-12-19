#!/usr/bin/env python3
"""TerraWatch — Single-Page Blind Third-Party Adjudication App (All 18 Open Disagreements).

Serves all 18 disputed claims from the Milestone 5 blind human audit on one clean
localhost page (http://127.0.0.1:8788/) with full 4-panel T1/T2 + crop strip images,
strict blindness (zero model decisions, proxy labels, or prior rater labels),
instant auto-save to POC/milestone5/evidence/human_audit/adjudications.csv, and a
one-click "Finalize 120/120 Audit" button.

Run:
    python POC/milestone5/scripts/adjudication_app.py --port 8788
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = REPO_ROOT / "POC" / "milestone5" / "evidence" / "human_audit"
STRIPS_DIR = (
    REPO_ROOT
    / "POC"
    / "milestone5"
    / "evidence"
    / "test_captioner_and_verifier"
    / "blind_human_audit_packet"
    / "blind_audit_strips"
)
ADJ_CSV = AUDIT_DIR / "adjudications.csv"
M5_SCRIPTS_DIR = Path(__file__).resolve().parent

if str(M5_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(M5_SCRIPTS_DIR))

import m5_compute_human_audit as audit_mod  # noqa: E402


def load_18_items():
    _, dis_rows = audit_mod.read_csv(AUDIT_DIR / "disagreements.csv")
    _, blind_rows = audit_mod.read_csv(AUDIT_DIR / "full_blind_120.csv")
    blind_by_id = {audit_mod.parse_id(r["audit_id"], "full_blind_120.csv"): r for r in blind_rows}

    saved = {}
    reviewer_name = ""
    if ADJ_CSV.is_file():
        _, adj_rows = audit_mod.read_csv(ADJ_CSV)
        for r in adj_rows:
            cid = audit_mod.parse_id(r["claim_id"], "adjudications.csv")
            saved[cid] = {
                "adjudicated_label": r.get("adjudicated_label", "").strip().lower(),
                "error_category": r.get("error_category", "").strip().lower() or "none",
                "adjudicator_notes": r.get("adjudicator_notes", "").strip(),
                "adjudicator": r.get("adjudicator", "").strip(),
            }
            if r.get("adjudicator", "").strip() and not reviewer_name:
                reviewer_name = r["adjudicator"].strip()

    items = []
    for d in sorted(dis_rows, key=lambda x: int(x["claim_id"])):
        cid = int(d["claim_id"])
        b = blind_by_id[cid]
        aid = b["audit_id"]
        img_name = f"{aid}.png"
        s = saved.get(cid, {})
        items.append(
            {
                "claim_id": cid,
                "audit_id": aid,
                "slice": d["slice"],
                "pair_id": b["pair_id"],
                "stratum": b["stratum"],
                "caption": b["caption"],
                "claim_span": b["claim_span"],
                "object": b["object"],
                "action": b["action"],
                "location": b["location"],
                "quantity": b["quantity"],
                "image_url": f"/images/{img_name}",
                "image_exists": (STRIPS_DIR / img_name).is_file(),
                "adjudicated_label": s.get("adjudicated_label", ""),
                "error_category": s.get("error_category", "none"),
                "adjudicator_notes": s.get("adjudicator_notes", ""),
            }
        )
    return {"reviewer": reviewer_name, "items": items, "categories": audit_mod.CATS}


def save_adjudications(reviewer: str, entries: list[dict]) -> dict:
    rev = (reviewer or "").strip()
    if not rev:
        raise ValueError("Please enter the adjudicator's name or initials first.")
    _, dis_rows = audit_mod.read_csv(AUDIT_DIR / "disagreements.csv")
    slice_by_cid = {int(d["claim_id"]): d["slice"] for d in dis_rows}

    rows = []
    for e in sorted(entries, key=lambda x: int(x["claim_id"])):
        cid = int(e["claim_id"])
        lab = str(e.get("adjudicated_label") or "").strip().lower()
        if not lab:
            continue
        if lab not in audit_mod.LABELS:
            raise ValueError(f"Invalid label {lab!r} on claim {cid}")
        cat = str(e.get("error_category") or "none").strip().lower() or "none"
        if lab == "supported":
            cat = "none"
        if cat not in audit_mod.CATS:
            cat = "none"
        notes = str(e.get("adjudicator_notes") or "").strip()
        rows.append(
            {
                "claim_id": cid,
                "slice": slice_by_cid.get(cid, ""),
                "adjudicator": rev,
                "adjudicated_label": lab,
                "error_category": cat,
                "adjudicator_notes": notes,
            }
        )

    audit_mod.write_csv(
        ADJ_CSV,
        ["claim_id", "slice", "adjudicator", "adjudicated_label", "error_category", "adjudicator_notes"],
        rows,
    )
    return {"saved_count": len(rows), "total": len(slice_by_cid), "csv_path": str(ADJ_CSV)}


def finalize_audit() -> dict:
    if not ADJ_CSV.is_file():
        raise ValueError("No adjudications saved yet.")
    _, rows = audit_mod.read_csv(ADJ_CSV)
    if len(rows) < 18:
        raise ValueError(f"Only {len(rows)}/18 claims adjudicated so far. Complete all 18 before finalizing.")
    summary = audit_mod.run(
        raters_dir=AUDIT_DIR,
        out=AUDIT_DIR,
        adjudication=ADJ_CSV,
        master_key=AUDIT_DIR / "test_audit_master_key.csv",
    )
    return {
        "counts": summary["counts"],
        "hybrid": summary.get("policies", {}).get("hybrid"),
        "unverified": summary.get("policies", {}).get("unverified"),
        "summary_path": str(AUDIT_DIR / "human_audit_summary.json"),
    }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>TerraWatch — Blind Human Adjudication (18 Claims)</title>
<style>
  :root {
    --bg: #f6f8f7; --card: #ffffff; --ink: #111827; --muted: #4b5563; --line: #e5e7eb;
    --green: #047857; --green-bg: #ecfdf5; --red: #b91c1c; --red-bg: #fef2f2;
    --amber: #b45309; --amber-bg: #fffbeb; --brand: #0f766e;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; background: var(--bg); color: var(--ink); line-height: 1.45; }
  .topbar {
    position: sticky; top: 0; z-index: 20; background: #fff; border-bottom: 1px solid var(--line);
    padding: 14px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
  }
  .title-wrap h1 { margin: 0; font-size: 19px; font-weight: 700; }
  .title-wrap p { margin: 2px 0 0; font-size: 13px; color: var(--muted); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
  .controls input {
    padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14px; min-width: 220px;
  }
  .pill { font-size: 13px; font-weight: 600; padding: 6px 12px; border-radius: 999px; background: #e6f4f1; color: var(--brand); }
  .btn-primary {
    background: var(--brand); color: #fff; border: 0; border-radius: 8px; padding: 9px 16px;
    font-size: 14px; font-weight: 600; cursor: pointer;
  }
  .btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
  .wrap { max-width: 1120px; margin: 20px auto 60px; padding: 0 20px; }
  .nav-dots { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 18px; }
  .dot {
    text-decoration: none; font-size: 12px; font-weight: 600; padding: 5px 10px; border-radius: 6px;
    border: 1px solid var(--line); background: #fff; color: var(--muted);
  }
  .dot.done-supported { background: var(--green-bg); border-color: #a7f3d0; color: var(--green); }
  .dot.done-contradicted { background: var(--red-bg); border-color: #fecaca; color: var(--red); }
  .dot.done-unverifiable { background: var(--amber-bg); border-color: #fde68a; color: var(--amber); }
  .guide {
    background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 14px 18px;
    margin-bottom: 18px; font-size: 13.5px; color: #374151;
  }
  .guide strong { color: var(--ink); }
  .card {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 20px;
    margin-bottom: 20px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }
  .card-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 12px; }
  .badge { font-size: 12px; font-weight: 700; padding: 3px 9px; border-radius: 6px; background: #f1f5f9; color: #334155; }
  .caption-box {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; margin-bottom: 14px;
  }
  .caption-main { font-size: 17px; font-weight: 700; margin: 0 0 6px; }
  .meta-row { font-size: 13px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 14px; }
  .strip-wrap { background: #0f172a; border-radius: 10px; padding: 8px; text-align: center; margin-bottom: 14px; }
  .strip-wrap img { max-width: 100%; height: auto; border-radius: 6px; cursor: zoom-in; display: block; margin: 0 auto; }
  .actions { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
  .vbtn {
    padding: 10px 18px; border-radius: 9px; border: 1.5px solid #d1d5db; background: #fff;
    font-size: 14px; font-weight: 700; cursor: pointer; transition: all 0.12s;
  }
  .vbtn:hover { border-color: #9ca3af; }
  .vbtn.active-supported { background: var(--green); border-color: var(--green); color: #fff; }
  .vbtn.active-contradicted { background: var(--red); border-color: var(--red); color: #fff; }
  .vbtn.active-unverifiable { background: var(--amber); border-color: var(--amber); color: #fff; }
  .extra-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; align-items: center; }
  .extra-row select, .extra-row input {
    padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13.5px;
  }
  .extra-row input { flex: 1; min-width: 240px; }
  .status-banner {
    display: none; margin-bottom: 18px; padding: 14px 18px; border-radius: 12px;
    background: var(--green-bg); border: 1px solid #6ee7b7; color: #065f46; font-size: 14px;
  }
  .lightbox {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88); z-index: 100;
    align-items: center; justify-content: center; padding: 20px; cursor: zoom-out;
  }
  .lightbox img { max-width: 96vw; max-height: 94vh; border-radius: 8px; }
  .save-msg { font-size: 12.5px; color: var(--muted); }
</style>
</head>
<body>
<div class="topbar">
  <div class="title-wrap">
    <h1>TerraWatch — Blind Adjudication (18 Claims)</h1>
    <p>Strict blind review · 100% independent of model verdicts and prior raters · Auto-saves after every click</p>
  </div>
  <div class="controls">
    <input id="reviewer" type="text" placeholder="Your Name / Initials (e.g. Alex K.)" />
    <span class="pill" id="progress">0 / 18 rated</span>
    <span class="save-msg" id="saveMsg"></span>
    <button class="btn-primary" id="finalizeBtn" disabled>Finalize 120/120 Audit</button>
  </div>
</div>

<div class="wrap">
  <div class="status-banner" id="finalBanner"></div>
  <div class="guide">
    <strong>Quick Guide (3–5 min total):</strong> Inspect each 4-panel strip (Full Before <code>T1</code>, Full After <code>T2</code>, Zoomed Before Crop, Zoomed After Crop — click any image to zoom full-screen) and judge whether the highlighted claim matches what you see:
    <strong>Supported</strong> (visually accurate) · <strong>Contradicted</strong> (clearly false / missed obvious change / wrong object) · <strong>Unverifiable</strong> (too small, blurry, shadowed, or ambiguous to tell).
  </div>
  <div class="nav-dots" id="navDots"></div>
  <div id="cards"></div>
</div>

<div class="lightbox" id="lightbox" onclick="this.style.display='none'">
  <img id="lightboxImg" src="" alt="Zoomed 4-panel strip" />
</div>

<script>
let STATE = { reviewer: "", items: [], categories: [] };
let saveTimer = null;

async function init() {
  const r = await fetch("/api/items");
  STATE = await r.json();
  document.getElementById("reviewer").value = STATE.reviewer || "";
  document.getElementById("reviewer").addEventListener("input", (e) => {
    STATE.reviewer = e.target.value;
    scheduleSave();
  });
  document.getElementById("finalizeBtn").addEventListener("click", doFinalize);
  render();
}

function updateProgress() {
  const done = STATE.items.filter(x => x.adjudicated_label).length;
  document.getElementById("progress").textContent = `${done} / ${STATE.items.length} rated`;
  document.getElementById("finalizeBtn").disabled = (done < STATE.items.length || !STATE.reviewer.trim());
  const dots = document.getElementById("navDots");
  dots.innerHTML = STATE.items.map((it, idx) => {
    const cls = it.adjudicated_label ? `dot done-${it.adjudicated_label}` : "dot";
    return `<a class="${cls}" href="#claim-${it.claim_id}">#${idx + 1} (C${it.claim_id})</a>`;
  }).join("");
}

function render() {
  const container = document.getElementById("cards");
  container.innerHTML = STATE.items.map((it, idx) => {
    const opts = STATE.categories.map(c => `<option value="${c}" ${it.error_category === c ? "selected" : ""}>${c}</option>`).join("");
    const showCat = it.adjudicated_label && it.adjudicated_label !== "supported";
    return `
    <div class="card" id="claim-${it.claim_id}">
      <div class="card-head">
        <div><span class="badge">Item ${idx + 1} of ${STATE.items.length}</span> &nbsp;<strong>${it.audit_id}</strong> · Claim #${it.claim_id}</div>
        <div style="font-size:12.5px;color:#64748b">${it.pair_id} · stratum: ${it.stratum}</div>
      </div>
      <div class="caption-box">
        <div class="caption-main">“${escapeHtml(it.caption)}”</div>
        <div class="meta-row">
          <span><strong>Claim span:</strong> ${escapeHtml(it.claim_span)}</span>
          <span><strong>Object:</strong> ${escapeHtml(it.object || "—")}</span>
          <span><strong>Action:</strong> ${escapeHtml(it.action || "—")}</span>
          ${it.quantity ? `<span><strong>Quantity:</strong> ${escapeHtml(it.quantity)}</span>` : ""}
          ${it.location ? `<span><strong>Location:</strong> ${escapeHtml(it.location)}</span>` : ""}
        </div>
      </div>
      <div class="strip-wrap">
        <img src="${it.image_url}" alt="${it.audit_id}" onclick="openZoom('${it.image_url}')" />
      </div>
      <div class="actions">
        <button class="vbtn ${it.adjudicated_label === 'supported' ? 'active-supported' : ''}" onclick="pick(${idx}, 'supported')">✓ Supported</button>
        <button class="vbtn ${it.adjudicated_label === 'contradicted' ? 'active-contradicted' : ''}" onclick="pick(${idx}, 'contradicted')">✕ Contradicted</button>
        <button class="vbtn ${it.adjudicated_label === 'unverifiable' ? 'active-unverifiable' : ''}" onclick="pick(${idx}, 'unverifiable')">? Unverifiable</button>
      </div>
      <div class="extra-row">
        <select onchange="setCat(${idx}, this.value)" style="${showCat ? '' : 'display:none'}">${opts}</select>
        <input type="text" placeholder="Optional brief visual note (e.g. clear new roof in upper-left crop)" value="${escapeAttr(it.adjudicator_notes || '')}" oninput="setNote(${idx}, this.value)" />
      </div>
    </div>`;
  }).join("");
  updateProgress();
}

function pick(idx, label) {
  if (!STATE.reviewer.trim()) {
    const inp = document.getElementById("reviewer");
    inp.focus();
    document.getElementById("saveMsg").textContent = "Enter your name/initials above first!";
    return;
  }
  STATE.items[idx].adjudicated_label = label;
  if (label === "supported") STATE.items[idx].error_category = "none";
  render();
  saveNow();
}

function setCat(idx, val) {
  STATE.items[idx].error_category = val;
  scheduleSave();
}

function setNote(idx, val) {
  STATE.items[idx].adjudicator_notes = val;
  scheduleSave();
}

function scheduleSave() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveNow, 350);
  updateProgress();
}

async function saveNow() {
  if (!STATE.reviewer.trim()) return;
  document.getElementById("saveMsg").textContent = "Saving…";
  const r = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reviewer: STATE.reviewer, items: STATE.items }),
  });
  const j = await r.json();
  document.getElementById("saveMsg").textContent = r.ok ? `Saved (${j.saved_count}/18)` : (j.error || "Save failed");
  updateProgress();
}

async function doFinalize() {
  await saveNow();
  const btn = document.getElementById("finalizeBtn");
  btn.disabled = true;
  btn.textContent = "Computing 120/120…";
  const r = await fetch("/api/finalize", { method: "POST" });
  const j = await r.json();
  const b = document.getElementById("finalBanner");
  b.style.display = "block";
  if (r.ok) {
    const h = j.hybrid || {};
    const pct = h.groundedness != null ? (h.groundedness * 100).toFixed(2) : "n/a";
    b.innerHTML = `<strong>Audit Closed (120 / 120 Gold Labels)!</strong> Unresolved: ${j.counts.unresolved_excluded} · Adjudicated: ${j.counts.gold_from_adjudication} · Hybrid Groundedness: <strong>${pct}% (${h.n_supported}/${h.n_accepted_with_gold})</strong>. Saved to <code>POC/milestone5/evidence/human_audit/human_audit_summary.json</code>.`;
    btn.textContent = "Audit Finalized ✓";
    window.scrollTo({ top: 0, behavior: "smooth" });
  } else {
    b.style.background = "#fef2f2"; b.style.borderColor = "#fca5a5"; b.style.color = "#991b1b";
    b.textContent = "Error: " + (j.error || "Finalize failed");
    btn.disabled = false; btn.textContent = "Finalize 120/120 Audit";
  }
}

function openZoom(url) {
  document.getElementById("lightboxImg").src = url;
  document.getElementById("lightbox").style.display = "flex";
}
function escapeHtml(s) { return String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
function escapeAttr(s) { return escapeHtml(s).replace(/'/g, "&#39;"); }

init();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if self.path == "/api/items":
            self._send_json(HTTPStatus.OK, load_18_items())
            return
        if self.path.startswith("/images/"):
            name = Path(unquote(self.path[len("/images/"):])).name
            fp = STRIPS_DIR / name
            if fp.is_file():
                raw = fp.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(body.decode("utf-8"))
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"})
            return
        if self.path == "/api/save":
            try:
                res = save_adjudications(data.get("reviewer", ""), data.get("items", []))
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if self.path == "/api/finalize":
            try:
                res = finalize_audit()
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self.send_error(HTTPStatus.NOT_FOUND)


def main():
    ap = argparse.ArgumentParser(description="Run TerraWatch 18-claim blind adjudication localhost app.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"TerraWatch Blind Adjudication App running at http://{args.host}:{args.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

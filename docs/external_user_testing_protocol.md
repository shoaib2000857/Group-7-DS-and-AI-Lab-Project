# TerraWatch — External Independent Installation & Usability Testing Protocol

This protocol provides a self-contained **10-minute verification and usability checklist** for a reviewer **outside Group 7** (e.g., an IIT Madras peer, teaching assistant, or municipal/remote-sensing analyst unfamiliar with the codebase) to test TerraWatch completely without assistance from the development team.

---

## Part A — Clean-Room External Installation Check (~3 Minutes)

Run the following commands in a fresh folder on any Windows, macOS, or Linux machine (no GPU or cloud keys required):

```bash
git clone https://github.com/shoaib2000857/Group-7-DS-and-AI-Lab-Project.git terrawatch-external-test
cd terrawatch-external-test
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/reproduce_all.py --offline-sample
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

**Pass Criteria (Part A):**
- [ ] `pip install -r requirements.txt` completes cleanly with zero manual edits.
- [ ] `python scripts/reproduce_all.py --offline-sample` prints `Overall Status : PASS` (4/4 stages PASS, 72/72 SHA-256 sample checks, 15/15 receipt checks).
- [ ] `http://127.0.0.1:8000/` opens the TerraWatch Workbench UI with zero console errors.

---

## Part B — Unassisted Analyst Usability Test (~7 Minutes)

Hand the browser (`http://127.0.0.1:8000/` or the live Cloud Run URL) to the external tester **without giving verbal hints** and ask them to complete these 5 tasks independently:

| # | Unassisted Analyst Task | Success Criteria | Completed Unassisted? | Time Taken | Friction / Comments |
|---|---|---|---|---|---|
| **1** | **Inspect a mixed verdict case (`test_000032.png`)** | Tester uses the Before/After wipe slider and explains in their own words: (a) what was accepted, (b) what was deferred, and (c) why the overall case says `DEFER` / Needs Human Review. | `[ ] Yes` / `[ ] With hint` | `___ s` | |
| **2** | **Understand an AI explanation** | Tester reads the deferred claim explanation and accurately explains *why* the system could not automatically verify the non-road/building detail. | `[ ] Yes` / `[ ] With hint` | `___ s` | |
| **3** | **Upload two satellite images (`T1` & `T2`)** | Tester uploads any two PNGs (e.g., from `data/samples/.../T1.png` and `T2.png`) and inspects the resulting change overlay and advisories (including small-change / haze / geography warnings). | `[ ] Yes` / `[ ] With hint` | `___ s` | |
| **4** | **Record a human review decision** | Tester accepts, rejects, or flags a deferred claim with a written comment and sees both the **original AI decision** and **their own decision** preserved separately in the Audit Trail. | `[ ] Yes` / `[ ] With hint` | `___ s` | |
| **5** | **Retrieve the audit record** | Tester exports the JSON audit bundle (`/api/export` button) and locates their recorded entry inside the downloaded file. | `[ ] Yes` / `[ ] With hint` | `___ s` | |

---

## Part C — External Tester Sign-Off Record

| Field | External Tester Entry |
|---|---|
| **Tester Name & Affiliation (Outside Group 7)** | *Pending external non-team tester sign-off* |
| **Test Date (UTC)** | `YYYY-MM-DD HH:MM UTC` |
| **OS / Browser / Python Version** | *e.g., Windows 11 / macOS / Chrome · Python 3.11* |
| **Part A (Clean-Room Install & `reproduce_all.py`)** | `[ ] PASS` / `[ ] FAIL` |
| **Part B (5 Unassisted Usability Tasks)** | `___ / 5 completed without assistance` |
| **Overall Usability Rating (1–5)** | `___ / 5` |
| **Key Feedback / Suggested Improvements** | *Summarize any confusing labels, layout friction, or positive observations.* |

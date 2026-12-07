# TA M. Nagarajan — Final Feedback, Reproducibility Mandate & Checklist

> **Archived:** 2026-12-08  
> **Source:** Course TA **M. Nagarajan** (IIT Madras BS DSAI Lab, BSDA4001)  
> **Scope:** Milestone 5 report clarifications, mandatory GitHub reproducibility & independent verification, Deployment & Reproducibility README checklist, and revised milestone report submissions.

---

## Part 1 — Milestone 5 Report Clarifications (M. Nagarajan, Nov 29, 8:38 PM)

The report demonstrates substantial progress in evaluating the trained models, testing robustness, analysing failures and implementing the end-to-end pipeline.

The following aspects need further clarification before the project can be considered fully evaluated.

### 1. Clarify the human evaluation results

The report claims 100% groundedness for 62 accepted claims in the human-audit subset. However, this should not be interpreted as 100% factual accuracy across the entire system.

Please clarify:
- How the **18 disagreements** between human reviewers were resolved,
- **Why only consensus-agreed claims** were included in the final groundedness calculation, and
- **What the results establish about the reliability of the system as a whole**.

### 2. Explain the limitations of the automatic evaluation

The automatic proxy labels do not always agree with human judgement. For example, a claim may be visually correct but marked as unsupported by the proxy evaluation.

Please:
- Explain how this affects the reported claim-verification scores, and
- **Distinguish clearly between proxy-based results and independently human-verified results**.

### 3. Clarify the system's ability to generalise

The detector performs well on LEVIR-MCI but considerably worse on SECOND-CC, particularly because the latter contains types of changes outside the model's training scope.

Please:
- Clarify the **types of satellite imagery and changes for which TerraWatch can reasonably be relied upon**,
- Ensure the system is **not presented as a general-purpose change detector** when its performance has been established primarily for **road and building changes**.

### 4. Explain the limitations of small-change detection

The report shows substantially weaker performance on small changes than on the overall test set.

Please:
- Explain **what this means for practical use**. For example, a user monitoring small buildings or structures should be made aware that the system may miss such changes even when its overall detection score appears satisfactory.

### 5. Distinguish caption similarity from factual correctness

The captioning model achieves good automatic captioning scores, but these scores do not necessarily establish that every statement in a description is factually correct.

For example, a caption may correctly identify that buildings have appeared but incorrectly state their number.

Please:
- Clarify how **factual correctness, object-count errors, missed changes and unsupported claims** are assessed separately.

---

## Part 2 — Mandatory Reproducibility & Independent Verification (M. Nagarajan, Dec 7, 2:12 PM)

**IMPORTANT NOTE: MUST READ and IMPLEMENT**

As a final and important requirement, your project should be completely reproducible by someone reviewing it on GitHub. A reviewer should be able to start with a fresh copy of your repository, follow the instructions provided, and reproduce your key results without having to guess or fill in missing steps.

Please ensure that:

- **README:** Clearly documents the complete process — data acquisition/preparation, environment setup, execution steps, key configurations and how to reproduce the reported results.
- **Code:** Includes all code required for the complete pipeline — data preparation, preprocessing, feature engineering, modelling, evaluation and results. Where practical, provide a **single entry-point script** that runs the major steps in sequence.
- **Data & Environment:** Include the required data (where permitted) or instructions for obtaining it, together with Python/package versions and other necessary dependencies. **Avoid hard-coded local paths or machine-specific files.**
- **Results:** Ensure that the key results reported in your project can be generated from the code and data provided in the repository.
- **Independent Verification:** Before submission, **at least one team member who was not primarily responsible for assembling the repository** should perform a **fresh clone/download** and reproduce the key results using only the instructions provided. Record this verification in the repository (e.g., in `REPRODUCIBILITY.md` or the `README.md`), stating:
  - Who performed the verification,
  - When it was performed,
  - Whether the key results were reproduced, and
  - Any significant deviations or issues encountered.  
  Any issues identified should be fixed before submission.

---

## Part 3 — GitHub README: Deployment & Reproducibility Checklist (M. Nagarajan, Dec 7, 2:16 PM)

### 1. Project Overview
- [ ] Clear description of the application and its purpose
- [ ] Key features highlighted
- [ ] High-level architecture (diagram if possible)

### 2. Environment Setup
- [ ] Python/version requirements specified
- [ ] OS/hardware requirements (if any)
- [ ] Virtual environment setup steps
- [ ] Dependencies listed (`requirements.txt` / `environment.yml`)

### 3. Configuration & Secrets
- [ ] List of required environment variables
- [ ] `.env.example` or sample config provided
- [ ] Clear instructions to set up API keys/tokens

### 4. Data & Inputs
- [ ] Dataset sources clearly mentioned
- [ ] Instructions to download/access datasets
- [ ] Data format and structure explained
- [ ] Preprocessing steps/scripts documented
- [ ] Sample/mock data provided (if real data not shareable)

### 5. Running the Application (Local Deployment)
- [ ] Step-by-step instructions to start the application
- [ ] Commands to run backend/services (e.g., FastAPI)
- [ ] Example input requests provided
- [ ] Expected outputs/results shown

### 6. Model / Pipeline Execution
- [ ] Training steps (if applicable)
- [ ] Inference steps clearly explained
- [ ] Model checkpoints access/download instructions
- [ ] Expected runtime and outputs described

### 7. End-to-End Reproducibility
- [ ] Complete workflow: `clone → setup → run → test`
- [ ] Minimal working example included
- [ ] Verified that instructions work on a clean setup

### 8. Deployment Details
- [ ] Deployment method explained (local / Docker / cloud)
- [ ] Port, endpoints, and access details provided
- [ ] Dockerfile and run steps (if applicable)
- [ ] Hosting limitations and constraints documented

### 9. Evaluation & Results
- [ ] Evaluation dataset description
- [ ] Metrics used (e.g., accuracy, mAP)
- [ ] Steps to reproduce results
- [ ] Limitations (e.g., synthetic data bias) acknowledged

### 10. Repository Structure
- [ ] Folder structure clearly outlined
- [ ] Key directories/files explained

### 11. Troubleshooting
- [ ] Common issues listed
- [ ] Fixes/workarounds provided

### 12. Contribution Summary
- [ ] Team member contributions documented

### 13. Future Improvements / Limitations
- [ ] Known gaps clearly stated
- [ ] Potential enhancements outlined

---

## Part 4 — Revised Milestone Reports Reminder

> `@all` This is a gentle reminder to submit any outstanding reports, including the **revised Milestone 3, 4, and/or 5 reports**, incorporating the feedback provided during the review process. Failure to submit the revised reports may result in lower scores, as project evaluation will be based on the completeness and quality of all required milestone submissions.

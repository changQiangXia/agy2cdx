# Parallel Wait-Time Ideation & Prep Protocol (等待期并行构思与备料 SOP)

Long training runs, Colab Ultra OOF reconstructions, or Kaggle cloud kernel commits often take **30 minutes to several hours**. **NEVER sit completely idle polling `sleep` while AutoDL CPU + Codex (DeepSeek Flash max) are sitting free!**

Whenever an asynchronous job is expected to run **`>= 10 minutes`**, immediately switch into a **bounded, zero-conflict Parallel Ideation Sprint**.

---

## 1. Resource Isolation Matrix (NEVER Sabotage the Running Job!)

| Where the Long Job Is Running | What AGY + Codex CAN Safely Run in Parallel | STRICTLY FORBIDDEN While Job Runs |
| :--- | :--- | :--- |
| **Google Colab Ultra** or **Kaggle Cloud Kernel** | AutoDL CPU + RAM are 100% free: error analysis, public notebook blind audits, `brainstorm_codex.sh`, pre-drafting `tasks/*_spec.md`, `pre_exec_leakage` audits, AND full **CPU-only Nested-CV post-processing / calibration / blending contenders** on already-cached `backbones/` in separate `experiments/<other_id>/` dirs! | Touching the active job's target output paths or saturating shared SSH/proxy tunnel |
| **Local AutoDL GPU** | **Light CPU / Read-Only Prep ONLY**: `brainstorm_codex.sh` (read-only), lightweight error analysis (`analysis/`), tunnel-safe public notebook blind audits & `kaggle-score-climb` lookups, pre-drafting `tasks/<next_exp>_spec.md` & `submission_kernel/` offline packaging, `pre_exec_leakage` audits on queued scripts | Launching ANY second GPU job, allocating heavy RAM that could OOM-kill training, saturating disk IO/tunnel, or editing files inside the running `experiments/<active_id>/` |

---

## 2. Four-Step Bounded Parallel Sprint (Convert Wait Time Into Concrete Next Moves)

1. **Confirm Background Job Is Running Cleanly (Async, No Blocking `sleep`)**:
   - Let the long command run as an async background task (or on Colab / Kaggle), using reactive task completion notification or a clean `schedule` wakeup timer — NEVER sit in a tight shell `sleep` polling loop!
2. **Run Fast Read-Only CPU Diagnostics & Intel Refresh (`search_indices` ONLY — NEVER Lockbox!)**:
   - Inspect worst-5% OOF errors, calibration bins, and subgroup / `slice_cols` failure modes on current `best_oof` (`analysis/error_diag_latest.md`).
   - Optionally audit 2–3 un-audited diverse public notebooks via `audit_codex.sh --mode notebook_blind_audit` (respecting tunnel-safe pacing) or query `kaggle-score-climb` (`case_search.py --deep`) for complementary endgame tricks.
3. **Co-Design Orthogonal Next-Step Hypotheses with Codex (`scripts/brainstorm_codex.sh`)**:
   ```bash
   bash scripts/brainstorm_codex.sh \
     --comp-dir <comp_dir> \
     --running-job "<what is currently training/committing>" \
     --error-analysis <comp_dir>/analysis/error_diag_latest.md \
     --out <comp_dir>/state/brainstorm_latest.json
   ```
   - Automatically feeds Codex (DeepSeek Flash max, **read-only**, zero Kaggle creds) the competition config, `loop_state.json`, `data_inventory.json`, `lb_ruler.json`, `shelved_branches.json`, `lessons_negative.md`, recent 12 experiments, and your error analysis.
   - Outputs 3–5 concrete, non-duplicate, zero-magic-number hypotheses in both JSON and plain-Chinese `state/parallel_ideas_latest.md`.
4. **Queue, Pre-Draft & Pre-Audit (Then Stop Busywork!)**:
   - Append the highest-ROI ideas into `registry/idea_backlog.md`.
   - Pre-write 1–3 ready-to-fire `tasks/<next_exp>_spec.md` contracts (and if any queued idea touches features/training, pre-audit its script with `audit_codex.sh --mode pre_exec_leakage` so zero GPU minutes are wasted on leakage once the current job ends!).
   - If AutoDL CPU/RAM are completely free (e.g. job is running on Colab/Kaggle) AND cached `backbones/` exist, you may also execute **1–2 pure CPU-only Arena contenders** in separate `experiments/<cpu_exp>/` folders via `dispatch_codex.sh` + `gate_exp.py`!
   - **Anti-Busywork Cap**: Once 2–3 solid next-step contracts (or parallel CPU contenders) are ready and queued, **STOP generating redundant brainstorms** so you don't bloat conversation context — pause cleanly and wait for the running job notification!

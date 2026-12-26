# Saturation Pivot, Error Analysis & Honest Stop SOP

When `consecutive_no_gain >= max_consecutive_no_gain` (default 5), DO NOT keep blindly tweaking the same post-processing parameters! Follow this strict two-stage escalation SOP.

---

## Stage 1 — Mandatory Pivot, Shelved-Branch Backtracking & Context Hygiene (Allowed Once per Run: `pivot_cycles_used == 0`)

0. **Check Shelved Branches, Gentle Mono-Loop Advisory & Context Reset (`scripts/handoff_snapshot.py`)**:
   - Inspect `state/shelved_branches.json` first: reopening a shelved non-adjacent branch often breaks local optima faster than pushing a stale linear chain.
   - If `evaluate.py` emits a gentle `mono_loop_advisory` (`>= 3` consecutive rejected runs with the same `action_tag`), shift to an orthogonal strategy family or reopen a shelved branch — never keep hammering the exact same tweak!
   - Review `registry/lessons_negative.md` (auto-injected into every `dispatch_codex.sh` call) so failed pitfalls are never repeated.
   - Every 5 experiments `gate_exp.py` refreshes `state/handoff_snapshot.md`; if your chat session has grown long, `/compact` or start a fresh session from `state/handoff_snapshot.md` to eliminate long-horizon drift.

1. **Quantitative Error Analysis (No Guessing)**:
   - Have Codex run a read-only diagnostic script on `best_oof` (`search_indices` ONLY — never Lockbox!):
     - Inspect the Top 5% worst-error samples (largest residuals / worst log-loss / false positives & false negatives).
     - Slice the official metric by key subgroups (target buckets, prediction confidence deciles, rare categories, time periods, missingness clusters).
     - Check calibration curve (predicted mean vs empirical target mean across 10 quantile bins) to identify systematic overconfidence/underconfidence or tail distortion.
2. **Diversity Gap Hunt (Zero-Training First)**:
   - Re-scan `nvidia-kaggle-skill` (`kernel_query.py` + `discussion_query.py`) specifically for **orthogonal model families** not yet in `backbones/` (e.g., if anchor is GBDT, hunt clean Neural/TabNet/Linear/Pretrained-Transformer `TIER_A` kernels).
   - Run `audit_codex.sh --mode notebook_blind_audit` on new candidates.
   - Re-query `kaggle-score-climb` via our 1-command bridge with your concrete error-analysis symptoms:
     `python3 scripts/consult_climb.py --comp-dir <comp_dir> --stage pivot --query "<top_error_symptom_or_metric>" --technique "<candidate_trick>"` (inspects 264 cases, `strict >= 2` GM claims, and technique counterexamples before wasting GPU/Codex cycles).
3. **Optional Targeted Lightweight Supplement (Max 1 Run, ≤ 2h)**:
   - ONLY if:
     - Error Analysis + correlation check prove a genuine model/feature diversity gap, AND
     - Zero-training public OOF reconstruction cannot fill that gap, AND
     - `supplement_train_runs_used < max_supplement_train_runs` (default 1), AND
     - Estimated runtime ≤ `max_supplement_hours` (default 2h; prefer Colab Ultra `L4`/`A100` via `hybrid-compute-autodl-colab` if AutoDL is in No-GPU mode).
   - Record via `python3 scripts/check_graduation.py --comp-dir <comp_dir> --record-supplement`.
   - Note: Any supplement that touches features or training pipeline MUST pass `audit_codex.sh --mode pipeline_change` before promotion!
4. **Record Pivot**:
   ```bash
   python3 scripts/check_graduation.py --comp-dir <comp_dir> --record-pivot
   ```

---

## Stage 2 — Second Saturation or Budget Exhausted → Honest 收口

When ANY hard limit hits (`experiments_run >= max_experiments`, elapsed hours `>= max_hours`, or `consecutive_no_gain >= max_consecutive_no_gain` after pivot):
1. If a genuine `VERIFIED_BEST` candidate exists above Anchor → proceed to Phase 4 (LOO Ablation → Final Codex Red-Team Audit → Single-Use Lockbox → Graduation Check → Machine Truth Report).
2. If NO verified improvement survived all gates (or Lockbox rejected the candidate):
   - Run:
     ```bash
     python3 scripts/check_graduation.py --comp-dir <comp_dir> --evaluate-breaker
     python3 scripts/render_report.py --comp-dir <comp_dir>
     ```
   - Honestly present the `NO_VERIFIED_IMPROVEMENT` machine truth report with every rejected experiment clearly listed. **Never lower thresholds, never cherry-pick single folds, and never deceive the user.**

## Emergency `CV_BROKEN` Freeze
If `cv_lb_check.py` detects that Local CV improved while a user-approved Public LB submission dropped:
- Immediately halt all post-processing/hyperparameter sweeps.
- Diagnose root cause in order:
  1. Submission ID ordering / column mapping / rounding / NaN handling bug;
  2. Train/test preprocessing mismatch (re-check Inference Parity `< 1e-5` & OOF-vs-Test KS);
  3. Public LB sample size noise (run `KExperienceSkill/scripts/lb_noise.py`);
  4. Genuine train/test distribution shift or split leakage (re-check Adversarial Validation & Group/Time leakage).
- Only resume after fixing root cause and logging `cv_lb_check.py --clear-cv-broken --reason "..."`.

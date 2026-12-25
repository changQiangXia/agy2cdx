# Task Specification (AGY -> Codex Single-Variable Contract)

- **exp_id**: `exp_001_example`
- **competition_slug**: `<slug>`
- **competition_dir**: `<abs_path_to_comp_dir>`
- **phase**: `Phase 2 - Post-Processing / Ensembling`
- **mode**: `surgical_override | postprocess | ensemble | oof_reconstruct | lightweight_repro | code_notebook_pack`
- **source_reference**: `<climb case_id / tricks_vault id / audited Tier B kernel ref / error analysis finding>`

## 1. Single Falsifiable Hypothesis (Minimally Invasive Surgery Principle)
- **What changes (EXACTLY ONE variable)**:
- **Why it should improve the official metric** (mechanism, not guesswork):
- **Surgical restraint & High-Anchor Qualitative Discipline**:
  - When iterating on an already strong notebook (`--delicate-regime`): stay focused on ONE clear hypothesis — do NOT refactor unrelated code, do NOT bundle multiple independent ideas, and NEVER silently edit random seeds, fold splits, or model hyperparameters during post-processing (checked via `scripts/diff_budget_guard.py`, judged qualitatively rather than by rigid line count).
  - If adding a custom module or conflict-row post-processing (`surgical_override`): target ONLY high-confidence conflict rows (`modification_rate <= 5%`, `surgical_precision >= 70%` — better to flip fewer than cause collateral damage).
  - Respect diminishing marginal returns: a tiny, ultra-certain, non-overfit micro-gain (`+0.0001`, ≥80% fold wins, zero degradation) is worth preserving conservatively — NEVER over-hype it as a breakthrough and NEVER stack multiple unverified edits hoping for a dramatic LB jump!
- **Sober Pre-Mortem & Online LB Skepticism (MANDATORY — default Null Hypothesis = 0 real online gain)**:
  - **Top 2 ways this idea could overfit locally or fail on online LB**:
  - **Hard Kill Criteria** (exact failure condition upon which we discard this direction immediately with zero excuse-making):
  - **Online LB transfer uncertainty** (compare expected gain vs `lb_noise` / historical CV-LB gap volatility — do NOT predict a target LB score):
- **Runtime / Timeout & `< 1 MB` Code Size safety**:
  - Keep inference/post-processing vectorized (NO slow Python row loops like `iterrows()`/`.apply(axis=1)` on test set); projected Kaggle hidden-test runtime MUST stay `<= 70%` of official timeout limit.
  - Submitted kernel code (`submission_kernel/`) MUST be strictly `< 1 MB` (`< 1,048,576` bytes, official Kaggle limit). NEVER inline lookup tables, weights, large dicts/arrays, or heavy notebook cell outputs — offload artifacts to a private Kaggle Dataset and strip outputs!
- **Expected Nested OOF CV direction & minimum meaningful gain**:
- **Failure / Reject criterion**:

## 2. Scope & File Boundaries (STRICT)
- **Allowed to create/edit**:
  - `experiments/<exp_id>/...`
- **STRICTLY READ-ONLY (DO NOT MODIFY)**:
  - `locked/*` (`metric.py`, `folds.parquet`, `lockbox_idx.npy`, `schema.json`)
  - `registry/*` (updated ONLY by deterministic `agy2cdx` scripts)
  - `backbones/*` (immutable cached OOF/test predictions)
- **Zero Magic-Number Rule**:
  - Do NOT hardcode thresholds, blend weights, clipping bounds, temperature scalars, or constants copied from public notebooks.
  - Define an explicit search space and fit ALL parameters strictly inside `K-1` folds (Nested OOF CV) via `param_sweep.py` or an equivalent nested-CV driver.

## 3. Required Outputs in `experiments/<exp_id>/`
1. `oof_pred.npy` — aligned 1:1 with `locked/folds.parquet` (exact row count & order)
2. `test_pred.npy` — aligned 1:1 with `sample_submission.csv`
3. `parity_val_pred.npy` & `parity_val_indices.npy` — validation fold subset passed through the EXACT test inference/post-processing function (for `< 1e-5` parity verification)
4. `sweep_summary.json` — parameter search space, fold-wise optimal params, neighbor perturbation results (when experiment has tunable parameters)
5. `run_summary.json` — machine-readable summary matching the required contract below:
```json
{
  "exp_id": "exp_001_example",
  "status": "completed | failed | blocked",
  "touched_pipeline_or_features": false,
  "has_tunable_params": true,
  "n_tunable_params": 1,
  "oof_path": "experiments/exp_001_example/oof_pred.npy",
  "test_path": "experiments/exp_001_example/test_pred.npy",
  "parity_val_pred_path": "experiments/exp_001_example/parity_val_pred.npy",
  "parity_val_indices_path": "experiments/exp_001_example/parity_val_indices.npy",
  "sweep_summary_path": "experiments/exp_001_example/sweep_summary.json",
  "notes": "Concise factual summary of implementation and smoke test."
}
```

## 4. Verification & Smoke Test Command
- Smoke test (must pass before full run):
  ```bash
  python3 experiments/<exp_id>/run.py --smoke-test
  ```
- Full Nested-CV run:
  ```bash
  python3 experiments/<exp_id>/run.py
  ```

## 5. Recent Context & Pitfalls (Do Not Repeat)
- Latest verified best `exp_id` & Nested OOF CV:
- Recent rejected experiments and why they failed:
- Known leakage traps / metric subtleties in this competition:

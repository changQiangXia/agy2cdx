# Four-Stage Post-Processing & Ensembling Verification Protocol

Post-processing and blending deliver huge Kaggle rank jumps — and are the #1 source of silent CV/LB overfitting when done carelessly. Every tunable experiment MUST obey this protocol.

---

## 1. Zero Magic Numbers & Strict Nested OOF CV
- **FORBIDDEN**: Fitting a threshold, temperature, rank power, clipping bound, or ensemble weight on all OOF rows and reporting that same OOF score.
- **REQUIRED**: Wrap ALL parameter fitting inside **Nested K-Fold CV** on `search_indices` ONLY (the 10% Lockbox is invisible):
  - For each fold `k in 0..K-1`: fit parameters $\theta^*_k$ strictly on the other `K-1` folds (`folds != k`), then apply $\theta^*_k$ to predict held-out fold `k`.
  - For `test_pred` (and untouched Lockbox evaluation at graduation): aggregate fold-fitted parameters cleanly via **fold median** (`np.median([theta_0, ..., theta_{K-1}])`) — never re-fit on the Lockbox!

## 2. Four Mandatory Verification Stages (`scripts/param_sweep.py`)
1. **Stage 1 — Coarse Scan**: Wide linear/log grid covering the plausible parameter domain inside each inner training fold. Confirms a genuine macro trend exists rather than random noise.
2. **Stage 2 — Fine Search**: Zoomed search around each inner fold's coarse winner (`[coarse - step, coarse + step]`).
3. **Stage 3 — Plateau & Cross-Fold Parameter Stability Check**:
   - **Plateau Test**: Perturb each fold's optimal $\theta^*_k$ by **±5%** and **±10%** on held-out fold `k`. At least **75%** (`min_neighbor_pass_ratio = 0.75`) of neighbors must STILL beat baseline. Isolated needle spikes are automatically rejected!
   - **Fold-Param Variance Test**: Compute scale-aware Coefficient of Variation of $[\theta^*_0, \dots, \theta^*_{K-1}]$. Must satisfy `max_fold_param_cv <= 0.35`. If Fold 0 wants `alpha = 0.2` and Fold 1 wants `alpha = 1.8`, the parameter is fitting fold noise → **REJECT**!
4. **Stage 4 — Leave-One-Out (LOO) Ablation**:
   - Before Graduation Gate, take the final multi-step post-processing / ensemble pipeline `[S1, S2, ..., Sm]` and run `param_sweep.leave_one_out_ablation(...)`.
   - Drop each step one at a time. Any step whose removal does NOT degrade Nested OOF CV beyond `min_abs_gain` MUST be deleted (Occam's Razor).

## 3. Statistical Acceptance Bar (`scripts/evaluate.py`)
A candidate is kept ONLY if ALL hold simultaneously on `search_indices`:
- `delta_vs_best > min_abs_gain`
- `fold_win_ratio >= 0.60` (e.g. ≥ 3/5 folds strictly improve)
- **Paired Bootstrap 95% CI lower bound > 0**, with **Bonferroni `--looks` correction** (`alpha / n_trials`) to defeat multiple-hypothesis Winner's Curse!
- `plateau_passed == True` (whenever `has_tunable_params == True`)
- `verify_exp.py` == `PASS` (Inference Parity max diff `< 1e-5`, OOF-vs-Test KS `< 0.25`, zero NaN/Inf, zero Lockbox reference).

## 4. Multi-Backbone Ensembling Discipline
When combining multiple `TIER_A` backbones cached in `backbones/`:
1. First compute pairwise Spearman/Pearson correlation of their OOF predictions. If correlation `> 0.995`, adding the second model rarely justifies extra complexity unless LOO proves it.
2. Verify all backbones share the EXACT same row order & `locked/folds.csv` alignment (cross-check IDs & target correlation individually!).
3. Prefer low-DOF constrained combinations first (non-negative simplex weights summing to 1, rank average, log-odds / logit blending, ridge with L2 regularization fitted inside Nested CV) before complex stackers.
4. Apply post-processing AFTER ensembling (or verify order via LOO ablation) so individual models aren't distorted before blending.

## 5. High-Anchor Delicate Regime, Non-Degradation & Minimally Invasive Surgery
Near the leaderboard frontier, **diminishing marginal returns (边缘效应)** dominate: modifying too many pieces of an already-strong notebook destroys its delicate error-cancellation equilibrium and causes painful LB drops, while tiny, ultra-certain, reproducible micro-gains (`+0.0001`–`+0.001`) compound safely into medals.

1. **0-Edit Reproduction Lock & Safe-Preservation Default ("改不好就原封不动明哲保身")**:
   - Always reproduce the unmodified strong public notebook locally FIRST (`corr > 0.9999` / verified anchor CV) and lock it in `backbones/` before touching a single line.
   - **Refine existing proven logic before inventing new wheels**: make existing mechanisms cleaner, smoother, and better calibrated rather than tearing them out to build complex replacements.
   - **Default to keeping the original intact**: every refinement is guilty until proven innocent. If a refinement fails ANY statistical, non-degradation, surgical, or Lockbox check, discard it immediately and roll back cleanly to the uncorrupted safe baseline (even if Lockbox rejects it at the very end, `check_graduation.py` automatically restores `best_exp_id` back to the untouched anchor!).
2. **Qualitative Scope & Anti-Silent-Refactor Guard (`scripts/diff_budget_guard.py`)**:
   - **Qualitative restraint, NEVER rigid line counting**: Clean, well-structured single-variable code is never rejected merely for having more lines or helper functions. Instead, keep every edit conceptually atomic, focused on ONE clear intent, and avoid "cleanup refactors" of unrelated code in a strong notebook.
   - **Hard-block objective silent scope creep (`SILENT_SCOPE_CREEP`)**: Forbids secretly altering random seeds, fold splits, model hyperparameters, or `.fit()`/`.train()` calls inside a `postprocess` / `surgical_override` step; broad or scattered edits trigger a gentle qualitative advisory for Codex Red-Team Audit rather than a bureaucratic line-count block.
   - Enable `--delicate-regime` on strong backbones: tightens fold win bar to **`>= 80%`**, worst-fold drop cap to **`<= 0.05%`**, suspicious-jump red-team trigger to **`0.5%`** (instead of `2%`), logs anchor prediction correlation as a soft advisory, AND welcomes tiny verified micro-gains down to **`>= 1e-7`** once all certainty gates pass!
   - Lock every single verified micro-gain cleanly (and prune via Stage 4 LOO ablation) before attempting the next — never bundle 4 unrelated changes hoping for a huge jump.
3. **Monotonic Non-Degradation Gate (Enforced on EVERY Experiment in `evaluate.py`)**:
   - **Zero Worst-Fold Regression**: Never sacrifice one fold to inflate mean CV ("拆东墙补西墙"). `worst_fold_delta` must stay above `-min(max_worst_fold_rel_drop * |best_cv|, 0.5 * delta_vs_best)`.
   - **Quantile-Slice Non-Degradation**: Across 5 prediction quantile slices (`Q1..Q5`), no slice may suffer a severe relative drop (`> 1.5%`) and at most `40%` of slices may regress slightly.
   - **Bootstrap Downside Risk Cap**: `p_non_improve <= 0.025` (resampling probability of degradation strictly bounded).
   - **Convex Damping Fallback**: If an idea improves mean CV but trips worst-fold or slice degradation, shrink intervention strength (`pred_damped = (1 - λ) * base + λ * cand`, fitting `λ ∈ (0, 1]` inside Nested CV) or raise the conflict confidence threshold until degradation disappears; if it still degrades, **roll back cleanly**.
4. **Minimally Invasive Surgery (`--surgical-mode`: 宁可少翻绝不误伤)**:
   - Target ONLY high-confidence conflict rows: **`modification_rate <= 5%`** (tighter `1%–2%` is even better!), **`surgical_precision = n_helped / (n_helped + n_hurt) >= 70%`** (`collateral_damage_rate <= 30%`), and **`test_oof_mod_rate_ratio in [0.40, 2.50]`**.
   - Single-variable restraint: test one surgical rule at a time, then prune via Stage 4 LOO ablation.

## 6. Probe-Calibrated Tight Local Ruler (`scripts/lb_ruler.py`)
Once you organically accumulate `M >= 3` **user-approved** online submissions with real Public LB scores in `registry/lb_anchors.jsonl`, treat them as **calibration probes** (NEVER submit dummy LB probes to leak targets!):
1. **Strict Anti-Overfitting LOPO Calibration**:
   - `lb_ruler.py --calibrate` compares candidate local rulers strictly via **Leave-One-Probe-Out (LOPO) Cross-Validation**:
     - `uniform_oof` (unweighted overall OOF)
     - `mean_fold` (unweighted fold average)
     - `variance_penalized_lcb` (`CV ± 0.5 * fold_std` — rewards fold stability)
     - `adversarial_density_weighted` (0-DOF test-density reweighting if `locked/test_density_weights.npy` was saved in Phase 0)
     - `regularized_fold_weighted` (ONLY when `M >= 4`: heavily L2-shrunk toward uniform on bounded simplex `w_k >= 0.05`, selected ONLY if it strictly beats `uniform_oof` in LOPO RMSE & concordance!).
2. **Dual-Ruler Agreement Enforcement**:
   - Once `state/lb_ruler.json` reaches `CALIBRATED`, `evaluate.py` evaluates every new candidate on BOTH the primary locked metric AND the Tight Local Ruler (`ruler_delta_vs_best > 0`), rejecting candidates with `RULER_DISAGREEMENT` so local gains maximize real online transfer.
   - Also tracks `min_transferable_cv_gain` (CV-LB noise band) so you avoid wasting daily submission slots on gains smaller than the CV-LB residual noise floor!

## 7. Submission Timeout & `< 1 MB` Code-Size Prevention Gate (`scripts/runtime_budget_check.py`)
Never lose a medal to a Kaggle Notebook Timeout or get rejected by Kaggle's official **1 MB code upload limit**!
1. **Official `< 1 MB` Submitted Code Size Limit (`max_code_bytes = 1,048,576`)**:
   - Every candidate kernel under `submission_kernel/` MUST stay strictly **`< 1 MB`** (warn at `800 KB`, hard FAIL at `>= 1,048,576` bytes for any individual file OR total kernel directory payload).
   - **Never inline** serialized models, lookup dicts/arrays, large prompt templates, base64 blobs, or saved `.ipynb` outputs/images inside submitted code! Put all artifacts into a private Kaggle Dataset (via `agentic-kaggle-skill/scripts/prepare_kaggle_dataset.py`), strip all cell outputs before pushing, and keep the kernel itself pure, modular code (typically `< 100 KB`).
2. **Conservative Hidden-Test Projection**:
   $$\text{projected\_sec} = \text{fixed\_overhead\_sec} + \frac{\text{bench\_elapsed\_sec}}{\text{bench\_samples}} \times \text{expected\_hidden\_test\_rows} \times \text{hardware\_speed\_ratio}$$
   - Must stay **`<= 70%`** of `kaggle_timeout_limit_sec` (leaving 30% headroom for Kaggle GPU/IO jitter and hidden test growth).
   - Account for hardware slowdown (`hardware_speed_ratio`: e.g. `2.0x` when local AutoDL/Colab L4/A100 is faster than Kaggle T4/P100!).
3. **Mandatory Timeout, OOM & Packaging Discipline**:
   - **Vectorize post-processing** (NumPy / Polars / vectorized Pandas — NEVER `.iterrows()` or `.apply(axis=1)` on test DataFrames!).
   - **Offline-safe loading**: `local_files_only=True` and `/kaggle/input/...` paths; zero `pip install` or online URL fetches inside `submission_kernel/`.
   - **Memory hygiene**: Wrap PyTorch inference in `torch.inference_mode()` (or `torch.no_grad()`), delete models & call `gc.collect(); torch.cuda.empty_cache()` between sequential models/folds.
   - **Soft Deadline Watchdog**: In multi-model ensembles, record `t_start = time.monotonic()` and check remaining budget before starting each secondary backbone/TTA pass; gracefully fall back to the completed primary backbone predictions if remaining time drops below a safe margin so a valid `submission.csv` is ALWAYS written!
   - **Artifact SHA-256 Manifest Lock (`scripts/manifest_lock.py`)**: Lock all weights/tables staged for a private Kaggle Dataset into `submission_kernel/artifact_manifest.json` + `_verify_manifest.py` and call `verify_kaggle_artifacts("/kaggle/input/<slug>")` at kernel startup — prevents silently running stale dataset versions!
   - **End-to-End Packaging Parity & Chaos Stress Test (`scripts/kernel_chaos_test.py`)**: Execute the actual packaged `submission_kernel/` offline on (a) real public `test.csv` asserting `max(|sub_pred - best_test_pred|) <= 1e-5` and (b) a synthetic 3× chaos test set (injected NaNs, unseen categories, extremes, shuffled IDs) asserting zero crash, valid ID alignment, zero NaNs, and peak RSS within Kaggle RAM limits!

## 8. Single-Use 10% OOF Lockbox (`N >= 5000`)
- Never inspect Lockbox scores during iteration.
- Only after Graduation Checks 1–5 & `runtime_budget_verified` are ALL green (including Codex `final_graduation` `AUDIT_PASS`), run `check_graduation.py --open-lockbox` ONCE.
- If Lockbox delta vs Anchor is `<= 0`, the loop overfit during search (`LOCKBOX_OVERFIT_REJECTED`). Accept the rejection honestly!

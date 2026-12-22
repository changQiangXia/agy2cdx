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

## 5. Minimally Invasive Surgery Rule (微创手术原则：宁可少翻绝不误伤)
When adding custom post-processing modules, conflict-resolution overrides, or rule-based adjustments on top of a strong verified public backbone:
1. **Target ONLY High-Confidence Conflict Rows**: Never apply aggressive global overrides to low-confidence regions where the backbone is already strong.
2. **Enforce `--surgical-mode` in `evaluate.py`**:
   - **`modification_rate <= 5%`** (configurable per competition — tighter `1%–2%` is even better!): keep interventions surgical and minimal.
   - **`surgical_precision = n_helped / (n_helped + n_hurt) >= 70%`** (`collateral_damage_rate <= 30%`): prefer flipping fewer rows with 85% precision over flipping 10× more rows at 53% precision!
   - **`test_oof_mod_rate_ratio in [0.40, 2.50]`**: if a surgical rule fires on 1.5% of OOF rows, it MUST fire on a comparable share of Test rows (a 10× spike on Test signals a distribution/pipeline bug!).
3. **Single-Variable Restraint**: Never bundle 3 conflict rules into one experiment. Validate each surgical rule individually, then run Stage 4 LOO ablation.

## 6. Submission Timeout Prevention Gate (`scripts/runtime_budget_check.py`)
Never lose a medal to a Kaggle Notebook Timeout on hidden private test data!
1. **Conservative Hidden-Test Projection**:
   $$\text{projected\_sec} = \text{fixed\_overhead\_sec} + \frac{\text{bench\_elapsed\_sec}}{\text{bench\_samples}} \times \text{expected\_hidden\_test\_rows} \times \text{hardware\_speed\_ratio}$$
   - Must stay **`<= 70%`** of `kaggle_timeout_limit_sec` (leaving 30% headroom for Kaggle GPU/IO jitter and hidden test growth).
   - Account for hardware slowdown (`hardware_speed_ratio`: e.g. `2.0x` when local AutoDL/Colab L4/A100 is faster than Kaggle T4/P100!).
2. **Mandatory Timeout & OOM Coding Discipline**:
   - **Vectorize post-processing** (NumPy / Polars / vectorized Pandas — NEVER `.iterrows()` or `.apply(axis=1)` on test DataFrames!).
   - **Offline-safe loading**: `local_files_only=True` and `/kaggle/input/...` paths; zero `pip install` or online URL fetches inside `submission_kernel/`.
   - **Memory hygiene**: Wrap PyTorch inference in `torch.inference_mode()` (or `torch.no_grad()`), delete models & call `gc.collect(); torch.cuda.empty_cache()` between sequential models/folds.
   - **Soft Deadline Watchdog**: In multi-model ensembles, record `t_start = time.monotonic()` and check remaining budget before starting each secondary backbone/TTA pass; gracefully fall back to the completed primary backbone predictions if remaining time drops below a safe margin so a valid `submission.csv` is ALWAYS written!

## 7. Single-Use 10% OOF Lockbox (`N >= 5000`)
- Never inspect Lockbox scores during iteration.
- Only after Graduation Checks 1–5 & `runtime_budget_verified` are ALL green (including Codex `final_graduation` `AUDIT_PASS`), run `check_graduation.py --open-lockbox` ONCE.
- If Lockbox delta vs Anchor is `<= 0`, the loop overfit during search (`LOCKBOX_OVERFIT_REJECTED`). Accept the rejection honestly!

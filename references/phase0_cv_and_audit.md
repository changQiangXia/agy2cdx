# Phase 0 — Universal CV Design, Anti-Leakage & Adversarial Validation Checklist

Complete EVERY applicable check BEFORE running `scripts/seal_locked.py --seal`.

---

## 1. Submission Mode Classification
Determine from official competition rules (`nvidia-kaggle-skill/scripts/fetch_competition_info.py` + `KSkills`):
- **`classic_csv`**: Predictions evaluated directly from uploaded `submission.csv`.
- **`code_notebook`**: Final Kaggle Notebook must run offline (`internet=off`) on a hidden test set within time/RAM/GPU limits. Plan test-time runtime budget early so post-processing/ensembling stays within Kaggle inference caps!

## 2. Modality-Specific CV Split Rules (Root Cause #1 of CV/LB Decoupling)
Never default blindly to random KFold! Choose the split that mirrors **how Kaggle constructed the test set**:

| Data Structure | Mandatory Split Strategy | Fatal Trap to Avoid |
| :--- | :--- | :--- |
| **Grouped entities** (same user, patient, store, image series, document, molecule scaffold) | `GroupKFold` / `StratifiedGroupKFold` | Same entity split across train & val → massive fake CV gain, LB crash |
| **Time-ordered** (forecasting, drift over dates/seasons, sequential events) | Purged `TimeSeriesSplit` or Temporal Block Holdout (with embargo gap if lag features exist) | Random shuffle leaks future regimes & target autocorrelation into past |
| **Imbalanced classification / rare classes** | `StratifiedKFold` (or Multilabel Iterative Stratification) | High fold variance, unstable AUC/F1 thresholds |
| **Exact or near-duplicate rows / images / texts** | Deduplicate or group near-duplicates into the same fold | Near-identical train/val pairs memorize noise |
| **Multi-target / ranking / query groups** | Group by `query_id` / `session_id` | Splitting a query across folds breaks MAP@K / NDCG@K |

## 2.5. Auxiliary Data Asset Inventory (`scripts/data_inventory.py`)
Never silently ignore auxiliary tables, lookup metadata, or secondary modality subdirectories shipped alongside `train.csv`!
1. Run `python3 scripts/data_inventory.py --comp-dir <comp_dir>` right after downloading competition data.
2. Inspect `state/data_inventory.json`: explicitly account for every auxiliary CSV/parquet/subdirectory (`used` vs `intentionally_skipped` with reason) before locking your plan.

## 3. Mandatory Train vs Test Audit (Adversarial Validation)
Before locking folds or trusting public notebooks:
1. Check column-by-column missing rates, ranges, and unseen categories between `train` and `test`.
2. Train a fast **Adversarial Validation** classifier (`is_test = 0 vs 1`, excluding raw ID only after checking if ID itself encodes time/order!):
   - **AUC < 0.55**: Train and test are well-aligned (IID).
   - **0.55 ≤ AUC ≤ 0.65**: Mild shift — inspect top discriminative features; watch OOF-vs-Test KS closely.
   - **AUC > 0.65**: **SEVERE DISTRIBUTION SHIFT ALERT!** Identify drifting columns (often timestamp, site, group, or device). Re-design CV split (e.g., temporal or group-based) to mirror the shift BEFORE modeling or post-processing!

## 4. Official Metric Exactness (`locked/metric.py`)
Verify ALL 5 subtleties before sealing `locked/metric.py`:
1. **`overall_oof` vs `mean_fold`**: Does official evaluation compute the metric once over the entire test set (`overall_oof` — critical for ROC AUC, PR AUC, F1, LogLoss, R², QWK) or average across groups/queries?
2. **Probability clipping / epsilon**: Exact `eps` for LogLoss / BCE? Exact tie-breaking for ranking / AUC?
3. **Sample weights / class weights**: Does the competition apply per-row or per-class weights?
4. **Target transform**: Is RMSE evaluated on `log1p(y)` (RMSLE) or raw `y`?
5. **Unit tests**: Write explicit known-answer tests in `locked/metric.py:run_unit_tests()` and pass `--self-test`.

## 5. Sealing Checklist
1. Save `locked/folds.csv` with exact original train row order (`id`, `target`, `fold`, optional `group`, plus any optional domain slice columns you want guarded in `competition_config.json["slice_cols"]` — leave `slice_cols: []` if the competition has no clear domain slices).
2. Run `python3 scripts/lockbox_split.py --comp-dir <comp_dir>` (creates 10% group-safe Lockbox when `N >= 5000`).
3. Run `python3 scripts/seal_locked.py --comp-dir <comp_dir> --seal`.
4. From this point onward, `locked/*` is immutable.

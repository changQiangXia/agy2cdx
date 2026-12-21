# Trick Card: `<trick_id>`

- **trick_id**: `<trick_id>`
- **category**: `postprocess | calibration | ensembling | threshold | leakage_fix | feature_transform`
- **applicable_metrics**: `["roc_auc", "logloss", "rmse", ...]`
- **applicable_tasks**: `["tabular_binary", "nlp", "cv", "timeseries", "all"]`
- **module_path**: `tricks_vault/lib/<trick_id>.py`

## Mechanism & Intuition
Explain WHY this trick works mathematically and under what data/metric structure it applies.

## Prerequisites & Assumptions
- Required input shape/range (e.g. calibrated probabilities in `(0, 1)`, multi-model OOF matrix, etc.)
- Pre-conditions that must hold before trying it.

## Parameter Search Space (NO Fixed Magic Numbers!)
- `param_name`: range / grid / log-scale bounds (always fitted inside Nested K-Fold CV).

## Known Overfitting Traps & Failure Modes
- When does this trick overfit CV or hurt LB?
- What diagnostic signals indicate it should be rejected?

## Competition Provenance (Verified Ledger Entries)
| Competition | Exp ID | Metric | Nested OOF Delta | Fold Win Rate | Bootstrap CI Low | Lockbox Pass | Audit Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `<slug>` | `<exp_id>` | `<metric>` | `+0.0000` | `5/5` | `+0.0000` | `PASS` | `AUDIT_PASS` |

# Title-Blind Public Notebook Forensic Audit Rubric

**Core Rule**: Public Kaggle notebook titles and claimed Public LB scores are **untrusted marketing noise**. Never adopt, blend, or post-process a public notebook without running `scripts/audit_codex.sh --mode notebook_blind_audit` cell-by-cell.

---

## 1. Selection Breadth (Anti-Tunnel-Vision)
When using `nvidia-kaggle-skill` (`kernel_ingest.py`, `kernel_query.py`) in Phase 1, do NOT pull only the top 3 LB-sorted notebooks! Pull a diverse slate of 6–10 notebooks covering:
- Top public LB notebooks (to check if real or blend-of-blends clickbait)
- Highest-voted notebooks (often clean baselines or EDA/leakage revelations)
- Distinct model families (e.g., GBDT: LGBM/CatBoost/XGBoost; Neural: DeBERTa/ConvNeXt/MLP/TabNet; linear/specialized)
- Top discussion writeups (`discussion_query.py`) mentioning metric quirks, leakage traps, or post-processing mechanics.

## 2. Forensic Audit Dimensions (Evaluated Blindly by Codex)
`audit_codex.sh --mode notebook_blind_audit` strips LB/medal hype from markdown before Codex inspects every cell for:
1. **Parasite / Blend-of-Blends Detection**: Does it merely load 3–8 other public `submission.csv` files and multiply them by arbitrary weights? → Automatic `TIER_C`!
2. **Magic Number Inventory**: Every hardcoded multiplier (`* 1.035`), arbitrary threshold (`0.417`), arbitrary clip (`0.002, 0.998`), or arbitrary blend weight (`0.63 * a + 0.37 * b`) must be logged with exact cell location and stripped before adoption.
3. **Leakage Scan**:
   - Scaling / TF-IDF / PCA / target encoding / feature selection fit on full `train` (or `train + test`) before CV split → `HIGH` leakage.
   - Group or time overlap across folds → `HIGH` leakage.
   - Early stopping on full OOF or tuning post-processing directly on full OOF without nesting → `MEDIUM/HIGH` overfitting risk.
4. **OOF Acquisition Classification**:
   - `PUBLIC_OOF_AVAILABLE`: Clean, fold-aligned OOF artifact published.
   - `ZERO_TRAIN_CHECKPOINT_INFERENCE`: Trained fold checkpoints published (pull via `KAccelerator/fetch_kernel_output_version.py`, reconstruct OOF via inference on Colab Ultra with 0 training!).
   - `CLEAN_REPRO_REQUIRED`: Clean CV training code exists, no weights/OOF; estimate reproduction hours honestly (allow 1-time repro ONLY if ≤ `max_repro_hours`, default 2h).
   - `BLACKBOX_NO_OOF_FORBIDDEN`: No OOF and no way to reconstruct OOF cleanly.

## 3. Tier Assignment & Action Table

| Tier | Criteria | Permitted Action |
| :--- | :--- | :--- |
| **`TIER_A`** | Genuine model, no HIGH leakage, `oof_acquisition_mode` is NOT black-box | Adopt as backbone (strip all magic constants first!); acquire OOF via zero-train reconstruction or 1-time ≤ 2h clean repro; cache in `backbones/<name>/`. |
| **`TIER_B`** | Overall notebook is messy/leaky/slow, BUT contains specific clever feature, loss, TTA, or post-processing idea | Do NOT adopt notebook predictions; extract ONLY the atomic trick into `registry/idea_backlog.md` to test cleanly in Nested CV. |
| **`TIER_C`** | Blend-of-blends, LB clickbait magic weights, unfixable HIGH leakage, or pure black-box | **QUARANTINE & REJECT.** Never tune parameters on it. |

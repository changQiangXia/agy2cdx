# Transferable Tricks Vault (`tricks_vault/`)

This vault starts **intentionally empty** — zero unverified boilerplate.

## Admission Iron Rules
A trick may enter `tricks_vault/` **ONLY** via `scripts/promote_trick.py`, which enforces:
1. It achieved a verified Nested OOF CV improvement in a real competition (`verdict == VERIFIED_KEEP` or `VERIFIED_BEST`), with Bootstrap 95% CI lower bound `> 0` and fold-majority agreement.
2. It survived the **Plateau & Fold-Param Stability Check** AND **Leave-One-Out Ablation**.
3. It passed **Codex Skeptical Red-Team Audit** (`AUDIT_PASS`, `high_severity_count == 0`).
4. **Search Space Only — Zero Fixed Magic Numbers**: Every vaulted code module must expose a clean `fit(oof_train, y_train, metric_fn)` + `transform(pred)` + `SEARCH_SPACE` interface. Hardcoded magic constants from a single competition are rejected.

## Directory Layout
```text
tricks_vault/
├── README.md
├── vault_index.jsonl                 # Append-only machine index of all verified tricks
├── cards/                            # Human & agent readable trick cards (<trick_id>.md)
├── lib/                              # Directly importable Nested-CV Python modules (<trick_id>.py)
└── templates/
    ├── trick_card.md                 # Card template
    └── trick_module_template.py      # Module contract template
```

## Retrieval at New Competition Start (Phase 0 / Phase 2)
At the beginning of each new competition, AGY queries BOTH:
1. `kaggle-score-climb` (`KExperienceSkill` 264-case history), AND
2. `tricks_vault/vault_index.jsonl` (your own battle-tested, runnable code modules)
matching on `task_type` and `metric_family`.

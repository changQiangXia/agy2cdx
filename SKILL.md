---
name: agy2cdx
description: >-
  Autonomous Kaggle medal-hunting orchestrator uniting AGY (planner/dispatcher),
  Codex (DeepSeek Flash max executor & hostile red-team auditor), deterministic
  Nested-CV verification scripts, and 5 installed AutoDL/Colab Kaggle skills.
  Use whenever the user asks to run, audit, post-process, ensemble, or improve
  a Kaggle competition with minimal human intervention, strict anti-overfitting,
  zero silent submissions, and verifiable OOF gains.
---

# `agy2cdx` — Autonomous Kaggle Orchestration & Anti-Bullshit Verification Kernel

> **Core Philosophy**: Reuse verified public backbones before training; focus compute on rigorous Nested-CV post-processing, ensembling, and transferable tricks; enforce three-branch checks and balances (**AGY plans → Deterministic Scripts verify → Codex executes & skeptically falsifies**).

## Iron Laws (NEVER Violate)

1. **Zero Silent Submissions + Overnight Bounded Lease (`finished_only` accounting)**: NEVER run `kaggle competitions submit`, `kaggle kernels push`, `submit_kernel.py`, `upload_dataset.py`, or `submit_kaggle.sh` without explicit user authorization in chat. By default `PreToolUse` enforces `force_ask` on every external commit/upload/submit. When the user explicitly grants an overnight/batch commit or scoring quota in chat (e.g., *"给你 2 次 commit 机会，成功 finish 才算 1 次"* or *"给你 3 次提交额度，允许 commit 和 commit 成功后直接提交 scoring，不用确认"*) or via [submit_lease.py](./scripts/submit_lease.py), `PreToolUse` + `PostToolUse` ([post_tool_lease_settle.py](./hooks/post_tool_lease_settle.py)) auto-allows dataset uploads, kernel commits (`submit_kaggle.sh --commit-only --wait` / `kaggle kernels push`), and commit-success scoring submits (`submit_kaggle.sh --wait-and-score` / `kaggle competitions submit`) with **zero click prompts** — **ONLY a successfully finished (`COMPLETE`) commit or successful scoring submission consumes 1 unit** (failed commits/pushes consume **0** so AGY can fix bugs and re-push freely!), automatically expiring at the **nearest upcoming Beijing 08:00 (`UTC 00:00`, Kaggle daily quota reset)** and snapping immediately back to `force_ask` once exhausted or expired!
2. **No Artifact, No Claim (Anti-False-Reporting)**: NEVER compute, cherry-pick, or summarize CV scores from raw logs or memory. Every score reported to the user MUST come verbatim from [render_report.py](./scripts/render_report.py) reading machine-owned ledgers (`registry/experiments.jsonl`, `state/loop_state.json`).
3. **Immutable Ground Truth**: After Phase 0 sealing (`seal_locked.py --seal`), NEVER touch `locked/*` (`metric.py`, `folds.csv`, `lockbox_idx.json`) or hand-edit `registry/*.jsonl` / `state/loop_state.json`.
4. **Zero Magic Numbers**: Strip ALL hardcoded thresholds, blend weights, multipliers, and clips copied from public notebooks. Every tunable parameter MUST pass the 4-stage Nested CV sweep + ±5%/±10% Plateau + Fold Stability + Leave-One-Out Ablation protocol.
5. **Strict Lockbox Quarantine**: When `n_samples >= 5000`, `locked/lockbox_idx.json` reserves 10% of OOF rows. Neither AGY nor Codex may read or fit on Lockbox indices during search. Open it AT MOST ONCE at Graduation Gate via `check_graduation.py --open-lockbox`.
6. **High-Anchor Delicate Regime, Minimally Invasive Surgery & Non-Degradation (边缘效应精细微调 + 微创 + 不劣化铁律)**:
   - **0-Edit Reproduction First**: Before touching a single line of a strong public notebook, first verify faithful local reproduction and lock it as `ANCHOR_BASELINE`.
   - **Diminishing Marginal Returns (`--delicate-regime`)**: The stronger the base notebook, the more restrained and deliberate each edit MUST be — judged **qualitatively by single-variable intent, NOT rigid line counts**! Use [diff_budget_guard.py](./scripts/diff_budget_guard.py) to block objective silent scope creep (secretly altering seeds, fold splits, or model hyperparameters during post-processing) while letting Codex Red-Team Audit assess conceptual restraint qualitatively. Enable stricter `>= 80%` fold wins, a tightened `0.5%` `SUSPICIOUS_JUMP` red-team audit trigger, and **welcome tiny verified micro-gains (`>= 1e-7`, e.g. `+0.0001`)** as long as they are certain, non-overfit, non-degrading, and reproducible online — NEVER bundle multiple unrelated changes chasing a dramatic jump!
   - **Refine Existing Approaches, Don't Reinvent or Over-Clever (已有做法做细腻，不造轮子不弄巧成拙；改不好就原封不动明哲保身；化繁为简也算赢)**: Prefer refining proven mechanisms already present in strong public notebooks over inventing complex replacements from scratch. Default to **keeping the original untouched**: any refinement that fails even ONE gate (or fails the 10% Lockbox) is automatically rolled back to the intact safe baseline — leaving the original unharmed is ALWAYS better than forcing a clever-looking regression! Conversely, removing redundant steps/features/complexity while keeping an equal/non-inferior score with zero fold or slice degradation IS a first-class win (**Karpathy Simplicity Win**: pass `--simplification-mode` to `gate_exp.py`/`evaluate.py` → `VERIFIED_SIMPLIFY`)!
   - **Non-Degradation**: Guard worst-fold regression, 5 quantile prediction slices (`Q1..Q5`), and Bootstrap downside risk (`p_degrade <= 2.5%`). If an idea hurts a fold/slice, apply convex damping (`λ ∈ (0, 1]`) or roll back!
   - **Minimally Invasive Surgery (`--surgical-mode`)**: For conflict-row overrides / custom modules, enforce `modification_rate <= 5%`, `surgical_precision >= 70%`, `test/oof_mod_ratio in [0.4, 2.5]` — better to flip fewer rows than cause collateral damage (*宁可少翻绝不误伤*).
7. **Qualitative Online Probe Ruler (线上探针定性标尺)**: Once `>= 3` user-approved online submissions are logged in `registry/lb_anchors.jsonl`, use [lb_ruler.py](./scripts/lb_ruler.py) to summarize **qualitative** transfer patterns (NO brittle numeric `CV->LB` regression or overfit fold weights!): overall directional reliability grade (`高度一致`/`大体一致`/`存在分歧`), high-trust reference fold(s) (`watch_folds`) and optional domain slices (`watch_slices` when `slice_cols` is configured), whether the CV-LB gap is stable or widening, and which change types historically helped vs backfired online. `evaluate.py` blocks candidates that degrade high-trust `watch_folds` or `watch_slices`.
8. **Zero-Timeout & `< 1 MB` Code-Size Submission Discipline (防超时 + 提交代码 `< 1 MB` 铁律)**: Every submitted model/notebook MUST pass [runtime_budget_check.py](./scripts/runtime_budget_check.py) — conservative hidden-test projected runtime `<= 70%` of Kaggle's official timeout limit, **submitted kernel code strictly `< 1 MB` (`< 1,048,576` bytes, official Kaggle rule — never inline large tables/weights/outputs; offload artifacts to a Kaggle Dataset and strip notebook outputs)**, zero offline network traps, vectorized post-processing, and soft time-budget fallback in multi-model ensembles.
9. **`3x -> x` Arena Tournament & Pre-Commit Full-Pipeline Fixed-Seed A/B (擂台赛 + 提交前全链路固定种子 A/B)**:
   - Whenever the user asks to incubate `x` submission candidates (e.g., `x=1` → at least `3` challengers; `x=2` → at least `6` challengers), initialize with `--target-candidates x` and NEVER stop after 1 lucky tweak! Incubate at least **`3 * x`** distinct, verified challengers (`verify_exp.py == PASS`, anti-clone), then run [arena_select.py](./scripts/arena_select.py) on Search OOF (10% Lockbox stays sealed!) to select the top `x` winners.
   - **Full-Pipeline Fixed-Seed A/B Before Commit (有条件时必跑)**: Whenever local/Colab compute permits, BEFORE finalizing candidates to commit, run [fixed_seed_ab.py](./scripts/fixed_seed_ab.py) executing Baseline A and Candidate B end-to-end through the **entire pipeline under the exact same locked random seed (`--seed 42`)** (verifying Search OOF gain, non-degradation, and E2E-vs-modular parity). Any candidate that fails full-pipeline fixed-seed A/B is automatically eliminated from the arena and blocked from graduation/commit. If hardware genuinely cannot re-run full training locally, run `--skip-unavailable --skip-reason "..."` so the skip reason is shown transparently in the Chinese report (never silently faked).
10. **Honest Autonomous Loop**: Keep iterating until ALL Graduation Gates pass OR an honest budget/saturation circuit breaker fires (`NO_VERIFIED_IMPROVEMENT` / `CV_BROKEN`). Never stop early to boast; never fake a gain.
11. **Tunnel-Aware Network Protection (优先分离通道满速，共享隧道温和留余量 — 绝不削弱 `kaggle-download-accelerator`)**: On remote AutoDL hosts where terminal egress may share an SSH/proxy tunnel with AGY's control channel, avoid TCP Head-of-Line blocking WITHOUT crippling download speed:
    - **Priority 1 — Separate Data Plane (Full Speed, Zero Throttling!)**: Whenever the target/mirror is directly reachable (Kaggle GCS signed URLs via `kaggle-download-accelerator`, `HF_ENDPOINT=https://hf-mirror.com`, AutoDL native egress, or a separate `AGY2CDX_DATA_PROXY`), bypass AGY's control proxy (`env -u http_proxy -u https_proxy -u ALL_PROXY` or [safe_download.sh](./scripts/safe_download.sh) `--bypass-proxy` / `--data-proxy`) so `KAccelerator` & `aria2c` run **100% unthrottled at full speed**!
    - **Priority 2 — Gentle Headroom ONLY on Shared Tunnel**: When a bulk download genuinely MUST share AGY's proxy/SSH tunnel, leave ~20–30% buffer headroom instead of saturating 100%: default `safe_download.sh` rate `40M`, `<= 8` connections, single-flight (max **1** bulk download at a time — never `dl1 & dl2 &`), quiet progress logging, and `HF_HUB_ENABLE_HF_TRANSFER=0`. For batch Kaggle notebook/API crawlers, keep concurrency `<= 3` (`-P 2..3`) with brief pacing (`0.5s`) in batches of 10–15 items.
    - **Priority 3 — Offload Multi-GB Weights to Colab Ultra**: For huge pretrained model weights needed only for zero-train OOF inference, download & run directly on Colab Ultra (`hybrid-compute-autodl-colab`) so only lightweight `.npy` files traverse AutoDL!
12. **Never Sit Idle During Long Runs — Parallel AGY × Codex Ideation & Prep (长等待期绝不干等，与 Codex 并行构思备料)**: Read [wait_time_parallel_protocol.md](./references/wait_time_parallel_protocol.md). Whenever a training run, Colab OOF job, or Kaggle kernel commit is expected to take **`>= 10 minutes`**, NEVER waste hours in idle `sleep` polling! Launch it asynchronously and immediately run a bounded, zero-conflict **Parallel Ideation Sprint** (zero GPU/RAM contention with the running job, never touching its active directory or the 10% Lockbox):
    - Run lightweight CPU error analysis on `best_oof` (`search_indices` ONLY), tunnel-safe blind audits on remaining diverse public notebooks, or `kaggle-score-climb` lookups;
    - Collaborate with Codex (**read-only**) via [brainstorm_codex.sh](./scripts/brainstorm_codex.sh) (`--running-job "<desc>"`) to produce 3–5 orthogonal, non-duplicate, zero-magic-number next-step hypotheses (`state/parallel_ideas_latest.md`);
    - Pre-draft 1–3 ready-to-fire `tasks/<next_exp>_spec.md` specs (and `pre_exec_leakage` audit any queued training scripts), or — when the long job runs remotely on Colab/Kaggle and AutoDL CPU is free — execute 1–2 **pure CPU-only** Arena contenders on cached `backbones/` in separate `experiments/<other_id>/` folders;
    - Once 2–3 solid next moves are queued, stop busywork cleanly and wait reactively for job completion!
13. **Sober Calibration & Stage-Aware Restraint (冷静客观铁律：尊重后期微小真提升，但严守证据边界、不吹“突破”、不对线上 LB 盲目自信)**:
    - **Stage- & Certainty-Aware (NO rigid percentage cutoffs!)**: Judge the importance of a gain qualitatively by **competition tightness, stage, and statistical certainty** — in fierce or late-stage competitions where diminishing marginal returns dominate, a small but high-certainty, 4/5–5/5-fold, narrow-CI, non-degrading gain IS genuinely valuable and accumulates meaningfully!
    - **Respect Evidence Boundaries (Zero Hype)**: Value a solid marginal gain calmly without overselling it! **NEVER** call an unverified or wide-CI local gain a `重大突破`/`飞跃`/`质变`/`稳涨`/`冲牌稳了` before Graduation + 10% Lockbox + real online LB confirmation — always quote the machine `sober_assessment.gain_tier_cn` and conservative Bootstrap lower bound `ci_low`.
    - **Zero Online LB Overconfidence**: NEVER predict a numeric future Public/Private LB score or guarantee single-submission LB jumps! Always contrast local gain with `lb_noise.py` and historical CV-LB volatility (`gap_std` in `state/lb_ruler.json`): if `n_probes < 3` or `delta < gap_std`, state factually that single-submission online LB may stay flat or wiggle even if the gain is real. If online LB drops, suspect overfitting / leakage / inference skew FIRST — NEVER lazily blame "Public LB noise".
    - **Risks First, Zero Excuse-Making**: Lead every progress update with **rejections, worst-fold/slice risks, and online uncertainty** before point-estimate gains. A rejected experiment is simply rejected — never spin it as "almost worked".

---

## Five-Skill Ecosystem Orchestration

Before improvising tools, run [preflight_autodl.sh](./scripts/preflight_autodl.sh) to probe GPU/disk/Codex/Colab and resolve your 5 installed skills (see [external_skills_bridge.md](./references/external_skills_bridge.md)):

| Role | Installed Skill | When to Invoke |
| :--- | :--- | :--- |
| Public Zone Intel | `nvidia-kaggle-skill` | Phase 0/1/Pivot: fetch competition metadata, top & diverse public kernels, discussions, quota |
| Past Experience & Stats | `kaggle-score-climb` (`KExperienceSkill`) | **Active low-friction reference via `scripts/consult_climb.py`** at Phase 0, Brainstorm, and stalled pivots (`recommend.py`, `case_search.py --deep`, `gm_claim_search.py --strict-units 2`, `technique_lookup.py`, `lb_noise.py`, `submission_guard.py`) — use for inspiration & counterexamples, NEVER copy blindly! |
| Fast Resumable Pulls | `kaggle-download-accelerator` (`KAccelerator`) | Phase 0/1: download data, public kernel outputs/fold checkpoints (`fetch_kernel_output_version.py`), HF weights |
| Competition Ops & Code Mode | `agentic-kaggle-skill` (`KSkills`) | Phase 0/4: rules, Classic CSV vs Code/Notebook offline-rerun packaging & Kaggle GPU offload |
| Hybrid GPU Dispatch | `hybrid-compute-autodl-colab` (`AgyColabAutodl`) | Phase 2: keep AutoDL in No-GPU mode; offload zero-training OOF reconstruction & single-GPU inference to Colab Ultra (`L4`/`T4`) and tear down idle runtimes |

**Colab Safety Rule**: Never pass `KAGGLE_API_TOKEN` or submit credentials to Colab. Always run `verify_exp.py` back on AutoDL after syncing Colab artifacts.

---

## State Machine Workflow (Phase 0 → Phase 4)

### Phase 0 — Competition Setup, CV Design & Lockbox Seal (Once)
Read [phase0_cv_and_audit.md](./references/phase0_cv_and_audit.md) before locking folds.
1. Run preflight, verify live Codex (DeepSeek Flash max) connectivity once per host, and initialize workspace:
   ```bash
   bash scripts/preflight_autodl.sh
   bash scripts/smoke_test_codex_live.sh
   bash scripts/init_competition.sh --slug <slug> --comp-dir <comp_dir> --mode <classic_csv|code_notebook> --metric <name> --higher-is-better <true|false> [--target-candidates <x>] [--delicate-regime] --activate
   ```
2. Gather competition facts via `nvidia-kaggle-skill` (`fetch_competition_info.py`) and classify submission mode (`classic_csv` vs `code_notebook` per `agentic-kaggle-skill`).
3. **Actively Consult Past Experience & Persistent Vault (启发与避坑，严禁生搬硬套)**:
   Run our 1-command bridge to `kaggle-score-climb` (runs `recommend.py` + `case_search.py --deep` + `gm_claim_search.py --strict-units 2`, writing `state/climb_brief_latest.md` for AGY and Codex) AND inspect `tricks_vault/vault_index.jsonl` to spark candidate ideas — **critically filter every retrieved case/claim against THIS competition's actual data & metric, and freely discard anything that does not fit**:
   ```bash
   python3 scripts/consult_climb.py --comp-dir <comp_dir> --stage phase0 --task "<task_desc>" --tags "<tags>"
   ```
4. Download data cleanly via `kaggle-download-accelerator`, then audit EVERY file in `data/` so auxiliary tables, metadata, or subdirectories are never silently overlooked:
   ```bash
   python3 scripts/data_inventory.py --comp-dir <comp_dir>
   ```
5. Run data & leakage audit (Group/Time/Stratified/Duplicates + Adversarial Validation). If Adversarial Validation AUC > 0.65, log shift warning and align folds accordingly. If the competition has meaningful domain slice columns (e.g. `season`, `source`, `category`), optionally include them in `locked/folds.csv` and list them in `competition_config.json["slice_cols"]` (leave `[]` if not applicable — cleanly skipped!).
6. Implement exact official `locked/metric.py` (with `--self-test`), write `locked/folds.csv`, generate the 10% OOF Lockbox (`python3 scripts/lockbox_split.py --comp-dir <comp_dir>`), and **SEAL**:
   ```bash
   python3 scripts/seal_locked.py --comp-dir <comp_dir> --seal
   ```

### Phase 1 — Title-Blind Public Notebook Forensic Audit
Read [public_blind_audit_rubric.md](./references/public_blind_audit_rubric.md).
1. Use `nvidia-kaggle-skill` (`kernel_ingest.py`, `kernel_query.py`, `kernel_read.py`, `discussion_ingest.py`) to collect both top-scoring AND diverse/high-voted public notebooks and key discussions.
2. **NEVER skim or trust titles/claimed LB scores.** Run Codex cell-by-cell blind audit on each candidate notebook (marketing titles & LB claims are automatically redacted):
   ```bash
   bash scripts/audit_codex.sh --mode notebook_blind_audit --comp-dir <comp_dir> \
     --kernel-ref <ref> --notebook-path <local_ipynb> --out <comp_dir>/public_audits/<ref>.json
   ```
3. Enforce Tiering:
   - `TIER_A`: Clean backbone candidate.
   - `TIER_B`: Extractable trick(s) only → queue in `registry/idea_backlog.md` (magic numbers stripped).
   - `TIER_C`: Blend-of-blends, LB magic hype, or HIGH leakage → **QUARANTINE & REJECT**.

### Phase 2 — Tiered OOF Acquisition & Anchor Baseline
Follow the **Tiered OOF-First Hierarchy** (minimal training, zero blind LB guessing):
1. **Priority 1 (Zero Training)**: Download published fold checkpoints or clean OOF via `kaggle-download-accelerator` (`fetch_kernel_output_version.py`). If checkpoints exist without OOF, dispatch inference-only OOF reconstruction on Colab Ultra (`hybrid-compute-autodl-colab`) or local GPU and sync `oof.npy` + `test_pred.npy` back to `backbones/<name>/`.
2. **Priority 2 (One-Time Clean Repro, ≤ 2h)**: If the best `TIER_A` backbone has clean CV training code but no saved weights/OOF and fits within `max_repro_hours` (2h), run ONE clean reproduction on our locked folds and cache outputs permanently in `backbones/<name>/`.
3. **Priority 3 (Black-Box Ban)**: Pure `submission.csv` black-boxes with no OOF are **FORBIDDEN** from parametric post-processing optimization.
4. Strip any public magic constants from the top `TIER_A` backbone, verify & register it as the `ANCHOR_BASELINE`:
   ```bash
   python3 scripts/verify_exp.py --comp-dir <comp_dir> --exp-id exp_000_anchor --oof <oof> --test <test> --skip-parity-for-anchor
   python3 scripts/evaluate.py --comp-dir <comp_dir> --exp-id exp_000_anchor --oof <oof> --is-anchor --hypothesis "Verified Tier-A anchor (magic numbers stripped)"
   ```

### Phase 3 — Autonomous Self-Auditing Iteration Loop
Read [postprocess_protocol.md](./references/postprocess_protocol.md) and [error_analysis_pivot.md](./references/error_analysis_pivot.md).
Repeat until Graduation Gate passes (including `>= 3x` arena pool when `--target-candidates x` is active) or Circuit Breaker fires:
1. **Pick ONE Single-Variable Hypothesis** from `registry/idea_backlog.md` (prioritizing verified `tricks_vault/` modules, `kaggle-score-climb` analogies from `state/climb_brief_latest.md`, `TIER_B` extracted tricks, diverse `TIER_A` blending, error-analysis / diagnostic-only residual bias findings, or reopening a shelved branch from `state/shelved_branches.json`; flexibly draw from 4 soft exploration angles — `refine` 精细打磨 / `reframe` 换思路表征 / `simplify` 化繁为简 / `question_assumption` 质疑隐含前提 — without rigid rotation).
   - **Proactive `climb` Inspiration & Counterexample Check (合则借鉴，不合则弃)**: Before trying an unfamiliar post-processing / feature / ensembling trick — or when `consecutive_no_gain >= 2` — query `kaggle-score-climb` to see proven variants and **counterexamples (失效侧)**, then judge strictly by THIS competition's own error analysis & Nested CV:
     ```bash
     python3 scripts/consult_climb.py --comp-dir <comp_dir> --stage pivot --query "<symptom_or_metric>" --technique "<technique_name>"
     ```
   - If you decide to pause a promising alternative track for later, archive it via `python3 scripts/handoff_snapshot.py --comp-dir <comp_dir> --shelve --exp-id <id> --reason "<why>"`.
   - Watch for `mono_loop_advisory` (gentle warning when `>= 3` consecutive rejected runs repeat the same `action_tag` — consider switching strategy family or reopening a shelved branch!).
2. **Write Structured Contract**: Create `tasks/<exp_id>_spec.md` from [task_spec.md](./templates/task_spec.md).
3. **Dispatch Codex (Executor — Auto-Injected Scoped Memory)**:
   ```bash
   bash scripts/dispatch_codex.sh --comp-dir <comp_dir> --exp-id <exp_id> --task-spec <comp_dir>/tasks/<exp_id>_spec.md [--parent-exp <parent_id>]
   ```
   `dispatch_codex.sh` automatically injects a compact scoped memory pack (parent + recent sibling outcomes + qualitative LB ruler + `registry/lessons_negative.md` pitfall blacklist) so Codex never repeats dead ends.
   - **Pre-Execution Leakage Gate (ONLY when `touched_pipeline == true`, zero overhead for pure post-processing)**: Before running an expensive feature/training script on GPU, audit the preprocessing code first:
     ```bash
     bash scripts/audit_codex.sh --mode pre_exec_leakage --comp-dir <comp_dir> --exp-id <exp_id> --script-path <comp_dir>/experiments/<exp_id>/train.py --out <comp_dir>/experiments/<exp_id>/pre_leakage_audit.json
     ```
4. **Pre-Run AST Dedup & Unified 1-Command Gatekeeper (`gate_exp.py`, chains Scope Guard + Verify + Evaluate + k=5 Handoff)**:
   - Optional 0-compute pre-check before running an edited Python script to avoid re-running comment/whitespace-only clones:
     ```bash
     python3 scripts/gate_exp.py --comp-dir <comp_dir> --check-ast-only --script-path <comp_dir>/experiments/<exp_id>/run.py
     ```
   - Gate & record experiment (also computes diagnostic-only `residual_diagnostics` without altering the official selection metric, and binds `source_sha256` when `--script-path` is given):
     ```bash
     python3 scripts/gate_exp.py --comp-dir <comp_dir> --exp-id <exp_id> \
       --oof <oof> --test <test> --parity-pred <pp> --parity-idx <pi> \
       [--script-path <comp_dir>/experiments/<exp_id>/run.py] \
       [--base-file <base_py_or_nb> --cand-file <cand_py_or_nb> --scope-mode postprocess] \
       --action-tag <postprocess|ensemble|surgical|feature|calibration|...> --parent-exp <parent_id> \
       --hypothesis "<hypothesis>" [--has-tunable-params] [--surgical-mode] [--delicate-regime] [--simplification-mode] [--touched-pipeline]
     ```
   *(Every 5 experiments, `gate_exp.py` auto-refreshes `state/handoff_snapshot.md` — use `/compact` or open a fresh session reading `state/handoff_snapshot.md` when context grows long to prevent long-horizon decay! For rapid overnight/CPU-only `3x -> x` Arena incubation, you may also fan out 2–3 concurrent CPU-only workers sharing the live `best` incumbent under an atomic ledger lock via `python3 scripts/parallel_cpu_arena.py --comp-dir <comp_dir> --spec-dir <dir> --workers 2 --gate-after` — NEVER GPU!)*
5. **Tiered Red-Team Audit (Hostile Falsification)**:
   - If `evaluate.py` outputs `SUSPICIOUS_AUDIT_REQUIRED` or `AUDIT_REQUIRED`, IMMEDIATELY run Codex skeptical audit (AGY narrative excluded!):
     ```bash
     bash scripts/audit_codex.sh --mode suspicious_jump --comp-dir <comp_dir> --exp-id <exp_id> --out <comp_dir>/experiments/<exp_id>/audit.json
     python3 scripts/evaluate.py --comp-dir <comp_dir> --exp-id <exp_id> --promote-audited --audit-json <comp_dir>/experiments/<exp_id>/audit.json
     ```
6. **Wait-Time Parallel Ideation (During Any `>= 10 min` Training / Colab / Kernel Commit Job)**:
   - NEVER sit idle waiting! Follow [wait_time_parallel_protocol.md](./references/wait_time_parallel_protocol.md): run lightweight CPU error analysis (`search_indices` ONLY), invoke `bash scripts/brainstorm_codex.sh --comp-dir <comp_dir> --running-job "<desc>" --out <comp_dir>/state/brainstorm_latest.json`, queue orthogonal ideas into `registry/idea_backlog.md`, pre-draft `tasks/<next_exp>_spec.md` (and pre-audit queued pipeline scripts via `--mode pre_exec_leakage`), or run pure CPU-only Arena contenders when AutoDL CPU is free (e.g. during Colab/Kaggle jobs).
7. **Saturation Pivot (Two-Stage Ceiling Escape)**:
   - If `consecutive_no_gain >= max_consecutive_no_gain` (default 5) and `pivot_cycles_used == 0`:
     - Re-check `state/shelved_branches.json` for promising non-adjacent branches to reopen + run structured **Error Analysis** on worst OOF errors + re-scan `nvidia-kaggle-skill` for low-correlation diverse `TIER_A` model families + re-query `kaggle-score-climb`.
     - If a clear diversity gap remains and budget allows, at most **1 targeted lightweight supplement** (≤ 2h, tracked via `check_graduation.py --record-supplement`).
     - Mark pivot via `python3 scripts/check_graduation.py --comp-dir <comp_dir> --record-pivot`.

### Phase 4 — Pre-Commit Fixed-Seed A/B, `3x -> x` Arena Finals, LOO Ablation, Red-Team Audit, Single-Use Lockbox & User Approval
0. **Local Full-Pipeline Fixed-Seed A/B & `3x -> x` Arena Selection (Before Selecting Commit Candidates)**:
   - Whenever local/Colab compute permits, run full end-to-end fixed-seed A/B (`--seed 42`) on the shortlist candidates BEFORE finalizing commit selection (verifies the complete raw-to-submission pipeline beats Baseline A under identical RNG state and matches modular OOF/Test):
     ```bash
     python3 scripts/fixed_seed_ab.py --comp-dir <comp_dir> --exp-id <exp_id> --seed 42 \
       --cmd-a "<baseline_e2e_cmd>" --a-oof <a_oof> --a-test <a_test> \
       --cmd-b "<cand_e2e_cmd>" --b-oof <b_oof> --b-test <b_test> \
       --expected-b-oof <experiments/exp_id/oof_pred.npy> --expected-b-test <experiments/exp_id/test_pred.npy> \
       [--script-b <experiments/exp_id/run.py>]
     ```
     *(If compute truly cannot rerun full training end-to-end, log honestly via `--skip-unavailable --skip-reason "..."` — never silently pretend it passed!)*
   - Once at least `3 * x` distinct verified contenders have been incubated (when `--target-candidates x` / `arena.enabled == true`), run the round-robin arena on Search OOF (automatically eliminates any candidate with a FAILED `fixed_seed_ab_report.json`; Lockbox stays 100% sealed!):
     ```bash
     python3 scripts/arena_select.py --comp-dir <comp_dir> --target-x <x>
     ```
   - If `POOL_INSUFFICIENT` or `INSUFFICIENT_QUALIFIED`, return to Phase 3 and incubate diverse new contenders (or reopen shelved branches) until `ARENA_PASS` (or circuit breaker fires honestly).
1. Run **Stage 4 Leave-One-Out Ablation** on the champion/finalist multi-step post-processing/ensemble chain, pruning every redundant step and saving `experiments/<exp_id>/loo_ablation.json`.
2. For `code_notebook` competitions (and any slow/ensemble inference pipeline), have Codex build the offline-reproducible Kaggle consumer notebook in `submission_kernel/` (strictly `< 1 MB`, `local_files_only=True`, `torch.inference_mode()`, `gc.collect()`/`cuda.empty_cache()`, soft deadline watchdog), lock any external Kaggle Dataset weights with [manifest_lock.py](./scripts/manifest_lock.py) (emitting `_verify_manifest.py`), and pass BOTH **Runtime/Code-Size Gate** and **End-to-End Chaos & Packaging Parity Test** for each finalist:
   ```bash
   python3 scripts/manifest_lock.py --comp-dir <comp_dir> --artifact-dir <dataset_staging_dir> --dataset-ref <owner/slug> --emit-verifier
   python3 scripts/runtime_budget_check.py --comp-dir <comp_dir> --exp-id <exp_id> \
     --bench-samples <N> --bench-elapsed-sec <S> --expected-hidden-test-rows <M> --hardware-speed-ratio <R>
   python3 scripts/kernel_chaos_test.py --comp-dir <comp_dir> --exp-id <exp_id> \
     --kernel-cmd "<offline_kernel_cmd>" --test-csv <data/test.csv> --best-test-pred <experiments/exp_id/test_pred.npy>
   ```
   If `utilization_ratio > 0.70`, code `>= 1 MB`, any HIGH static trap, packaging parity drift `> 1e-5`, or chaos crash occurs, fix/prune BEFORE graduating!
3. Run mandatory **Final Codex Red-Team Audit** on the champion (and EVERY finalist in `selected_exp_ids` when `target_x > 1`):
   ```bash
   bash scripts/audit_codex.sh --mode final_graduation --comp-dir <comp_dir> --exp-id <exp_id> --out <comp_dir>/experiments/<exp_id>/final_audit.json
   ```
4. Check Graduation Gate & open the 10% Lockbox ONCE (if checks 1–5, runtime budget, and arena are ALL green — evaluates all `x` finalists together in one single Lockbox open!):
   ```bash
   python3 scripts/check_graduation.py --comp-dir <comp_dir> --final-audit-json <final_audit.json> --open-lockbox --evaluate-breaker
   ```
   - If Lockbox fails (`LOCKBOX_OVERFIT_REJECTED`) → candidate was overfit! Reject honestly; do NOT submit.
5. If `GRADUATION_PASS`, promote any genuinely new, generalizable trick into `tricks_vault/` via [promote_trick.py](./scripts/promote_trick.py).
6. **Render Plain-Chinese Machine Approval Report (终审提交审批单) & STOP for User Approval**:
   ```bash
   python3 scripts/render_report.py --comp-dir <comp_dir>
   ```
   Paste the unmodified plain-Chinese report verbatim (zero jargon spin). **Wait for the user's explicit submission instruction.**
7. **On User Command ("提交" / 过夜额度授权)**:
   - Execute [submit_kaggle.sh](./scripts/submit_kaggle.sh) (for Code Competitions overnight commit→scoring, pass `--wait-and-score` so it pushes, polls until `COMPLETE`, and ONLY on success submits scoring; or `--commit-only --wait` to push & verify `COMPLETE` without scoring — if a commit fails/errors, `PostToolUse` refunds 100% of quota so AGY can fix the bug and push again freely!). If pushing raw `kaggle kernels push`, settle status via `python3 scripts/submit_lease.py --comp-dir <comp_dir> --check-kaggle-status --kernel-slug <slug>`.
   - If the user granted an overnight/batch quota in chat or via `python3 scripts/submit_lease.py --comp-dir <comp_dir> --grant --max-submits N`, `PreToolUse` skips confirmation popups automatically until all `N` scoring slots are used or the **nearest Beijing 08:00 (`UTC 00:00`, Kaggle daily reset)** arrives (and immediately re-locks to `force_ask` afterward!). Check remaining quota anytime with `submit_lease.py --status`, or revoke with `--revoke`.
   - Once Kaggle scores a submission, log the real LB via `python3 scripts/cv_lb_check.py --comp-dir <comp_dir> --record-lb --exp-id <id> --lb <score>` — this automatically checks CV-LB direction (`CV_BROKEN` breaker) AND recalibrates `state/lb_ruler.json` via [lb_ruler.py](./scripts/lb_ruler.py) once `>= 3` probes accumulate!

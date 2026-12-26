# Five External Skills Orchestration Bridge

`agy2cdx` deliberately avoids reinventing wheels. It orchestrates the 5 specialized skills already installed on your AutoDL host (auto-resolved by `scripts/preflight_autodl.sh` via `config/external_skills.json`).

---

## 1. `nvidia-kaggle-skill` (`NVIDIA/nvidia-kaggle`) — Public Zone Intelligence
- **Used in**: Phase 0 (competition overview), Phase 1 (public kernels & discussions), Phase 3 Pivot (diverse model family hunt), Phase 4 (Code competition kernel submission ONLY after user approval).
- **Recommended commands** (run from the resolved `nvidia-kaggle-skill` dir):
  - Competition metadata: `python scripts/fetch_competition_info.py <slug>`
  - Ingest & query top/diverse kernels: `kernel_ingest.py`, `kernel_query.py`, `kernel_read.py`, `fetch_top_kernel_scores.py`
  - Ingest & query discussions/writeups: `discussion_ingest.py`, `discussion_query.py`, `discussion_read.py`, `fetch_leaderboard_writeups.py`
  - Check remaining daily slots before proposing submit: `submission_quota.py`, `submission_history.py`
- **Hard Guardrail**: NEVER invoke `submit_kernel.py` or `upload_dataset.py` autonomously; `PreToolUse` Hook enforces `force_ask`, and `submit_kaggle.sh` wraps submission cleanly once the user commands it.
- **Anti-Tunnel-Choking Pacing Rule**: Batch public notebook/discussion ingestion smoothly (`10–15` items per batch, concurrency `<= 3`, brief `0.5s` pacing); avoid extreme `xargs -P 6+` / high-worker scraper storms on AutoDL's shared tunnel!

## 2. `kaggle-score-climb` (`changQiangXia/KExperienceSkill`) — 264-Case History & Stats
- **Used ACTIVELY as Inspiration & Pitfall-Check (NEVER Copy Blindly!)**: Phase 0 initial routing, Phase 2/3 technique counterexamples (auto-injected into `brainstorm_codex.sh`), stalled pivots (`consecutive_no_gain >= 2`), and Phase 4 (`lb_noise.py` & `submission_guard.py`). Always evaluate retrieved analogies critically against THIS competition's actual data & metric — discard anything that doesn't fit!
- **Preferred 1-Command Bridge (Zero CLI Friction — USE THIS FIRST!)**:
  ```bash
  # Phase 0 initial routing (runs recommend.py + case_search.py --deep + gm_claim_search.py --strict-units 2)
  python3 scripts/consult_climb.py --comp-dir <comp_dir> --stage phase0 --task "<task>" --tags "<tags>"
  # Stalled / Pivot / Technique counterexample lookup
  python3 scripts/consult_climb.py --comp-dir <comp_dir> --stage pivot --query "<error_symptom>" --technique "<idea>"
  # Inspect specific top case card (+ champion links)
  python3 scripts/consult_climb.py --comp-dir <comp_dir> --stage case_deep_dive --case <slug>
  ```
- **Additional direct scripts** (in the resolved `kaggle-score-climb` dir):
  - Estimate Public LB noise floor before overreacting to LB deltas: `python scripts/lb_noise.py --metric <m> --score <cv> --n-test <N> --public-frac <f> --delta <d>`
  - Complementary FDR OOF report: `python scripts/oof_report.py --oof ... --looks N`
  - Final CSV sanity double-check: `python scripts/submission_guard.py --submission <sub> --sample <sample> --strict`
- **Token Budget Rule** (from `KExperienceSkill`): Never read entire `references/case-books/*.md` wholesale; `consult_climb.py` automatically enforces structured progressive disclosure (`recommend.py` → `case_search.py --deep` → `gm_claim_search.py --strict-units 2` → targeted `technique_lookup.py` / `case_card.py`).

## 3. `kaggle-download-accelerator` (`changQiangXia/KAccelerator`) — Fast Resumable Downloads
- **Used in**: Phase 0 (competition dataset pull), Phase 1/2 (pulling public kernel outputs, fold checkpoints, OOF files, HuggingFace weights).
- **Key scripts**:
  - Public kernel output / checkpoints (for Zero-Training OOF Reconstruction!): `python scripts/fetch_kernel_output_version.py ...`
  - Large Kaggle dataset files: `python scripts/kaggle_signed_url.py ...` + `bash scripts/parallel_range_download.sh ...` or `python scripts/fetch_kaggle_file.py ...`
  - Verify checksums/archives (`unzip -t` / load `.npy`/`.pt`) before treating any download as complete.
  - **Tunnel-Aware Speed Policy (Full Speed When Isolated, Gentle Headroom When Shared)**: `PreToolUse` NEVER throttles `KAccelerator` scripts! To keep `KAccelerator` running at **full speed** without choking remote AGY:
    1. **Preferred (Full Speed, Unthrottled)**: Isolate data plane from AGY's control tunnel via `env -u http_proxy -u https_proxy -u ALL_PROXY` or `safe_download.sh --bypass-proxy` / `--data-proxy` (for direct Kaggle GCS signed URLs, `hf-mirror.com`, or a dedicated data proxy) — runs at 100% speed with up to 16 threads!
    2. **Shared-Tunnel Fallback**: Only when traffic must pass through the exact same proxy/SSH tunnel as AGY, run **1 bulk download at a time** with gentle headroom (e.g. `<= 8` streams, `--max-overall-download-limit=40M`, `HF_HUB_ENABLE_HF_TRANSFER=0`, quiet logs);
    3. **Colab Offload**: For multi-GB weights needed only for zero-train OOF inference, pull & run directly on **Colab Ultra (`hybrid-compute-autodl-colab`)** and sync only tiny `.npy` outputs back to AutoDL!

## 4. `agentic-kaggle-skill` (`changQiangXia/KSkills`) — Kaggle Native & Code Competition Ops
- **Used in**: Phase 0 (classify `classic_csv` vs `code_notebook`, rules/compliance check), Phase 4 (`code_notebook` offline consumer kernel construction & hidden-test debugging).
- **Key references/scripts**:
  - Code competition offline rerun & hidden test safety: `references/kaggle-code-competition-pipeline.md`, `references/code-competition-debugging.md`
  - Producer/consumer dataset & kernel preparation: `scripts/prepare_kaggle_dataset.py`, `scripts/prepare_kaggle_kernel.py`
  - Rule compliance: never violate competition external-data, sharing, or automation rules.

## 5. `hybrid-compute-autodl-colab` (`changQiangXia/AgyColabAutodl`) — AutoDL + Colab Ultra Dispatch
- **Used in**: Phase 2 (Zero-Training OOF Reconstruction via fold-checkpoint inference; single-GPU sweeps/ablations; fast overseas HF pulls) & optional 1x ≤ 2h lightweight supplement.
- **Compute Routing Policy**:
  1. Keep **AutoDL in 无卡模式 (No-GPU Mode)** as persistent storage (`/root/autodl-tmp`), Codex editing/auditing, and deterministic verification (`evaluate.py`, `verify_exp.py`, `param_sweep.py`).
  2. Dispatch **single-GPU inference / zero-training OOF reconstruction / ablations** to **Google Colab Ultra** (prefer `L4` for 7B-14B / vision / NLP inference, `T4` for smoke tests; confirm ETA before `A100`; never use `H100` without explicit request).
  3. Use **AutoDL GPU Mode** only for multi-GPU DDP or >20 GB local NVMe IO jobs.
  4. **Mandatory Teardown**: Always stop/release idle Colab runtimes immediately after syncing outputs back to AutoDL.
  5. **Mandatory Sync Security & Verification**:
     - NEVER pass `KAGGLE_API_TOKEN`, `KAGGLE_KEY`, or `~/.kaggle/kaggle.json` to Colab for submission.
     - Always run `verify_exp.py` back on AutoDL after pulling `oof_pred.npy` and `test_pred.npy` from Colab to verify SHA-256 integrity, row alignment, inference parity (`< 1e-5`), and distribution KS alignment.

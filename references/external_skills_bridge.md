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
- **Anti-Tunnel-Choking Pacing Rule**: Batch public notebook/discussion ingestion in small slices (`5–10` items per batch, concurrency `<= 2`, `0.5s–1.5s` pacing); NEVER wrap `kernel_read.py` or `kernel_ingest.py` in `xargs -P 4+` or high-worker thread pools that saturate AutoDL's shared tunnel!

## 2. `kaggle-score-climb` (`changQiangXia/KExperienceSkill`) — 264-Case History & Stats
- **Used in**: Phase 0 (structural analogies & improvement plan), Phase 2/3 (metric-specific ideas & LB noise calibration), Phase 4 (extra CSV guard).
- **Recommended commands**:
  - Structural competition search: `python scripts/case_search.py --deep ...` & `case_card.py`
  - GM decision lookup: `python scripts/gm_claim_search.py --strict-units 2 ...`
  - Estimate Public LB noise floor before overreacting to LB deltas: `python scripts/lb_noise.py ...`
  - Complementary FDR OOF report: `python scripts/oof_report.py --oof ... --looks N`
  - Final CSV sanity double-check: `python scripts/submission_guard.py --submission <sub> --sample <sample> --strict`
- **Token Budget Rule** (from `KExperienceSkill`): Never read entire `references/case-books/*.md` wholesale; query via `case_search.py` and read targeted slices only.

## 3. `kaggle-download-accelerator` (`changQiangXia/KAccelerator`) — Fast Resumable Downloads
- **Used in**: Phase 0 (competition dataset pull), Phase 1/2 (pulling public kernel outputs, fold checkpoints, OOF files, HuggingFace weights).
- **Key scripts**:
  - Public kernel output / checkpoints (for Zero-Training OOF Reconstruction!): `python scripts/fetch_kernel_output_version.py ...`
  - Large Kaggle dataset files: `python scripts/kaggle_signed_url.py ...` + `bash scripts/parallel_range_download.sh ...` or `python scripts/fetch_kaggle_file.py ...`
  - Verify checksums/archives (`unzip -t` / load `.npy`/`.pt`) before treating any download as complete.
  - **CRITICAL Anti-TCP-HoL-Blocking Rule (AutoDL Remote AGY)**: NEVER run unthrottled high-thread downloads (`aria2c -x 16`, `parallel_range_download.sh` with `> 4` streams, or `HF_HUB_ENABLE_HF_TRANSFER=1`) through the same SSH/proxy tunnel as AGY! Always:
    1. Wrap via `bash scripts/safe_download.sh` (enforces single-flight lock, `--rate 15M`, `<= 4` connections, `HF_HUB_ENABLE_HF_TRANSFER=0`, quiet logging), OR pass explicit rate limit & `<= 4` connections;
    2. Separate data plane from control plane (`--bypass-proxy` for direct domestic mirrors like `hf-mirror.com` or `--data-proxy` via `AGY2CDX_DATA_PROXY` in `config/codex.env`);
    3. For multi-GB model weights needed only for zero-train OOF inference, download & run directly on **Colab Ultra (`hybrid-compute-autodl-colab`)** so only lightweight `.npy` files transfer back to AutoDL!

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

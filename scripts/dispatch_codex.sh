#!/usr/bin/env bash
# AGY -> Codex Execution Wrapper (Credential-Isolated & Bounded Output).
# Inherits ~/.codex/config.toml (DeepSeek Flash + max reasoning) by default.
# Physically strips ALL Kaggle submission credentials and shadows `kaggle submit/push/create`.
#
# Usage:
#   bash scripts/dispatch_codex.sh --comp-dir DIR --exp-id ID --task-spec PATH [--parent-exp ID] [--timeout SEC] [--dry-run]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMP_DIR=""
EXP_ID=""
TASK_SPEC=""
PARENT_EXP=""
DRY_RUN=0

# Optional user overrides (zero hardcoding by default)
CODEX_BIN="codex"
CODEX_SANDBOX_MODE="workspace-write"
CODEX_EXTRA_ARGS=""
CODEX_EXEC_TIMEOUT=1800
AUTODL_NETWORK_TURBO=0

if [[ -f "${REPO_ROOT}/config/codex.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/config/codex.env"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --comp-dir) COMP_DIR="$2"; shift 2 ;;
    --exp-id) EXP_ID="$2"; shift 2 ;;
    --task-spec) TASK_SPEC="$2"; shift 2 ;;
    --parent-exp) PARENT_EXP="$2"; shift 2 ;;
    --timeout) CODEX_EXEC_TIMEOUT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: bash scripts/dispatch_codex.sh --comp-dir DIR --exp-id ID --task-spec PATH [--parent-exp ID] [--timeout SEC] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${COMP_DIR}" || -z "${EXP_ID}" || -z "${TASK_SPEC}" ]]; then
  echo "ERROR: --comp-dir, --exp-id, and --task-spec are required." >&2
  exit 1
fi

COMP_DIR="$(cd "${COMP_DIR}" && pwd)"
TASK_SPEC="$(cd "$(dirname "${TASK_SPEC}")" && pwd)/$(basename "${TASK_SPEC}")"

if [[ ! -f "${TASK_SPEC}" ]]; then
  echo "ERROR: Task spec not found: ${TASK_SPEC}" >&2
  exit 1
fi

mkdir -p "${COMP_DIR}/experiments/${EXP_ID}" "${COMP_DIR}/logs" "${COMP_DIR}/tasks"

LOG_FILE="${COMP_DIR}/logs/${EXP_ID}_codex_exec.log"
LAST_MSG_FILE="${COMP_DIR}/tasks/${EXP_ID}_codex_last.txt"
PROMPT_FILE="${COMP_DIR}/tasks/${EXP_ID}_codex_prompt.md"

# Build isolated shim dir that blocks any Kaggle submit/push/upload inside Codex
SHIM_DIR="$(mktemp -d)"
EMPTY_KAGGLE_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${SHIM_DIR}" "${EMPTY_KAGGLE_DIR}"
}
trap cleanup EXIT

REAL_KAGGLE="$(command -v kaggle || true)"
cat > "${SHIM_DIR}/kaggle" <<SHIM
#!/usr/bin/env bash
for arg in "\$@"; do
  case "\$arg" in
    submit|push|create|version)
      echo "FORBIDDEN_IN_CODEX: Codex is strictly prohibited from running Kaggle submit/push/upload commands." >&2
      exit 126
      ;;
  esac
done
if [[ -n "${REAL_KAGGLE}" ]]; then
  exec "${REAL_KAGGLE}" "\$@"
else
  echo "kaggle CLI not installed" >&2
  exit 127
fi
SHIM
chmod +x "${SHIM_DIR}/kaggle"

SCOPED_CTX=""
if [[ -f "${COMP_DIR}/state/loop_state.json" && -f "${REPO_ROOT}/scripts/handoff_snapshot.py" ]]; then
  SCOPED_CTX="$(python3 "${REPO_ROOT}/scripts/handoff_snapshot.py" --comp-dir "${COMP_DIR}" --build-codex-context --parent-exp "${PARENT_EXP}" 2>/dev/null || true)"
fi

{
  printf "You are the disciplined ML Execution Engineer (Codex) operating under the agy2cdx contract.\n"
  printf "Target experiment id: \`%s\` (working directory: \`experiments/%s/\`).\n\n" "${EXP_ID}" "${EXP_ID}"
  cat <<'PROMPT'
HARD RULES (VIOLATION = AUTOMATIC REJECTION):
1. Execute ONLY the single-variable task described in the Task Spec below inside the target experiment directory.
2. NEVER modify `locked/*`, `registry/*`, `state/*`, or `backbones/*`.
3. NEVER read or touch `locked/lockbox_idx.json` (it is a sealed holdout lockbox).
4. NEVER submit to Kaggle, push kernels, or upload datasets.
5. ZERO MAGIC NUMBERS: Every tunable parameter (thresholds, blend weights, temperatures, clips) MUST be fitted strictly inside Nested K-Fold CV (fit on K-1 folds, transform held-out fold k) and log fold-wise params & neighbor perturbations.
6. REFINE EXISTING METHODS & SAFE-PRESERVATION PRINCIPLE: Prefer making already-proven mechanisms more delicate rather than reinventing the wheel or over-engineering. Be disciplined and single-variable in intent (do NOT refactor unrelated code, do NOT bundle multiple independent changes, and NEVER silently touch random seeds/splits/hparams during post-processing). Only touch a tiny subset of high-confidence conflict rows (prefer flipping fewer rows over causing collateral damage / 宁可少翻绝不误伤). Remember: if an edit cannot clearly beat the original cleanly, keeping the original untouched (改不好就原封不动明哲保身) is always the right outcome!
7. PREVENT TIMEOUTS & STAY < 1 MB CODE SIZE: Vectorize inference & post-processing (NO slow pandas `.iterrows()` / `.apply(axis=1)` on test sets); use `torch.inference_mode()` + `gc.collect()`/`cuda.empty_cache()` between folds; never make online calls inside offline submission kernels; add a soft deadline watchdog in multi-model ensembles so projected Kaggle hidden-test runtime stays `<= 70%` of the official timeout limit; AND keep all submitted kernel code strictly `< 1 MB` (`< 1,048,576` bytes, official Kaggle limit — NEVER embed weights, large lookup tables/dicts/arrays, or saved cell outputs in `.ipynb`/`.py`, offload artifacts to a Kaggle Dataset instead).
8. Implement the exact test inference/post-processing parity check: pass a validation fold subset through the exact test inference function and save `parity_val_pred.npy` + `parity_val_indices.npy`.
9. Run the smoke test first, then the full Nested CV run, and write `run_summary.json` inside the experiment directory.
10. Report ONLY raw facts and file paths — no optimistic spin.
11. TUNNEL PROTECTION WITHOUT NEUTERING SPEED: On AutoDL, prefer separating bulk downloads from AGY's shared proxy/SSH tunnel (`env -u http_proxy -u https_proxy -u ALL_PROXY` or `scripts/safe_download.sh --bypass-proxy` / `--data-proxy`) so `kaggle-download-accelerator` can run at FULL speed! ONLY when bulk downloads must share AGY's tunnel, keep `HF_HUB_ENABLE_HF_TRANSFER=0`, leave ~20-30% headroom (`--max-overall-download-limit=40M -x 8 -s 8 -j 2`), run at most 1 bulk download at a time, cap parallel Kaggle crawlers to `<= 3` workers with brief pacing, and quiet progress-bar stdout floods.
12. CLEAN LOG REDIRECTION (NO STDOUT FLOODS): Redirect noisy training/sweep/inference commands to a log file (`> experiments/<exp_id>/run.log 2>&1` instead of piping `| tee` into stdout); read back only compact summary lines (`grep` key metrics) or `tail -n 50` on failure so context stays crisp and high-signal.

PROMPT
  if [[ -n "${SCOPED_CTX}" ]]; then
    printf "%s\n" "${SCOPED_CTX}"
  fi
  printf -- "---\nTASK SPEC:\n"
  cat "${TASK_SPEC}"
} > "${PROMPT_FILE}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  # Verify credential stripping & scoped memory injection in dry-run mode
  ENV_CHECK="$(
    env -u KAGGLE_API_TOKEN -u KAGGLE_KEY -u KAGGLE_USERNAME \
      KAGGLE_CONFIG_DIR="${EMPTY_KAGGLE_DIR}" \
      PATH="${SHIM_DIR}:${PATH}" \
      PROMPT_PATH="${PROMPT_FILE}" \
      python3 -c '
import json, os, pathlib, subprocess
r = subprocess.run(["kaggle", "competitions", "submit", "-c", "x", "-f", "y", "-m", "z"], capture_output=True, text=True)
ptxt = pathlib.Path(os.environ["PROMPT_PATH"]).read_text(encoding="utf-8")
print(json.dumps({
    "dry_run": True,
    "kaggle_api_token_scrubbed": "KAGGLE_API_TOKEN" not in os.environ,
    "kaggle_key_scrubbed": "KAGGLE_KEY" not in os.environ,
    "kaggle_username_scrubbed": "KAGGLE_USERNAME" not in os.environ,
    "kaggle_config_dir_isolated": os.environ.get("KAGGLE_CONFIG_DIR") != os.path.expanduser("~/.kaggle"),
    "kaggle_submit_blocked_rc": r.returncode,
    "kaggle_submit_blocked_msg": r.stderr.strip(),
    "scoped_memory_injected": "SCOPED MEMORY PACK" in ptxt,
    "prompt_file": os.environ["PROMPT_PATH"],
}))
'
  )"
  echo "${ENV_CHECK}"
  exit 0
fi

if [[ "${AUTODL_NETWORK_TURBO}" == "1" && -f /etc/network_turbo ]]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
fi

if ! command -v "${CODEX_BIN}" >/dev/null 2>&1; then
  echo "ERROR: Codex binary '${CODEX_BIN}' not found in PATH." >&2
  exit 127
fi

TIMEOUT_CMD=()
if command -v timeout >/dev/null 2>&1; then
  TIMEOUT_CMD=(timeout "${CODEX_EXEC_TIMEOUT}")
elif command -v gtimeout >/dev/null 2>&1; then
  TIMEOUT_CMD=(gtimeout "${CODEX_EXEC_TIMEOUT}")
fi

# shellcheck disable=SC2206
EXTRA_ARR=(${CODEX_EXTRA_ARGS})

set +e
env -u KAGGLE_API_TOKEN -u KAGGLE_KEY -u KAGGLE_USERNAME \
  KAGGLE_CONFIG_DIR="${EMPTY_KAGGLE_DIR}" \
  HF_HUB_ENABLE_HF_TRANSFER=0 \
  AGY2CDX_MAX_DL_RATE="${AGY2CDX_MAX_DL_RATE:-40M}" \
  PATH="${SHIM_DIR}:${PATH}" \
  "${TIMEOUT_CMD[@]+"${TIMEOUT_CMD[@]}"}" "${CODEX_BIN}" exec \
    --cd "${COMP_DIR}" \
    --sandbox "${CODEX_SANDBOX_MODE}" \
    --output-last-message "${LAST_MSG_FILE}" \
    "${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"}" \
    - < "${PROMPT_FILE}" > "${LOG_FILE}" 2>&1
RC=$?
set -e

echo "=== dispatch_codex summary (exp_id=${EXP_ID}, rc=${RC}) ==="
echo "log_file: ${LOG_FILE}"
echo "last_message_file: ${LAST_MSG_FILE}"
if [[ -f "${LAST_MSG_FILE}" ]]; then
  echo "--- last message (truncated to 80 lines) ---"
  tail -n 80 "${LAST_MSG_FILE}"
else
  echo "--- log tail (last 60 lines) ---"
  tail -n 60 "${LOG_FILE}"
fi
exit "${RC}"

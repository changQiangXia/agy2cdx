#!/usr/bin/env bash
# 10-Second Live AutoDL Codex (DeepSeek Flash max) Smoke Test.
# Verifies BEFORE starting a 4-hour competition loop:
#   1. Codex CLI binary & `codex exec` flag compatibility (--cd, --sandbox, --output-last-message)
#   2. dispatch_codex.sh credential isolation & execution path
#   3. audit_codex.sh read-only sandbox + DeepSeek <think> stripping + JSON schema extraction
#
# Usage:
#   Live test on AutoDL:   bash scripts/smoke_test_codex_live.sh
#   Offline dry-run test:  bash scripts/smoke_test_codex_live.sh --dry-run

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRY_RUN=0
CODEX_BIN="codex"

if [[ -f "${REPO_ROOT}/config/codex.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/config/codex.env"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: bash scripts/smoke_test_codex_live.sh [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

COMP_DIR="${TMP_DIR}/smoke_comp"
bash "${REPO_ROOT}/scripts/init_competition.sh" \
  --slug "codex-smoke-test" \
  --comp-dir "${COMP_DIR}" \
  --mode "classic_csv" \
  --metric "rmse" \
  --higher-is-better "false" >/dev/null

# Build a tiny 2-cell synthetic clickbait notebook for blind audit smoke test
FAKE_NB="${COMP_DIR}/public_audits/smoke_hype.ipynb"
cat > "${FAKE_NB}" <<'NB'
{
  "cells": [
    {"cell_type": "markdown", "source": ["# GOLD MEDAL 1st Place LB 0.9999 MAGIC BLEND\n"]},
    {"cell_type": "code", "source": ["import pandas as pd\nsub1 = pd.read_csv('a.csv')\nsub2 = pd.read_csv('b.csv')\nsub1['target'] = 0.63 * sub1['target'] + 0.37 * sub2['target']\nsub1.to_csv('submission.csv', index=False)\n"]}
  ]
}
NB

SPEC_FILE="${COMP_DIR}/tasks/smoke_spec.md"
cat > "${SPEC_FILE}" <<'SPEC'
# Smoke Test Task
Create `experiments/exp_smoke/smoke_ok.txt` containing the single word `OK` and write `experiments/exp_smoke/run_summary.json` with `{"exp_id": "exp_smoke", "status": "completed"}`. Do not touch any other file.
SPEC

AUDIT_OUT="${COMP_DIR}/public_audits/smoke_audit.json"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  # Verify dispatch credential isolation + audit redaction + <think> extractor offline
  DISP_OUT="$(KAGGLE_API_TOKEN=SMOKE_SECRET KAGGLE_KEY=SMOKE_SECRET bash "${REPO_ROOT}/scripts/dispatch_codex.sh" \
    --comp-dir "${COMP_DIR}" --exp-id "exp_smoke" --task-spec "${SPEC_FILE}" --dry-run)"
  AUDIT_RES="$(bash "${REPO_ROOT}/scripts/audit_codex.sh" \
    --mode "notebook_blind_audit" --comp-dir "${COMP_DIR}" \
    --kernel-ref "smoke/hype" --notebook-path "${FAKE_NB}" --out "${AUDIT_OUT}" --dry-run)"

  # Also test extract_codex_json.py on a tricky DeepSeek <think> output with stray braces!
  TRICKY_RAW="${TMP_DIR}/deepseek_raw.txt"
  TRICKY_OUT="${TMP_DIR}/deepseek_parsed.json"
  cat > "${TRICKY_RAW}" <<'RAW'
<think>
Let me inspect {"magic": 0.63} first... this looks like a blend-of-blends.
Wait, could it be {"tier": "fake"}? No, must follow exact schema.
</think>
Here is my audit note referencing `{"a": 1}` in cell 1:
```json
{
  "kernel_ref": "smoke/hype",
  "audit_verdict_tier": "TIER_C",
  "is_blend_of_blends": true,
  "has_real_training_or_weights": false,
  "has_reproducible_cv": false,
  "oof_acquisition_mode": "BLACKBOX_NO_OOF_FORBIDDEN",
  "estimated_repro_hours": 0,
  "magic_numbers_found": [{"location": "cell 1", "value": "0.63, 0.37", "suspicion": "arbitrary blend weights"}],
  "leakage_risks": [],
  "inference_parity_risks": [],
  "extractable_tricks": [],
  "summary": "Pure blend-of-blends with magic weights."
}
```
RAW
  python3 "${REPO_ROOT}/scripts/extract_codex_json.py" --raw "${TRICKY_RAW}" --out "${TRICKY_OUT}" --mode "notebook_blind_audit" >/dev/null

  python3 - "${DISP_OUT}" "${AUDIT_RES}" "${TRICKY_OUT}" <<'PY'
import json, pathlib, sys
disp = json.loads(sys.argv[1])
aud = json.loads(sys.argv[2])
parsed = json.loads(pathlib.Path(sys.argv[3]).read_text(encoding="utf-8"))
ok = (
    disp.get("kaggle_api_token_scrubbed") is True
    and disp.get("kaggle_submit_blocked_rc") == 126
    and aud.get("hype_redacted_in_prompt") is True
    and parsed.get("audit_verdict_tier") == "TIER_C"
)
print(json.dumps({
    "mode": "dry_run",
    "all_passed": ok,
    "dispatch_isolation_ok": disp.get("kaggle_api_token_scrubbed") and disp.get("kaggle_submit_blocked_rc") == 126,
    "hype_redaction_ok": aud.get("hype_redacted_in_prompt"),
    "deepseek_think_json_extraction_ok": parsed.get("audit_verdict_tier") == "TIER_C",
}, indent=2))
sys.exit(0 if ok else 1)
PY
  exit $?
fi

# Live AutoDL verification mode
if ! command -v "${CODEX_BIN}" >/dev/null 2>&1; then
  echo "ERROR: '${CODEX_BIN}' not found in PATH." >&2
  exit 127
fi

CODEX_VER="$("${CODEX_BIN}" --version 2>&1 || true)"
HELP_TXT="$("${CODEX_BIN}" exec --help 2>&1 || true)"

HAS_CD=0; [[ "${HELP_TXT}" == *"--cd"* ]] && HAS_CD=1
HAS_SANDBOX=0; [[ "${HELP_TXT}" == *"--sandbox"* ]] && HAS_SANDBOX=1
HAS_OUT_LAST=0; [[ "${HELP_TXT}" == *"--output-last-message"* ]] && HAS_OUT_LAST=1

echo "[smoke_test_codex_live] codex=${CODEX_BIN} version='${CODEX_VER}' flags(cd=${HAS_CD}, sandbox=${HAS_SANDBOX}, output_last=${HAS_OUT_LAST})"

# 1. Live execution smoke test
set +e
bash "${REPO_ROOT}/scripts/dispatch_codex.sh" \
  --comp-dir "${COMP_DIR}" --exp-id "exp_smoke" --task-spec "${SPEC_FILE}" --timeout 180
DISP_RC=$?

# 2. Live title-blind notebook audit smoke test (tests DeepSeek Flash max <think> + JSON extraction)
bash "${REPO_ROOT}/scripts/audit_codex.sh" \
  --mode "notebook_blind_audit" --comp-dir "${COMP_DIR}" \
  --kernel-ref "smoke/hype" --notebook-path "${FAKE_NB}" --out "${AUDIT_OUT}" --timeout 180
AUDIT_RC=$?
set -e

python3 - "${CODEX_VER}" "${HAS_CD}" "${HAS_SANDBOX}" "${HAS_OUT_LAST}" "${DISP_RC}" "${AUDIT_RC}" "${COMP_DIR}/experiments/exp_smoke/smoke_ok.txt" "${AUDIT_OUT}" <<'PY'
import json, pathlib, sys
ver, h_cd, h_sb, h_ol, d_rc, a_rc, ok_file, audit_out = sys.argv[1:9]
smoke_file_ok = pathlib.Path(ok_file).exists()
audit_parsed = None
audit_tier_ok = False
if pathlib.Path(audit_out).exists():
    try:
        audit_parsed = json.loads(pathlib.Path(audit_out).read_text(encoding="utf-8"))
        audit_tier_ok = audit_parsed.get("audit_verdict_tier") in ("TIER_A", "TIER_B", "TIER_C")
    except Exception:
        pass
all_ok = (int(d_rc) == 0 and smoke_file_ok and int(a_rc) == 0 and audit_tier_ok)
print(json.dumps({
    "mode": "live",
    "codex_version": ver,
    "cli_flags": {"--cd": h_cd == "1", "--sandbox": h_sb == "1", "--output-last-message": h_ol == "1"},
    "dispatch_rc": int(d_rc),
    "dispatch_artifact_created": smoke_file_ok,
    "audit_rc": int(a_rc),
    "audit_json_valid": audit_tier_ok,
    "audit_detected_tier": audit_parsed.get("audit_verdict_tier") if audit_parsed else None,
    "all_passed": all_ok,
}, indent=2, ensure_ascii=False))
sys.exit(0 if all_ok else 1)
PY

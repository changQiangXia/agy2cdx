#!/usr/bin/env bash
# AGY -> Codex Skeptical Red-Team Auditor (Hostile Falsification Mode).
# Never feeds AGY's optimistic narrative to Codex; strips marketing titles & claimed LB scores
# during notebook blind audits; enforces read-only sandbox + complete Kaggle credential scrubbing.
#
# Modes:
#   1) notebook_blind_audit:
#      bash scripts/audit_codex.sh --mode notebook_blind_audit --comp-dir DIR \
#           --kernel-ref REF --notebook-path PATH --out OUT_JSON [--dry-run]
#   2) pre_exec_leakage (fast pre-GPU leakage check ONLY when touched_pipeline == true):
#      bash scripts/audit_codex.sh --mode pre_exec_leakage --comp-dir DIR \
#           --exp-id ID --script-path PATH --out OUT_JSON [--dry-run]
#   3) suspicious_jump | pipeline_change | final_graduation:
#      bash scripts/audit_codex.sh --mode final_graduation --comp-dir DIR \
#           --exp-id ID --out OUT_JSON [--dry-run]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE=""
COMP_DIR=""
EXP_ID=""
KERNEL_REF=""
NOTEBOOK_PATH=""
SCRIPT_PATH=""
OUT_JSON=""
DRY_RUN=0

CODEX_BIN="codex"
CODEX_AUDIT_SANDBOX_MODE="read-only"
CODEX_AUDIT_EXTRA_ARGS=""
CODEX_AUDIT_TIMEOUT=900
AUTODL_NETWORK_TURBO=0

if [[ -f "${REPO_ROOT}/config/codex.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/config/codex.env"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --comp-dir) COMP_DIR="$2"; shift 2 ;;
    --exp-id) EXP_ID="$2"; shift 2 ;;
    --kernel-ref) KERNEL_REF="$2"; shift 2 ;;
    --notebook-path) NOTEBOOK_PATH="$2"; shift 2 ;;
    --script-path) SCRIPT_PATH="$2"; shift 2 ;;
    --out) OUT_JSON="$2"; shift 2 ;;
    --timeout) CODEX_AUDIT_TIMEOUT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: bash scripts/audit_codex.sh --mode notebook_blind_audit|pre_exec_leakage|suspicious_jump|pipeline_change|final_graduation --comp-dir DIR --out OUT_JSON [--exp-id ID] [--script-path PATH] [--kernel-ref REF --notebook-path PATH] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${MODE}" || -z "${COMP_DIR}" || -z "${OUT_JSON}" ]]; then
  echo "ERROR: --mode, --comp-dir, and --out are required." >&2
  exit 1
fi

COMP_DIR="$(cd "${COMP_DIR}" && pwd)"
mkdir -p "$(dirname "${OUT_JSON}")" "${COMP_DIR}/logs" "${COMP_DIR}/tasks"

TMP_DIR="$(mktemp -d)"
EMPTY_KAGGLE_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}" "${EMPTY_KAGGLE_DIR}"
}
trap cleanup EXIT

PROMPT_FILE="${TMP_DIR}/audit_prompt.md"
SCHEMA_FILE=""

if [[ "${MODE}" == "notebook_blind_audit" ]]; then
  if [[ -z "${KERNEL_REF}" || -z "${NOTEBOOK_PATH}" || ! -f "${NOTEBOOK_PATH}" ]]; then
    echo "ERROR: notebook_blind_audit requires --kernel-ref and an existing --notebook-path." >&2
    exit 1
  fi
  SCHEMA_FILE="${REPO_ROOT}/templates/notebook_audit_schema.json"
  SANITIZED_NB="${TMP_DIR}/sanitized_notebook.txt"

  # Strip marketing titles, LB score claims, and medal hype BEFORE Codex reads cells
  python3 - "${NOTEBOOK_PATH}" "${SANITIZED_NB}" <<'PY'
import json
import pathlib
import re
import sys

nb_path = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
raw = nb_path.read_text(encoding="utf-8", errors="replace")

HYPE_RE = re.compile(
    r"(?i)(\b(?:public\s*)?lb\s*[:=]?\s*[0-9.]+|\bgold\s*medal\b|\btop\s*\d+%?|\b(?:1st|2nd|3rd)\s*place\b|\bmagic\s*blend\b|\bbest\s*public\b)"
)

lines = []
if nb_path.suffix == ".ipynb":
    nb = json.loads(raw)
    for idx, cell in enumerate(nb.get("cells", [])):
        ctype = cell.get("cell_type", "unknown")
        src = "".join(cell.get("source", []))
        if ctype == "markdown":
            src = HYPE_RE.sub("[REDACTED_HYPE_CLAIM]", src)
        lines.append(f"### CELL {idx} ({ctype})\n{src}\n")
else:
    lines.append(HYPE_RE.sub("[REDACTED_HYPE_CLAIM]", raw))

out_path.write_text("\n".join(lines), encoding="utf-8")
PY

  {
    printf "You are a ruthless, title-blind Kaggle Grandmaster Forensic Auditor.\n"
    printf "Marketing titles and claimed Public LB scores have been stripped so you are NOT clickbaited.\n\n"
    printf "Audit kernel_ref=\`%s\` cell-by-cell with extreme skepticism:\n" "${KERNEL_REF}"
    cat <<'PROMPT'
1. Is it a genuine model training/inference notebook, or a parasite "blend-of-blends" combining other public submission CSVs?
2. List EVERY hardcoded magic number (weights, multipliers, thresholds, clipping bounds) with exact cell/line locations.
3. Identify EVERY data leakage risk (full-data fit before split, target encoding leak, test stats leak, group/time split violation).
4. Determine `oof_acquisition_mode`:
   - PUBLIC_OOF_AVAILABLE (clean OOF artifact exists)
   - ZERO_TRAIN_CHECKPOINT_INFERENCE (fold checkpoints exist; OOF can be reconstructed via local inference with 0 training)
   - CLEAN_REPRO_REQUIRED (clean training code exists, no weights/OOF; estimate reproduction hours honestly)
   - BLACKBOX_NO_OOF_FORBIDDEN (blend-of-blends or single black-box submission with no OOF possible)
5. Assign tier strictly:
   - TIER_A: clean backbone, no HIGH leakage, reproducible CV or zero-train OOF reconstruction possible.
   - TIER_B: dirty/mediocre overall, but contains specific extractable tricks worth testing cleanly in Nested CV.
   - TIER_C: clickbait, blend-of-blends, unverified LB magic constants, or HIGH leakage -> REJECT.

Return ONLY valid JSON conforming to this schema:
PROMPT
    cat "${SCHEMA_FILE}"
    printf "\n---\nSANITIZED NOTEBOOK SOURCE (READ EVERY CELL):\n"
    cat "${SANITIZED_NB}"
  } > "${PROMPT_FILE}"

elif [[ "${MODE}" == "pre_exec_leakage" ]]; then
  if [[ -z "${EXP_ID}" || -z "${SCRIPT_PATH}" || ! -f "${SCRIPT_PATH}" ]]; then
    echo "ERROR: pre_exec_leakage requires --exp-id and an existing --script-path." >&2
    exit 1
  fi
  SCHEMA_FILE="${REPO_ROOT}/templates/audit_report_schema.json"
  PRE_BUNDLE="${TMP_DIR}/pre_exec_bundle.txt"
  python3 - "${COMP_DIR}" "${SCRIPT_PATH}" "${PRE_BUNDLE}" <<'PY'
import pathlib, sys
comp_dir = pathlib.Path(sys.argv[1])
script_path = pathlib.Path(sys.argv[2])
out_path = pathlib.Path(sys.argv[3])
parts = [f"# PRE-EXECUTION PIPELINE LEAKAGE BUNDLE (ONLY PREPROCESSING/TRAINING CODE)\n"]
for label, p, limit in (
    ("LOCKED METRIC", comp_dir / "locked" / "metric.py", 6000),
    (f"TARGET SCRIPT: {script_path.name}", script_path, 30000),
):
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="replace")
        if len(txt) > limit:
            txt = txt[:limit] + f"\n... [TRUNCATED, total {len(txt)} chars]"
        parts.append(f"\n## {label} ({p})\n```python\n{txt}\n```\n")
out_path.write_text("\n".join(parts), encoding="utf-8")
PY

  {
    printf "You are a HOSTILE PRE-EXECUTION DATA LEAKAGE AUDITOR inspecting \`%s\` BEFORE GPU execution (audit_mode=\`pre_exec_leakage\`).\n" "${EXP_ID}"
    cat <<'PROMPT'
Your ONLY job is to catch silent preprocessing/training data-leakage bugs BEFORE burning GPU time:
1. Are ANY scalers, imputers, encoders, TF-IDF/vectorizers, target encoders, PCA/SVD, or feature stats fitted BEFORE the K-Fold split or on `train + test` combined? -> HIGH severity DATA_LEAKAGE.
2. Is early stopping, feature selection, or threshold tuning performed directly on the scored validation fold without inner isolation? -> HIGH severity OVERFITTING_NO_NESTED_CV.
3. Are group/time boundaries violated across folds (same entity/group/future timestamp leaking into train)? -> HIGH severity DATA_LEAKAGE.
4. Does the script read or reference `lockbox_idx` anywhere? -> HIGH severity LOCKBOX_CONTAMINATION.
5. Does train vs test feature engineering have subtle train/test skew or missing-column/order bugs? -> HIGH severity INFERENCE_PARITY_BUG.
6. Only output `verdict: "AUDIT_PASS"` if `high_severity_count == 0`.

Return ONLY valid JSON conforming to this schema:
PROMPT
    cat "${SCHEMA_FILE}"
    printf "\n---\n"
    cat "${PRE_BUNDLE}"
  } > "${PROMPT_FILE}"

else
  if [[ -z "${EXP_ID}" ]]; then
    echo "ERROR: mode '${MODE}' requires --exp-id." >&2
    exit 1
  fi
  SCHEMA_FILE="${REPO_ROOT}/templates/audit_report_schema.json"
  EVIDENCE_BUNDLE="${TMP_DIR}/evidence_bundle.txt"

  python3 - "${COMP_DIR}" "${EXP_ID}" "${EVIDENCE_BUNDLE}" <<'PY'
import json
import pathlib
import sys

comp_dir = pathlib.Path(sys.argv[1])
exp_id = sys.argv[2]
out_path = pathlib.Path(sys.argv[3])
exp_dir = comp_dir / "experiments" / exp_id

parts = [f"# COLD EVIDENCE BUNDLE FOR {exp_id} (AGY NARRATIVE INTENTIONALLY EXCLUDED)\n"]

def add_file(label: str, path: pathlib.Path, max_chars: int = 20000) -> None:
    if path.exists():
        txt = path.read_text(encoding="utf-8", errors="replace")
        if len(txt) > max_chars:
            txt = txt[:max_chars] + f"\n... [TRUNCATED, total {len(txt)} chars]"
        parts.append(f"\n## {label} ({path})\n```\n{txt}\n```\n")

add_file("LOCKED METRIC", comp_dir / "locked" / "metric.py", 8000)
add_file("EVAL REPORT", exp_dir / "eval_report.json", 12000)
add_file("VERIFY REPORT", exp_dir / "verify_report.json", 12000)
add_file("RUNTIME BUDGET REPORT", exp_dir / "runtime_budget_report.json", 8000)
add_file("DIFF BUDGET REPORT", exp_dir / "diff_budget_report.json", 6000)
add_file("TIGHT LB RULER", comp_dir / "state" / "lb_ruler.json", 8000)
add_file("SWEEP SUMMARY", exp_dir / "sweep_summary.json", 12000)
add_file("RUN SUMMARY", exp_dir / "run_summary.json", 8000)

# Include all Python source files inside the experiment directory
if exp_dir.exists():
    for py_file in sorted(exp_dir.rglob("*.py")):
        add_file(f"EXPERIMENT CODE: {py_file.relative_to(comp_dir)}", py_file, 20000)

out_path.write_text("\n".join(parts), encoding="utf-8")
PY

  {
    printf "You are a HOSTILE SKEPTICAL RED-TEAM AUDITOR reviewing Kaggle experiment \`%s\` (audit_mode=\`%s\`).\n" "${EXP_ID}" "${MODE}"
    cat <<'PROMPT'
AGY's optimistic narrative has been INTENTIONALLY WITHHELD.

YOUR ASSUMPTION: Assume this CV gain is 100% caused by data leakage, overfitting (fitting params on full OOF instead of Nested CV), hardcoded magic numbers, lockbox contamination (reading locked/lockbox_idx.json), metric mismatch, or train/test inference parity bugs.

CHECKLIST TO ATTACK RUTHLESSLY:
1. Does ANY code read or touch `lockbox_idx` during parameter fitting/selection? -> HIGH severity LOCKBOX_CONTAMINATION.
2. Are ANY parameters fitted on full OOF instead of strictly inside K-1 training folds? -> HIGH severity OVERFITTING_NO_NESTED_CV.
3. Are there ANY hardcoded magic constants not backed by Nested CV search + plateau stability? -> HIGH severity MAGIC_NUMBER.
4. Is there ANY target/feature/scaler/encoder leakage across folds or from test set? -> HIGH severity DATA_LEAKAGE.
5. Does test inference/post-processing match validation/OOF pipeline 100% identically? -> HIGH severity INFERENCE_PARITY_BUG.
6. Does this edit violate High-Anchor Delicate Restraint / Minimally Invasive Surgery (conceptually bundling multiple unrelated changes, silently refactoring unrelated code or seeds/hparams/data loading on an already strong notebook — judge qualitatively by intent rather than rigid line count — or causing excessive collateral damage `n_hurt` / fold or quantile-slice degradation)? -> HIGH severity EXCESSIVE_COLLATERAL_DAMAGE, SCOPE_CREEP_OVER_MODIFICATION, or FOLD_OR_SLICE_DEGRADATION.
7. Could inference/post-processing/submission kernel TIME OUT, OOM, or EXCEED Kaggle's official `< 1 MB` submitted code size limit (slow row loops, missing `torch.no_grad()`, online `from_pretrained()`, >70% timeout budget, embedded large tables/outputs/weights inside `.ipynb`/`.py` pushing code `>= 1 MB`)? -> HIGH severity TIMEOUT_OR_OOM_RISK or CODE_SIZE_OVER_1MB.
8. Only output `verdict: "AUDIT_PASS"` if `high_severity_count == 0` and you genuinely failed to falsify the result.

Return ONLY valid JSON conforming to this schema:
PROMPT
    cat "${SCHEMA_FILE}"
    printf "\n---\n"
    cat "${EVIDENCE_BUNDLE}"
  } > "${PROMPT_FILE}"
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  python3 - "${MODE}" "${EXP_ID}" "${KERNEL_REF}" "${PROMPT_FILE}" "${OUT_JSON}" <<'PY'
import json, pathlib, sys
mode, exp_id, kernel_ref, prompt_file, out_json = sys.argv[1:6]
prompt_text = pathlib.Path(prompt_file).read_text(encoding="utf-8")
if mode == "notebook_blind_audit":
    result = {
        "dry_run": True,
        "kernel_ref": kernel_ref,
        "hype_redacted_in_prompt": "[REDACTED_HYPE_CLAIM]" in prompt_text,
        "audit_verdict_tier": "TIER_A",
        "is_blend_of_blends": False,
        "has_real_training_or_weights": True,
        "has_reproducible_cv": True,
        "oof_acquisition_mode": "ZERO_TRAIN_CHECKPOINT_INFERENCE",
        "estimated_repro_hours": 0.0,
        "magic_numbers_found": [],
        "leakage_risks": [],
        "inference_parity_risks": [],
        "extractable_tricks": [],
        "summary": "Dry-run placeholder audit.",
    }
else:
    result = {
        "dry_run": True,
        "exp_id": exp_id,
        "audit_mode": mode,
        "verdict": "AUDIT_PASS",
        "high_severity_count": 0,
        "medium_severity_count": 0,
        "findings": [],
        "falsification_tests_proposed_or_run": ["dry-run check"],
        "summary": "Dry-run placeholder red-team audit.",
    }
pathlib.Path(out_json).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2, ensure_ascii=False))
PY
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
  TIMEOUT_CMD=(timeout "${CODEX_AUDIT_TIMEOUT}")
elif command -v gtimeout >/dev/null 2>&1; then
  TIMEOUT_CMD=(gtimeout "${CODEX_AUDIT_TIMEOUT}")
fi

LOG_FILE="${COMP_DIR}/logs/audit_${MODE}_${EXP_ID:-nb}.log"
RAW_OUT="${TMP_DIR}/codex_audit_raw.txt"
# shellcheck disable=SC2206
EXTRA_ARR=(${CODEX_AUDIT_EXTRA_ARGS})

set +e
env -u KAGGLE_API_TOKEN -u KAGGLE_KEY -u KAGGLE_USERNAME \
  KAGGLE_CONFIG_DIR="${EMPTY_KAGGLE_DIR}" \
  "${TIMEOUT_CMD[@]+"${TIMEOUT_CMD[@]}"}" "${CODEX_BIN}" exec \
    --cd "${COMP_DIR}" \
    --sandbox "${CODEX_AUDIT_SANDBOX_MODE}" \
    --output-last-message "${RAW_OUT}" \
    "${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"}" \
    - < "${PROMPT_FILE}" > "${LOG_FILE}" 2>&1
RC=$?
set -e

if [[ "${RC}" -ne 0 || ! -f "${RAW_OUT}" ]]; then
  echo "ERROR: Codex audit failed (rc=${RC}). See ${LOG_FILE}" >&2
  tail -n 40 "${LOG_FILE}" >&2 || true
  exit "${RC:-1}"
fi

# Extract and validate JSON cleanly from Codex / DeepSeek Flash max output
# (strips <think>/<reasoning> tags and scans last-to-first against required schema keys)
python3 "${REPO_ROOT}/scripts/extract_codex_json.py" \
  --raw "${RAW_OUT}" \
  --out "${OUT_JSON}" \
  --mode "${MODE}"

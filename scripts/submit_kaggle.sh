#!/usr/bin/env bash
# Smooth Gated Kaggle Submitter (Classic CSV & Code Notebook Dual-Mode).
#
# Physical Guard:
#   `hooks/pre_tool_guard.py` intercepts ANY call to `submit_kaggle.sh` with
#   `decision: "force_ask"`, so AGY can NEVER submit silently without your explicit approval.
#   Once you tell AGY to submit and click Approve, this script validates, submits smoothly,
#   and logs the pending LB anchor into registry/lb_anchors.jsonl.
#
# Usage:
#   bash scripts/submit_kaggle.sh --comp-dir DIR --exp-id ID --message "MSG" \
#       [--submission-file PATH] [--kernel-dir PATH] [--artifact-dir PATH] \
#       [--commit-only | --wait-and-score] [--kernel-slug SLUG] [--output-file submission.csv] \
#       [--poll-interval 30] [--wait-timeout 36000] [--dry-run] [--force-ungraduated]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMP_DIR=""
EXP_ID=""
MESSAGE=""
SUB_FILE=""
KERNEL_DIR=""
ARTIFACT_DIR=""
KERNEL_SLUG=""
OUTPUT_FILE="submission.csv"
POLL_INTERVAL=30
WAIT_TIMEOUT=36000
COMMIT_ONLY=0
WAIT_COMMIT=0
WAIT_AND_SCORE=0
DRY_RUN=0
FORCE_UNGRADUATED=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --comp-dir) COMP_DIR="$2"; shift 2 ;;
    --exp-id) EXP_ID="$2"; shift 2 ;;
    --message) MESSAGE="$2"; shift 2 ;;
    --submission-file) SUB_FILE="$2"; shift 2 ;;
    --kernel-dir) KERNEL_DIR="$2"; shift 2 ;;
    --artifact-dir) ARTIFACT_DIR="$2"; shift 2 ;;
    --kernel-slug) KERNEL_SLUG="$2"; shift 2 ;;
    --output-file) OUTPUT_FILE="$2"; shift 2 ;;
    --poll-interval) POLL_INTERVAL="$2"; shift 2 ;;
    --wait-timeout) WAIT_TIMEOUT="$2"; shift 2 ;;
    --commit-only) COMMIT_ONLY=1; shift ;;
    --wait) WAIT_COMMIT=1; shift ;;
    --wait-and-score) WAIT_AND_SCORE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --force-ungraduated) FORCE_UNGRADUATED=1; shift ;;
    -h|--help)
      echo "Usage: bash scripts/submit_kaggle.sh --comp-dir DIR --exp-id ID --message MSG [--submission-file PATH] [--kernel-dir PATH] [--artifact-dir PATH] [--commit-only [--wait] | --wait-and-score] [--kernel-slug SLUG] [--output-file submission.csv] [--dry-run] [--force-ungraduated]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${COMP_DIR}" || -z "${EXP_ID}" || -z "${MESSAGE}" ]]; then
  echo "ERROR: --comp-dir, --exp-id, and --message are required." >&2
  exit 1
fi

COMP_DIR="$(cd "${COMP_DIR}" && pwd)"

# 1. Verify graduation gate and read competition mode / slug
META_JSON="$(python3 - "${COMP_DIR}" "${EXP_ID}" "${FORCE_UNGRADUATED}" <<'PY'
import json, pathlib, sys
comp_dir, exp_id, force_flag = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
cfg = json.loads((comp_dir / "competition_config.json").read_text(encoding="utf-8"))
state = json.loads((comp_dir / "state" / "loop_state.json").read_text(encoding="utf-8"))

if not force_flag:
    if state.get("graduation_status") != "GRADUATION_PASS":
        print(f"ERROR: Graduation Gate NOT passed (status={state.get('graduation_status')}). Pass --force-ungraduated ONLY with explicit user override.", file=sys.stderr)
        sys.exit(2)
    allowed_ids = set()
    if state.get("best_exp_id"):
        allowed_ids.add(state["best_exp_id"])
    for fid in (state.get("arena") or {}).get("selected_exp_ids") or []:
        allowed_ids.add(fid)
    if allowed_ids and exp_id not in allowed_ids:
        print(f"ERROR: Requested exp_id={exp_id} is not in verified finalist(s) {sorted(allowed_ids)}.", file=sys.stderr)
        sys.exit(2)
    rb_path = comp_dir / "experiments" / exp_id / "runtime_budget_report.json"
    comp_mode = cfg.get("competition_mode", "classic_csv")
    if comp_mode == "code_notebook" and not rb_path.exists():
        print("ERROR: Code competition submission blocked — missing runtime_budget_report.json (run scripts/runtime_budget_check.py first).", file=sys.stderr)
        sys.exit(2)
    if rb_path.exists():
        rb = json.loads(rb_path.read_text(encoding="utf-8"))
        if not rb.get("passed", False):
            print(f"ERROR: Submission blocked due to timeout/code-size risk (runtime_budget status={rb.get('status')}).", file=sys.stderr)
            sys.exit(2)
    chaos_path = comp_dir / "experiments" / exp_id / "chaos_test_report.json"
    if chaos_path.exists():
        ch = json.loads(chaos_path.read_text(encoding="utf-8"))
        if not ch.get("passed", False):
            print(f"ERROR: Submission blocked — kernel_chaos_test.py FAILED ({ch.get('errors')}).", file=sys.stderr)
            sys.exit(2)
    ab_path = comp_dir / "experiments" / exp_id / "fixed_seed_ab_report.json"
    if ab_path.exists():
        ab = json.loads(ab_path.read_text(encoding="utf-8"))
        if not ab.get("passed", False):
            print(f"ERROR: Submission blocked — local full-pipeline fixed-seed A/B FAILED ({ab.get('failures')}).", file=sys.stderr)
            sys.exit(2)

print(json.dumps({
    "slug": cfg["competition_slug"],
    "mode": cfg.get("competition_mode", "classic_csv"),
    "sample_sub": cfg.get("sample_submission_path", ""),
    "kernel_dir": cfg.get("code_competition", {}).get("kernel_dir", "submission_kernel"),
    "kernel_slug": cfg.get("code_competition", {}).get("kernel_slug", ""),
    "artifact_staging_dir": cfg.get("code_competition", {}).get("artifact_staging_dir", ""),
    "best_cv": state.get("best_cv"),
}))
PY
)"

SLUG="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["slug"])' "${META_JSON}")"
MODE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["mode"])' "${META_JSON}")"
BEST_CV="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["best_cv"])' "${META_JSON}")"

if [[ "${MODE}" == "code_notebook" ]]; then
  if [[ -z "${KERNEL_DIR}" ]]; then
    KDIR_REL="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["kernel_dir"])' "${META_JSON}")"
    KERNEL_DIR="${COMP_DIR}/${KDIR_REL}"
  fi
  if [[ ! -d "${KERNEL_DIR}" ]]; then
    echo "ERROR: Code competition kernel dir not found: ${KERNEL_DIR}" >&2
    exit 1
  fi
  # Hard Kaggle official rule: submitted kernel code MUST be strictly < 1 MB (1,048,576 bytes)
  python3 - "${KERNEL_DIR}" <<'PY'
import pathlib, sys
kdir = pathlib.Path(sys.argv[1])
LIMIT = 1048576
total = 0
for p in kdir.rglob("*"):
    if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
        sz = p.stat().st_size
        total += sz
        if sz >= LIMIT:
            print(f"ERROR: Kaggle official <1MB code limit violated by '{p.name}' ({sz} bytes >= {LIMIT}). Offload artifacts to a Kaggle Dataset and strip notebook outputs.", file=sys.stderr)
            sys.exit(2)
if total >= LIMIT:
    print(f"ERROR: Kaggle official <1MB code limit violated by total kernel dir size ({total} bytes >= {LIMIT}).", file=sys.stderr)
    sys.exit(2)
print(f"[agy2cdx] Kernel code size verified: {total / 1024.0:.1f} KB (< 1024 KB Kaggle limit)")
PY
  # Verify SHA-256 artifact manifest if present and an artifact staging dir is configured
  if [[ -z "${ARTIFACT_DIR}" ]]; then
    ARTIFACT_DIR="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("artifact_staging_dir",""))' "${META_JSON}")"
  fi
  if [[ -f "${KERNEL_DIR}/artifact_manifest.json" && -n "${ARTIFACT_DIR}" ]]; then
    python3 "${REPO_ROOT}/scripts/manifest_lock.py" \
      --comp-dir "${COMP_DIR}" --artifact-dir "${ARTIFACT_DIR}" \
      --manifest "${KERNEL_DIR}/artifact_manifest.json" --verify
  fi
  if [[ -z "${KERNEL_SLUG}" ]]; then
    KERNEL_SLUG="$(python3 - "${KERNEL_DIR}" "${META_JSON}" <<'PY'
import json, pathlib, sys
kdir = pathlib.Path(sys.argv[1])
meta = json.loads(sys.argv[2])
km = kdir / "kernel-metadata.json"
slug = ""
if km.exists():
    try:
        slug = str(json.loads(km.read_text(encoding="utf-8")).get("id") or "")
    except Exception:
        pass
print(slug or meta.get("kernel_slug") or "")
PY
)"
  fi

  echo "[agy2cdx] Mode=code_notebook | slug=${SLUG} | exp=${EXP_ID} | kernel_dir=${KERNEL_DIR} | commit_only=${COMMIT_ONLY} | wait=${WAIT_COMMIT} | wait_and_score=${WAIT_AND_SCORE}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    if [[ "${COMMIT_ONLY}" -eq 1 && "${WAIT_COMMIT}" -eq 1 ]]; then
      echo "[agy2cdx][DRY-RUN] Would commit kernel and poll '${KERNEL_SLUG}' until COMPLETE (failed commit exits non-zero -> 0 quota consumed)"
    elif [[ "${COMMIT_ONLY}" -eq 1 ]]; then
      echo "[agy2cdx][DRY-RUN] Would commit kernel only: kaggle kernels push -p ${KERNEL_DIR}"
    elif [[ "${WAIT_AND_SCORE}" -eq 1 ]]; then
      echo "[agy2cdx][DRY-RUN] Would commit kernel, poll '${KERNEL_SLUG}' until COMPLETE, then submit scoring: kaggle competitions submit -c ${SLUG} -k ${KERNEL_SLUG} -f ${OUTPUT_FILE} -m \"${MESSAGE}\""
    else
      echo "[agy2cdx][DRY-RUN] Would push/submit kernel from ${KERNEL_DIR} with message: ${MESSAGE}"
    fi
  elif [[ "${COMMIT_ONLY}" -eq 1 ]]; then
    kaggle kernels push -p "${KERNEL_DIR}"
    if [[ "${WAIT_COMMIT}" -eq 1 ]]; then
      if [[ -z "${KERNEL_SLUG}" ]]; then
        echo "ERROR: --commit-only --wait requires --kernel-slug or kernel-metadata.json 'id'." >&2
        exit 1
      fi
      echo "[agy2cdx] Kernel commit pushed (${KERNEL_SLUG}). Polling status every ${POLL_INTERVAL}s until COMPLETE..."
      ELAPSED=0
      while true; do
        sleep "${POLL_INTERVAL}"
        ELAPSED=$((ELAPSED + POLL_INTERVAL))
        KSTAT="$(kaggle kernels status "${KERNEL_SLUG}" 2>&1 || true)"
        echo "[agy2cdx] [${ELAPSED}s] ${KSTAT}"
        if echo "${KSTAT}" | grep -iqE 'has status "complete"|status.*complete'; then
          echo "[agy2cdx] Kernel commit COMPLETE (1 finished commit)."
          break
        elif echo "${KSTAT}" | grep -iqE 'has status "(error|cancel)|status.*(error|cancel)'; then
          echo "ERROR: Kernel commit failed/cancelled (${KSTAT}); 0 commit quota consumed — fix and push again." >&2
          exit 3
        elif [[ "${ELAPSED}" -ge "${WAIT_TIMEOUT}" ]]; then
          echo "ERROR: Timed out waiting for kernel commit (${ELAPSED}s >= ${WAIT_TIMEOUT}s)." >&2
          exit 4
        fi
      done
    fi
  elif [[ "${WAIT_AND_SCORE}" -eq 1 ]]; then
    if [[ -z "${KERNEL_SLUG}" ]]; then
      echo "ERROR: --wait-and-score requires --kernel-slug or kernel-metadata.json 'id'." >&2
      exit 1
    fi
    kaggle kernels push -p "${KERNEL_DIR}"
    echo "[agy2cdx] Kernel commit pushed (${KERNEL_SLUG}). Polling status every ${POLL_INTERVAL}s until COMPLETE..."
    ELAPSED=0
    while true; do
      sleep "${POLL_INTERVAL}"
      ELAPSED=$((ELAPSED + POLL_INTERVAL))
      KSTAT="$(kaggle kernels status "${KERNEL_SLUG}" 2>&1 || true)"
      echo "[agy2cdx] [${ELAPSED}s] ${KSTAT}"
      if echo "${KSTAT}" | grep -iqE 'has status "complete"|status.*complete'; then
        echo "[agy2cdx] Kernel commit COMPLETE -> submitting for competition scoring..."
        kaggle competitions submit -c "${SLUG}" -k "${KERNEL_SLUG}" -f "${OUTPUT_FILE}" -m "${MESSAGE}"
        break
      elif echo "${KSTAT}" | grep -iqE 'has status "(error|cancel)|status.*(error|cancel)'; then
        echo "ERROR: Kernel commit failed/cancelled (${KSTAT}); aborting scoring submission without wasting quota." >&2
        exit 3
      elif [[ "${ELAPSED}" -ge "${WAIT_TIMEOUT}" ]]; then
        echo "ERROR: Timed out waiting for kernel commit (${ELAPSED}s >= ${WAIT_TIMEOUT}s)." >&2
        exit 4
      fi
    done
  else
    # Prefer nvidia-kaggle-skill submit_kernel.py if installed, else kaggle kernels push
    NV_SUBMIT="$(python3 - "${REPO_ROOT}" <<'PY'
import json, os, pathlib, sys
cfg = json.loads((pathlib.Path(sys.argv[1]) / "config" / "external_skills.json").read_text(encoding="utf-8"))
for root in cfg["search_roots"]:
    p = pathlib.Path(os.path.expanduser(root)) / "nvidia-kaggle-skill" / "scripts" / "submit_kernel.py"
    if p.exists():
        print(str(p))
        break
PY
)"
    if [[ -n "${NV_SUBMIT}" ]]; then
      python3 "${NV_SUBMIT}" --kernel-dir "${KERNEL_DIR}" --competition "${SLUG}" --message "${MESSAGE}"
    else
      kaggle kernels push -p "${KERNEL_DIR}"
    fi
  fi
else
  if [[ -z "${SUB_FILE}" ]]; then
    SUB_FILE="${COMP_DIR}/submissions/${EXP_ID}_submission.csv"
  fi
  if [[ ! -f "${SUB_FILE}" ]]; then
    echo "ERROR: Submission CSV not found: ${SUB_FILE}" >&2
    exit 1
  fi
  echo "[agy2cdx] Mode=classic_csv | slug=${SLUG} | exp=${EXP_ID} | file=${SUB_FILE}"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[agy2cdx][DRY-RUN] Would run: kaggle competitions submit -c ${SLUG} -f ${SUB_FILE} -m \"${MESSAGE}\""
  else
    kaggle competitions submit -c "${SLUG}" -f "${SUB_FILE}" -m "${MESSAGE}"
  fi
fi

# Log submission receipt into registry/lb_anchors.jsonl (pending LB score update)
python3 - "${COMP_DIR}" "${EXP_ID}" "${SLUG}" "${MODE}" "${MESSAGE}" "${BEST_CV}" "${DRY_RUN}" "${COMMIT_ONLY}" <<'PY'
import datetime, json, pathlib, sys
comp_dir, exp_id, slug, mode, msg, best_cv, dry_run, commit_only = sys.argv[1:9]
status = "DRY_RUN" if dry_run == "1" else ("COMMIT_ONLY" if commit_only == "1" else "SUBMITTED_PENDING_LB")
entry = {
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "exp_id": exp_id,
    "competition_slug": slug,
    "mode": mode,
    "message": msg,
    "local_cv": None if best_cv in ("None", "") else float(best_cv),
    "public_lb": None,
    "status": status,
}
if dry_run != "1" and commit_only != "1":
    anchors = pathlib.Path(comp_dir) / "registry" / "lb_anchors.jsonl"
    with anchors.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
print(json.dumps(entry, indent=2, ensure_ascii=False))
PY

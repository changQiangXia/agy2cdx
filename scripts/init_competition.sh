#!/usr/bin/env bash
# Initialize a standardized agy2cdx competition workspace (supports Classic CSV & Code Notebook modes).
# Usage:
#   bash scripts/init_competition.sh --slug <slug> --comp-dir <path> \
#       [--mode classic_csv|code_notebook] [--metric rmse] [--higher-is-better false] \
#       [--target-col target] [--id-col id] [--n-folds 5] [--data-dir PATH] \
#       [--target-candidates X] [--delicate-regime] [--activate]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SLUG=""
COMP_DIR=""
MODE="classic_csv"
METRIC="rmse"
HIGHER_IS_BETTER="false"
TARGET_COL="target"
ID_COL="id"
N_FOLDS="5"
DATA_DIR=""
ACTIVATE=0
DELICATE_REGIME=0
TARGET_CANDIDATES="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --slug) SLUG="$2"; shift 2 ;;
    --comp-dir) COMP_DIR="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --metric) METRIC="$2"; shift 2 ;;
    --higher-is-better) HIGHER_IS_BETTER="$2"; shift 2 ;;
    --target-col) TARGET_COL="$2"; shift 2 ;;
    --id-col) ID_COL="$2"; shift 2 ;;
    --n-folds) N_FOLDS="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --target-candidates) TARGET_CANDIDATES="$2"; shift 2 ;;
    --delicate-regime) DELICATE_REGIME=1; shift ;;
    --activate) ACTIVATE=1; shift ;;
    -h|--help)
      echo "Usage: bash scripts/init_competition.sh --slug SLUG --comp-dir DIR [--mode classic_csv|code_notebook] [--metric NAME] [--higher-is-better true|false] [--target-candidates X] [--delicate-regime] [--activate]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${SLUG}" || -z "${COMP_DIR}" ]]; then
  echo "ERROR: --slug and --comp-dir are required." >&2
  exit 1
fi

if [[ -z "${DATA_DIR}" ]]; then
  DATA_DIR="${COMP_DIR}/data"
fi

mkdir -p "${COMP_DIR}"/{data,locked,backbones,public_audits,experiments,registry,tasks,state,submissions,submission_kernel,logs}

cp -n "${REPO_ROOT}/templates/metric_template.py" "${COMP_DIR}/locked/metric.py" || true

python3 - "${REPO_ROOT}" "${COMP_DIR}" "${SLUG}" "${MODE}" "${METRIC}" "${HIGHER_IS_BETTER}" "${TARGET_COL}" "${ID_COL}" "${N_FOLDS}" "${DATA_DIR}" "${DELICATE_REGIME}" "${TARGET_CANDIDATES}" <<'PY'
import datetime
import json
import pathlib
import sys

(
    repo_root,
    comp_dir_str,
    slug,
    mode,
    metric,
    higher_str,
    target_col,
    id_col,
    n_folds_str,
    data_dir,
    delicate_str,
    target_cands_str,
) = sys.argv[1:13]

comp_dir = pathlib.Path(comp_dir_str).resolve()
tpl = json.loads((pathlib.Path(repo_root) / "templates" / "competition_config.json").read_text(encoding="utf-8"))

tpl["competition_slug"] = slug
tpl["competition_mode"] = mode
tpl["metric_name"] = metric
tpl["higher_is_better"] = higher_str.lower() in ("true", "1", "yes")
tpl["target_col"] = target_col
tpl["id_col"] = id_col
tpl["n_folds"] = int(n_folds_str)
tpl["data_dir"] = data_dir
tpl["sample_submission_path"] = str(pathlib.Path(data_dir) / "sample_submission.csv")
tpl.setdefault("delicate_regime", {})["enabled"] = (delicate_str == "1")
target_x = int(target_cands_str or "0")
if target_x >= 1:
    ar = tpl.setdefault("arena", {})
    ar["enabled"] = True
    ar["target_x"] = target_x
    ar.setdefault("min_pool_multiplier", 3)

cfg_path = comp_dir / "competition_config.json"
if not cfg_path.exists():
    cfg_path.write_text(json.dumps(tpl, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

# Initialize ledgers cleanly
for fname in ("experiments.jsonl", "lb_anchors.jsonl", "public_audits.jsonl"):
    p = comp_dir / "registry" / fname
    if not p.exists():
        p.write_text("", encoding="utf-8")

neg_path = comp_dir / "registry" / "lessons_negative.md"
if not neg_path.exists():
    neg_path.write_text(
        "# 负向踩坑黑名单（什么操作曾失败 / 过拟合 / 拉低线上分）\n\n"
        "> 每次派发任务给 Codex 时会自动注入本清单尾部，严禁重复踩同一个坑。\n\n",
        encoding="utf-8",
    )

shelved_path = comp_dir / "state" / "shelved_branches.json"
if not shelved_path.exists():
    shelved_path.write_text("[]\n", encoding="utf-8")

backlog = comp_dir / "registry" / "idea_backlog.md"
if not backlog.exists():
    backlog.write_text(
        f"# Idea Backlog — {slug}\n\n"
        "> All AGY hypotheses MUST enter this queue before implementation.\n"
        "> Rank by: Expected ROI / Implementation Complexity / Leakage Risk.\n"
        "> Execute strictly ONE variable per experiment.\n\n"
        "| Priority | Idea ID | Source (climb/vault/public/error_analysis) | Category | Hypothesis | Leakage Risk | Status |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n",
        encoding="utf-8",
    )

state_path = comp_dir / "state" / "loop_state.json"
if not state_path.exists():
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    state = {
        "competition_slug": slug,
        "competition_mode": mode,
        "loop_active": True,
        "started_at_utc": now_iso,
        "phase": "PHASE_0_SETUP",
        "experiments_run": 0,
        "consecutive_no_gain": 0,
        "pivot_cycles_used": 0,
        "supplement_train_runs_used": 0,
        "anchor_exp_id": None,
        "best_exp_id": None,
        "best_cv": None,
        "cv_broken": False,
        "lockbox_opened": False,
        "lockbox_passed": None,
        "final_audit_passed": False,
        "final_audit_exp_id": None,
        "loo_ablation_passed": False,
        "tricks_promoted": [],
        "graduation_status": "PENDING",
        "graduation_missing_checks": [
            "anchor_backbone_verified",
            "verified_improvement_over_anchor",
            "plateau_and_loo_verified",
            "sanity_and_parity_verified",
            "final_redteam_audit_passed",
            "lockbox_and_cv_lb_aligned",
        ] + (["runtime_budget_verified"] if mode == "code_notebook" else [])
          + (["arena_selection_passed"] if target_x >= 1 else []),
        "mono_loop_advisory": "",
        "arena": {
            "enabled": target_x >= 1,
            "target_x": target_x if target_x >= 1 else 1,
            "min_pool_multiplier": 3,
            "min_pool_required": (target_x * 3) if target_x >= 1 else 3,
            "status": "PENDING",
            "passed": False,
            "selected_exp_ids": [],
        },
        "circuit_breaker_status": "NONE",
        "report_rendered_for_latest_state": False,
    }
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print(f"[agy2cdx] Initialized competition workspace at {comp_dir}")
PY

if [[ "${ACTIVATE}" -eq 1 ]]; then
  printf "%s\n" "$(cd "${COMP_DIR}" && pwd)" > "${PWD}/.agy2cdx_active_comp"
  echo "[agy2cdx] Activated workspace pointer: ${PWD}/.agy2cdx_active_comp -> $(cd "${COMP_DIR}" && pwd)"
fi

#!/usr/bin/env bash
# AGY x Codex Parallel Wait-Time Brainstorm & Next-Contender Ideation Wrapper (brainstorm_codex.sh).
#
# Use while a long GPU training, Colab OOF reconstruction, or Kaggle kernel commit job
# runs asynchronously in the background (estimated >= 10 min) so AGY + Codex (DeepSeek
# Flash max) convert dead wait time into concrete, orthogonal, ready-to-run hypotheses
# without touching GPU, active training directories, Lockbox, or Kaggle credentials!
#
# Usage:
#   bash scripts/brainstorm_codex.sh --comp-dir DIR --running-job "DESC" \
#       --out OUT_JSON [--error-analysis PATH] [--public-notes PATH] [--timeout SEC] [--dry-run]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMP_DIR=""
RUNNING_JOB=""
OUT_JSON=""
ERROR_ANALYSIS=""
PUBLIC_NOTES=""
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
    --comp-dir) COMP_DIR="$2"; shift 2 ;;
    --running-job) RUNNING_JOB="$2"; shift 2 ;;
    --out) OUT_JSON="$2"; shift 2 ;;
    --error-analysis) ERROR_ANALYSIS="$2"; shift 2 ;;
    --public-notes) PUBLIC_NOTES="$2"; shift 2 ;;
    --timeout) CODEX_AUDIT_TIMEOUT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: bash scripts/brainstorm_codex.sh --comp-dir DIR --running-job DESC --out OUT_JSON [--error-analysis PATH] [--public-notes PATH] [--timeout SEC] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${COMP_DIR}" || -z "${RUNNING_JOB}" || -z "${OUT_JSON}" ]]; then
  echo "ERROR: --comp-dir, --running-job, and --out are required." >&2
  exit 1
fi

COMP_DIR="$(cd "${COMP_DIR}" && pwd)"
mkdir -p "$(dirname "${OUT_JSON}")" "${COMP_DIR}/logs" "${COMP_DIR}/state"

TMP_DIR="$(mktemp -d)"
EMPTY_KAGGLE_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}" "${EMPTY_KAGGLE_DIR}"
}
trap cleanup EXIT

SCHEMA_FILE="${REPO_ROOT}/templates/brainstorm_schema.json"
CONTEXT_BUNDLE="${TMP_DIR}/brainstorm_context.md"
PROMPT_FILE="${COMP_DIR}/state/brainstorm_prompt_latest.md"

# Auto-consult kaggle-score-climb if installed and not yet briefed (so Codex ALWAYS reasons over 264 verified cases!)
if [[ ! -f "${COMP_DIR}/state/climb_brief_latest.md" && -f "${REPO_ROOT}/scripts/consult_climb.py" ]]; then
  python3 "${REPO_ROOT}/scripts/consult_climb.py" --comp-dir "${COMP_DIR}" --stage brainstorm >/dev/null 2>&1 || true
fi

python3 - "${COMP_DIR}" "${RUNNING_JOB}" "${ERROR_ANALYSIS}" "${PUBLIC_NOTES}" "${CONTEXT_BUNDLE}" <<'PY'
import json
import pathlib
import sys

comp_dir = pathlib.Path(sys.argv[1])
running_job = sys.argv[2]
ea_path = sys.argv[3]
pub_path = sys.argv[4]
out_path = pathlib.Path(sys.argv[5])

parts = [
    f"# PARALLEL WAIT-TIME IDEATION CONTEXT (READ-ONLY — LOCKBOX EXCLUDED)\n",
    f"- **Currently running background job (DO NOT duplicate)**: {running_job}\n",
]

def add_text(label: str, path: pathlib.Path, limit: int = 8000) -> None:
    if path.exists():
        txt = path.read_text(encoding="utf-8", errors="replace").strip()
        if txt:
            if len(txt) > limit:
                txt = txt[:limit] + f"\n... [TRUNCATED, total {len(txt)} chars]"
            parts.append(f"\n## {label}\n```\n{txt}\n```\n")

add_text("COMPETITION CONFIG", comp_dir / "competition_config.json", 5000)
add_text("LOOP STATE", comp_dir / "state" / "loop_state.json", 5000)
add_text("DATA INVENTORY (CHECK UNUSED AUXILIARY ASSETS)", comp_dir / "state" / "data_inventory.json", 4000)
add_text("QUALITATIVE ONLINE PROBE RULER", comp_dir / "state" / "lb_ruler.json", 4000)
add_text("SHELVED BRANCHES POOL", comp_dir / "state" / "shelved_branches.json", 4000)
add_text("NEGATIVE PITFALL BLACKLIST (NEVER REPEAT)", comp_dir / "registry" / "lessons_negative.md", 4000)
add_text("KAGGLE-SCORE-CLIMB EXPERIENCE BRIEF (264 CASES + 364 GM CLAIMS)", comp_dir / "state" / "climb_brief_latest.md", 6000)
add_text("CURRENT IDEA BACKLOG", comp_dir / "registry" / "idea_backlog.md", 5000)

# Compact tail of last 12 experiments
ledger_p = comp_dir / "registry" / "experiments.jsonl"
if ledger_p.exists():
    rows = []
    for ln in ledger_p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            r = json.loads(s)
            if r.get("event") is None:
                rows.append(r)
        except Exception:
            pass
    if rows:
        lines = []
        for r in rows[-12:]:
            reasons = "; ".join(r.get("reject_reasons") or r.get("suspicious_reasons") or [])
            lines.append(
                f"- {r.get('exp_id')} [parent={r.get('parent_exp_id')}, tag={r.get('action_tag') or r.get('change_type')}] "
                f"-> {r.get('verdict')} (CV={r.get('overall_cv')}, delta={r.get('delta_vs_best')}): {reasons or r.get('hypothesis', '')}"
            )
        parts.append("\n## RECENT 12 EXPERIMENTS\n" + "\n".join(lines) + "\n")

if ea_path:
    add_text("CPU ERROR ANALYSIS DIAGNOSTICS (SEARCH OOF ONLY)", pathlib.Path(ea_path), 10000)
if pub_path:
    add_text("AUDITED PUBLIC ZONE / CLIMB NOTES", pathlib.Path(pub_path), 8000)

out_path.write_text("\n".join(parts), encoding="utf-8")
PY

{
  printf "You are a Kaggle Grandmaster Co-Strategist (Codex / DeepSeek Flash max) collaborating with AGY during a long background job.\n"
  printf "Currently running background job: \`%s\`\n\n" "${RUNNING_JOB}"
  cat <<'PROMPT'
YOUR GOAL: Turn otherwise wasted waiting hours into 3-5 HIGH-ROI, ORTHOGONAL, FALSIFIABLE next-step candidate ideas that AGY can immediately queue, pre-draft, or run on CPU while waiting.

STRICT DISCIPLINE:
1. ZERO DUPLICATION: Every idea MUST be orthogonal to the currently running job AND must NOT repeat anything in the Negative Pitfall Blacklist (`lessons_negative.md`) or recent rejected siblings.
2. RESPECT DIMINISHING RETURNS & SAFE-PRESERVATION: On an already-strong backbone, prioritize delicate refinements of existing mechanisms, surgical conflict-row rules (`<= 5%` rows, high precision), calibration/rank/logit blends, and genuinely orthogonal model/feature families — NEVER propose sprawling multi-variable rewrites or hardcoded magic numbers!
3. ZERO MAGIC NUMBERS: For every parametric idea, specify the exact Nested-CV search space (fit on K-1 folds, transform held-out fold k, plateau ±5%/±10%).
4. RESPECT ARENA DIVERSITY (`3x -> x`) & 4 SOFT EXPLORATION ANGLES: Propose diverse `action_tag` directions and draw flexibly from the 4 complementary lenses (`refine` 精细打磨现有有效机制 / `reframe` 换表征或互补思路 / `simplify` 化繁为简删冗余保分 / `question_assumption` 质疑被默认的隐含前提 — set `exploration_angle` on each idea; pick whichever angles truly fit the current bottleneck, NEVER rigid forced rotation!).
5. CHECK UNUSED ASSETS, SHELVED BRANCHES & CLIMB ANALOGIES CRITICALLY: Inspect `data_inventory.json`, `shelved_branches.json`, and `climb_brief_latest.md` for inspiration and known failure modes — NEVER copy past Kaggle tricks blindly; discard any analogy that does not fit THIS competition's exact data structure and metric!
6. NEVER reference or request reading `locked/lockbox_idx.json`.
7. Write the `summary` and key explanations in crisp, plain Chinese (少黑话) so AGY and the user can scan them in 15 seconds.

Return ONLY valid JSON conforming to this schema:
PROMPT
  cat "${SCHEMA_FILE}"
  printf "\n---\n"
  cat "${CONTEXT_BUNDLE}"
} > "${PROMPT_FILE}"

render_markdown_summary() {
  python3 - "${OUT_JSON}" "${COMP_DIR}/state/parallel_ideas_latest.md" <<'PY'
import datetime, json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
md_path = pathlib.Path(sys.argv[2])
now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
lines = [
    "# 等待期并行构思备选方案（AGY × Codex）",
    "",
    f"> 生成时间：`{now}` ｜ 后台运行中任务：`{data.get('running_job', '-')}`",
    "",
    f"**核心结论**：{data.get('summary', '-')}",
    "",
    "## 建议优先推进的正交候选思路",
    "",
    "| 编号 | 策略类型 | 探索视角 | 算力层级 | 泄漏风险 | 核心假设与不重复原因 | 落地要点 |",
    "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
]
angle_cn = {
    "refine": "精细打磨",
    "reframe": "换思路/表征",
    "simplify": "化繁为简",
    "question_assumption": "质疑前提",
}
for item in data.get("orthogonal_ideas") or []:
    ang = angle_cn.get(str(item.get("exploration_angle") or ""), str(item.get("exploration_angle") or "-"))
    lines.append(
        f"| `{item.get('idea_id')}` | `{item.get('action_tag')}` | {ang} | `{item.get('compute_tier')}` | `{item.get('leakage_risk')}` | "
        f"{item.get('hypothesis')}（差异：{item.get('why_not_duplicate_of_failed_or_running')}） | {item.get('exact_implementation_outline')} |"
    )
if data.get("shelved_reopen_recommendation"):
    lines.extend(["", "## 搁置分支回溯建议", f"- {data['shelved_reopen_recommendation']}"])
if data.get("error_analysis_gaps_to_check"):
    lines.extend(["", "## 等待期可立即跑的轻量 CPU 诊断"])
    for g in data["error_analysis_gaps_to_check"]:
        lines.append(f"- {g}")
md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
}

if [[ "${DRY_RUN}" -eq 1 ]]; then
  python3 - "${RUNNING_JOB}" "${PROMPT_FILE}" "${OUT_JSON}" <<'PY'
import json, pathlib, sys
running_job, prompt_file, out_json = sys.argv[1:4]
ptxt = pathlib.Path(prompt_file).read_text(encoding="utf-8")
res = {
    "dry_run": True,
    "running_job": running_job,
    "prompt_has_negative_lessons": "NEGATIVE PITFALL BLACKLIST" in ptxt,
    "prompt_has_running_job": running_job in ptxt,
    "orthogonal_ideas": [
        {
            "idea_id": "idea_parallel_01",
            "action_tag": "calibration",
            "exploration_angle": "refine",
            "parent_exp_id": "best",
            "hypothesis": "Dry-run placeholder: Nested-CV temperature/rank calibration on cached OOFs while GPU job runs.",
            "expected_gain_regime": "micro_safe_gain",
            "compute_tier": "cpu_minutes",
            "leakage_risk": "LOW",
            "zero_magic_param_space": "temperature in logspace(-0.3, 0.3, 13) inside K-1 Nested CV",
            "why_not_duplicate_of_failed_or_running": "Orthogonal CPU calibration while background GPU model trains.",
            "exact_implementation_outline": "Fit temperature per inner fold on search_indices only, run gate_exp.py.",
        }
    ],
    "shelved_reopen_recommendation": "检查 state/shelved_branches.json 中暂缓分支是否与当前后台任务互补。",
    "error_analysis_gaps_to_check": ["统计 Search OOF 最差 5% 误差样本的分布与业务切片归属"],
    "summary": "等待期并行构思演练完成：已产出 1 条零 GPU 冲突的正交候选思路。",
}
pathlib.Path(out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(res, indent=2, ensure_ascii=False))
PY
  render_markdown_summary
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

LOG_FILE="${COMP_DIR}/logs/brainstorm_codex.log"
RAW_OUT="${TMP_DIR}/codex_brainstorm_raw.txt"
# shellcheck disable=SC2206
EXTRA_ARR=(${CODEX_AUDIT_EXTRA_ARGS})

set +e
env -u KAGGLE_API_TOKEN -u KAGGLE_KEY -u KAGGLE_USERNAME \
  KAGGLE_CONFIG_DIR="${EMPTY_KAGGLE_DIR}" \
  HF_HUB_ENABLE_HF_TRANSFER=0 \
  "${TIMEOUT_CMD[@]+"${TIMEOUT_CMD[@]}"}" "${CODEX_BIN}" exec \
    --cd "${COMP_DIR}" \
    --sandbox "${CODEX_AUDIT_SANDBOX_MODE}" \
    --output-last-message "${RAW_OUT}" \
    "${EXTRA_ARR[@]+"${EXTRA_ARR[@]}"}" \
    - < "${PROMPT_FILE}" > "${LOG_FILE}" 2>&1
RC=$?
set -e

if [[ "${RC}" -ne 0 || ! -f "${RAW_OUT}" ]]; then
  echo "ERROR: Codex brainstorm failed (rc=${RC}). See ${LOG_FILE}" >&2
  tail -n 40 "${LOG_FILE}" >&2 || true
  exit "${RC:-1}"
fi

python3 "${REPO_ROOT}/scripts/extract_codex_json.py" \
  --raw "${RAW_OUT}" \
  --out "${OUT_JSON}" \
  --mode "brainstorm"

render_markdown_summary
echo "[agy2cdx] Parallel ideation summary written to: ${COMP_DIR}/state/parallel_ideas_latest.md"

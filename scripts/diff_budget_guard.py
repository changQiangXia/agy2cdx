#!/usr/bin/env python3
"""Qualitative Scope & Silent-Refactor Guard for High-Anchor Notebooks (diff_budget_guard.py).

Design Principle (Qualitative Restraint, NOT Rigid Line Counting):
We do NOT hard-reject clean, well-structured single-variable code simply because it
has more lines or helper functions. Instead, this script:
  1. HARD-BLOCKS ONLY objective scope violations (`SILENT_SCOPE_CREEP`): silently
     altering random seeds, fold splits, model hyperparameters, or `.fit()`/`.train()`
     calls while claiming to run a `postprocess` or `surgical_override` step.
  2. Summarizes diff touchpoints qualitatively (`focused` vs `broad_review_recommended`)
     as a gentle advisory for AGY & Codex Red-Team Audit — never failing on an arbitrary
     line or hunk count!

Writes `experiments/<exp_id>/diff_budget_report.json`.

Usage:
  python3 scripts/diff_budget_guard.py --comp-dir DIR --exp-id ID \
      --base-file PATH --cand-file PATH \
      [--mode postprocess|surgical_override|feature|model|ensemble]
"""

from __future__ import annotations

import argparse
import datetime
import difflib
import json
import pathlib
import re
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402

FORBIDDEN_IN_POSTPROCESS_RE = [
    ("SEED_OR_SPLIT_EDIT", re.compile(r"\b(random_state|seed|n_splits|KFold|StratifiedKFold|GroupKFold)\b")),
    ("MODEL_HPARAM_EDIT", re.compile(r"\b(learning_rate|num_leaves|max_depth|n_estimators|lr|epochs|batch_size|weight_decay|dropout)\s*=")),
    ("TRAINING_FIT_EDIT", re.compile(r"\.(fit|train)\s*\(")),
]


def load_code_lines(path: pathlib.Path) -> List[str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".ipynb":
        nb = json.loads(raw)
        out: List[str] = []
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "code":
                out.append(f"# --- CELL {idx} ---")
                out.extend("".join(cell.get("source", [])).splitlines())
        return out
    return raw.splitlines()


def is_logical_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith("#")


def analyze_scope(
    base_lines: List[str],
    cand_lines: List[str],
    mode: str,
    forbid_silent_edits: bool,
) -> Dict[str, Any]:
    sm = difflib.SequenceMatcher(None, base_lines, cand_lines)
    opcodes = [op for op in sm.get_opcodes() if op[0] != "equal"]

    changed_hunks = len(opcodes)
    added_logical = 0
    removed_logical = 0
    scope_creep_hits: List[Dict[str, Any]] = []
    hunk_summaries: List[Dict[str, Any]] = []

    check_scope = forbid_silent_edits and mode in ("postprocess", "surgical_override")

    for tag, i1, i2, j1, j2 in opcodes:
        rem = [ln for ln in base_lines[i1:i2] if is_logical_line(ln)]
        add = [ln for ln in cand_lines[j1:j2] if is_logical_line(ln)]
        removed_logical += len(rem)
        added_logical += len(add)
        hunk_summaries.append({
            "tag": tag,
            "base_lines": f"{i1 + 1}-{i2}",
            "cand_lines": f"{j1 + 1}-{j2}",
            "removed_logical": len(rem),
            "added_logical": len(add),
        })

        if check_scope:
            for ln in rem + add:
                for rule_id, pat in FORBIDDEN_IN_POSTPROCESS_RE:
                    if pat.search(ln):
                        scope_creep_hits.append({
                            "rule": rule_id,
                            "line": ln.strip()[:120],
                            "hunk_cand_lines": f"{j1 + 1}-{j2}",
                        })

    total_logical_changed = added_logical + removed_logical
    errors: List[str] = []
    advisories: List[str] = []

    # Qualitative assessment only (NEVER hard-fails on line or hunk count!)
    if total_logical_changed == 0:
        scope_assessment = "unchanged"
        advisories.append("候选代码与基线无实质逻辑差异，请确认修改是否生效。")
    elif changed_hunks <= 3 and removed_logical <= 25:
        scope_assessment = "focused"
    else:
        scope_assessment = "broad_review_recommended"
        advisories.append(
            "改动分散在多处或删改了较多原有代码：不按行数一刀切拦截，但请红队复审定性确认是否为单一清晰意图、未顺手重构无关逻辑。"
        )

    # ONLY objective silent scope creep is a hard error
    if scope_creep_hits:
        errors.append(
            f"SILENT_SCOPE_CREEP: postprocess/surgical step modified forbidden seed/split/hparam/fit lines ({len(scope_creep_hits)} hits)"
        )

    passed = len(errors) == 0
    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "mode": mode,
        "scope_assessment": scope_assessment,
        "added_logical_lines": added_logical,
        "removed_logical_lines": removed_logical,
        "changed_logical_lines": total_logical_changed,
        "changed_hunks": changed_hunks,
        "scope_creep_hits": scope_creep_hits[:20],
        "hunks": hunk_summaries[:20],
        "errors": errors,
        "advisories": advisories,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Qualitative scope & anti-silent-refactor guard for strong notebooks")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--base-file", required=True, help="Baseline .py or .ipynb file")
    parser.add_argument("--cand-file", required=True, help="Candidate modified .py or .ipynb file")
    parser.add_argument("--mode", default="postprocess", choices=["postprocess", "surgical_override", "feature", "model", "ensemble"])
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    dr_cfg = cfg.get("delicate_regime", {})
    forbid_silent = bool(dr_cfg.get("forbid_silent_seed_or_hparam_edits_in_postprocess", True))

    base_p = pathlib.Path(args.base_file).resolve()
    cand_p = pathlib.Path(args.cand_file).resolve()
    if not base_p.exists() or not cand_p.exists():
        print(f"ERROR: base_file or cand_file missing ({base_p}, {cand_p})", file=sys.stderr)
        return 1

    res = analyze_scope(
        load_code_lines(base_p),
        load_code_lines(cand_p),
        mode=args.mode,
        forbid_silent_edits=forbid_silent,
    )
    report = {
        "exp_id": args.exp_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "base_file": str(base_p),
        "cand_file": str(cand_p),
        **res,
    }

    exp_dir = comp_dir / "experiments" / args.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    cio.save_json(exp_dir / "diff_budget_report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

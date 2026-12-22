#!/usr/bin/env python3
"""High-Anchor Delicate Regime Code-Diff Budget & Scope-Creep Guard (diff_budget_guard.py).

Why this exists (Diminishing Marginal Returns / High-Anchor Fragility):
When iterating on top of an ALREADY strong Kaggle notebook, changing too many things
at once (or silently refactoring unrelated blocks while tweaking one idea) frequently
produces exciting local CV illusions followed by a painful Public/Private LB crash.

This guard deterministically enforces delicate, single-variable code edits:
  1. Counts logical changed lines (ignoring blank lines & comment-only edits) and
     contiguous edit hunks between `--base-file` and `--cand-file` via `difflib`.
  2. Hard caps:
     - `changed_logical_lines <= max_changed_lines_per_step` (default 80; warns at 40)
     - `changed_hunks <= max_changed_hunks_per_step` (default 3)
  3. Scope-creep detector (when `--mode postprocess` or `surgical_override`):
     - Flags silent edits to random seeds, fold splitting, model architecture, or
       training hyperparameters (`SILENT_SCOPE_CREEP`) that should NEVER be touched
       during a delicate post-processing step!

Writes `experiments/<exp_id>/diff_budget_report.json`.

Usage:
  python3 scripts/diff_budget_guard.py --comp-dir DIR --exp-id ID \
      --base-file PATH --cand-file PATH \
      [--mode postprocess|surgical_override|feature|model] \
      [--max-lines 80] [--max-hunks 3]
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


def analyze_diff(
    base_lines: List[str],
    cand_lines: List[str],
    mode: str,
    max_lines: int,
    warn_lines: int,
    max_hunks: int,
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
    warnings: List[str] = []

    if total_logical_changed == 0:
        warnings.append("NO_LOGICAL_CODE_CHANGE: candidate file has 0 logical line differences from baseline.")
    if total_logical_changed > max_lines:
        errors.append(
            f"DIFF_TOO_LARGE: changed_logical_lines={total_logical_changed} > max_changed_lines_per_step={max_lines} "
            "(high-anchor delicate regime forbids big rewrites — split into smaller single-variable steps!)"
        )
    elif total_logical_changed > warn_lines:
        warnings.append(
            f"DIFF_SIZE_WARN: changed_logical_lines={total_logical_changed} > warn_threshold={warn_lines}; verify single-variable restraint."
        )

    if changed_hunks > max_hunks:
        errors.append(
            f"TOO_MANY_HUNKS: changed_hunks={changed_hunks} > max_changed_hunks_per_step={max_hunks} "
            "(do not bundle multiple unrelated edits into one experiment!)"
        )

    if scope_creep_hits:
        errors.append(
            f"SILENT_SCOPE_CREEP: postprocess/surgical step modified forbidden seed/split/hparam/fit lines ({len(scope_creep_hits)} hits)"
        )

    passed = len(errors) == 0
    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "mode": mode,
        "added_logical_lines": added_logical,
        "removed_logical_lines": removed_logical,
        "changed_logical_lines": total_logical_changed,
        "max_changed_lines_per_step": max_lines,
        "changed_hunks": changed_hunks,
        "max_changed_hunks_per_step": max_hunks,
        "scope_creep_hits": scope_creep_hits[:20],
        "hunks": hunk_summaries[:20],
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Enforce High-Anchor Delicate Regime code-diff budget & anti-scope-creep guard")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--base-file", required=True, help="Baseline .py or .ipynb file")
    parser.add_argument("--cand-file", required=True, help="Candidate modified .py or .ipynb file")
    parser.add_argument("--mode", default="postprocess", choices=["postprocess", "surgical_override", "feature", "model", "ensemble"])
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--max-hunks", type=int, default=None)
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    dr_cfg = cfg.get("delicate_regime", {})

    max_lines = int(args.max_lines if args.max_lines is not None else dr_cfg.get("max_changed_lines_per_step", 80))
    warn_lines = int(dr_cfg.get("warn_changed_lines_per_step", 40))
    max_hunks = int(args.max_hunks if args.max_hunks is not None else dr_cfg.get("max_changed_hunks_per_step", 3))
    forbid_silent = bool(dr_cfg.get("forbid_silent_seed_or_hparam_edits_in_postprocess", True))

    base_p = pathlib.Path(args.base_file).resolve()
    cand_p = pathlib.Path(args.cand_file).resolve()
    if not base_p.exists() or not cand_p.exists():
        print(f"ERROR: base_file or cand_file missing ({base_p}, {cand_p})", file=sys.stderr)
        return 1

    res = analyze_diff(
        load_code_lines(base_p),
        load_code_lines(cand_p),
        mode=args.mode,
        max_lines=max_lines,
        warn_lines=warn_lines,
        max_hunks=max_hunks,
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

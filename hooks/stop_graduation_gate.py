#!/usr/bin/env python3
"""Antigravity Stop Hook (Graduation Gate Enforcement) for agy2cdx.

Prevents AGY from lazily terminating an active autonomous Kaggle loop before EITHER:
  (A) All 6 Graduation Gate checks pass (verified by check_graduation.py) AND
      the machine truth report has been rendered (render_report.py), OR
  (B) An honest circuit breaker triggered (budget exhausted / NO_VERIFIED_IMPROVEMENT /
      CV_BROKEN / unrecoverable blocker) AND the honest stop report was rendered.

Always allows stop immediately on:
  - Non-Kaggle sessions (no active competition loop found)
  - USER_CANCELED / ERROR / MAX_TOKEN_BUDGET_EXCEEDED / MAX_INVOCATIONS / MAX_FORCED_INVOCATIONS
  - Safety anti-infinite-loop cap (executionNum >= 12)

Zero third-party dependencies (Python stdlib only).
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
from typing import Any, Dict, Optional

MAX_FORCED_STOP_CONTINUATIONS = 12


def emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def find_active_comp_dir(cwd: str, workspace_paths: list[str]) -> Optional[pathlib.Path]:
    env_dir = os.environ.get("AGY2CDX_COMP_DIR", "").strip()
    if env_dir:
        p = pathlib.Path(os.path.expanduser(env_dir))
        if (p / "state" / "loop_state.json").exists():
            return p

    roots = []
    if cwd:
        roots.append(pathlib.Path(cwd))
    for wp in workspace_paths:
        roots.append(pathlib.Path(wp))

    for root in roots:
        if (root / "state" / "loop_state.json").exists():
            return root
        ptr = root / ".agy2cdx_active_comp"
        if ptr.exists():
            try:
                target = pathlib.Path(ptr.read_text(encoding="utf-8").strip())
                if (target / "state" / "loop_state.json").exists():
                    return target
            except OSError:
                pass
    return None


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            emit({"decision": "stop"})
            return 0
        payload = json.loads(raw)
    except Exception:
        emit({"decision": "stop"})
        return 0

    termination_reason = str(payload.get("terminationReason") or "")
    execution_num = int(payload.get("executionNum") or 0)
    cwd = str(payload.get("cwd") or "")
    workspace_paths = [str(p) for p in (payload.get("workspacePaths") or [])]

    # Never trap manual user cancels, errors, or hard runtime limits
    if termination_reason and termination_reason != "NO_TOOL_CALL":
        emit({"decision": "stop"})
        return 0

    if execution_num >= MAX_FORCED_STOP_CONTINUATIONS:
        emit({"decision": "stop"})
        return 0

    comp_dir = find_active_comp_dir(cwd, workspace_paths)
    if comp_dir is None:
        emit({"decision": "stop"})
        return 0

    state_file = comp_dir / "state" / "loop_state.json"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        emit({"decision": "stop"})
        return 0

    if not state.get("loop_active", False):
        emit({"decision": "stop"})
        return 0

    # Check if graduation passed AND report rendered
    grad_status = str(state.get("graduation_status") or "PENDING")
    breaker_status = str(state.get("circuit_breaker_status") or "NONE")
    report_rendered = bool(state.get("report_rendered_for_latest_state", False))

    if grad_status == "GRADUATION_PASS" and report_rendered:
        emit({"decision": "stop"})
        return 0

    if breaker_status != "NONE" and report_rendered:
        emit({"decision": "stop"})
        return 0

    missing = state.get("graduation_missing_checks") or []
    missing_str = ", ".join(str(m) for m in missing) if missing else "check_graduation.py has not been run yet"

    if (grad_status == "GRADUATION_PASS" or breaker_status != "NONE") and not report_rendered:
        reason = (
            "AGY2CDX STOP GATE: Before stopping and reporting to the user, you MUST run "
            f"`render_report.py --comp-dir {comp_dir}` and paste the unmodified machine truth table "
            "(No Artifact, No Claim)."
        )
    else:
        reason = (
            f"AGY2CDX STOP GATE: Autonomous Kaggle loop in '{comp_dir}' is still active "
            f"(graduation_status={grad_status}, circuit_breaker={breaker_status}). "
            f"Unmet Graduation Gate checks: [{missing_str}]. "
            "Continue the self-auditing iteration loop (or run check_graduation.py to evaluate "
            "graduation / honest budget stop, followed by render_report.py)."
        )

    emit({
        "decision": "continue",
        "reason": reason,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

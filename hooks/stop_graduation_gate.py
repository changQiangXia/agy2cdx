#!/usr/bin/env python3
"""Antigravity Stop Hook (Graduation Gate Enforcement) for agy2cdx.

Prevents the MAIN Kaggle conversation from lazily stopping before EITHER:
  (A) All Graduation Gate checks pass (verified by check_graduation.py) AND
      the machine truth report has been rendered (render_report.py), OR
  (B) An honest circuit breaker triggered AND the honest stop report was rendered.

STRICTLY NEVER TRAPS `/btw` SIDE-BRANCHES, OTHER CHAT TABS, OR BLOCKED TURNS:
  1. Instant bypass for `/btw` commands or read-only side branches.
  2. Strict `conversationId` ownership check against `state/loop_owner.json` (bound
     automatically by `pre_tool_guard.py` when the main loop runs agy2cdx scripts):
     any other conversation/branch in the same workspace stops immediately!
  3. Zero-progress anti-nag guard: if `continuationActive == true` and competition
     state files did not change since the last nudge, stop immediately (never loop!).
  4. Always stops on USER_CANCELED / ERROR / MAX_* / non-Kaggle dirs / executionNum >= 3.

Zero third-party dependencies (Python stdlib only).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import tempfile
from typing import Any, Dict, Optional

MAX_FORCED_STOP_CONTINUATIONS = 3
BTW_RE = re.compile(r"(?:^|\s)/btw\b", flags=re.IGNORECASE)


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


def is_btw_or_unrelated_transcript(transcript_path_str: str) -> bool:
    """Fast heuristic on transcript.jsonl: detect /btw read-only branch or totally unrelated chat."""
    if not transcript_path_str:
        return False
    p = pathlib.Path(os.path.expanduser(transcript_path_str))
    if not p.exists():
        return False
    try:
        size = p.stat().st_size
        with p.open("rb") as fh:
            head = fh.read(min(size, 4096)).decode("utf-8", errors="ignore")
            tail = ""
            if size > 4096:
                fh.seek(max(0, size - 4096))
                tail = fh.read(4096).decode("utf-8", errors="ignore")
        sample = head + "\n" + tail
        # Explicit /btw side-branch markers
        if "/btw" in sample.lower() or "read-only side" in sample.lower() or "只读" in tail and "/btw" in tail:
            return True
    except OSError:
        return False
    return False


def comp_state_fingerprint(comp_dir: pathlib.Path) -> str:
    parts = []
    for rel in ("state/loop_state.json", "registry/experiments.jsonl", "state/truth_report_latest.md"):
        p = comp_dir / rel
        if p.exists():
            st = p.stat()
            parts.append(f"{rel}:{st.st_mtime_ns}:{st.st_size}")
        else:
            parts.append(f"{rel}:missing")
    return "|".join(parts)


def nudge_tracker_path(artifact_dir: str, conversation_id: str) -> pathlib.Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", conversation_id or "default")
    if artifact_dir:
        base = pathlib.Path(os.path.expanduser(artifact_dir)) / "scratch"
    else:
        base = pathlib.Path(tempfile.gettempdir()) / "agy2cdx_stop_tracker"
    return base / f".stop_nudge_{safe_id}.json"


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
    continuation_active = bool(payload.get("continuationActive", False))
    cwd = str(payload.get("cwd") or "")
    workspace_paths = [str(p) for p in (payload.get("workspacePaths") or [])]
    conversation_id = str(payload.get("conversationId") or "").strip()
    last_user_input = str(payload.get("lastUserInput") or "").strip()
    transcript_path = str(payload.get("transcriptPath") or "").strip()
    artifact_dir = str(payload.get("artifactDirectoryPath") or "").strip()

    # 1. Never trap manual user cancels, errors, or hard runtime limits
    if termination_reason and termination_reason != "NO_TOOL_CALL":
        emit({"decision": "stop"})
        return 0

    if execution_num >= MAX_FORCED_STOP_CONTINUATIONS:
        emit({"decision": "stop"})
        return 0

    # 2. Instant bypass for /btw side-branch conversations
    if BTW_RE.search(last_user_input) or is_btw_or_unrelated_transcript(transcript_path):
        emit({"decision": "stop"})
        return 0

    comp_dir = find_active_comp_dir(cwd, workspace_paths)
    if comp_dir is None:
        emit({"decision": "stop"})
        return 0

    # 3. Strict conversationId ownership check: ONLY gate the conversation that owns this loop!
    owner_file = comp_dir / "state" / "loop_owner.json"
    if owner_file.exists() and conversation_id:
        try:
            owner_data = json.loads(owner_file.read_text(encoding="utf-8"))
            owner_id = str(owner_data.get("owner_conversation_id") or "").strip()
            if owner_id and owner_id != conversation_id:
                emit({"decision": "stop"})
                return 0
        except Exception:
            pass

    state_file = comp_dir / "state" / "loop_state.json"
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        emit({"decision": "stop"})
        return 0

    if not state.get("loop_active", False):
        emit({"decision": "stop"})
        return 0

    # 4. Check if graduation passed OR honest breaker fired AND report rendered
    grad_status = str(state.get("graduation_status") or "PENDING")
    breaker_status = str(state.get("circuit_breaker_status") or "NONE")
    report_rendered = bool(state.get("report_rendered_for_latest_state", False))

    if grad_status == "GRADUATION_PASS" and report_rendered:
        emit({"decision": "stop"})
        return 0

    if breaker_status != "NONE" and report_rendered:
        emit({"decision": "stop"})
        return 0

    # 5. Zero-progress anti-loop guard: if we already nudged this turn and NO competition state
    #    changed (e.g. read-only /btw branch, blocked on user input, or missing permissions), STOP!
    fp = comp_state_fingerprint(comp_dir)
    tracker = nudge_tracker_path(artifact_dir, conversation_id)
    if continuation_active and tracker.exists():
        try:
            prev = json.loads(tracker.read_text(encoding="utf-8"))
            if prev.get("fingerprint") == fp:
                emit({"decision": "stop"})
                return 0
        except Exception:
            pass

    try:
        tracker.parent.mkdir(parents=True, exist_ok=True)
        tracker.write_text(json.dumps({"fingerprint": fp, "execution_num": execution_num}) + "\n", encoding="utf-8")
    except OSError:
        pass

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

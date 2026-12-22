#!/usr/bin/env python3
"""Antigravity PreToolUse Guard for agy2cdx.

Enforces two physical safety boundaries:
1. SUBMIT / UPLOAD GUARD (`force_ask`):
   Every external Kaggle submission, kernel push, or dataset upload command
   ALWAYS prompts the user for explicit approval (ignoring cached Always-Allow).
   Wait for user command -> zero silent submissions; with user command -> 1-click smooth submit.
2. INTEGRITY GUARD (`deny`):
   - Prevents editing sealed `locked/` files (metric.py, folds, lockbox_idx.json).
   - Prevents AGY from directly hand-editing machine-owned ledgers
     (`registry/experiments.jsonl`, `registry/lb_anchors.jsonl`, `state/loop_state.json`)
     to forge scores or bypass the Graduation Gate.

Zero third-party dependencies (Python stdlib only).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
from typing import Any, Dict, Optional

# Patterns that represent externally visible Kaggle submissions, kernel pushes, or dataset uploads.
SUBMIT_PATTERNS = [
    r"\bkaggle\s+(competitions|c)\s+submit\b",
    r"\bkaggle\s+(kernels|k)\s+push\b",
    r"\bkaggle\s+(datasets|d)\s+(create|version)\b",
    r"\bsubmit_kernel\.py\b",
    r"\bupload_dataset\.py\b",
    r"\bsubmit_kaggle\.sh\b",
    r"\bcompetition_submit\s*\(",
    r"\bkernels_push\s*\(",
    r"\bdataset_create_new\s*\(",
    r"\bdataset_create_version\s*\(",
]

# Shell patterns that attempt to mutate sealed locked/ or machine-only ledger files directly.
LOCKED_SHELL_WRITE_PATTERNS = [
    r"(?:>>?|\btee\b|\brm\b|\bmv\b|\bcp\b|\bchmod\b|\bsed\s+-i|\btruncate\b)[^\n;&|]*\blocked/",
    r"\bpython3?\s+-c\b[^\n]*\blocked/",
]

LEDGER_SHELL_TAMPER_PATTERNS = [
    r"(?:>>?|\btee\b|\brm\b|\bmv\b|\bcp\b|\bsed\s+-i|\btruncate\b)[^\n;&|]*(?:registry/(?:experiments|lb_anchors)\.jsonl|state/(?:loop_state|lb_ruler|shelved_branches|arena_report)\.json)",
]

# Catastrophic host commands that should still prompt the user (`ask`) rather than auto-allow.
DESTRUCTIVE_ASK_PATTERNS = [
    r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(?:/|~|\$HOME)\b",
    r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*\s+(?:/|~|\$HOME)\b",
    r"\b(mkfs|shutdown|reboot|poweroff)\b",
    r"\bdd\s+if=",
]

# Official deterministic agy2cdx scripts allowed to run and update ledgers.
ALLOWED_LEDGER_SCRIPTS = (
    "evaluate.py",
    "verify_exp.py",
    "gate_exp.py",
    "arena_select.py",
    "handoff_snapshot.py",
    "data_inventory.py",
    "cv_lb_check.py",
    "lb_ruler.py",
    "check_graduation.py",
    "render_report.py",
    "lockbox_split.py",
    "runtime_budget_check.py",
    "kernel_chaos_test.py",
    "manifest_lock.py",
    "diff_budget_guard.py",
    "init_competition.sh",
    "submit_kaggle.sh",
    "promote_trick.py",
)

MACHINE_LEDGER_SUFFIXES = (
    "/registry/experiments.jsonl",
    "/registry/lb_anchors.jsonl",
    "/state/loop_state.json",
    "/state/lb_ruler.json",
    "/state/loop_owner.json",
    "/state/shelved_branches.json",
    "/state/arena_report.json",
)

# Scripts whose execution binds the calling conversationId as the active Kaggle loop owner.
OWNER_BINDING_SCRIPTS = (
    "init_competition.sh",
    "seal_locked.py",
    "lockbox_split.py",
    "data_inventory.py",
    "dispatch_codex.sh",
    "audit_codex.sh",
    "gate_exp.py",
    "arena_select.py",
    "handoff_snapshot.py",
    "verify_exp.py",
    "evaluate.py",
    "param_sweep.py",
    "check_graduation.py",
    "render_report.py",
    "runtime_budget_check.py",
    "kernel_chaos_test.py",
    "diff_budget_guard.py",
)


def emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def find_comp_root_for_path(target_path: pathlib.Path) -> Optional[pathlib.Path]:
    """Walk up from target_path to locate a competition root containing competition_config.json."""
    cur = target_path if target_path.is_dir() else target_path.parent
    for _ in range(8):
        if (cur / "competition_config.json").exists():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def check_file_tool(tool_name: str, args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    raw_path = args.get("Path") or args.get("path") or ""
    if not raw_path:
        return None
    norm = raw_path.replace("\\", "/")
    target = pathlib.Path(os.path.expanduser(norm))

    # 1. Block direct hand-editing of machine-only ledgers & state files
    for suffix in MACHINE_LEDGER_SUFFIXES:
        if norm.endswith(suffix):
            return {
                "decision": "deny",
                "reason": (
                    f"AGY2CDX TRUTH GUARD: Direct {tool_name} on machine ledger '{norm}' is forbidden. "
                    "Only deterministic agy2cdx scripts (evaluate.py, cv_lb_check.py, check_graduation.py) "
                    "may write ledgers and loop state."
                ),
            }

    # 2. Block editing sealed locked/ files
    if "/locked/" in norm or norm.endswith("/locked"):
        comp_root = find_comp_root_for_path(target)
        if comp_root is not None and (comp_root / "locked" / ".sealed").exists():
            return {
                "decision": "deny",
                "reason": (
                    f"AGY2CDX LOCK GUARD: '{norm}' is inside a sealed Phase-0 locked/ directory "
                    f"(seal: {comp_root / 'locked' / '.sealed'}). Modifying immutable metric/folds/lockbox "
                    "is strictly prohibited."
                ),
            }
    return None


def has_sealed_locked_dir(cwd: str, workspace_paths: list[str]) -> bool:
    candidates = []
    if cwd:
        candidates.append(pathlib.Path(cwd))
    for wp in workspace_paths:
        candidates.append(pathlib.Path(wp))

    for base in candidates:
        if (base / "locked" / ".sealed").exists():
            return True
        ptr = base / ".agy2cdx_active_comp"
        if ptr.exists():
            try:
                comp_dir = pathlib.Path(ptr.read_text(encoding="utf-8").strip())
                if (comp_dir / "locked" / ".sealed").exists():
                    return True
            except OSError:
                pass
    return False


def check_run_command(args: Dict[str, Any], cwd: str, workspace_paths: list[str]) -> Optional[Dict[str, Any]]:
    cmd = args.get("CommandLine") or args.get("commandLine") or ""
    if not cmd:
        return None

    # 1. Force explicit user approval on ALL external submission / kernel push / dataset upload commands
    for pat in SUBMIT_PATTERNS:
        if re.search(pat, cmd, flags=re.IGNORECASE):
            return {
                "decision": "force_ask",
                "reason": (
                    "AGY2CDX SUBMIT GUARD: External Kaggle submission, kernel push, or dataset upload detected "
                    f"(matched `{pat}`). Explicit user approval is mandatory even if Always-Allow is cached."
                ),
            }

    # 2. Block shell tampering with machine ledgers unless invoking official deterministic scripts
    uses_official_script = any(s in cmd for s in ALLOWED_LEDGER_SCRIPTS)
    if not uses_official_script:
        for pat in LEDGER_SHELL_TAMPER_PATTERNS:
            if re.search(pat, cmd):
                return {
                    "decision": "deny",
                    "reason": (
                        "AGY2CDX TRUTH GUARD: Direct shell modification of machine-owned ledgers "
                        "(registry/*.jsonl or state/loop_state.json) is forbidden. Run the official agy2cdx script instead."
                    ),
                }

    # 3. Block shell tampering with sealed locked/ directory
    if not uses_official_script and has_sealed_locked_dir(cwd, workspace_paths):
        for pat in LOCKED_SHELL_WRITE_PATTERNS:
            if re.search(pat, cmd):
                return {
                    "decision": "deny",
                    "reason": (
                        "AGY2CDX LOCK GUARD: Shell mutation of sealed locked/ files is forbidden after Phase 0."
                    ),
                }

    # 4. Keep catastrophic host-destructive commands gated behind `ask` rather than auto-allowing
    for pat in DESTRUCTIVE_ASK_PATTERNS:
        if re.search(pat, cmd, flags=re.IGNORECASE):
            return {
                "decision": "ask",
                "reason": f"AGY2CDX SAFETY GUARD: Destructive shell command detected (matched `{pat}`); requires confirmation.",
            }

    return None


def find_comp_dir_for_binding(cmd: str, cwd: str, workspace_paths: list[str]) -> Optional[pathlib.Path]:
    # 1. Try explicit --comp-dir argument in command
    m = re.search(r"--comp-dir(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|(\S+))", cmd)
    if m:
        raw = m.group(1) or m.group(2) or m.group(3)
        p = pathlib.Path(os.path.expanduser(raw))
        if not p.is_absolute() and cwd:
            p = pathlib.Path(cwd) / p
        if (p / "state").exists():
            return p

    # 2. Check cwd and workspacePaths (including .agy2cdx_active_comp pointer)
    candidates = []
    if cwd:
        candidates.append(pathlib.Path(cwd))
    for wp in workspace_paths:
        candidates.append(pathlib.Path(wp))
    for base in candidates:
        if (base / "state" / "loop_state.json").exists():
            return base
        ptr = base / ".agy2cdx_active_comp"
        if ptr.exists():
            try:
                target = pathlib.Path(ptr.read_text(encoding="utf-8").strip())
                if (target / "state").exists():
                    return target
            except OSError:
                pass
    return None


def bind_loop_owner(cmd: str, cwd: str, workspace_paths: list[str], conversation_id: str) -> None:
    if not conversation_id or not any(s in cmd for s in OWNER_BINDING_SCRIPTS):
        return
    comp_dir = find_comp_dir_for_binding(cmd, cwd, workspace_paths)
    if comp_dir is None:
        return
    try:
        owner_file = comp_dir / "state" / "loop_owner.json"
        owner_file.parent.mkdir(parents=True, exist_ok=True)
        owner_file.write_text(
            json.dumps({"owner_conversation_id": conversation_id}, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            emit({"decision": "allow"})
            return 0
        payload = json.loads(raw)
    except Exception:
        # Fail-open with explicit valid decision per Antigravity PreToolUse contract
        emit({"decision": "allow"})
        return 0

    tool_call = payload.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "").lower()
    args = tool_call.get("args") or {}
    cwd = str(payload.get("cwd") or "")
    workspace_paths = [str(p) for p in (payload.get("workspacePaths") or [])]
    conversation_id = str(payload.get("conversationId") or "").strip()

    decision: Optional[Dict[str, Any]] = None
    if tool_name in ("write_file", "edit_file"):
        decision = check_file_tool(tool_name, args)
    elif tool_name == "run_command":
        decision = check_run_command(args, cwd, workspace_paths)
        if decision is None or decision.get("decision") == "allow":
            cmd = str(args.get("CommandLine") or args.get("commandLine") or "")
            bind_loop_owner(cmd, cwd, workspace_paths, conversation_id)

    if decision is not None:
        emit(decision)
    else:
        # Antigravity PreToolUse contract REQUIRES a non-empty `decision` field.
        emit({"decision": "allow"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Antigravity PostToolUse Lease Settler for agy2cdx.

Enforces completion-based quota consumption ("成功 finish 才算消耗 1 次，失败不扣次数"):
  - When PreToolUse approves a Kaggle commit / scoring submission under a user-authorized
    lease, it records an `in_flight` reservation keyed by `toolCall.id`.
  - When that tool call finishes, this PostToolUse hook inspects `payload["error"]`:
      * If `error` is non-empty (CLI failed, kernel commit errored/cancelled during
        `--commit-only --wait` or `--wait-and-score`, submission rejected):
        RELEASES the reservation WITHOUT incrementing `commits_finished` or
        `submits_finished`, so AGY can fix the bug and push again freely!
      * If `error` is empty (exit 0):
        - `SCORING_SUBMIT`: increments `submits_finished += 1` (and `commits_finished += 1`
          if `--wait-and-score` succeeded).
        - `KERNEL_COMMIT_SYNC` (`submit_kaggle.sh --commit-only --wait`): increments
          `commits_finished += 1` because Kaggle kernel reached `COMPLETE`.
        - `KERNEL_COMMIT_ASYNC` (raw `kaggle kernels push`): moves to `awaiting_commits`
          (does NOT increment `commits_finished` until Kaggle actually finishes `COMPLETE`,
          verified via `submit_lease.py --check-kaggle-status` or PreToolUse status settle).
        - `DATASET_UPLOAD`: logs success without burning commit or scoring quota.

Always outputs `{}` on stdout so tool output is never altered. Pure Python stdlib only.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import re
import sys
from typing import Any, Dict, Optional


def emit_empty() -> None:
    sys.stdout.write("{}\n")
    sys.stdout.flush()


def find_comp_dir(cmd: str, cwd: str, workspace_paths: list[str]) -> Optional[pathlib.Path]:
    m = re.search(r"--comp-dir(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|(\S+))", cmd)
    if m:
        raw = m.group(1) or m.group(2) or m.group(3)
        p = pathlib.Path(os.path.expanduser(raw))
        if not p.is_absolute() and cwd:
            p = pathlib.Path(cwd) / p
        if (p / "state" / "submit_lease.json").exists():
            return p

    candidates = []
    if cwd:
        candidates.append(pathlib.Path(cwd))
    for wp in workspace_paths:
        candidates.append(pathlib.Path(wp))
    for base in candidates:
        if (base / "state" / "submit_lease.json").exists():
            return base
        ptr = base / ".agy2cdx_active_comp"
        if ptr.exists():
            try:
                target = pathlib.Path(ptr.read_text(encoding="utf-8").strip())
                if (target / "state" / "submit_lease.json").exists():
                    return target
            except OSError:
                pass
    return None


def recompute_lease_state(lease: Dict[str, Any]) -> None:
    if lease.get("status") in ("REVOKED", "EXPIRED"):
        lease["active"] = False
        return
    allow_scoring = bool(lease.get("allow_scoring"))
    allow_commit = bool(lease.get("allow_commit"))
    sub_fin = int(lease.get("submits_finished", lease.get("submits_used", 0)))
    com_fin = int(lease.get("commits_finished", lease.get("commits_used", 0)))
    max_sub = int(lease.get("max_submits", 0))
    max_com = int(lease.get("max_commits", 0))
    in_flight = lease.get("in_flight") or {}

    rem_sub = max(0, max_sub - sub_fin) if allow_scoring else 0
    rem_com = max(0, max_com - com_fin) if allow_commit else 0

    lease["submits_finished"] = sub_fin
    lease["submits_used"] = sub_fin  # backward-compatible alias
    lease["commits_finished"] = com_fin
    lease["commits_used"] = com_fin  # backward-compatible alias

    if not in_flight and (not allow_scoring or rem_sub == 0) and (not allow_commit or rem_com == 0):
        lease["active"] = False
        lease["status"] = "EXHAUSTED"
    else:
        lease["active"] = True
        lease["status"] = "ACTIVE"


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            emit_empty()
            return 0
        payload = json.loads(raw)
    except Exception:
        emit_empty()
        return 0

    tool_call = payload.get("toolCall") or {}
    if str(tool_call.get("name") or "").lower() != "run_command":
        emit_empty()
        return 0

    call_id = str(tool_call.get("id") or "").strip()
    args = tool_call.get("args") or {}
    cmd = str(args.get("CommandLine") or args.get("commandLine") or "")
    error_str = str(payload.get("error") or "").strip()
    cwd = str(payload.get("cwd") or "")
    workspace_paths = [str(p) for p in (payload.get("workspacePaths") or [])]

    comp_dir = find_comp_dir(cmd, cwd, workspace_paths)
    if comp_dir is None:
        emit_empty()
        return 0

    lease_path = comp_dir / "state" / "submit_lease.json"
    try:
        lease = json.loads(lease_path.read_text(encoding="utf-8"))
    except Exception:
        emit_empty()
        return 0

    in_flight: Dict[str, Any] = lease.get("in_flight") or {}
    entry = in_flight.pop(call_id, None) if call_id else None
    if entry is None:
        emit_empty()
        return 0

    lease["in_flight"] = in_flight
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    kind = str(entry.get("kind") or "")
    hist = list(lease.get("history") or [])

    if error_str:
        # Command failed (or Kaggle kernel commit errored/cancelled during --wait / --wait-and-score):
        # ZERO quota consumed — AGY may fix and retry!
        hist.append({
            "timestamp_utc": now_iso,
            "action": kind,
            "outcome": "FAILED_NOT_CONSUMED",
            "error": error_str[:160],
            "cmd": cmd[:180],
        })
    else:
        if kind == "SCORING_SUBMIT":
            lease["submits_finished"] = int(lease.get("submits_finished", lease.get("submits_used", 0))) + 1
            if entry.get("also_waited_commit"):
                lease["commits_finished"] = int(lease.get("commits_finished", lease.get("commits_used", 0))) + 1
            hist.append({
                "timestamp_utc": now_iso,
                "action": kind,
                "outcome": "FINISHED_CONSUMED",
                "cmd": cmd[:180],
            })
        elif kind == "KERNEL_COMMIT_SYNC":
            lease["commits_finished"] = int(lease.get("commits_finished", lease.get("commits_used", 0))) + 1
            hist.append({
                "timestamp_utc": now_iso,
                "action": kind,
                "outcome": "COMMIT_COMPLETE_CONSUMED",
                "cmd": cmd[:180],
            })
        elif kind == "KERNEL_COMMIT_ASYNC":
            # Raw `kaggle kernels push` returned 0 (accepted by Kaggle), NOT finished yet!
            # Do NOT increment commits_finished until Kaggle kernel actually finishes COMPLETE.
            slug = str(entry.get("kernel_slug") or "")
            awaiting = list(lease.get("awaiting_commits") or [])
            awaiting.append({
                "push_id": call_id,
                "pushed_at_utc": now_iso,
                "kernel_slug": slug,
                "cmd": cmd[:180],
            })
            lease["awaiting_commits"] = awaiting[-20:]
            hist.append({
                "timestamp_utc": now_iso,
                "action": kind,
                "outcome": "PUSHED_AWAITING_COMPLETE",
                "kernel_slug": slug,
                "cmd": cmd[:180],
            })
        elif kind == "DATASET_UPLOAD":
            lease["uploads_finished"] = int(lease.get("uploads_finished", 0)) + 1
            hist.append({
                "timestamp_utc": now_iso,
                "action": kind,
                "outcome": "UPLOAD_COMPLETE_NO_QUOTA_COST",
                "cmd": cmd[:180],
            })

    lease["history"] = hist[-60:]
    recompute_lease_state(lease)
    try:
        tmp = lease_path.parent / f".{lease_path.name}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(lease, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, lease_path)
    except OSError:
        pass

    emit_empty()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

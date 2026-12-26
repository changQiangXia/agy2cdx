#!/usr/bin/env python3
"""User-Authorized Overnight / Batch Submission Lease Manager (submit_lease.py).

Enables hands-free overnight Kaggle workflows (e.g., kernel commit + auto-scoring
after commit succeeds, up to N granted submissions) WITHOUT weakening default
zero-silent-submission safety:

  - By default (no active lease), `hooks/pre_tool_guard.py` enforces `force_ask`
    on every external commit/upload/submit command.
  - When the user grants a quota (either via explicit chat instruction or by
    running this script), `state/submit_lease.json` tracks:
      * `max_submits` & `submits_used` (scoring submissions; auto-locks back to
        `force_ask` the moment `submits_used >= max_submits`)
      * `allow_commit` & `commits_used` / `max_commits` (kernel push & dataset
        uploads do NOT consume scoring quota!)
      * `allow_scoring` (whether commit-success scoring submits auto-allow)
      * `expires_at_utc` / `expires_at_beijing` (defaults to the nearest upcoming
        Beijing Time 08:00 / UTC 00:00 — exact Kaggle daily quota reset! E.g. if
        granted at 02:00 CST, expires in 6 hours at 08:00 CST so it NEVER burns
        next day's freshly reset quota while the user is still asleep)
  - `state/submit_lease.json` is protected against direct LLM `write_file` /
    `edit_file` / shell tampering by `hooks/pre_tool_guard.py`.

Zero third-party dependencies (Python stdlib only).

Usage:
  Grant overnight quota (default expires at nearest Beijing 08:00 / Kaggle reset):
    python3 scripts/submit_lease.py --comp-dir DIR --grant --max-submits 3
  Grant commit-only (allow kernel push & dataset upload, still ask before scoring):
    python3 scripts/submit_lease.py --comp-dir DIR --grant --commit-only --max-commits 10
  Check remaining quota:
    python3 scripts/submit_lease.py --comp-dir DIR --status
  Revoke immediately:
    python3 scripts/submit_lease.py --comp-dir DIR --revoke
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Any, Dict, Optional

BEIJING_TZ = datetime.timezone(datetime.timedelta(hours=8))


def next_beijing_8am(now_utc: Optional[datetime.datetime] = None) -> datetime.datetime:
    """Return the nearest strictly upcoming 08:00:00 Asia/Shanghai (UTC+8) == Kaggle 00:00 UTC reset."""
    now = now_utc or datetime.datetime.now(datetime.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    now_bj = now.astimezone(BEIJING_TZ)
    target = now_bj.replace(hour=8, minute=0, second=0, microsecond=0)
    if target <= now_bj:
        target += datetime.timedelta(days=1)
    return target


def load_lease(comp_dir: pathlib.Path) -> Dict[str, Any]:
    p = comp_dir / "state" / "submit_lease.json"
    if not p.exists():
        return {"active": False, "status": "NONE"}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"active": False, "status": "CORRUPTED"}


def save_lease(comp_dir: pathlib.Path, data: Dict[str, Any]) -> pathlib.Path:
    p = comp_dir / "state" / "submit_lease.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def evaluate_lease_status(lease: Dict[str, Any]) -> Dict[str, Any]:
    now = datetime.datetime.now(datetime.timezone.utc)
    if not lease or not lease.get("active"):
        return {
            **lease,
            "effective_active": False,
            "remaining_submits": 0,
            "remaining_commits": 0,
        }
    exp_raw = lease.get("expires_at_utc")
    expired = False
    remaining_hours = 0.0
    if exp_raw:
        try:
            exp_dt = datetime.datetime.fromisoformat(str(exp_raw))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=datetime.timezone.utc)
            expired = now >= exp_dt
            remaining_hours = max(0.0, round((exp_dt - now).total_seconds() / 3600.0, 2))
        except Exception:
            expired = True

    max_sub = int(lease.get("max_submits", 0))
    used_sub = int(lease.get("submits_finished", lease.get("submits_used", 0)))
    max_com = int(lease.get("max_commits", 0))
    used_com = int(lease.get("commits_finished", lease.get("commits_used", 0)))
    in_fl = lease.get("in_flight") or {}
    rem_sub = max(0, max_sub - used_sub) if lease.get("allow_scoring") else 0
    rem_com = max(0, max_com - used_com) if lease.get("allow_commit") else 0

    if expired:
        status = "EXPIRED"
        eff_active = False
    elif not in_fl and (not lease.get("allow_scoring") or rem_sub == 0) and (not lease.get("allow_commit") or rem_com == 0):
        status = "EXHAUSTED"
        eff_active = False
    else:
        status = "ACTIVE"
        eff_active = True

    return {
        **lease,
        "status": status,
        "effective_active": eff_active,
        "remaining_hours": remaining_hours,
        "remaining_submits": rem_sub,
        "remaining_commits": rem_com,
        "in_flight_count": len(in_fl),
        "awaiting_commits_count": len(lease.get("awaiting_commits") or []),
    }


def check_and_settle_kaggle_commit(comp_dir: pathlib.Path, kernel_slug: str) -> Dict[str, Any]:
    """Query real `kaggle kernels status <slug>` and settle awaiting commit (COMPLETE -> +1; ERROR/CANCEL -> 0)."""
    lease = load_lease(comp_dir)
    r = subprocess.run(["kaggle", "kernels", "status", kernel_slug], capture_output=True, text=True, timeout=30)
    raw_out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    awaiting = list(lease.get("awaiting_commits") or [])
    matched_idx = None
    for idx, item in enumerate(awaiting):
        if not item.get("kernel_slug") or item.get("kernel_slug") == kernel_slug:
            matched_idx = idx
            break

    outcome = "RUNNING"
    consumed = False
    if re.search(r'has status "complete"|status.*complete', raw_out, flags=re.IGNORECASE):
        outcome = "COMPLETE"
        if matched_idx is not None:
            awaiting.pop(matched_idx)
            lease["awaiting_commits"] = awaiting
            lease["commits_finished"] = int(lease.get("commits_finished", lease.get("commits_used", 0))) + 1
            lease["commits_used"] = lease["commits_finished"]
            consumed = True
            hist = list(lease.get("history") or [])
            hist.append({
                "timestamp_utc": now_iso,
                "action": "KERNEL_COMMIT_ASYNC",
                "outcome": "COMMIT_COMPLETE_CONSUMED",
                "kernel_slug": kernel_slug,
            })
            lease["history"] = hist[-60:]
            ev = evaluate_lease_status(lease)
            lease["active"] = ev["effective_active"]
            lease["status"] = ev["status"]
            save_lease(comp_dir, lease)
    elif re.search(r'has status "(?:error|cancel)|status.*(?:error|cancel)', raw_out, flags=re.IGNORECASE):
        outcome = "FAILED_NOT_CONSUMED"
        if matched_idx is not None:
            awaiting.pop(matched_idx)
            lease["awaiting_commits"] = awaiting
            hist = list(lease.get("history") or [])
            hist.append({
                "timestamp_utc": now_iso,
                "action": "KERNEL_COMMIT_ASYNC",
                "outcome": "FAILED_NOT_CONSUMED",
                "kernel_slug": kernel_slug,
                "raw_status": raw_out[:160],
            })
            lease["history"] = hist[-60:]
            save_lease(comp_dir, lease)

    return {
        "kernel_slug": kernel_slug,
        "kaggle_status_raw": raw_out,
        "settled_outcome": outcome,
        "commit_quota_consumed": consumed,
        "lease": evaluate_lease_status(load_lease(comp_dir)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Manage user-authorized overnight/batch submission leases (commit + scoring quota)"
    )
    parser.add_argument("--comp-dir", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--grant", action="store_true", help="Grant a bounded submission/commit lease")
    group.add_argument("--status", action="store_true", help="Show current lease status & remaining quota")
    group.add_argument("--revoke", action="store_true", help="Immediately revoke any active lease")
    group.add_argument("--check-kaggle-status", action="store_true", help="Query real `kaggle kernels status` and settle awaiting async commit (COMPLETE=+1; ERROR/CANCEL=0)")

    parser.add_argument("--kernel-slug", default="", help="Kernel slug (`user/slug`) for --check-kaggle-status")
    parser.add_argument("--max-submits", type=int, default=1, help="Max finished scoring submissions allowed (1..10, default 1)")
    parser.add_argument("--max-commits", type=int, default=0, help="Max successfully finished COMPLETE kernel commits allowed (failed pushes never count!)")
    parser.add_argument("--ttl-hours", type=float, default=0.0, help="Optional shorter cap in hours; default 0 = expire at nearest Beijing 08:00 (Kaggle UTC 00:00 reset)")
    parser.add_argument("--commit-only", action="store_true", help="Allow kernel commit & dataset upload only; still ask before scoring submission")
    parser.add_argument("--note", default="", help="Optional user note explaining the granted quota")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()

    if args.check_kaggle_status:
        if not args.kernel_slug.strip():
            print("ERROR: --check-kaggle-status requires --kernel-slug", file=sys.stderr)
            return 1
        res = check_and_settle_kaggle_commit(comp_dir, args.kernel_slug.strip())
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.status:
        info = evaluate_lease_status(load_lease(comp_dir))
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if args.revoke:
        cur = load_lease(comp_dir)
        cur["active"] = False
        cur["status"] = "REVOKED"
        cur["in_flight"] = {}
        cur["revoked_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save_lease(comp_dir, cur)
        print(json.dumps(cur, indent=2, ensure_ascii=False))
        return 0

    # --grant (default expiry: nearest upcoming Beijing 08:00 / Kaggle daily reset)
    allow_scoring = not bool(args.commit_only)
    max_submits = 0 if not allow_scoring else max(1, min(10, int(args.max_submits)))
    max_commits = int(args.max_commits) if int(args.max_commits) > 0 else (max(max_submits * 2, 4) if allow_scoring else 1)

    now = datetime.datetime.now(datetime.timezone.utc)
    reset_bj = next_beijing_8am(now)
    reset_utc = reset_bj.astimezone(datetime.timezone.utc)
    if float(args.ttl_hours) > 0.0:
        custom_exp = now + datetime.timedelta(hours=max(0.1, float(args.ttl_hours)))
        # Never cross Beijing 08:00 Kaggle daily reset accidentally
        expires = min(custom_exp, reset_utc)
    else:
        expires = reset_utc
    expires_bj = expires.astimezone(BEIJING_TZ)
    ttl_h = round((expires - now).total_seconds() / 3600.0, 3)

    lease = {
        "active": True,
        "status": "ACTIVE",
        "granted_by": "submit_lease_cli",
        "granted_at_utc": now.isoformat(),
        "expires_at_utc": expires.isoformat(),
        "expires_at_beijing": expires_bj.isoformat(),
        "expiry_policy": "next_beijing_08_00",
        "consumption_policy": "finished_only",
        "ttl_hours": ttl_h,
        "allow_commit": True,
        "allow_scoring": allow_scoring,
        "max_submits": max_submits,
        "submits_finished": 0,
        "submits_used": 0,
        "max_commits": max_commits,
        "commits_finished": 0,
        "commits_used": 0,
        "commit_attempts": 0,
        "max_commit_attempts": max(max_commits * 10, 30),
        "uploads_finished": 0,
        "in_flight": {},
        "awaiting_commits": [],
        "note": args.note or ("commit-only lease" if args.commit_only else f"overnight/batch lease ({max_submits} scoring submits, until {expires_bj.strftime('%Y-%m-%d %H:%M CST')})"),
        "history": [],
    }
    save_lease(comp_dir, lease)
    print(json.dumps(evaluate_lease_status(lease), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

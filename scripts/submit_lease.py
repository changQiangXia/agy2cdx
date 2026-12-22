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
      * `expires_at_utc` (default 12h TTL so forgotten leases never stay open)
  - `state/submit_lease.json` is protected against direct LLM `write_file` /
    `edit_file` / shell tampering by `hooks/pre_tool_guard.py`.

Zero third-party dependencies (Python stdlib only).

Usage:
  Grant overnight quota (e.g. 3 submissions, 12h valid, commit + scoring allowed):
    python3 scripts/submit_lease.py --comp-dir DIR --grant --max-submits 3 --ttl-hours 12
  Grant commit-only (allow kernel push & dataset upload, still ask before scoring):
    python3 scripts/submit_lease.py --comp-dir DIR --grant --commit-only --max-commits 10 --ttl-hours 12
  Check remaining quota:
    python3 scripts/submit_lease.py --comp-dir DIR --status
  Revoke immediately:
    python3 scripts/submit_lease.py --comp-dir DIR --revoke
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
from typing import Any, Dict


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
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
    if exp_raw:
        try:
            exp_dt = datetime.datetime.fromisoformat(str(exp_raw))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=datetime.timezone.utc)
            expired = now >= exp_dt
        except Exception:
            expired = True

    max_sub = int(lease.get("max_submits", 0))
    used_sub = int(lease.get("submits_used", 0))
    max_com = int(lease.get("max_commits", 0))
    used_com = int(lease.get("commits_used", 0))
    rem_sub = max(0, max_sub - used_sub) if lease.get("allow_scoring") else 0
    rem_com = max(0, max_com - used_com) if lease.get("allow_commit") else 0

    if expired:
        status = "EXPIRED"
        eff_active = False
    elif (not lease.get("allow_scoring") or rem_sub == 0) and (not lease.get("allow_commit") or rem_com == 0):
        status = "EXHAUSTED"
        eff_active = False
    else:
        status = "ACTIVE"
        eff_active = True

    return {
        **lease,
        "status": status,
        "effective_active": eff_active,
        "remaining_submits": rem_sub,
        "remaining_commits": rem_com,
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

    parser.add_argument("--max-submits", type=int, default=1, help="Max scoring submissions allowed (1..10, default 1)")
    parser.add_argument("--max-commits", type=int, default=0, help="Max kernel commits / dataset uploads allowed (default max(4*max_submits, 12))")
    parser.add_argument("--ttl-hours", type=float, default=12.0, help="Lease expiration window in hours (default 12.0, max 48.0)")
    parser.add_argument("--commit-only", action="store_true", help="Allow kernel commit & dataset upload only; still ask before scoring submission")
    parser.add_argument("--note", default="", help="Optional user note explaining the granted quota")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()

    if args.status:
        info = evaluate_lease_status(load_lease(comp_dir))
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if args.revoke:
        cur = load_lease(comp_dir)
        cur["active"] = False
        cur["status"] = "REVOKED"
        cur["revoked_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save_lease(comp_dir, cur)
        print(json.dumps(cur, indent=2, ensure_ascii=False))
        return 0

    # --grant
    ttl_h = max(0.25, min(48.0, float(args.ttl_hours)))
    allow_scoring = not bool(args.commit_only)
    max_submits = 0 if not allow_scoring else max(1, min(10, int(args.max_submits)))
    max_commits = int(args.max_commits) if int(args.max_commits) > 0 else max(max_submits * 4, 12)

    now = datetime.datetime.now(datetime.timezone.utc)
    expires = now + datetime.timedelta(hours=ttl_h)

    lease = {
        "active": True,
        "status": "ACTIVE",
        "granted_by": "submit_lease_cli",
        "granted_at_utc": now.isoformat(),
        "expires_at_utc": expires.isoformat(),
        "ttl_hours": ttl_h,
        "allow_commit": True,
        "allow_scoring": allow_scoring,
        "max_submits": max_submits,
        "submits_used": 0,
        "max_commits": max_commits,
        "commits_used": 0,
        "note": args.note or ("commit-only lease" if args.commit_only else f"overnight/batch lease ({max_submits} scoring submits)"),
        "history": [],
    }
    save_lease(comp_dir, lease)
    print(json.dumps(evaluate_lease_status(lease), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

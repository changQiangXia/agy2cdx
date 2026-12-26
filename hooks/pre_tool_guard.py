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

import datetime
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Any, Dict, Optional, Tuple

# Category A1: Dataset artifact uploads (support action; NEVER burns commit or scoring quota).
DATASET_UPLOAD_PATTERNS = [
    r"\bkaggle\s+(datasets|d)\s+(create|version)\b",
    r"\bupload_dataset\.py\b",
    r"\bdataset_create_new\s*\(",
    r"\bdataset_create_version\s*\(",
]

# Category A2: Kernel commits (ONLY a successfully finished COMPLETE commit counts as 1!).
KERNEL_COMMIT_PATTERNS = [
    r"\bkaggle\s+(kernels|k)\s+push\b",
    r"\bkernels_push\s*\(",
]

# Category B: Competition scoring submissions (ONLY a successful scoring submit counts as 1!).
SCORING_SUBMIT_PATTERNS = [
    r"\bkaggle\s+(competitions|c)\s+submit\b",
    r"\bsubmit_kernel\.py\b",
    r"\bsubmit_kaggle\.sh\b",
    r"\bcompetition_submit\s*\(",
]

LEASE_GRANT_PATTERN = r"\bsubmit_lease\.py\b[^\n]*--grant\b"

# Global prohibition patterns in user input -> NEVER auto-grant scoring!
NO_SUBMIT_NEGATION_RE = re.compile(
    r"(?:未(?:经)?允许|没有(?:我的)?允许|严禁|禁止|不得|不要|别|先不(?:要)?|切勿|不可)"
    r"[\s，,、]{0,6}(?:自动|私自|直接)?[\s]{0,2}(?:提交|交|scoring|评分|submit)"
    r"|\b(?:do\s+not|don't|never|no)\s+(?:auto[- ]?)?submit\b",
    flags=re.IGNORECASE,
)

NO_COMMIT_NEGATION_RE = re.compile(
    r"(?:严禁|禁止|不得|不要|别|先不(?:要)?|切勿)[\s]{0,4}(?:自动|直接)?[\s]{0,2}(?:commit|push|推送)"
    r"|\b(?:do\s+not|don't|never|no)\s+(?:commit|push)\b",
    flags=re.IGNORECASE,
)

CN_NUM_MAP = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}

# Explicit positive authorization patterns in host-verified lastUserInput.
# Intentionally strict so questions ("每天能提交几次?") or past-tense mentions ("上次提交的日志") NEVER match.
EXPLICIT_QUOTA_GRANT_RE = re.compile(
    r"(?:给你|下发|分配|开放|授权|允许(?:你)?|批准|配额|额度|留给你|给它)"
    r"[^\n。！？!?]{0,18}?"
    r"(?:([0-9]+|[一二两三四五六七八九十])\s*(?:次|个|份|发))?"
    r"[^\n。！？!?]{0,8}?(?:提交(?:次数|额度|名额|机会)?|scoring|评分)"
    r"|(?:提交(?:次数|额度|名额)|scoring\s*(?:quota|submits?))"
    r"[^\n。！？!?]{0,8}?([0-9]+|[一二两三四五六七八九十])\s*(?:次|个)?"
    r"|\b(?:grant|allow|authorize|give)\b[^\n.!?]{0,24}\b([0-9]+)\s*(?:kaggle\s+)?(?:submits?|submissions?)\b",
    flags=re.IGNORECASE,
)

EXPLICIT_SCORING_CMD_RE = re.compile(
    r"(?:commit\s*(?:成功|完成|完|通过)?\s*(?:后|之后|即可|就|并)?\s*(?:可以|直接|自动)?\s*(?:提交|交|跑)?\s*(?:scoring|评分|提交)?)"
    r"|(?:(?:直接|自动|现在|立刻|马上|可以[，,、\s]*|批准|同意|放行|免确认|跳过(?:确认|限制)|不用(?:我)?(?:点击)?确认)[^\n。！？!?]{0,16}(?:提交|scoring|评分))"
    r"|(?:(?:提交|scoring)[^\n。！？!?]{0,14}(?:吧|免确认|跳过(?:确认|限制)|不用(?:我)?(?:点击)?确认))"
    r"|\b(?:go\s+ahead\s+and\s+submit|auto[- ]?submit|submit\s+for\s+scoring\s+without\s+(?:asking|confirmation))\b",
    flags=re.IGNORECASE,
)

EXPLICIT_COMMIT_CMD_RE = re.compile(
    r"(?:允许|批准|可以|直接|自动|跳过(?:确认|限制)|不用(?:我)?(?:点击)?确认|下发|给它|给你)[^\n。！？!?]{0,20}(?:commit|kernels?\s*push|push|推送)"
    r"|(?:([0-9]+|[一二两三四五六七八九十])\s*(?:次|个)\s*commit)"
    r"|(?:commit\s*(?:机会|次数|额度|和|与|并|并且|之后|后|成功))"
    r"|\b(?:auto[- ]?commit|allow\s+commit|commit\s+and\s+(?:auto[- ]?)?submit)\b",
    flags=re.IGNORECASE,
)

COUNT_EXTRACT_RE = re.compile(
    r"([0-9]+|[一二两三四五六七八九十])\s*(?:次|个|份|发)\s*(?:线上)?(?:提交|候选|scoring|评分)"
    r"|(?:提交(?:次数|额度|名额)|(?:submits?|submissions?)\s*(?:quota|limit)?)\s*[:=：]?\s*([0-9]+|[一二两三四五六七八九十])"
    r"|\b([0-9]+)\s*(?:submits?|submissions?)\b",
    flags=re.IGNORECASE,
)

COMMIT_COUNT_EXTRACT_RE = re.compile(
    r"([0-9]+|[一二两三四五六七八九十])\s*(?:次|个)\s*(?:kernel\s*)?commit(?:机会|次数|额度)?"
    r"|(?:commit\s*(?:机会|次数|额度))\s*[:=：]?\s*([0-9]+|[一二两三四五六七八九十])"
    r"|\b([0-9]+)\s*commits?\b",
    flags=re.IGNORECASE,
)

# Shell patterns that attempt to mutate sealed locked/ or machine-only ledger files directly.
LOCKED_SHELL_WRITE_PATTERNS = [
    r"(?:>>?|\btee\b|\brm\b|\bmv\b|\bcp\b|\bchmod\b|\bsed\s+-i|\btruncate\b)[^\n;&|]*\blocked/",
    r"\bpython3?\s+-c\b[^\n]*\blocked/",
]

LEDGER_SHELL_TAMPER_PATTERNS = [
    r"(?:>>?|\btee\b|\brm\b|\bmv\b|\bcp\b|\bsed\s+-i|\btruncate\b)[^\n;&|]*(?:registry/(?:experiments|lb_anchors)\.jsonl|state/(?:loop_state|lb_ruler|shelved_branches|arena_report|submit_lease|submit_lease_prompts|ast_fingerprints|parallel_cpu_arena_report)\.json)",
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
    "parallel_cpu_arena.py",
    "fixed_seed_ab.py",
    "consult_climb.py",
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
    "submit_lease.py",
    "safe_download.sh",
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
    "/state/parallel_cpu_arena_report.json",
    "/state/ast_fingerprints.json",
    "/state/submit_lease.json",
    "/state/submit_lease_prompts.json",
)

# Scripts whose execution binds the calling conversationId as the active Kaggle loop owner.
OWNER_BINDING_SCRIPTS = (
    "init_competition.sh",
    "seal_locked.py",
    "lockbox_split.py",
    "data_inventory.py",
    "dispatch_codex.sh",
    "audit_codex.sh",
    "brainstorm_codex.sh",
    "gate_exp.py",
    "arena_select.py",
    "parallel_cpu_arena.py",
    "fixed_seed_ab.py",
    "consult_climb.py",
    "handoff_snapshot.py",
    "submit_lease.py",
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


def _parse_int_token(tok: str) -> Optional[int]:
    t = tok.strip()
    if not t:
        return None
    if t.isdigit():
        return int(t)
    return CN_NUM_MAP.get(t)


def parse_user_submit_authorization(last_user_input: str) -> Dict[str, Any]:
    """Parse explicit user authorization for commit / scoring / submission quota from host-verified lastUserInput."""
    text = (last_user_input or "").strip()
    if not text:
        return {"allow_commit": False, "allow_scoring": False, "max_submits": 0, "max_commits": 0}

    # Ignore pure questions asking about Kaggle rules (e.g. "每天可以提交几次?")
    if text.endswith(("?", "？")) and not re.search(r"(?:给你|下发|批准|允许|免确认|跳过确认|不用确认)", text):
        return {"allow_commit": False, "allow_scoring": False, "max_submits": 0, "max_commits": 0}

    scoring_negated = bool(NO_SUBMIT_NEGATION_RE.search(text))
    commit_negated = bool(NO_COMMIT_NEGATION_RE.search(text))

    has_quota = bool(EXPLICIT_QUOTA_GRANT_RE.search(text))
    has_scoring_cmd = bool(EXPLICIT_SCORING_CMD_RE.search(text))
    has_commit_cmd = bool(EXPLICIT_COMMIT_CMD_RE.search(text))

    allow_scoring = (not scoring_negated) and (has_quota or has_scoring_cmd)
    allow_commit = (not commit_negated) and (has_commit_cmd or allow_scoring)

    max_submits = 0
    if allow_scoring:
        counts = []
        for m in COUNT_EXTRACT_RE.finditer(text):
            for g in m.groups():
                if g:
                    v = _parse_int_token(g)
                    if v is not None and v > 0:
                        counts.append(v)
        max_submits = max(1, min(10, counts[0])) if counts else 1

    max_commits = 0
    if allow_commit:
        c_counts = []
        for m in COMMIT_COUNT_EXTRACT_RE.finditer(text):
            for g in m.groups():
                if g:
                    v = _parse_int_token(g)
                    if v is not None and v > 0:
                        c_counts.append(v)
        if c_counts:
            max_commits = max(1, min(20, c_counts[0]))
        elif max_submits > 0:
            max_commits = max(max_submits * 2, 4)
        else:
            max_commits = 1

    return {
        "allow_commit": allow_commit,
        "allow_scoring": allow_scoring,
        "max_submits": max_submits,
        "max_commits": max_commits,
    }


def _prompt_fingerprint(last_user_input: str, conversation_id: str) -> str:
    raw = f"{conversation_id}::{last_user_input.strip()}".encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:24]


def _load_consumed_prompts(comp_dir: pathlib.Path) -> set[str]:
    p = comp_dir / "state" / "submit_lease_prompts.json"
    if not p.exists():
        return set()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return set(data.get("consumed_hashes") or [])
    except Exception:
        return set()


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _record_consumed_prompt(comp_dir: pathlib.Path, phash: str) -> None:
    p = comp_dir / "state" / "submit_lease_prompts.json"
    hashes = sorted(_load_consumed_prompts(comp_dir) | {phash})[-64:]
    _atomic_write_json(p, {"consumed_hashes": hashes})


def _load_active_lease(comp_dir: pathlib.Path) -> Optional[Dict[str, Any]]:
    p = comp_dir / "state" / "submit_lease.json"
    if not p.exists():
        return None
    try:
        lease = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not lease.get("active"):
        return None
    exp_raw = lease.get("expires_at_utc")
    if exp_raw:
        try:
            exp_dt = datetime.datetime.fromisoformat(str(exp_raw))
            if exp_dt.tzinfo is None:
                exp_dt = exp_dt.replace(tzinfo=datetime.timezone.utc)
            if datetime.datetime.now(datetime.timezone.utc) >= exp_dt:
                lease["active"] = False
                lease["status"] = "EXPIRED"
                _atomic_write_json(p, lease)
                return None
        except Exception:
            return None
    return lease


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


def _save_lease(comp_dir: pathlib.Path, lease: Dict[str, Any]) -> None:
    _atomic_write_json(comp_dir / "state" / "submit_lease.json", lease)


def _extract_kernel_slug_from_cmd(cmd: str, cwd: str, comp_dir: Optional[pathlib.Path]) -> str:
    m = re.search(r"--kernel-slug(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|(\S+))", cmd)
    if m:
        return str(m.group(1) or m.group(2) or m.group(3) or "")
    # Try -p <dir> or --kernel-dir <dir> -> read kernel-metadata.json['id']
    m_dir = re.search(r"(?:-p|--kernel-dir)(?:=|\s+)(?:\"([^\"]+)\"|'([^']+)'|(\S+))", cmd)
    kdir = None
    if m_dir:
        raw = m_dir.group(1) or m_dir.group(2) or m_dir.group(3)
        p = pathlib.Path(os.path.expanduser(raw))
        if not p.is_absolute() and cwd:
            p = pathlib.Path(cwd) / p
        kdir = p
    elif comp_dir is not None:
        kdir = comp_dir / "submission_kernel"
    if kdir and (kdir / "kernel-metadata.json").exists():
        try:
            return str(json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8")).get("id") or "")
        except Exception:
            pass
    return ""


def _settle_awaiting_commits_live(lease: Dict[str, Any]) -> None:
    """Optionally settle awaiting async `kaggle kernels push` entries via fast 4s `kaggle kernels status` check."""
    if os.environ.get("AGY2CDX_NO_LIVE_KAGGLE") == "1":
        return
    awaiting = list(lease.get("awaiting_commits") or [])
    if not awaiting:
        return
    still_waiting = []
    hist = list(lease.get("history") or [])
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    for item in awaiting:
        slug = str(item.get("kernel_slug") or "").strip()
        if not slug:
            still_waiting.append(item)
            continue
        try:
            r = subprocess.run(["kaggle", "kernels", "status", slug], capture_output=True, text=True, timeout=4)
            txt = (r.stdout or "") + "\n" + (r.stderr or "")
        except Exception:
            still_waiting.append(item)
            continue
        if re.search(r'has status "complete"|status.*complete', txt, flags=re.IGNORECASE):
            lease["commits_finished"] = int(lease.get("commits_finished", lease.get("commits_used", 0))) + 1
            lease["commits_used"] = lease["commits_finished"]
            hist.append({"timestamp_utc": now_iso, "action": "KERNEL_COMMIT_ASYNC", "outcome": "COMMIT_COMPLETE_CONSUMED", "kernel_slug": slug})
        elif re.search(r'has status "(?:error|cancel)|status.*(?:error|cancel)', txt, flags=re.IGNORECASE):
            hist.append({"timestamp_utc": now_iso, "action": "KERNEL_COMMIT_ASYNC", "outcome": "FAILED_NOT_CONSUMED", "kernel_slug": slug})
        else:
            still_waiting.append(item)
    lease["awaiting_commits"] = still_waiting
    lease["history"] = hist[-60:]


def _classify_external_action(cmd: str) -> Optional[Tuple[str, str]]:
    """Return ('LEASE_GRANT'|'DATASET_UPLOAD'|'KERNEL_COMMIT_SYNC'|'KERNEL_COMMIT_ASYNC'|'SCORING_SUBMIT', pattern) or None."""
    if re.search(LEASE_GRANT_PATTERN, cmd, flags=re.IGNORECASE):
        return ("LEASE_GRANT", LEASE_GRANT_PATTERN)
    # submit_kaggle.sh --commit-only counts as kernel commit (sync if --wait, else async); does NOT burn scoring quota
    if re.search(r"\bsubmit_kaggle\.sh\b", cmd, flags=re.IGNORECASE) and "--commit-only" in cmd:
        if "--wait" in cmd:
            return ("KERNEL_COMMIT_SYNC", r"\bsubmit_kaggle\.sh\b.*--commit-only.*--wait")
        return ("KERNEL_COMMIT_ASYNC", r"\bsubmit_kaggle\.sh\b.*--commit-only")
    for pat in SCORING_SUBMIT_PATTERNS:
        if re.search(pat, cmd, flags=re.IGNORECASE):
            return ("SCORING_SUBMIT", pat)
    for pat in KERNEL_COMMIT_PATTERNS:
        if re.search(pat, cmd, flags=re.IGNORECASE):
            return ("KERNEL_COMMIT_ASYNC", pat)
    for pat in DATASET_UPLOAD_PATTERNS:
        if re.search(pat, cmd, flags=re.IGNORECASE):
            return ("DATASET_UPLOAD", pat)
    return None


def _try_authorize_via_lease(
    action_kind: str,
    cmd: str,
    cwd: str,
    workspace_paths: list[str],
    last_user_input: str,
    conversation_id: str,
    tool_call_id: str = "",
) -> Optional[Dict[str, Any]]:
    """Return {'decision': 'allow', ...} if covered by an active lease or fresh explicit user authorization; else None."""
    comp_dir = find_comp_dir_for_binding(cmd, cwd, workspace_paths)
    if comp_dir is None:
        return None

    is_dry_run = "--dry-run" in cmd

    # Special handling: submit_lease.py --grant
    if action_kind == "LEASE_GRANT":
        auth = parse_user_submit_authorization(last_user_input)
        phash = _prompt_fingerprint(last_user_input, conversation_id) if last_user_input.strip() else ""
        if not phash or phash in _load_consumed_prompts(comp_dir):
            return None
        commit_only_req = "--commit-only" in cmd
        m_sub = re.search(r"--max-submits(?:=|\s+)(\d+)", cmd)
        m_com = re.search(r"--max-commits(?:=|\s+)(\d+)", cmd)
        req_submits = 0 if commit_only_req else (int(m_sub.group(1)) if m_sub else 1)
        req_commits = int(m_com.group(1)) if m_com else 0
        if commit_only_req:
            if auth["allow_commit"] and (req_commits == 0 or req_commits <= max(auth["max_commits"], 1)):
                _record_consumed_prompt(comp_dir, phash)
                return {"decision": "allow", "reason": "AGY2CDX SUBMIT LEASE: Auto-approved commit-only lease from explicit user prompt."}
            return None
        if auth["allow_scoring"] and req_submits <= auth["max_submits"]:
            _record_consumed_prompt(comp_dir, phash)
            return {
                "decision": "allow",
                "reason": f"AGY2CDX SUBMIT LEASE: Auto-approved {req_submits}-submit lease from explicit user prompt.",
            }
        return None

    # 1. Check existing active, non-expired lease (and settle any awaiting async kernel commits via live Kaggle check)
    lease = _load_active_lease(comp_dir)
    if lease is not None and action_kind in ("KERNEL_COMMIT_SYNC", "KERNEL_COMMIT_ASYNC"):
        _settle_awaiting_commits_live(lease)
        # Re-check exhaustion after live settlement
        sub_fin_chk = int(lease.get("submits_finished", lease.get("submits_used", 0)))
        com_fin_chk = int(lease.get("commits_finished", lease.get("commits_used", 0)))
        rem_sub_chk = max(0, int(lease.get("max_submits", 0)) - sub_fin_chk) if lease.get("allow_scoring") else 0
        rem_com_chk = max(0, int(lease.get("max_commits", 0)) - com_fin_chk) if lease.get("allow_commit") else 0
        if (not lease.get("allow_scoring") or rem_sub_chk == 0) and (not lease.get("allow_commit") or rem_com_chk == 0):
            lease["active"] = False
            lease["status"] = "EXHAUSTED"
        _save_lease(comp_dir, lease)

    def _lease_can_cover(ls: Optional[Dict[str, Any]]) -> bool:
        if not ls or not ls.get("active"):
            return False
        in_fl = ls.get("in_flight") or {}
        if action_kind == "DATASET_UPLOAD":
            return bool(ls.get("allow_commit"))
        if action_kind in ("KERNEL_COMMIT_SYNC", "KERNEL_COMMIT_ASYNC"):
            com_fin = int(ls.get("commits_finished", ls.get("commits_used", 0)))
            max_com = int(ls.get("max_commits", 0))
            attempts = int(ls.get("commit_attempts", 0))
            max_attempts = int(ls.get("max_commit_attempts", max(max_com * 10, 30)))
            # Only FINISHED commits consume quota; failed commits can be fixed and re-pushed freely (up to anti-spam fuse)!
            return bool(ls.get("allow_commit")) and com_fin < max_com and attempts < max_attempts
        if action_kind == "SCORING_SUBMIT":
            sub_fin = int(ls.get("submits_finished", ls.get("submits_used", 0)))
            in_fl_sub = sum(1 for v in in_fl.values() if v.get("kind") == "SCORING_SUBMIT")
            return bool(ls.get("allow_scoring")) and (sub_fin + in_fl_sub) < int(ls.get("max_submits", 0))
        return False

    # 2. If no active covering lease yet, check if host-verified lastUserInput is a FRESH explicit user authorization
    if not _lease_can_cover(lease) and last_user_input.strip():
        phash = _prompt_fingerprint(last_user_input, conversation_id)
        if phash not in _load_consumed_prompts(comp_dir):
            auth = parse_user_submit_authorization(last_user_input)
            can_mint = (
                (action_kind in ("KERNEL_COMMIT_SYNC", "KERNEL_COMMIT_ASYNC", "DATASET_UPLOAD") and auth["allow_commit"])
                or (action_kind == "SCORING_SUBMIT" and auth["allow_scoring"])
            )
            if can_mint:
                now = datetime.datetime.now(datetime.timezone.utc)
                expires_bj = next_beijing_8am(now)
                expires_utc = expires_bj.astimezone(datetime.timezone.utc)
                ttl_h = round((expires_utc - now).total_seconds() / 3600.0, 3)
                max_sub = int(auth["max_submits"]) if auth["allow_scoring"] else 0
                max_com = int(auth["max_commits"]) if auth["allow_commit"] else 0
                lease = {
                    "active": True,
                    "status": "ACTIVE",
                    "granted_by": "host_verified_user_prompt",
                    "granted_at_utc": now.isoformat(),
                    "expires_at_utc": expires_utc.isoformat(),
                    "expires_at_beijing": expires_bj.isoformat(),
                    "expiry_policy": "next_beijing_08_00",
                    "ttl_hours": ttl_h,
                    "consumption_policy": "finished_only",
                    "allow_commit": bool(auth["allow_commit"]),
                    "allow_scoring": bool(auth["allow_scoring"]),
                    "max_submits": max_sub,
                    "submits_finished": 0,
                    "submits_used": 0,
                    "max_commits": max_com,
                    "commits_finished": 0,
                    "commits_used": 0,
                    "commit_attempts": 0,
                    "max_commit_attempts": max(max_com * 10, 30),
                    "uploads_finished": 0,
                    "in_flight": {},
                    "awaiting_commits": [],
                    "note": last_user_input.strip()[:160],
                    "history": [],
                }
                _save_lease(comp_dir, lease)
                _record_consumed_prompt(comp_dir, phash)

    if not _lease_can_cover(lease) or lease is None:
        return None

    # 3. Record reservation in `in_flight` (settled by PostToolUse ONLY on success; failures refund 100%!)
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    if not is_dry_run:
        in_fl = dict(lease.get("in_flight") or {})
        res_id = tool_call_id or f"call_{now_iso}_{len(in_fl)}"
        kslug = _extract_kernel_slug_from_cmd(cmd, cwd, comp_dir) if action_kind in ("KERNEL_COMMIT_SYNC", "KERNEL_COMMIT_ASYNC", "SCORING_SUBMIT") else ""
        if action_kind in ("KERNEL_COMMIT_SYNC", "KERNEL_COMMIT_ASYNC"):
            lease["commit_attempts"] = int(lease.get("commit_attempts", 0)) + 1
        in_fl[res_id] = {
            "kind": action_kind,
            "started_at_utc": now_iso,
            "kernel_slug": kslug,
            "also_waited_commit": (action_kind == "SCORING_SUBMIT" and "--wait-and-score" in cmd),
            "cmd": cmd[:180],
        }
        lease["in_flight"] = in_fl
        _save_lease(comp_dir, lease)

    sub_fin = int(lease.get("submits_finished", lease.get("submits_used", 0)))
    com_fin = int(lease.get("commits_finished", lease.get("commits_used", 0)))
    exp_bj_str = str(lease.get("expires_at_beijing") or lease.get("expires_at_utc") or "")
    return {
        "decision": "allow",
        "reason": (
            f"AGY2CDX SUBMIT LEASE ({action_kind}): Allowed under active user-authorized lease "
            f"(finished_only policy: scoring finished={sub_fin}/{lease.get('max_submits', 0)}, "
            f"commits finished={com_fin}/{lease.get('max_commits', 0)}, "
            f"attempts={lease.get('commit_attempts', 0)}; expires={exp_bj_str})."
        ),
    }


def check_run_command(
    args: Dict[str, Any],
    cwd: str,
    workspace_paths: list[str],
    last_user_input: str = "",
    conversation_id: str = "",
    tool_call_id: str = "",
) -> Optional[Dict[str, Any]]:
    cmd = args.get("CommandLine") or args.get("commandLine") or ""
    if not cmd:
        return None

    # 1. External submission / kernel commit / dataset upload / lease grant guard
    classified = _classify_external_action(cmd)
    if classified is not None:
        action_kind, pat = classified
        allowed = _try_authorize_via_lease(action_kind, cmd, cwd, workspace_paths, last_user_input, conversation_id, tool_call_id)
        if allowed is not None:
            return allowed
        return {
            "decision": "force_ask",
            "reason": (
                f"AGY2CDX SUBMIT GUARD ({action_kind}): External Kaggle submission, kernel commit, dataset upload, "
                f"or lease grant detected (matched `{pat}`). No active user-authorized submission lease with remaining "
                "quota covers this action — explicit user approval is mandatory."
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

    # 5. Tunnel Protection / Anti-TCP-HoL-Blocking Guard (prevents choking remote AGY on AutoDL)
    # Can be explicitly bypassed only via AGY2CDX_ALLOW_UNLIMITED_DL=1 when on an isolated data-plane network.
    if "AGY2CDX_ALLOW_UNLIMITED_DL=1" not in cmd:
        hol_reason = check_tunnel_saturation(cmd)
        if hol_reason is not None:
            return {
                "decision": "deny",
                "reason": hol_reason,
            }

    return None


DATA_PLANE_ISOLATED_RE = re.compile(
    r"(?:\bsafe_download\.sh\b|\benv\s+[^\n;|&]*-u\s+(?:http_proxy|https_proxy|ALL_PROXY)\b"
    r"|\b(?:http_proxy|https_proxy|ALL_PROXY)=\s*(?:\"\"|''|\s)"
    r"|--noproxy\b|--no-proxy\b|\bAGY2CDX_DATA_PROXY=|\bAGY2CDX_ALLOW_UNLIMITED_DL=1\b)",
    flags=re.IGNORECASE,
)

# Never neuter installed kaggle-download-accelerator scripts (they handle chunked/resumable pulls cleanly).
KACCELERATOR_SCRIPT_RE = re.compile(
    r"\b(?:parallel_range_download\.sh|fetch_kernel_output_version\.py|fetch_kaggle_file\.py|kaggle_signed_url\.py)\b",
    flags=re.IGNORECASE,
)


def check_tunnel_saturation(cmd: str) -> Optional[str]:
    """Block ONLY extreme shared-tunnel multi-stream storms; never throttle isolated data planes or KAccelerator!"""
    # 1. If data plane is explicitly isolated from AGY's control tunnel (or using safe_download.sh / KAccelerator),
    # allow FULL speed without artificial throttling!
    if DATA_PLANE_ISOLATED_RE.search(cmd) or KACCELERATOR_SCRIPT_RE.search(cmd):
        return None

    # 2. Rust hf_transfer on a shared tunnel opens unbounded parallel TCP streams that freeze remote AGY
    if re.search(r"\bHF_HUB_ENABLE_HF_TRANSFER\s*=\s*(?:1|true)\b", cmd, flags=re.IGNORECASE):
        return (
            "AGY2CDX TUNNEL GUARD: `HF_HUB_ENABLE_HF_TRANSFER=1` on the shared tunnel opens unbounded parallel TCP "
            "streams that freeze remote AGY (TCP HoL blocking). Either isolate data traffic (`env -u http_proxy -u https_proxy -u ALL_PROXY` "
            "or `safe_download.sh --bypass-proxy`) to run full speed, or set `HF_HUB_ENABLE_HF_TRANSFER=0`."
        )

    # 3. Extreme unthrottled aria2c (-x/-s >= 12 or -j >= 5 without a rate limit) on the shared tunnel.
    # Moderate aria2c (e.g. -x 8 -s 8 --max-overall-download-limit=40M) is allowed freely!
    if re.search(r"\baria2c\b", cmd):
        extreme_conn = re.search(
            r"(?:^|\s)(?:-x\s*(?:1[2-9]|[2-9]\d+)|-s\s*(?:1[2-9]|[2-9]\d+)|-j\s*(?:[5-9]|[1-9]\d+)"
            r"|--max-connection-per-server(?:=|\s+)(?:1[2-9]|[2-9]\d+)"
            r"|--split(?:=|\s+)(?:1[2-9]|[2-9]\d+)"
            r"|--max-concurrent-downloads(?:=|\s+)(?:[5-9]|[1-9]\d+))\b",
            cmd,
        )
        has_rate_limit = bool(re.search(r"--max-(?:overall-)?download-limit(?:=|\s+)\S+", cmd))
        if extreme_conn and not has_rate_limit:
            return (
                "AGY2CDX TUNNEL GUARD: Extreme unthrottled `aria2c` (`-x/-s >= 12` or `-j >= 5` with no rate cap) "
                "on the shared tunnel risks TCP HoL blocking. Either bypass the shared proxy (`env -u http_proxy -u https_proxy -u ALL_PROXY` "
                "or `safe_download.sh --bypass-proxy`) for full speed, OR add `--max-overall-download-limit=40M -x 8 -s 8 -j 2`."
            )

    # 4. Extreme parallel crawler / scraper storm (-P >= 6 or -j >= 6)
    if re.search(r"\b(?:xargs[^\n;|&]*-P\s*(?:[6-9]|[1-9]\d+)|parallel[^\n;|&]*-j\s*(?:[6-9]|[1-9]\d+))", cmd):
        if re.search(r"\b(?:curl|wget|aria2c|kaggle|kernel_read|kernel_ingest|fetch_kernel|huggingface-cli|hf_hub)\b", cmd, flags=re.IGNORECASE):
            return (
                "AGY2CDX TUNNEL GUARD: Extreme parallel download/crawler storm (`-P >= 6` / `-j >= 6`) can choke "
                "AGY's shared tunnel. Cap concurrency to `-P 2..4` with brief pacing (or isolate proxy via `env -u http_proxy ...`)."
            )

    # 5. Multiple concurrent background bulk downloads launched simultaneously in one command (`dl1 & dl2 &`)
    bg_dl_hits = re.findall(
        r"\b(?:curl|wget|aria2c|huggingface-cli\s+download|kaggle\s+(?:competitions|datasets)\s+download)\b[^\n;&]*&(?![&>])",
        cmd,
        flags=re.IGNORECASE,
    )
    if len(bg_dl_hits) >= 2:
        return (
            "AGY2CDX TUNNEL GUARD: Launching multiple concurrent background downloads (`& ... &`) stacks TCP streams "
            "and saturates shared tunnel buffers. Run bulk downloads sequentially (max 1 at a time) or via `safe_download.sh`."
        )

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
        _atomic_write_json(comp_dir / "state" / "loop_owner.json", {"owner_conversation_id": conversation_id})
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
    tool_call_id = str(tool_call.get("id") or "").strip()
    args = tool_call.get("args") or {}
    cwd = str(payload.get("cwd") or "")
    workspace_paths = [str(p) for p in (payload.get("workspacePaths") or [])]
    conversation_id = str(payload.get("conversationId") or "").strip()
    last_user_input = str(payload.get("lastUserInput") or "")

    decision: Optional[Dict[str, Any]] = None
    if tool_name in ("write_file", "edit_file"):
        decision = check_file_tool(tool_name, args)
    elif tool_name == "run_command":
        decision = check_run_command(args, cwd, workspace_paths, last_user_input, conversation_id, tool_call_id)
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

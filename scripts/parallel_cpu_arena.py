#!/usr/bin/env python3
"""Lightweight Async CPU-Only Multi-Worker Arena Contender Incubator (parallel_cpu_arena.py).

Inspired by `local-autoresearch` (`runner/parallel.py` + `docs/eight-worker-results.md`),
tailored safely for `agy2cdx`:
  - Runs 2-3 concurrent CPU-only workers (strictly clamped to `1 <= workers <= 3`;
    NEVER touches GPU — enforces `CUDA_VISIBLE_DEVICES=""`) to incubate lightweight
    post-processing / calibration / blending / surgical contenders for the `3x -> x` Arena.
  - Shared-Incumbent Asynchronous Wave Dispatch: whenever any worker slot opens, the
    next queued task reads the LATEST global `state/loop_state.json['best_exp_id']`
    as its `--parent-exp` so later tasks automatically build on any breakthrough found
    by earlier-finishing workers!
  - Atomic Ledger Locking: when `--gate-after` is enabled, each finished worker acquires
    a portable atomic `mkdir` lock (`state/.ledger.lock.d`) before invoking `gate_exp.py`,
    guaranteeing zero race conditions on `experiments.jsonl` and `loop_state.json`.
  - Clean Log Redirection: every worker redirects full stdout/stderr into
    `logs/<exp_id>_parallel_worker.log` (never floods context).

Zero third-party dependencies (Python stdlib only).

Usage:
  1) Preview clamped worker plan & shared incumbent:
     python3 scripts/parallel_cpu_arena.py --comp-dir DIR --specs s1.md,s2.md,s3.md --workers 2 --dry-run
  2) Incubate 3 CPU contenders concurrently (2 workers) and auto-gate each into the ledger:
     python3 scripts/parallel_cpu_arena.py --comp-dir DIR --spec-dir tasks/cpu_wave \
         --workers 2 --gate-after --simplification-for-simplify-angle
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import json
import os
import pathlib
import shlex
import subprocess
import sys
import time
from typing import Any, Dict, Iterator, List, Optional

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402

SOFT_ANGLES = ("refine", "reframe", "simplify", "question_assumption")


@contextlib.contextmanager
def atomic_ledger_lock(comp_dir: pathlib.Path, timeout_sec: float = 120.0, stale_sec: float = 300.0) -> Iterator[None]:
    """Portable cross-platform (macOS + Linux) mutex using atomic mkdir."""
    lock_dir = comp_dir / "state" / ".ledger.lock.d"
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_sec
    acquired = False
    while time.monotonic() < deadline:
        try:
            os.mkdir(lock_dir)
            acquired = True
            break
        except FileExistsError:
            try:
                age = time.time() - lock_dir.stat().st_mtime
                if age > stale_sec:
                    os.rmdir(lock_dir)
                    continue
            except OSError:
                pass
            time.sleep(0.05)
    if not acquired:
        raise TimeoutError(f"Could not acquire atomic ledger lock {lock_dir} within {timeout_sec}s")
    try:
        yield
    finally:
        try:
            os.rmdir(lock_dir)
        except OSError:
            pass


def read_current_best(comp_dir: pathlib.Path) -> Dict[str, Any]:
    sp = comp_dir / "state" / "loop_state.json"
    if not sp.exists():
        return {"best_exp_id": "", "best_cv": None}
    try:
        st = cio.load_json(sp)
        return {
            "best_exp_id": str(st.get("best_exp_id") or st.get("anchor_exp_id") or ""),
            "best_cv": st.get("best_cv"),
        }
    except Exception:
        return {"best_exp_id": "", "best_cv": None}


def discover_specs(specs_csv: str, spec_dir: str) -> List[pathlib.Path]:
    paths: List[pathlib.Path] = []
    if specs_csv.strip():
        for raw in specs_csv.split(","):
            s = raw.strip()
            if s:
                paths.append(pathlib.Path(s).resolve())
    if spec_dir.strip():
        sd = pathlib.Path(spec_dir).resolve()
        if sd.exists() and sd.is_dir():
            for p in sorted(sd.glob("*.md")):
                rp = p.resolve()
                if rp not in paths:
                    paths.append(rp)
    return paths


def run_worker_task(task: Dict[str, Any], comp_dir: pathlib.Path, cmd_template: str, timeout_sec: int) -> Dict[str, Any]:
    exp_id = task["exp_id"]
    exp_dir = comp_dir / "experiments" / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    log_dir = comp_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{exp_id}_parallel_worker.log"

    fmt_vars = {
        "comp_dir": str(comp_dir),
        "exp_id": exp_id,
        "spec": str(task["spec_path"]),
        "parent_exp": str(task["parent_exp"]),
        "exp_dir": str(exp_dir),
        "timeout": str(timeout_sec),
        "worker_idx": str(task["worker_idx"]),
        "action_tag": str(task["action_tag"]),
        "angle": str(task["exploration_angle"]),
    }
    cmd = cmd_template.format(**fmt_vars)

    env = dict(os.environ)
    # Hard CPU-only isolation: never collide with any GPU training or Colab job
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "2")
    env["OPENBLAS_NUM_THREADS"] = env.get("OPENBLAS_NUM_THREADS", "2")
    env["AGY2CDX_PARALLEL_PARENT_EXP"] = str(task["parent_exp"])
    env["AGY2CDX_PARALLEL_ANGLE"] = str(task["exploration_angle"])

    t0 = time.monotonic()
    rc = 1
    err_msg = ""
    try:
        with log_path.open("w", encoding="utf-8") as log_fh:
            p = subprocess.run(
                cmd,
                shell=True,
                cwd=str(comp_dir),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
            )
            rc = int(p.returncode)
    except subprocess.TimeoutExpired:
        rc = 124
        err_msg = f"TIMEOUT after {timeout_sec}s"
    except Exception as exc:
        rc = 1
        err_msg = str(exc)

    elapsed = round(time.monotonic() - t0, 3)
    return {
        **task,
        "cmd": cmd,
        "returncode": rc,
        "worker_ok": rc == 0,
        "elapsed_sec": elapsed,
        "log_file": str(log_path),
        "error": err_msg or None,
    }


def gate_worker_result(
    comp_dir: pathlib.Path,
    res: Dict[str, Any],
    simplification_for_simplify_angle: bool,
) -> Dict[str, Any]:
    exp_id = res["exp_id"]
    exp_dir = comp_dir / "experiments" / exp_id

    oof_p = next((p for p in (exp_dir / "oof_pred.npy", exp_dir / "oof_pred.csv") if p.exists()), None)
    test_p = next((p for p in (exp_dir / "test_pred.npy", exp_dir / "test_pred.csv") if p.exists()), None)
    if oof_p is None or test_p is None:
        return {"gated": False, "verdict": "MISSING_ARTIFACTS", "error": "Missing oof_pred or test_pred in experiment dir"}

    cmd = [
        sys.executable, str(SCRIPT_DIR / "gate_exp.py"),
        "--comp-dir", str(comp_dir),
        "--exp-id", exp_id,
        "--oof", str(oof_p),
        "--test", str(test_p),
        "--parent-exp", str(res["parent_exp"]),
        "--action-tag", str(res["action_tag"]),
        "--hypothesis", f"[{res['exploration_angle']}] parallel CPU contender from {pathlib.Path(res['spec_path']).name}",
    ]

    p_pred = exp_dir / "parity_val_pred.npy"
    p_idx = exp_dir / "parity_val_indices.npy"
    if p_pred.exists() and p_idx.exists():
        cmd += ["--parity-pred", str(p_pred), "--parity-idx", str(p_idx)]

    for script_name in ("run.py", "postprocess.py", "train.py"):
        cand_sp = exp_dir / script_name
        if cand_sp.exists():
            cmd += ["--script-path", str(cand_sp)]
            break

    if simplification_for_simplify_angle and res.get("exploration_angle") == "simplify":
        cmd.append("--simplification-mode")

    with atomic_ledger_lock(comp_dir):
        p = subprocess.run(cmd, capture_output=True, text=True)
        out_txt = (p.stdout or "").strip()
        try:
            parsed = json.loads(out_txt) if out_txt.startswith("{") else {"raw": out_txt or p.stderr[-400:]}
        except Exception:
            parsed = {"raw": out_txt[-400:] or p.stderr[-400:]}
        return {
            "gated": p.returncode == 0,
            "gate_rc": int(p.returncode),
            "verdict": parsed.get("final_verdict") or ("GATE_ERROR" if p.returncode != 0 else "UNKNOWN"),
            "overall_cv": parsed.get("overall_cv"),
            "delta_vs_best": parsed.get("delta_vs_best"),
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lightweight async CPU-only multi-worker Arena contender incubator (clamped 1..3 workers, shared best incumbent)"
    )
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--specs", default="", help="Comma-separated Task Spec paths")
    parser.add_argument("--spec-dir", default="", help="Optional directory containing *.md Task Specs")
    parser.add_argument("--exp-ids", default="", help="Optional comma-separated exp_ids (1-to-1 with specs)")
    parser.add_argument("--action-tags", default="", help="Optional comma-separated action_tags (default: postprocess)")
    parser.add_argument("--exploration-angles", default="", help="Optional comma-separated angles (refine/reframe/simplify/question_assumption)")
    parser.add_argument("--workers", type=int, default=2, help="Concurrent CPU workers (strictly clamped to 1..3, default 2)")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-worker timeout in seconds (default 1800)")
    parser.add_argument(
        "--worker-cmd-template",
        default="",
        help="Optional custom shell command template; defaults to dispatch_codex.sh with shared {parent_exp}",
    )
    parser.add_argument("--gate-after", action="store_true", help="Automatically run gate_exp.py under atomic ledger lock as each worker finishes")
    parser.add_argument(
        "--simplification-for-simplify-angle",
        action="store_true",
        help="When --gate-after is set, pass --simplification-mode for tasks tagged exploration_angle=simplify",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print clamped plan without executing workers")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    specs = discover_specs(args.specs, args.spec_dir)
    if not specs:
        print("ERROR: Provide at least one task spec via --specs or --spec-dir.", file=sys.stderr)
        return 1
    for sp in specs:
        if not sp.exists():
            print(f"ERROR: Task spec not found: {sp}", file=sys.stderr)
            return 1

    # Strict safety cap: never exceed 3 concurrent CPU workers (prevents CPU/RAM/network starvation)
    requested_workers = int(args.workers)
    effective_workers = max(1, min(3, requested_workers))

    raw_ids = [x.strip() for x in args.exp_ids.split(",") if x.strip()] if args.exp_ids.strip() else []
    raw_tags = [x.strip() for x in args.action_tags.split(",") if x.strip()] if args.action_tags.strip() else []
    raw_angles = [x.strip() for x in args.exploration_angles.split(",") if x.strip()] if args.exploration_angles.strip() else []

    default_tpl = (
        f"bash {shlex.quote(str(REPO_ROOT / 'scripts' / 'dispatch_codex.sh'))} "
        '--comp-dir "{comp_dir}" --exp-id "{exp_id}" --task-spec "{spec}" '
        '--parent-exp "{parent_exp}" --timeout "{timeout}"'
    )
    cmd_template = args.worker_cmd_template.strip() or default_tpl

    queue: List[Dict[str, Any]] = []
    for i, sp in enumerate(specs):
        eid = raw_ids[i] if i < len(raw_ids) else f"exp_cpu_{i + 1:02d}_{sp.stem[:24]}"
        tag = raw_tags[i] if i < len(raw_tags) else (raw_tags[-1] if raw_tags else "postprocess")
        ang = raw_angles[i] if i < len(raw_angles) else SOFT_ANGLES[i % len(SOFT_ANGLES)]
        queue.append({
            "queue_idx": i + 1,
            "worker_idx": (i % effective_workers) + 1,
            "exp_id": eid,
            "spec_path": str(sp),
            "action_tag": tag,
            "exploration_angle": ang,
        })

    initial_best = read_current_best(comp_dir)
    started_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report_path = comp_dir / "state" / "parallel_cpu_arena_report.json"

    if args.dry_run:
        plan = {
            "timestamp_utc": started_iso,
            "dry_run": True,
            "cpu_only_enforced": True,
            "requested_workers": requested_workers,
            "effective_workers": effective_workers,
            "clamped": effective_workers != requested_workers,
            "initial_best_exp_id": initial_best["best_exp_id"],
            "initial_best_cv": initial_best["best_cv"],
            "gate_after": bool(args.gate_after),
            "tasks": queue,
        }
        cio.save_json(report_path, plan)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    results: List[Dict[str, Any]] = []
    pending = list(queue)
    active: Dict[concurrent.futures.Future, Dict[str, Any]] = {}

    def flush_progress() -> None:
        cur_best = read_current_best(comp_dir)
        snapshot = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "started_at_utc": started_iso,
            "dry_run": False,
            "cpu_only_enforced": True,
            "requested_workers": requested_workers,
            "effective_workers": effective_workers,
            "clamped": effective_workers != requested_workers,
            "initial_best_exp_id": initial_best["best_exp_id"],
            "initial_best_cv": initial_best["best_cv"],
            "final_best_exp_id": cur_best["best_exp_id"],
            "final_best_cv": cur_best["best_cv"],
            "n_total_tasks": len(queue),
            "n_completed": len(results),
            "n_succeeded": sum(1 for r in results if r.get("worker_ok")),
            "results": results,
        }
        cio.save_json(report_path, snapshot)

    with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as pool:
        while pending or active:
            while pending and len(active) < effective_workers:
                task = pending.pop(0)
                with atomic_ledger_lock(comp_dir):
                    cur_best = read_current_best(comp_dir)
                task["parent_exp"] = cur_best["best_exp_id"]
                task["parent_cv_at_launch"] = cur_best["best_cv"]
                fut = pool.submit(run_worker_task, task, comp_dir, cmd_template, int(args.timeout))
                active[fut] = task

            if not active:
                break

            done, _ = concurrent.futures.wait(list(active.keys()), return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                active.pop(fut, None)
                res = fut.result()
                if args.gate_after and res.get("worker_ok"):
                    res["gate"] = gate_worker_result(
                        comp_dir,
                        res,
                        simplification_for_simplify_angle=bool(args.simplification_for_simplify_angle),
                    )
                results.append(res)
                flush_progress()

    final_report = cio.load_json(report_path)
    print(json.dumps(final_report, indent=2, ensure_ascii=False))
    all_ok = all(r.get("worker_ok") for r in results)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

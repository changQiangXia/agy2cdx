#!/usr/bin/env python3
"""Thin Unified Experiment Gatekeeper (gate_exp.py).

Grounded in HMA (arXiv:2610.13494): Keep invariants strict while making the daily
agent interface ultra-thin. One single command executes the full experiment gate chain:
  1. Qualitative Scope Guard (`diff_budget_guard.py`, if `--base-file` & `--cand-file` given)
  2. Artifact, Parity & Distribution Gate (`verify_exp.py`)
  3. Deterministic Evaluator, Non-Degradation, Qualitative Ruler & Genealogy (`evaluate.py`)
  4. Automatic Context-Reset Handoff Snapshot every `k=5` experiments (`handoff_snapshot.py`)

Underlying fine-grained scripts remain untouched and directly callable whenever needed.

Usage:
  python3 scripts/gate_exp.py --comp-dir DIR --exp-id ID \
      --oof PATH --test PATH \
      [--parity-pred PATH --parity-idx PATH | --skip-parity-for-anchor] \
      [--base-file PATH --cand-file PATH --scope-mode postprocess] \
      [--hypothesis "..."] [--action-tag postprocess] [--parent-exp ID] \
      [--is-anchor] [--has-tunable-params] [--surgical-mode] [--delicate-regime] \
      [--touched-pipeline] [--base-test PATH] [--submission-csv PATH]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def run_step(cmd: list[str]) -> tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified 1-command experiment gate (scope + verify + evaluate + k=5 handoff)")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", default="")
    parser.add_argument("--oof", default="")
    parser.add_argument("--test", default="")
    parser.add_argument("--check-ast-only", action="store_true", help="Pre-execution AST structural duplicate check only (zero compute waste!)")
    parser.add_argument("--script-path", default="", help="Optional experiment Python script for AST dedup & source_sha256 binding")
    parser.add_argument("--parity-pred", default="")
    parser.add_argument("--parity-idx", default="")
    parser.add_argument("--skip-parity-for-anchor", action="store_true")
    parser.add_argument("--base-test", default="")
    parser.add_argument("--submission-csv", default="")
    parser.add_argument("--base-file", default="")
    parser.add_argument("--cand-file", default="")
    parser.add_argument("--scope-mode", default="postprocess")
    parser.add_argument("--hypothesis", default="")
    parser.add_argument("--action-tag", default="")
    parser.add_argument("--parent-exp", default="")
    parser.add_argument("--is-anchor", action="store_true")
    parser.add_argument("--has-tunable-params", action="store_true")
    parser.add_argument("--surgical-mode", action="store_true")
    parser.add_argument("--delicate-regime", action="store_true")
    parser.add_argument("--simplification-mode", action="store_true")
    parser.add_argument("--touched-pipeline", action="store_true")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()

    # Optional pre-execution AST structural deduplication (local-autoresearch pattern)
    if args.check_ast_only:
        if not args.script_path:
            print("ERROR: --check-ast-only requires --script-path", file=sys.stderr)
            return 1
        sp = pathlib.Path(args.script_path).resolve()
        ast_h = cio.structural_hash_file(sp)
        dup = cio.find_duplicate_ast_hash(comp_dir, ast_h, exclude_exp_id=args.exp_id) if ast_h else None
        out_ast = {
            "script_path": str(sp),
            "structural_ast_hash": ast_h,
            "is_duplicate": dup is not None,
            "duplicate_of_exp_id": dup,
        }
        print(json.dumps(out_ast, indent=2, ensure_ascii=False))
        return 2 if dup is not None else 0

    if not args.exp_id or not args.oof or not args.test:
        print("ERROR: --exp-id, --oof, and --test are required unless --check-ast-only is used.", file=sys.stderr)
        return 1

    summary = {"exp_id": args.exp_id, "steps": {}}

    # Step 1: Optional Qualitative Scope & Silent-Refactor Guard
    if args.base_file and args.cand_file:
        rc, out, err = run_step([
            sys.executable, str(SCRIPT_DIR / "diff_budget_guard.py"),
            "--comp-dir", str(comp_dir), "--exp-id", args.exp_id,
            "--base-file", args.base_file, "--cand-file", args.cand_file,
            "--mode", args.scope_mode,
        ])
        summary["steps"]["scope_guard"] = {"rc": rc, "output": json.loads(out) if out.strip().startswith("{") else (out or err)}

    # Step 2: Deterministic Sanity, Parity & Distribution Gate
    v_cmd = [
        sys.executable, str(SCRIPT_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", args.exp_id,
        "--oof", args.oof, "--test", args.test,
    ]
    if args.parity_pred and args.parity_idx:
        v_cmd += ["--parity-pred", args.parity_pred, "--parity-idx", args.parity_idx]
    if args.skip_parity_for_anchor or args.is_anchor:
        v_cmd.append("--skip-parity-for-anchor")
    if args.base_test:
        v_cmd += ["--base-test", args.base_test]
    if args.submission_csv:
        v_cmd += ["--submission-csv", args.submission_csv]

    rc_v, out_v, err_v = run_step(v_cmd)
    summary["steps"]["verify"] = {"rc": rc_v, "output": json.loads(out_v) if out_v.strip().startswith("{") else (out_v or err_v)}
    if rc_v != 0:
        summary["final_verdict"] = "VERIFY_FAIL"
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return rc_v

    # Step 3: Deterministic Evaluation & Ledger Write
    e_cmd = [
        sys.executable, str(SCRIPT_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", args.exp_id,
        "--oof", args.oof, "--hypothesis", args.hypothesis,
    ]
    if args.action_tag:
        e_cmd += ["--change-type", args.action_tag]
    if args.parent_exp:
        e_cmd += ["--parent-exp", args.parent_exp]
    if args.is_anchor:
        e_cmd.append("--is-anchor")
    if args.has_tunable_params:
        e_cmd.append("--has-tunable-params")
    if args.surgical_mode:
        e_cmd.append("--surgical-mode")
    if args.delicate_regime:
        e_cmd.append("--delicate-regime")
    if args.simplification_mode:
        e_cmd.append("--simplification-mode")
    if args.script_path:
        e_cmd += ["--script-path", args.script_path]
    if args.touched_pipeline:
        e_cmd.append("--touched-pipeline")

    rc_e, out_e, err_e = run_step(e_cmd)
    ev_obj = json.loads(out_e) if out_e.strip().startswith("{") else {"raw": out_e or err_e}
    summary["steps"]["evaluate"] = {"rc": rc_e, "output": ev_obj}
    if rc_e != 0:
        summary["final_verdict"] = "EVAL_ERROR"
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return rc_e

    summary["final_verdict"] = ev_obj.get("verdict")
    summary["overall_cv"] = ev_obj.get("overall_cv")
    summary["delta_vs_best"] = ev_obj.get("delta_vs_best")
    summary["mono_loop_advisory"] = ev_obj.get("mono_loop_advisory")

    # Step 4: Auto-refresh Context-Reset Handoff Snapshot every k=5 experiments
    state = cio.load_json(comp_dir / "state" / "loop_state.json")
    exp_cnt = int(state.get("experiments_run", 0))
    if exp_cnt > 0 and exp_cnt % 5 == 0:
        rc_h, out_h, _ = run_step([
            sys.executable, str(SCRIPT_DIR / "handoff_snapshot.py"),
            "--comp-dir", str(comp_dir), "--write-handoff",
        ])
        summary["handoff_snapshot_refreshed"] = (rc_h == 0)
        summary["context_reset_hint"] = (
            f"已完成 {exp_cnt} 轮实验，已自动刷新 state/handoff_snapshot.md；若会话已偏长，建议 /compact 或开新会话续跑以防长程退化。"
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

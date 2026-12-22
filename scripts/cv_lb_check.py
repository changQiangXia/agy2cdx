#!/usr/bin/env python3
"""CV-LB Calibration Anchor Tracker & CV_BROKEN Circuit Breaker.

Usage:
  Record a real Public LB score returned after a user-approved submission:
    python3 scripts/cv_lb_check.py --comp-dir DIR --record-lb --exp-id exp_001 --lb 0.8421 [--note "..."]
  Check current CV-LB alignment status:
    python3 scripts/cv_lb_check.py --comp-dir DIR --check
  Clear CV_BROKEN flag ONLY after root cause is diagnosed & fixed:
    python3 scripts/cv_lb_check.py --comp-dir DIR --clear-cv-broken --reason "Fixed test scaler mismatch"
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402
import lb_ruler as lbr  # noqa: E402


def analyze_alignment(anchors: List[Dict[str, Any]], higher_is_better: bool, tol: float = 1e-5) -> Dict[str, Any]:
    scored = [a for a in anchors if a.get("public_lb") is not None and a.get("local_cv") is not None]
    if len(scored) < 2:
        return {
            "n_scored_anchors": len(scored),
            "cv_broken": False,
            "status": "INSUFFICIENT_ANCHORS" if len(scored) == 0 else "SINGLE_ANCHOR_OK",
            "divergences": [],
        }

    divergences = []
    # Check sequential pairs and compare latest against best prior CV anchor
    for i in range(1, len(scored)):
        prev = scored[i - 1]
        cur = scored[i]
        cv_d = cio.signed_delta(float(cur["local_cv"]), float(prev["local_cv"]), higher_is_better)
        lb_d = cio.signed_delta(float(cur["public_lb"]), float(prev["public_lb"]), higher_is_better)
        if cv_d > tol and lb_d < -tol:
            divergences.append({
                "from_exp": prev["exp_id"],
                "to_exp": cur["exp_id"],
                "cv_delta": cv_d,
                "lb_delta": lb_d,
                "cv_lb_gap_cur": float(cur["public_lb"]) - float(cur["local_cv"]),
            })

    cv_broken = len(divergences) > 0
    return {
        "n_scored_anchors": len(scored),
        "cv_broken": cv_broken,
        "status": "CV_BROKEN" if cv_broken else "ALIGNED",
        "divergences": divergences,
        "latest_anchor": scored[-1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CV-LB anchor tracker and divergence breaker")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--record-lb", action="store_true")
    parser.add_argument("--exp-id", default="")
    parser.add_argument("--lb", type=float, default=None)
    parser.add_argument("--local-cv", type=float, default=None)
    parser.add_argument("--change-type", default="", help="Optional qualitative tag e.g. postprocess / ensemble / surgical / feature")
    parser.add_argument("--note", default="")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--clear-cv-broken", action="store_true")
    parser.add_argument("--reason", default="")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    state_path = comp_dir / "state" / "loop_state.json"
    anchors_path = comp_dir / "registry" / "lb_anchors.jsonl"
    state = cio.load_json(state_path)
    anchors = cio.read_jsonl(anchors_path)
    higher_is_better = bool(cfg.get("higher_is_better", False))

    if args.clear_cv_broken:
        if not args.reason.strip():
            print("ERROR: --clear-cv-broken requires --reason explaining diagnosis.", file=sys.stderr)
            return 1
        state["cv_broken"] = False
        if state.get("circuit_breaker_status") == "CV_BROKEN":
            state["circuit_breaker_status"] = "NONE"
        state["cv_broken_resolution"] = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "reason": args.reason.strip(),
        }
        state["report_rendered_for_latest_state"] = False
        cio.save_json(state_path, state)
        print(json.dumps({"cleared": True, "reason": args.reason.strip()}, indent=2))
        return 0

    if args.record_lb:
        if not args.exp_id or args.lb is None:
            print("ERROR: --record-lb requires --exp-id and --lb", file=sys.stderr)
            return 1
        local_cv = args.local_cv
        if local_cv is None:
            eval_path = comp_dir / "experiments" / args.exp_id / "eval_report.json"
            if eval_path.exists():
                local_cv = float(cio.load_json(eval_path)["overall_cv"])
            else:
                print(f"ERROR: Could not find local_cv for {args.exp_id}; pass --local-cv explicitly.", file=sys.stderr)
                return 1

        entry = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "exp_id": args.exp_id,
            "local_cv": float(local_cv),
            "public_lb": float(args.lb),
            "change_type": args.change_type or "未分类",
            "note": args.note,
            "status": "SCORED",
        }
        cio.append_jsonl(anchors_path, entry)
        anchors.append(entry)

    result = analyze_alignment(anchors, higher_is_better)
    if result["cv_broken"]:
        state["cv_broken"] = True
        state["circuit_breaker_status"] = "CV_BROKEN"
        state["report_rendered_for_latest_state"] = False
        cio.save_json(state_path, state)

    # Auto-refresh Qualitative Online Probe Ruler whenever enough user-approved LB probes exist
    if args.record_lb and not result["cv_broken"]:
        ruler_res = lbr.calibrate(comp_dir)
        result["lb_ruler_calibration"] = {
            "status": ruler_res.get("status"),
            "n_probes": ruler_res.get("n_probes"),
            "alignment_grade": ruler_res.get("alignment_grade"),
            "watch_folds": ruler_res.get("watch_folds"),
            "qualitative_guidance": ruler_res.get("qualitative_guidance"),
        }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["cv_broken"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

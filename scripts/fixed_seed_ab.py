#!/usr/bin/env python3
"""End-to-End Full-Pipeline Fixed-Seed A/B Verifier (fixed_seed_ab.py).

Before selecting/committing final submission candidates, whenever compute permits,
runs BOTH Baseline (A) and Candidate (B) end-to-end through their complete pipelines
under the EXACT SAME locked random seed (`--seed 42`, PYTHONHASHSEED, deterministic
CUBLAS env), then verifies on Search OOF (keeping the 10% Lockbox 100% sealed!):

  1. Full end-to-end execution success & finite valid OOF/Test outputs for A and B.
  2. Optional parity check: End-to-End B reproduces standalone modular B's OOF/Test
     within `--parity-atol` (catches packaging/integration/RNG drift!).
  3. Strict paired statistical & non-degradation verdict of End-to-End B vs A:
     - delta_b_vs_a > min_abs_gain
     - fold_win_ratio >= min_fold_ratio (respecting delicate_regime)
     - paired bootstrap CI > 0 and p_non_improve <= max_bootstrap_p_degrade
     - worst-fold non-degradation, 5-quantile slice guard, optional domain-slice guard
     - optional qualitative LB ruler watch_folds / watch_slices check
  4. Runtime comparison (`elapsed_b_sec / elapsed_a_sec`) to flag unexpected slowdowns.
  5. Honest `--skip-unavailable --skip-reason "..."` mode when compute genuinely
     cannot re-run full end-to-end training locally (surfaced transparently in Chinese
     on render_report.py; never silently faked as PASS).

Zero third-party dependencies beyond Python stdlib + NumPy.

Usage:
  Live end-to-end execution:
    python3 scripts/fixed_seed_ab.py --comp-dir DIR --exp-id ID --seed 42 \
        --cmd-a "python3 run_baseline_e2e.py" --a-oof PATH --a-test PATH \
        --cmd-b "python3 run_candidate_e2e.py" --b-oof PATH --b-test PATH \
        [--expected-b-oof PATH --expected-b-test PATH]
  Score pre-executed fixed-seed A/B artifacts (e.g. synced from Colab Ultra):
    python3 scripts/fixed_seed_ab.py --comp-dir DIR --exp-id ID --seed 42 \
        --a-oof PATH --a-test PATH --b-oof PATH --b-test PATH
  Honest skip when local/Colab compute cannot run full end-to-end A/B:
    python3 scripts/fixed_seed_ab.py --comp-dir DIR --exp-id ID \
        --skip-unavailable --skip-reason "AutoDL 无卡且重跑全量训练超预算，已改用完整推理+后处理压测"
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402
import lb_ruler as lbr  # noqa: E402


def run_e2e_cmd(cmd: str, cwd: pathlib.Path, seed: int, timeout_sec: int) -> Dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(seed)
    env["AGY2CDX_FIXED_SEED"] = str(seed)
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["TOKENIZERS_PARALLELISM"] = "false"
    t0 = time.monotonic()
    try:
        p = subprocess.run(
            cmd,
            shell=True,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = round(time.monotonic() - t0, 3)
        return {
            "ok": p.returncode == 0,
            "returncode": p.returncode,
            "elapsed_sec": elapsed,
            "stdout_tail": p.stdout[-600:],
            "stderr_tail": p.stderr[-600:],
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "returncode": 124,
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "stdout_tail": "",
            "stderr_tail": f"TIMEOUT after {timeout_sec}s",
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run/verify full end-to-end fixed-seed A/B comparison before selecting commit candidates"
    )
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--seed", type=int, default=42, help="Shared fixed random seed for both A and B (default 42)")
    parser.add_argument("--cmd-a", default="", help="Optional shell command to run full end-to-end Baseline A")
    parser.add_argument("--cmd-b", default="", help="Optional shell command to run full end-to-end Candidate B")
    parser.add_argument("--a-oof", default="", help="Path to End-to-End Baseline A OOF predictions (.npy/.csv)")
    parser.add_argument("--a-test", default="", help="Path to End-to-End Baseline A Test predictions (.npy/.csv)")
    parser.add_argument("--b-oof", default="", help="Path to End-to-End Candidate B OOF predictions (.npy/.csv)")
    parser.add_argument("--b-test", default="", help="Path to End-to-End Candidate B Test predictions (.npy/.csv)")
    parser.add_argument("--expected-b-oof", default="", help="Optional modular Candidate B OOF path to verify E2E parity")
    parser.add_argument("--expected-b-test", default="", help="Optional modular Candidate B Test path to verify E2E parity")
    parser.add_argument("--script-b", default="", help="Optional Candidate B script path to bind & verify source_sha256 against eval_report.json")
    parser.add_argument("--parity-atol", type=float, default=0.0, help="Override E2E-vs-modular parity tolerance (default 1e-4)")
    parser.add_argument("--timeout", type=int, default=7200, help="Per-command timeout in seconds (default 7200)")
    parser.add_argument("--skip-unavailable", action="store_true", help="Record honest skip when full E2E compute is genuinely unavailable")
    parser.add_argument("--skip-reason", default="", help="Required plain-language reason when using --skip-unavailable")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    state_path = comp_dir / "state" / "loop_state.json"
    state = cio.load_json(state_path)
    ab_cfg = cfg.get("fixed_seed_ab", {})

    exp_dir = comp_dir / "experiments" / args.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_path = exp_dir / "fixed_seed_ab_report.json"
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    if args.skip_unavailable:
        if not args.skip_reason.strip():
            print("ERROR: --skip-unavailable requires a non-empty --skip-reason.", file=sys.stderr)
            return 1
        report = {
            "timestamp_utc": now_iso,
            "exp_id": args.exp_id,
            "status": "SKIPPED_CONDITION_UNAVAILABLE",
            "passed": True,
            "skipped": True,
            "skip_reason": args.skip_reason.strip(),
            "seed": args.seed,
        }
        cio.save_json(out_path, report)
        state["fixed_seed_ab"] = {
            "exp_id": args.exp_id,
            "status": report["status"],
            "passed": True,
            "skipped": True,
            "skip_reason": report["skip_reason"],
        }
        state["report_rendered_for_latest_state"] = False
        cio.save_json(state_path, state)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if not args.a_oof or not args.b_oof:
        print("ERROR: --a-oof and --b-oof are required unless --skip-unavailable is specified.", file=sys.stderr)
        return 1

    seed = int(args.seed if args.seed is not None else ab_cfg.get("seed", 42))
    parity_atol = float(args.parity_atol) if args.parity_atol > 0 else float(ab_cfg.get("parity_atol", 1e-4))
    max_rt_ratio = float(ab_cfg.get("max_runtime_ratio_vs_a", 2.0))

    exec_info: Dict[str, Any] = {"executed_live": bool(args.cmd_a or args.cmd_b), "seed": seed}
    failures: List[str] = []
    advisories: List[str] = []

    # Optional source_sha256 integrity binding (local-autoresearch final_protocol pattern)
    source_binding: Dict[str, Any] = {"checked": False, "ok": True}
    ev_p = exp_dir / "eval_report.json"
    ev_expected_sha = None
    ev_script_str = None
    if ev_p.exists():
        ev_d = cio.load_json(ev_p)
        ev_expected_sha = ev_d.get("source_sha256")
        ev_script_str = ev_d.get("source_script_path")
    target_script_b = pathlib.Path(args.script_b).resolve() if args.script_b else (pathlib.Path(ev_script_str) if ev_script_str else None)
    if target_script_b is not None:
        source_binding["checked"] = True
        source_binding["script_path"] = str(target_script_b)
        if not target_script_b.exists():
            source_binding["ok"] = False
            failures.append(f"MISSING_SOURCE_SCRIPT ({target_script_b})")
        else:
            actual_sha = cio.sha256_file(target_script_b)
            source_binding["actual_sha256"] = actual_sha
            source_binding["expected_sha256"] = ev_expected_sha
            if ev_expected_sha and actual_sha != ev_expected_sha:
                source_binding["ok"] = False
                failures.append(f"SOURCE_SHA256_MISMATCH (expected={ev_expected_sha[:12]}, actual={actual_sha[:12]})")

    if args.cmd_a:
        res_a = run_e2e_cmd(args.cmd_a, comp_dir, seed, args.timeout)
        exec_info["run_a"] = res_a
        if not res_a["ok"]:
            failures.append(f"E2E_CMD_A_FAILED (rc={res_a['returncode']})")
    if args.cmd_b:
        res_b = run_e2e_cmd(args.cmd_b, comp_dir, seed, args.timeout)
        exec_info["run_b"] = res_b
        if not res_b["ok"]:
            failures.append(f"E2E_CMD_B_FAILED (rc={res_b['returncode']})")

    if args.cmd_a and args.cmd_b and exec_info.get("run_a", {}).get("ok") and exec_info.get("run_b", {}).get("ok"):
        ea = max(float(exec_info["run_a"]["elapsed_sec"]), 1e-3)
        eb = float(exec_info["run_b"]["elapsed_sec"])
        ratio = round(eb / ea, 3)
        exec_info["b_to_a_runtime_ratio"] = ratio
        if ratio > max_rt_ratio:
            advisories.append(
                f"端到端耗时提醒：候选 B（{eb}s）比基线 A（{ea}s）慢了 {ratio} 倍（超过 {max_rt_ratio}x），请注意线上超时余量。"
            )

    a_oof_p = pathlib.Path(args.a_oof).resolve()
    b_oof_p = pathlib.Path(args.b_oof).resolve()
    if not a_oof_p.exists():
        failures.append(f"MISSING_A_OOF ({a_oof_p})")
    if not b_oof_p.exists():
        failures.append(f"MISSING_B_OOF ({b_oof_p})")

    if failures:
        report = {
            "timestamp_utc": now_iso,
            "exp_id": args.exp_id,
            "status": "FAIL",
            "passed": False,
            "skipped": False,
            "seed": seed,
            "execution": exec_info,
            "failures": failures,
            "advisories": advisories,
        }
        cio.save_json(out_path, report)
        state["fixed_seed_ab"] = {"exp_id": args.exp_id, "status": "FAIL", "passed": False, "failures": failures}
        state["report_rendered_for_latest_state"] = False
        cio.save_json(state_path, state)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1

    # Load ground truth (Search OOF ONLY — Lockbox remains 100% sealed!)
    metric_mod = cio.load_locked_metric(comp_dir)
    higher_is_better = bool(getattr(metric_mod, "HIGHER_IS_BETTER", cfg.get("higher_is_better", False)))
    eval_mode = getattr(metric_mod, "EVAL_MODE", cfg.get("eval_mode", "overall_oof"))

    y_true, folds, _ = cio.load_folds(comp_dir, cfg)
    lockbox = cio.load_lockbox(comp_dir, len(y_true))
    search_idx = np.asarray(lockbox["search_indices"], dtype=np.int64)
    y_s = y_true[search_idx]
    f_s = folds[search_idx]
    domain_slices_all = cio.load_domain_slices(comp_dir, cfg)
    domain_slices_s = {k: v[search_idx] for k, v in domain_slices_all.items()}

    a_oof = cio.load_array(a_oof_p)
    b_oof = cio.load_array(b_oof_p)
    if len(a_oof) != len(y_true) or len(b_oof) != len(y_true):
        failures.append(f"OOF_LENGTH_MISMATCH (len_a={len(a_oof)}, len_b={len(b_oof)}, expected={len(y_true)})")
    if not np.all(np.isfinite(a_oof)):
        failures.append("A_OOF_HAS_NAN_OR_INF")
    if not np.all(np.isfinite(b_oof)):
        failures.append("B_OOF_HAS_NAN_OR_INF")

    # Optional test prediction sanity & parity
    test_info: Dict[str, Any] = {}
    if args.a_test and args.b_test:
        at_p = pathlib.Path(args.a_test).resolve()
        bt_p = pathlib.Path(args.b_test).resolve()
        if not at_p.exists() or not bt_p.exists():
            failures.append("MISSING_E2E_TEST_PRED")
        else:
            a_test = cio.load_array(at_p)
            b_test = cio.load_array(bt_p)
            if len(a_test) != len(b_test) or len(b_test) == 0:
                failures.append(f"TEST_LENGTH_MISMATCH (len_a={len(a_test)}, len_b={len(b_test)})")
            elif not (np.all(np.isfinite(a_test)) and np.all(np.isfinite(b_test))):
                failures.append("TEST_PRED_HAS_NAN_OR_INF")
            else:
                ks_b = cio.ks_2samp_stat(b_oof[search_idx], b_test)
                test_info = {
                    "n_test": int(len(b_test)),
                    "mean_abs_diff_b_vs_a": round(float(np.mean(np.abs(b_test - a_test))), 6),
                    "b_oof_vs_test_ks": round(ks_b, 6),
                }
                if ks_b > float(cfg.get("sanity", {}).get("ks_shift_fail_threshold", 0.25)):
                    failures.append(f"E2E_TEST_DISTRIBUTION_SHIFT (ks={ks_b:.4f})")

    # Optional End-to-End vs Modular Candidate B Parity Check
    parity_info: Dict[str, Any] = {"checked": False, "ok": True, "atol": parity_atol}
    if not failures and args.expected_b_oof:
        exp_oof_p = pathlib.Path(args.expected_b_oof).resolve()
        if not exp_oof_p.exists():
            failures.append(f"MISSING_EXPECTED_B_OOF ({exp_oof_p})")
            parity_info = {"checked": True, "ok": False, "error": "MISSING_EXPECTED_B_OOF"}
        else:
            exp_oof = cio.load_array(exp_oof_p)
            oof_diff = float(np.max(np.abs(b_oof - exp_oof))) if len(exp_oof) == len(b_oof) else float("inf")
            parity_info["checked"] = True
            parity_info["oof_max_abs_diff"] = round(oof_diff, 8)
            if oof_diff > parity_atol:
                parity_info["ok"] = False
                failures.append(f"E2E_OOF_PARITY_DRIFT (max_abs_diff={oof_diff:.6g} > {parity_atol})")
    if not failures and args.expected_b_test and args.b_test:
        exp_test_p = pathlib.Path(args.expected_b_test).resolve()
        if exp_test_p.exists() and pathlib.Path(args.b_test).exists():
            exp_test = cio.load_array(exp_test_p)
            b_test_arr = cio.load_array(pathlib.Path(args.b_test))
            t_diff = float(np.max(np.abs(b_test_arr - exp_test))) if len(exp_test) == len(b_test_arr) else float("inf")
            parity_info["checked"] = True
            parity_info["test_max_abs_diff"] = round(t_diff, 8)
            if t_diff > parity_atol:
                parity_info["ok"] = False
                failures.append(f"E2E_TEST_PARITY_DRIFT (max_abs_diff={t_diff:.6g} > {parity_atol})")

    # Strict paired comparison on Search OOF
    metrics_block: Dict[str, Any] = {}
    if not failures:
        a_s = a_oof[search_idx]
        b_s = b_oof[search_idx]
        score_a, folds_a = cio.eval_with_mode(metric_mod, y_s, a_s, f_s, eval_mode)
        score_b, folds_b = cio.eval_with_mode(metric_mod, y_s, b_s, f_s, eval_mode)
        delta = cio.signed_delta(score_b, score_a, higher_is_better)

        fold_deltas = {fk: cio.signed_delta(folds_b[fk], folds_a[fk], higher_is_better) for fk in sorted(folds_a.keys())}
        fold_wins = sum(1 for d in fold_deltas.values() if d > 0.0)
        n_folds = len(fold_deltas)
        fold_win_ratio = fold_wins / float(max(1, n_folds))
        worst_fold_delta = min(fold_deltas.values()) if fold_deltas else 0.0

        val_cfg = cfg.get("validation", {})
        nd_cfg = cfg.get("non_degradation", {})
        dr_cfg = cfg.get("delicate_regime", {})
        plat_cfg = cfg.get("plateau", {})
        delicate_on = bool(dr_cfg.get("enabled", False))

        min_abs_gain = float(dr_cfg.get("min_abs_gain", 1e-7) if delicate_on else plat_cfg.get("min_abs_gain", 1e-6))
        min_fold_ratio = float(dr_cfg.get("min_fold_improve_ratio", 0.80) if delicate_on else val_cfg.get("min_fold_improve_ratio", 0.60))
        max_wf_rel = float(dr_cfg.get("max_worst_fold_rel_drop", 0.0005) if delicate_on else nd_cfg.get("max_worst_fold_rel_drop", 0.002))
        max_wf_ratio = float(nd_cfg.get("max_worst_fold_to_gain_ratio", 0.50))
        max_p_deg = float(nd_cfg.get("max_bootstrap_p_degrade", 0.025))

        boot = cio.paired_bootstrap_ci(
            y_s, b_s, a_s,
            metric_fn=metric_mod.compute_metric,
            higher_is_better=higher_is_better,
            n_resamples=int(val_cfg.get("bootstrap_resamples", 1000)),
            alpha=float(val_cfg.get("bootstrap_alpha", 0.05)),
            n_looks=1,
            seed=seed,
        )
        slice_chk = cio.slice_non_degradation(
            y_s, a_s, b_s,
            metric_fn=metric_mod.compute_metric,
            higher_is_better=higher_is_better,
            n_slices=int(nd_cfg.get("n_quantile_slices", 5)),
            max_slice_rel_drop=float(nd_cfg.get("max_slice_rel_drop", 0.015)),
            max_degraded_slices_ratio=float(nd_cfg.get("max_degraded_slices_ratio", 0.40)),
        )
        dom_chk = cio.domain_slice_metrics_and_check(
            y_s, a_s, b_s,
            domain_slices=domain_slices_s,
            metric_fn=metric_mod.compute_metric,
            higher_is_better=higher_is_better,
            max_slice_rel_drop=float(nd_cfg.get("max_slice_rel_drop", 0.015)),
        )

        # Optional qualitative LB ruler watch_folds / watch_slices check
        ruler_eval: Dict[str, Any] = {"active": False, "passed": True, "failures": [], "advisories": []}
        ruler_p = comp_dir / "state" / "lb_ruler.json"
        if ruler_p.exists():
            rs = cio.load_json(ruler_p)
            ruler_eval = lbr.evaluate_against_qualitative_ruler(
                ruler_state=rs,
                fold_deltas_vs_best=fold_deltas,
                domain_slice_deltas=dom_chk.get("deltas") if dom_chk.get("enabled") else None,
                enforce_watch_fold=bool(cfg.get("lb_ruler", {}).get("enforce_watch_fold_non_degradation", True)),
            )

        if delta <= min_abs_gain:
            failures.append(f"E2E_AB_NO_GAIN (delta_b_vs_a={delta:.6g} <= {min_abs_gain})")
        if fold_win_ratio < min_fold_ratio:
            failures.append(f"E2E_AB_FOLD_WIN_LOW ({fold_wins}/{n_folds}={fold_win_ratio:.2f} < {min_fold_ratio})")
        if not boot["significant_gain"]:
            failures.append(f"E2E_AB_BOOTSTRAP_NOT_SIG (ci_low={boot['ci_low']:.6g} <= 0)")
        if boot["p_non_improve"] > max_p_deg:
            failures.append(f"DOWNSIDE_RISK_TOO_HIGH (p_degrade={boot['p_non_improve']:.4f} > {max_p_deg})")
        if nd_cfg.get("enforce_worst_fold_guard", True) and worst_fold_delta < 0.0:
            allowed_drop = min(max_wf_rel * max(abs(score_a), 1e-6), max_wf_ratio * max(delta, 0.0)) if delta > 0 else 0.0
            if worst_fold_delta < -allowed_drop - 1e-12:
                failures.append(f"WORST_FOLD_DEGRADATION (worst_fold_delta={worst_fold_delta:.6g})")
        if nd_cfg.get("enforce_slice_guard", True) and slice_chk.get("evaluated") and not slice_chk.get("passed"):
            failures.append(f"SLICE_DEGRADATION (worst_rel_drop={slice_chk.get('worst_slice_rel_drop')})")
        if dom_chk.get("enabled") and not dom_chk.get("passed"):
            bad_d = [x["slice"] for x in dom_chk.get("severe_drops", [])]
            failures.append(f"DOMAIN_SLICE_DEGRADATION ({', '.join(bad_d)})")
        if ruler_eval.get("active") and not ruler_eval.get("passed"):
            failures.extend(ruler_eval.get("failures") or [])

        metrics_block = {
            "score_a": round(score_a, 6),
            "score_b": round(score_b, 6),
            "delta_b_vs_a": round(delta, 6),
            "fold_wins": fold_wins,
            "n_folds": n_folds,
            "fold_win_ratio": round(fold_win_ratio, 4),
            "worst_fold_delta": round(worst_fold_delta, 6),
            "fold_deltas": {k: round(v, 6) for k, v in fold_deltas.items()},
            "bootstrap": boot,
            "slice_check": slice_chk,
            "domain_slice_check": dom_chk,
            "lb_ruler": ruler_eval,
        }

    passed = len(failures) == 0
    report = {
        "timestamp_utc": now_iso,
        "exp_id": args.exp_id,
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "skipped": False,
        "seed": seed,
        "execution": exec_info,
        "source_binding": source_binding,
        "parity_vs_modular": parity_info,
        "test_sanity": test_info,
        "metrics": metrics_block,
        "failures": failures,
        "advisories": advisories,
    }
    cio.save_json(out_path, report)

    state["fixed_seed_ab"] = {
        "exp_id": args.exp_id,
        "status": report["status"],
        "passed": passed,
        "skipped": False,
        "seed": seed,
        "delta_b_vs_a": metrics_block.get("delta_b_vs_a"),
        "failures": failures,
    }
    state["report_rendered_for_latest_state"] = False
    cio.save_json(state_path, state)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

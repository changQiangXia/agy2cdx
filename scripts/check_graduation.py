#!/usr/bin/env python3
"""Six-Gate Graduation Verifier, Single-Use Lockbox Opener & Honest Circuit Breaker.

Verifies ALL 6 mandatory Graduation Gate checks:
  1. anchor_backbone_verified: Anchor baseline logged + locked/.sealed intact
  2. verified_improvement_over_anchor: best_exp != anchor, Nested OOF gain > 0, Bootstrap CI > 0, fold win >= 60%
  3. plateau_and_loo_verified: Plateau passed (if parametric) + LOO ablation clean (or single atomic step)
  4. sanity_and_parity_verified: verify_report.json PASS (parity < 1e-5, distribution OK, zero lockbox leak)
  5. final_redteam_audit_passed: Codex final_graduation audit verdict == AUDIT_PASS & high_severity == 0
  6. lockbox_and_cv_lb_aligned: cv_broken == false AND (if N >= 5000) one-time 10% Lockbox gain > 0

Also enforces honest budget circuit breakers (`NO_VERIFIED_IMPROVEMENT`) so AGY never
fakes a graduation or spins forever burning compute.

Usage:
  Check status (and optionally open Lockbox once when checks 1-5 are green):
    python3 scripts/check_graduation.py --comp-dir DIR [--loo-json PATH | --single-step] \
        [--final-audit-json PATH] [--open-lockbox] [--evaluate-breaker]
  Update pivot / supplement counters cleanly:
    python3 scripts/check_graduation.py --comp-dir DIR --record-pivot
    python3 scripts/check_graduation.py --comp-dir DIR --record-supplement
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402
import manifest_lock as mlock  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 6-Gate Graduation, open Lockbox once, or evaluate budget breaker")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--loo-json", default="")
    parser.add_argument("--single-step", action="store_true", help="Allow skipping LOO when candidate is a single atomic step")
    parser.add_argument("--final-audit-json", default="")
    parser.add_argument("--runtime-report-json", default="", help="Optional path to runtime_budget_report.json")
    parser.add_argument("--require-runtime-budget", action="store_true", help="Force runtime timeout gate even in classic_csv mode")
    parser.add_argument("--require-fixed-seed-ab", action="store_true", help="Require full end-to-end fixed-seed A/B report (or honest unavailable skip) before graduation")
    parser.add_argument("--open-lockbox", action="store_true")
    parser.add_argument("--evaluate-breaker", action="store_true")
    parser.add_argument("--record-pivot", action="store_true")
    parser.add_argument("--record-supplement", action="store_true")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    state_path = comp_dir / "state" / "loop_state.json"
    state = cio.load_json(state_path)

    if args.record_pivot:
        state["pivot_cycles_used"] = int(state.get("pivot_cycles_used", 0)) + 1
        state["consecutive_no_gain"] = 0
        state["report_rendered_for_latest_state"] = False
        cio.save_json(state_path, state)
        print(json.dumps({"pivot_cycles_used": state["pivot_cycles_used"]}, indent=2))
        return 0

    if args.record_supplement:
        state["supplement_train_runs_used"] = int(state.get("supplement_train_runs_used", 0)) + 1
        state["report_rendered_for_latest_state"] = False
        cio.save_json(state_path, state)
        print(json.dumps({"supplement_train_runs_used": state["supplement_train_runs_used"]}, indent=2))
        return 0

    val_cfg = cfg.get("validation", {})
    budget_cfg = cfg.get("budget", {})
    min_fold_ratio = float(val_cfg.get("min_fold_improve_ratio", 0.60))

    anchor_id = state.get("anchor_exp_id")
    best_id = state.get("best_exp_id")

    checks: Dict[str, Dict[str, Any]] = {}
    missing: List[str] = []

    # Check 1: Anchor & Sealed locked/
    seal_ok, seal_mismatches = cio.verify_locked_seal(comp_dir)
    c1_ok = bool(anchor_id and seal_ok)
    checks["anchor_backbone_verified"] = {
        "ok": c1_ok,
        "anchor_exp_id": anchor_id,
        "locked_seal_ok": seal_ok,
        "mismatches": seal_mismatches,
    }
    if not c1_ok:
        missing.append("anchor_backbone_verified")

    # Load best experiment artifacts if available
    best_eval = None
    best_verify = None
    if best_id:
        ep = comp_dir / "experiments" / best_id / "eval_report.json"
        vp = comp_dir / "experiments" / best_id / "verify_report.json"
        if ep.exists():
            best_eval = cio.load_json(ep)
        if vp.exists():
            best_verify = cio.load_json(vp)

    # Check 2: Verified improvement over anchor (Nested OOF + Bootstrap CI > 0 + fold majority)
    # Supports VERIFIED_SIMPLIFY (Karpathy simplicity win): directly verifies net significant gain over anchor on Search OOF!
    c2_ok = False
    c2_vs_anchor_boot = None
    c2_vs_anchor_fold_ratio = None
    if best_id and anchor_id and best_id != anchor_id and best_eval is not None:
        if best_eval.get("verdict") == "VERIFIED_SIMPLIFY":
            d_anc = float(best_eval.get("delta_vs_anchor", 0.0))
            if d_anc > 0.0 and state.get("best_oof_path") and state.get("anchor_oof_path"):
                y_chk, f_chk, _ = cio.load_folds(comp_dir, cfg)
                lb_chk = cio.load_lockbox(comp_dir, len(y_chk))
                s_idx = np.asarray(lb_chk["search_indices"], dtype=np.int64)
                m_mod = cio.load_locked_metric(comp_dir)
                hib = bool(getattr(m_mod, "HIGHER_IS_BETTER", cfg.get("higher_is_better", False)))
                em = str(getattr(m_mod, "EVAL_MODE", cfg.get("eval_mode", "overall_oof")))
                b_oof_s = cio.load_array(pathlib.Path(state["best_oof_path"]))[s_idx]
                a_oof_s = cio.load_array(pathlib.Path(state["anchor_oof_path"]))[s_idx]
                _, b_fs = cio.eval_with_mode(m_mod, y_chk[s_idx], b_oof_s, f_chk[s_idx], eval_mode=em)
                _, a_fs = cio.eval_with_mode(m_mod, y_chk[s_idx], a_oof_s, f_chk[s_idx], eval_mode=em)
                fw_a = sum(1 for fk in b_fs if cio.signed_delta(b_fs[fk], a_fs[fk], hib) > 0.0)
                c2_vs_anchor_fold_ratio = round(fw_a / float(max(1, len(b_fs))), 4)
                c2_vs_anchor_boot = cio.paired_bootstrap_ci(
                    y_chk[s_idx], b_oof_s, a_oof_s,
                    metric_fn=m_mod.compute_metric,
                    higher_is_better=hib,
                    n_resamples=int(val_cfg.get("bootstrap_resamples", 1000)),
                    alpha=float(val_cfg.get("bootstrap_alpha", 0.05)),
                    n_looks=1,
                    seed=42,
                )
                c2_ok = bool(c2_vs_anchor_boot["significant_gain"] and c2_vs_anchor_fold_ratio >= min_fold_ratio)
        else:
            c2_ok = bool(
                best_eval.get("verdict") in ("VERIFIED_BEST", "VERIFIED_KEEP")
                and float(best_eval.get("delta_vs_anchor", 0.0)) > 0.0
                and bool((best_eval.get("bootstrap") or {}).get("significant_gain", False))
                and float(best_eval.get("fold_win_ratio", 0.0)) >= min_fold_ratio
            )
    checks["verified_improvement_over_anchor"] = {
        "ok": c2_ok,
        "best_exp_id": best_id,
        "anchor_exp_id": anchor_id,
        "verdict": best_eval.get("verdict") if best_eval else None,
        "delta_vs_anchor": best_eval.get("delta_vs_anchor") if best_eval else None,
        "bootstrap_significant": (
            c2_vs_anchor_boot["significant_gain"] if c2_vs_anchor_boot is not None
            else ((best_eval.get("bootstrap") or {}).get("significant_gain") if best_eval else None)
        ),
        "fold_win_ratio": (
            c2_vs_anchor_fold_ratio if c2_vs_anchor_fold_ratio is not None
            else (best_eval.get("fold_win_ratio") if best_eval else None)
        ),
    }
    if not c2_ok:
        missing.append("verified_improvement_over_anchor")

    # Check 3: Plateau & Leave-One-Out Ablation
    plateau_ok = True
    if best_eval and best_eval.get("has_tunable_params"):
        plateau_ok = bool((best_eval.get("plateau") or {}).get("passed", False))
    elif best_eval is None:
        plateau_ok = False

    loo_ok = bool(state.get("loo_ablation_passed", False))
    loo_source = "state_cached" if loo_ok else None
    if args.loo_json:
        loo_data = cio.load_json(pathlib.Path(args.loo_json).resolve())
        loo_ok = bool(loo_data.get("ablation_clean", False))
        loo_source = str(pathlib.Path(args.loo_json).resolve())
        state["loo_ablation_passed"] = loo_ok
    elif best_id and (comp_dir / "experiments" / best_id / "loo_ablation.json").exists():
        loo_data = cio.load_json(comp_dir / "experiments" / best_id / "loo_ablation.json")
        loo_ok = bool(loo_data.get("ablation_clean", False))
        loo_source = str((comp_dir / "experiments" / best_id / "loo_ablation.json").resolve())
        state["loo_ablation_passed"] = loo_ok
    elif args.single_step and c2_ok:
        loo_ok = True
        loo_source = "single_atomic_step"
        state["loo_ablation_passed"] = True

    c3_ok = bool(plateau_ok and loo_ok)
    checks["plateau_and_loo_verified"] = {
        "ok": c3_ok,
        "plateau_ok": plateau_ok,
        "loo_ok": loo_ok,
        "loo_source": loo_source,
    }
    if not c3_ok:
        missing.append("plateau_and_loo_verified")

    # Check 8 (optional, evaluated early so multi-candidate arena finalists are checked in Gates 4-7):
    # 3x-to-x Arena Selection Gate
    arena_cfg = cfg.get("arena", {})
    arena_state = state.get("arena") or {}
    arena_enabled = bool(arena_cfg.get("enabled", False) or arena_state.get("enabled", False))
    arena_path = comp_dir / "state" / "arena_report.json"
    arena_ok = True
    arena_selected_ids: List[str] = []
    arena_summary: Dict[str, Any] = {"enabled": arena_enabled}

    if arena_enabled:
        if not arena_path.exists():
            arena_ok = False
            arena_summary["error"] = "MISSING_ARENA_REPORT: run scripts/arena_select.py after incubating >= 3*x valid contenders"
        else:
            ar = cio.load_json(arena_path)
            t_x = int(ar.get("target_x", arena_cfg.get("target_x", 1)))
            min_p = int(ar.get("min_pool_required", t_x * int(arena_cfg.get("min_pool_multiplier", 3))))
            n_val = int(ar.get("n_valid_challengers", 0))
            sel_ids = list(ar.get("selected_exp_ids") or [])
            arena_ok = bool(
                ar.get("passed", False)
                and ar.get("status") == "ARENA_PASS"
                and n_val >= min_p
                and len(sel_ids) == t_x
                and t_x >= 1
            )
            arena_selected_ids = sel_ids
            arena_summary.update({
                "status": ar.get("status"),
                "target_x": t_x,
                "min_pool_required": min_p,
                "n_valid_challengers": n_val,
                "n_qualified": ar.get("n_qualified"),
                "selected_exp_ids": sel_ids,
                "shortfall": ar.get("shortfall", 0),
            })
        checks["arena_selection_passed"] = {"ok": arena_ok, "details": arena_summary}
        if not arena_ok:
            missing.append("arena_selection_passed")

    # Target experiment(s) to verify across Gates 4, 5, 6, 7
    target_exp_ids: List[str] = (
        arena_selected_ids if (arena_enabled and arena_ok and len(arena_selected_ids) >= 1)
        else ([best_id] if best_id else [])
    )

    # Check 4: Sanity, Parity (<1e-5), Distribution & Zero Lockbox Leak (all target finalists)
    c4_ok = False
    c4_per_exp: Dict[str, Any] = {}
    if target_exp_ids:
        all_v_ok = True
        for eid in target_exp_ids:
            vp = comp_dir / "experiments" / eid / "verify_report.json"
            if not vp.exists():
                all_v_ok = False
                c4_per_exp[eid] = {"ok": False, "error": "MISSING_VERIFY_REPORT"}
                continue
            vd = cio.load_json(vp)
            v_ok = bool(
                vd.get("status") == "PASS"
                and bool((vd.get("checks") or {}).get("inference_parity", {}).get("ok", False))
                and bool((vd.get("checks") or {}).get("lockbox_static_scan", {}).get("ok", False))
            )
            c4_per_exp[eid] = {
                "ok": v_ok,
                "verify_status": vd.get("status"),
                "parity": (vd.get("checks") or {}).get("inference_parity"),
            }
            if not v_ok:
                all_v_ok = False
        c4_ok = all_v_ok
    checks["sanity_and_parity_verified"] = {
        "ok": c4_ok,
        "verify_status": best_verify.get("status") if best_verify else None,
        "parity": (best_verify.get("checks") or {}).get("inference_parity") if best_verify else None,
        "per_finalist": c4_per_exp if len(target_exp_ids) > 1 else None,
    }
    if not c4_ok:
        missing.append("sanity_and_parity_verified")

    # Check 5: Final Codex Red-Team Audit (AUDIT_PASS & high_severity == 0 for all target finalists)
    c5_ok = False
    audit_summary: Any = None
    if len(target_exp_ids) <= 1:
        audit_path = None
        if args.final_audit_json:
            audit_path = pathlib.Path(args.final_audit_json).resolve()
        elif best_id and (comp_dir / "experiments" / best_id / "final_audit.json").exists():
            audit_path = (comp_dir / "experiments" / best_id / "final_audit.json").resolve()

        if audit_path and audit_path.exists():
            ad = cio.load_json(audit_path)
            c5_ok = bool(
                ad.get("exp_id") == best_id
                and ad.get("audit_mode") == "final_graduation"
                and ad.get("verdict") == "AUDIT_PASS"
                and int(ad.get("high_severity_count", 1)) == 0
            )
            audit_summary = {
                "verdict": ad.get("verdict"),
                "high_severity_count": ad.get("high_severity_count"),
                "medium_severity_count": ad.get("medium_severity_count"),
                "path": str(audit_path),
            }
            if c5_ok:
                state["final_audit_passed"] = True
                state["final_audit_exp_id"] = best_id
        elif state.get("final_audit_passed") and state.get("final_audit_exp_id") == best_id and best_id:
            c5_ok = True
            audit_summary = {"cached": True, "exp_id": best_id}
    else:
        per_audit: Dict[str, Any] = {}
        all_aud_ok = True
        explicit_ad = cio.load_json(pathlib.Path(args.final_audit_json).resolve()) if (args.final_audit_json and pathlib.Path(args.final_audit_json).exists()) else None
        for eid in target_exp_ids:
            ap = comp_dir / "experiments" / eid / "final_audit.json"
            ad = None
            if ap.exists():
                ad = cio.load_json(ap)
            elif explicit_ad and explicit_ad.get("exp_id") == eid:
                ad = explicit_ad
            if ad is None:
                all_aud_ok = False
                per_audit[eid] = {"ok": False, "error": "MISSING_FINAL_AUDIT"}
                continue
            a_ok = bool(
                ad.get("exp_id") == eid
                and ad.get("audit_mode") == "final_graduation"
                and ad.get("verdict") == "AUDIT_PASS"
                and int(ad.get("high_severity_count", 1)) == 0
            )
            per_audit[eid] = {
                "ok": a_ok,
                "verdict": ad.get("verdict"),
                "high_severity_count": ad.get("high_severity_count"),
            }
            if not a_ok:
                all_aud_ok = False
        c5_ok = all_aud_ok
        audit_summary = {"multi_finalist": True, "per_finalist": per_audit}
        if c5_ok:
            state["final_audit_passed"] = True
            state["final_audit_exp_id"] = best_id

    checks["final_redteam_audit_passed"] = {"ok": c5_ok, "audit": audit_summary}
    if not c5_ok:
        missing.append("final_redteam_audit_passed")

    # Check 7 (evaluated before Lockbox open!): Runtime / Timeout Budget Gate
    rb_cfg = cfg.get("runtime_budget", {})
    comp_mode = cfg.get("competition_mode", "classic_csv")
    rb_path = None
    if args.runtime_report_json:
        rb_path = pathlib.Path(args.runtime_report_json).resolve()
    elif best_id and (comp_dir / "experiments" / best_id / "runtime_budget_report.json").exists():
        rb_path = (comp_dir / "experiments" / best_id / "runtime_budget_report.json").resolve()

    rb_required = bool(
        args.require_runtime_budget
        or (comp_mode == "code_notebook" and rb_cfg.get("enforce_for_code_competition", True))
        or (comp_mode != "code_notebook" and rb_cfg.get("enforce_for_classic_csv", False))
        or (rb_path is not None and rb_path.exists())
    )
    if not rb_required:
        c7_ok = True
        rb_summary: Dict[str, Any] = {"required": False, "note": "classic_csv mode without runtime report; optional."}
    elif len(target_exp_ids) > 1:
        per_rb: Dict[str, Any] = {}
        all_rb_ok = True
        for eid in target_exp_ids:
            ep_rb = comp_dir / "experiments" / eid / "runtime_budget_report.json"
            if not ep_rb.exists() and args.runtime_report_json and eid == best_id:
                ep_rb = pathlib.Path(args.runtime_report_json).resolve()
            if not ep_rb.exists():
                all_rb_ok = False
                per_rb[eid] = {"ok": False, "error": "MISSING_RUNTIME_BUDGET_REPORT"}
                continue
            rb_d = cio.load_json(ep_rb)
            r_ok = bool(rb_d.get("passed", False) and rb_d.get("status") == "PASS")
            per_rb[eid] = {
                "ok": r_ok,
                "status": rb_d.get("status"),
                "utilization_ratio": (rb_d.get("projection") or {}).get("utilization_ratio"),
            }
            if not r_ok:
                all_rb_ok = False
        c7_ok = all_rb_ok
        rb_summary = {"required": True, "multi_finalist": True, "per_finalist": per_rb}
    elif rb_path is None or not rb_path.exists():
        c7_ok = False
        rb_summary = {"required": True, "error": "MISSING_RUNTIME_BUDGET_REPORT: run scripts/runtime_budget_check.py"}
    else:
        rb_data = cio.load_json(rb_path)
        c7_ok = bool(rb_data.get("passed", False) and rb_data.get("status") == "PASS")
        rb_summary = {
            "required": True,
            "status": rb_data.get("status"),
            "utilization_ratio": (rb_data.get("projection") or {}).get("utilization_ratio"),
            "projected_total_min": (rb_data.get("projection") or {}).get("projected_total_min"),
            "high_traps": (rb_data.get("static_scan") or {}).get("high_traps", []),
            "path": str(rb_path),
        }
    checks["runtime_budget_verified"] = {"ok": c7_ok, "details": rb_summary}

    # Sub-checks inside Gate 7 for Code Competitions: Chaos Stress Test + Artifact Manifest Lock
    chaos_path = (comp_dir / "experiments" / best_id / "chaos_test_report.json") if best_id else None
    chaos_required = bool(
        (comp_mode == "code_notebook" and rb_cfg.get("enforce_chaos_for_code_competition", True))
        or (chaos_path is not None and chaos_path.exists())
    )
    chaos_ok = True
    chaos_summary: Dict[str, Any] = {"required": chaos_required}
    if chaos_required:
        if len(target_exp_ids) > 1:
            per_ch: Dict[str, Any] = {}
            all_ch_ok = True
            for eid in target_exp_ids:
                cp = comp_dir / "experiments" / eid / "chaos_test_report.json"
                if not cp.exists():
                    all_ch_ok = False
                    per_ch[eid] = {"ok": False, "error": "MISSING_CHAOS_TEST_REPORT"}
                    continue
                cd = cio.load_json(cp)
                co = bool(cd.get("passed", False))
                per_ch[eid] = {"ok": co, "status": cd.get("status")}
                if not co:
                    all_ch_ok = False
            chaos_ok = all_ch_ok
            chaos_summary["multi_finalist"] = True
            chaos_summary["per_finalist"] = per_ch
        elif chaos_path is None or not chaos_path.exists():
            chaos_ok = False
            chaos_summary["error"] = "MISSING_CHAOS_TEST_REPORT: run scripts/kernel_chaos_test.py"
        else:
            cd = cio.load_json(chaos_path)
            chaos_ok = bool(cd.get("passed", False))
            chaos_summary.update({
                "status": cd.get("status"),
                "packaging_parity_ok": (cd.get("clean_pass") or {}).get("packaging_parity", {}).get("ok"),
                "chaos_submission_valid": (cd.get("chaos_pass") or {}).get("submission_valid"),
                "peak_rss_mb": (cd.get("memory") or {}).get("peak_rss_mb"),
                "errors": cd.get("errors", []),
            })
    checks["runtime_budget_verified"]["chaos_test"] = chaos_summary

    manifest_ok = True
    manifest_summary: Dict[str, Any] = {"checked": False}
    kdir = comp_dir / cfg.get("code_competition", {}).get("kernel_dir", "submission_kernel")
    staging_dir = str(cfg.get("code_competition", {}).get("artifact_staging_dir") or "").strip()
    if (kdir / "artifact_manifest.json").exists() and staging_dir:
        m_ok, m_res = mlock.verify_manifest(comp_dir, pathlib.Path(staging_dir).resolve())
        manifest_ok = m_ok
        manifest_summary = {"checked": True, **m_res}
    checks["runtime_budget_verified"]["artifact_manifest"] = manifest_summary

    c7_ok = bool(c7_ok and chaos_ok and manifest_ok)
    checks["runtime_budget_verified"]["ok"] = c7_ok
    if not c7_ok:
        missing.append("runtime_budget_verified")

    # Optional/Conditional Gate 9: Full End-to-End Fixed-Seed A/B Verification
    # Enforced whenever configured/requested OR whenever a fixed_seed_ab_report.json exists for any finalist (never ignore a FAILED A/B!)
    ab_cfg = cfg.get("fixed_seed_ab", {})
    any_ab_exists = any((comp_dir / "experiments" / eid / "fixed_seed_ab_report.json").exists() for eid in target_exp_ids)
    ab_required = bool(args.require_fixed_seed_ab or ab_cfg.get("enforce", False) or any_ab_exists)
    ab_ok = True
    ab_summary: Dict[str, Any] = {"required": ab_required}
    if ab_required:
        per_ab: Dict[str, Any] = {}
        all_ab_ok = bool(target_exp_ids)
        for eid in target_exp_ids:
            ap = comp_dir / "experiments" / eid / "fixed_seed_ab_report.json"
            if not ap.exists():
                if args.require_fixed_seed_ab or ab_cfg.get("enforce", False):
                    all_ab_ok = False
                    per_ab[eid] = {"ok": False, "error": "MISSING_FIXED_SEED_AB_REPORT: run scripts/fixed_seed_ab.py"}
                else:
                    per_ab[eid] = {"ok": True, "status": "NOT_RUN"}
                continue
            ad = cio.load_json(ap)
            a_ok = bool(ad.get("passed", False))
            per_ab[eid] = {
                "ok": a_ok,
                "status": ad.get("status"),
                "seed": ad.get("seed"),
                "delta_b_vs_a": (ad.get("metrics") or {}).get("delta_b_vs_a"),
                "skip_reason": ad.get("skip_reason"),
                "failures": ad.get("failures", []),
            }
            if not a_ok:
                all_ab_ok = False
        ab_ok = all_ab_ok
        ab_summary["per_finalist"] = per_ab
        checks["fixed_seed_ab_verified"] = {"ok": ab_ok, "details": ab_summary}
        if not ab_ok:
            missing.append("fixed_seed_ab_verified")

    # Check 6: CV-LB alignment & Single-Use 10% Lockbox Verification
    cv_broken = bool(state.get("cv_broken", False))
    y_true, folds, _ = cio.load_folds(comp_dir, cfg)
    lockbox = cio.load_lockbox(comp_dir, len(y_true))
    lb_enabled = bool(lockbox.get("enabled", False))
    lb_ok = False
    lb_info: Dict[str, Any] = {"enabled": lb_enabled, "cv_broken": cv_broken}

    if cv_broken:
        lb_ok = False
        lb_info["error"] = "CV_BROKEN"
    elif not lb_enabled:
        lb_ok = True
        lb_info["note"] = "Lockbox disabled (n_samples < lockbox_min_samples); Nested CV + Bootstrap applies."
    else:
        already_opened_for_best = (
            state.get("lockbox_opened_exp_id") == best_id and state.get("lockbox_passed") is not None
        )
        if already_opened_for_best:
            lb_ok = bool(state.get("lockbox_passed"))
            lb_info["cached_result"] = state.get("lockbox_result")
        elif args.open_lockbox:
            # Guard: only open lockbox once checks 1-5, runtime budget, arena, and fixed-seed A/B (if active) are ALL green!
            if not (c1_ok and c2_ok and c3_ok and c4_ok and c5_ok and c7_ok and arena_ok and ab_ok):
                lb_ok = False
                lb_info["error"] = "REFUSED_EARLY_LOCKBOX_OPEN: Checks 1-5, runtime_budget_verified, arena_selection_passed, and fixed_seed_ab_verified (when active) must ALL pass before opening the 10% Lockbox."
            else:
                opens_used = int(state.get("lockbox_opens_used", 0))
                max_opens = int(lockbox.get("max_opens", val_cfg.get("lockbox_max_opens", 1)))
                if opens_used >= max_opens:
                    lb_ok = False
                    lb_info["error"] = f"LOCKBOX_OPEN_QUOTA_EXHAUSTED ({opens_used}/{max_opens})"
                else:
                    metric_mod = cio.load_locked_metric(comp_dir)
                    higher_is_better = bool(getattr(metric_mod, "HIGHER_IS_BETTER", cfg.get("higher_is_better", False)))
                    lb_idx = np.asarray(lockbox["lockbox_indices"], dtype=np.int64)
                    best_oof = cio.load_array(pathlib.Path(state["best_oof_path"]))
                    anchor_oof = cio.load_array(pathlib.Path(state["anchor_oof_path"]))

                    lb_best = float(metric_mod.compute_metric(y_true[lb_idx], best_oof[lb_idx]))
                    lb_anchor = float(metric_mod.compute_metric(y_true[lb_idx], anchor_oof[lb_idx]))
                    lb_delta = cio.signed_delta(lb_best, lb_anchor, higher_is_better)
                    lb_passed = lb_delta > 0.0

                    per_finalist_lb: Dict[str, Any] = {}
                    if len(target_exp_ids) > 1:
                        all_fin_lb_ok = True
                        for eid in target_exp_ids:
                            ep = comp_dir / "experiments" / eid / "eval_report.json"
                            oof_p_str = cio.load_json(ep).get("oof_path") if ep.exists() else None
                            oof_p = pathlib.Path(str(oof_p_str)) if oof_p_str else (comp_dir / "experiments" / eid / "oof_pred.npy")
                            if not oof_p.exists():
                                all_fin_lb_ok = False
                                per_finalist_lb[eid] = {"passed": False, "error": "MISSING_OOF"}
                                continue
                            f_oof = cio.load_array(oof_p)
                            f_sc = float(metric_mod.compute_metric(y_true[lb_idx], f_oof[lb_idx]))
                            f_d = cio.signed_delta(f_sc, lb_anchor, higher_is_better)
                            f_ok = f_d > 0.0
                            per_finalist_lb[eid] = {
                                "lockbox_score": round(f_sc, 6),
                                "lockbox_delta_vs_anchor": round(f_d, 6),
                                "passed": f_ok,
                            }
                            if not f_ok:
                                all_fin_lb_ok = False
                        lb_passed = bool(lb_passed and all_fin_lb_ok)

                    lb_res = {
                        "opened_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        "exp_id": best_id,
                        "n_lockbox_samples": int(len(lb_idx)),
                        "lockbox_anchor_score": lb_anchor,
                        "lockbox_best_score": lb_best,
                        "lockbox_delta_vs_anchor": lb_delta,
                        "passed": lb_passed,
                    }
                    if per_finalist_lb:
                        lb_res["per_finalist"] = per_finalist_lb
                    state["lockbox_opened"] = True
                    state["lockbox_opens_used"] = opens_used + 1
                    state["lockbox_opened_exp_id"] = best_id
                    state["lockbox_passed"] = lb_passed
                    state["lockbox_result"] = lb_res
                    lb_ok = lb_passed
                    lb_info["opened_now"] = lb_res
                    if not lb_passed:
                        lb_info["error"] = "LOCKBOX_OVERFIT_REJECTED"
                        # Safe-Preservation Rollback ("改不好就原封不动明哲保身"):
                        # Never leave a Lockbox-rejected overfit candidate as best_exp_id!
                        state["rolled_back_overfit_exp_id"] = best_id
                        state["safe_preserved_exp_id"] = anchor_id
                        state["best_exp_id"] = anchor_id
                        state["best_cv"] = state.get("anchor_cv")
                        state["best_oof_path"] = state.get("anchor_oof_path")
                        state["best_test_path"] = state.get("anchor_test_path")
        else:
            lb_ok = False
            lb_info["note"] = "Pass --open-lockbox once checks 1-5 are green to perform single-use Lockbox verification."

    checks["lockbox_and_cv_lb_aligned"] = {"ok": lb_ok, "details": lb_info}
    if not lb_ok:
        missing.append("lockbox_and_cv_lb_aligned")

    # Determine graduation status & honest circuit breakers
    grad_passed = len(missing) == 0
    if grad_passed:
        state["graduation_status"] = "GRADUATION_PASS"
        state["phase"] = "PHASE_4_READY_FOR_USER_SUBMIT"
    else:
        state["graduation_status"] = "LOCKBOX_OVERFIT_REJECTED" if (lb_enabled and state.get("lockbox_passed") is False) else "PENDING"

    state["graduation_missing_checks"] = missing

    # Evaluate budget / honest stop circuit breaker
    breaker_reason = state.get("circuit_breaker_status", "NONE")
    if args.evaluate_breaker and not grad_passed:
        max_exps = int(budget_cfg.get("max_experiments", 20))
        max_hours = float(budget_cfg.get("max_hours", 4.0))
        max_no_gain = int(budget_cfg.get("max_consecutive_no_gain", 5))
        max_pivots = int(budget_cfg.get("max_pivot_cycles", 1))

        started = datetime.datetime.fromisoformat(state["started_at_utc"])
        elapsed_hours = (datetime.datetime.now(datetime.timezone.utc) - started).total_seconds() / 3600.0

        if state.get("cv_broken"):
            breaker_reason = "CV_BROKEN"
        elif state.get("lockbox_passed") is False:
            breaker_reason = "NO_VERIFIED_IMPROVEMENT_LOCKBOX_REJECTED"
        elif int(state.get("experiments_run", 0)) >= max_exps:
            breaker_reason = "NO_VERIFIED_IMPROVEMENT_MAX_EXPERIMENTS"
        elif elapsed_hours >= max_hours:
            breaker_reason = "NO_VERIFIED_IMPROVEMENT_MAX_HOURS"
        elif (
            int(state.get("consecutive_no_gain", 0)) >= max_no_gain
            and int(state.get("pivot_cycles_used", 0)) >= max_pivots
        ):
            breaker_reason = "NO_VERIFIED_IMPROVEMENT_SATURATED"

        state["circuit_breaker_status"] = breaker_reason
        if breaker_reason != "NONE":
            state["safe_preserved_exp_id"] = state.get("best_exp_id") or anchor_id

    state["report_rendered_for_latest_state"] = False
    cio.save_json(state_path, state)

    out = {
        "graduation_status": state["graduation_status"],
        "circuit_breaker_status": state["circuit_breaker_status"],
        "missing_checks": missing,
        "checks": checks,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if grad_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

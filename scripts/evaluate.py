#!/usr/bin/env python3
"""Unique Legal Scorer & Ledger Writer (Truth Engine) for agy2cdx.

Responsibilities:
- Verifies locked/.sealed SHA-256 integrity & verify_report.json PASS before scoring.
- Scores STRICTLY on search_indices (never peeks at the 10% Lockbox).
- Computes Nested OOF overall CV, per-fold scores, fold win rate, and Paired Bootstrap
  95% CI with Bonferroni `--looks` multiple-testing adjustment.
- Enforces plateau stability for parametric experiments (sweep_summary.json).
- Triggers SUSPICIOUS_AUDIT_REQUIRED on suspicious jumps or AUDIT_REQUIRED on pipeline edits.
- Updates registry/experiments.jsonl and state/loop_state.json atomically.

Usage:
  1) Register anchor baseline:
     python3 scripts/evaluate.py --comp-dir DIR --exp-id exp_000_anchor --oof PATH --is-anchor --hypothesis "Verified Tier A anchor"
  2) Evaluate candidate experiment:
     python3 scripts/evaluate.py --comp-dir DIR --exp-id exp_001_temp --oof PATH --hypothesis "..." [--has-tunable-params] [--touched-pipeline]
  3) Promote an audited experiment after Codex AUDIT_PASS:
     python3 scripts/evaluate.py --comp-dir DIR --exp-id exp_001_temp --promote-audited --audit-json PATH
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
import handoff_snapshot as hsnap  # noqa: E402
import lb_ruler as lbr  # noqa: E402


def promote_audited(comp_dir: pathlib.Path, exp_id: str, audit_json_path: pathlib.Path) -> int:
    state_path = comp_dir / "state" / "loop_state.json"
    ledger_path = comp_dir / "registry" / "experiments.jsonl"
    eval_path = comp_dir / "experiments" / exp_id / "eval_report.json"

    if not eval_path.exists():
        print(f"ERROR: Missing eval_report.json for {exp_id}", file=sys.stderr)
        return 1
    if not audit_json_path.exists():
        print(f"ERROR: Missing audit JSON: {audit_json_path}", file=sys.stderr)
        return 1

    eval_rep = cio.load_json(eval_path)
    audit = cio.load_json(audit_json_path)
    state = cio.load_json(state_path)

    if audit.get("exp_id") != exp_id:
        print(f"ERROR: Audit exp_id ({audit.get('exp_id')}) != {exp_id}", file=sys.stderr)
        return 1
    if audit.get("verdict") != "AUDIT_PASS" or int(audit.get("high_severity_count", 1)) != 0:
        eval_rep["verdict"] = "REJECT_AUDIT_FAIL"
        eval_rep["audit_verdict"] = audit.get("verdict")
        cio.save_json(eval_path, eval_rep)
        state["consecutive_no_gain"] = int(state.get("consecutive_no_gain", 0)) + 1
        state["report_rendered_for_latest_state"] = False
        cio.save_json(state_path, state)
        cio.append_jsonl(ledger_path, {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "event": "AUDIT_REJECT",
            "exp_id": exp_id,
            "verdict": "REJECT_AUDIT_FAIL",
            "audit_json": str(audit_json_path),
            "high_severity_count": audit.get("high_severity_count"),
        })
        hsnap.append_negative_lesson(
            comp_dir,
            f"实验 {exp_id} 未通过红队复审（高危问题 {audit.get('high_severity_count')} 个）：{audit.get('summary', '')[:120]}",
            source="audit_reject",
        )
        print(json.dumps({"exp_id": exp_id, "promoted": False, "verdict": "REJECT_AUDIT_FAIL"}, indent=2))
        return 1

    if eval_rep.get("verdict") not in ("SUSPICIOUS_AUDIT_REQUIRED", "AUDIT_REQUIRED"):
        print(f"ERROR: Cannot promote exp_id={exp_id} with verdict={eval_rep.get('verdict')}", file=sys.stderr)
        return 1

    promoted_verdict = "VERIFIED_SIMPLIFY" if eval_rep.get("simplification_mode") else "VERIFIED_BEST"
    eval_rep["verdict"] = promoted_verdict
    eval_rep["audit_verdict"] = "AUDIT_PASS"
    eval_rep["audit_json"] = str(audit_json_path.resolve())
    cio.save_json(eval_path, eval_rep)

    state["best_exp_id"] = exp_id
    state["best_cv"] = eval_rep["overall_cv"]
    state["best_oof_path"] = eval_rep["oof_path"]
    if eval_rep.get("test_path"):
        state["best_test_path"] = eval_rep["test_path"]
    state["consecutive_no_gain"] = 0
    state["report_rendered_for_latest_state"] = False
    cio.save_json(state_path, state)

    cio.append_jsonl(ledger_path, {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event": "AUDIT_PROMOTE",
        "exp_id": exp_id,
        "overall_cv": eval_rep["overall_cv"],
        "delta_vs_best": eval_rep.get("delta_vs_best"),
        "delta_vs_anchor": eval_rep.get("delta_vs_anchor"),
        "verdict": promoted_verdict,
        "audit_json": str(audit_json_path.resolve()),
    })
    print(json.dumps({"exp_id": exp_id, "promoted": True, "verdict": promoted_verdict, "best_cv": eval_rep["overall_cv"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Deterministic Nested OOF evaluator and ledger writer")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--oof", default="")
    parser.add_argument("--hypothesis", default="")
    parser.add_argument("--change-type", default="", help="Qualitative action_tag e.g. postprocess / surgical / ensemble / feature / model")
    parser.add_argument("--parent-exp", default="", help="Parent exp_id for lightweight branch genealogy (defaults to current best)")
    parser.add_argument("--is-anchor", action="store_true")
    parser.add_argument("--has-tunable-params", action="store_true")
    parser.add_argument("--touched-pipeline", action="store_true")
    parser.add_argument("--surgical-mode", action="store_true", help="Enforce Minimally Invasive Surgery gates (mod_rate <= 5%%, precision >= 70%%, test/oof mod ratio consistent)")
    parser.add_argument("--delicate-regime", action="store_true", help="Enable High-Anchor Delicate Regime: accept verified micro-gains (>=1e-7) with strict 80%% fold agreement, 0.5%% suspicious-jump audit trigger, and qualitative scope guard")
    parser.add_argument("--simplification-mode", action="store_true", help="Karpathy Simplicity-Win non-inferiority mode: accept equal/non-inferior score when removing complexity/steps/params with zero fold or slice degradation")
    parser.add_argument("--script-path", default="", help="Optional experiment Python script path for source_sha256 binding and AST structural hash dedup")
    parser.add_argument("--promote-audited", action="store_true")
    parser.add_argument("--audit-json", default="")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    if args.promote_audited:
        if not args.audit_json:
            print("ERROR: --promote-audited requires --audit-json", file=sys.stderr)
            return 1
        return promote_audited(comp_dir, args.exp_id, pathlib.Path(args.audit_json).resolve())

    if not args.oof:
        print("ERROR: --oof is required unless --promote-audited is specified.", file=sys.stderr)
        return 1

    # 1. Verify locked seal integrity
    seal_ok, seal_mismatches = cio.verify_locked_seal(comp_dir)
    if not seal_ok:
        print(f"ERROR: locked/ integrity check FAILED: {seal_mismatches}", file=sys.stderr)
        return 1

    exp_dir = comp_dir / "experiments" / args.exp_id
    verify_path = exp_dir / "verify_report.json"
    if not verify_path.exists():
        print(f"ERROR: Missing {verify_path}. Run scripts/verify_exp.py BEFORE evaluate.py.", file=sys.stderr)
        return 1
    verify_rep = cio.load_json(verify_path)
    if verify_rep.get("status") != "PASS":
        print(f"ERROR: verify_exp.py status is {verify_rep.get('status')} (errors={verify_rep.get('errors')}). Refusing to score.", file=sys.stderr)
        return 1

    cfg = cio.load_json(comp_dir / "competition_config.json")
    val_cfg = cfg.get("validation", {})
    plat_cfg = cfg.get("plateau", {})
    sanity_cfg = cfg.get("sanity", {})
    state_path = comp_dir / "state" / "loop_state.json"
    ledger_path = comp_dir / "registry" / "experiments.jsonl"
    state = cio.load_json(state_path)
    ledger = cio.read_jsonl(ledger_path)

    metric_mod = cio.load_locked_metric(comp_dir)
    higher_is_better = bool(getattr(metric_mod, "HIGHER_IS_BETTER", cfg.get("higher_is_better", False)))
    eval_mode = str(getattr(metric_mod, "EVAL_MODE", cfg.get("eval_mode", "overall_oof")))

    y_true, folds, _ = cio.load_folds(comp_dir, cfg)
    lockbox = cio.load_lockbox(comp_dir, len(y_true))
    search_idx = np.asarray(lockbox["search_indices"], dtype=np.int64)

    oof_path = pathlib.Path(args.oof).resolve()
    cand_oof = cio.load_array(oof_path)
    if len(cand_oof) != len(y_true):
        print(f"ERROR: OOF length {len(cand_oof)} != y_true length {len(y_true)}", file=sys.stderr)
        return 1

    y_s = y_true[search_idx]
    f_s = folds[search_idx]
    p_s = cand_oof[search_idx]
    domain_slices_full = cio.load_domain_slices(comp_dir, cfg)
    domain_slices_s = {k: v[search_idx] for k, v in domain_slices_full.items()}

    overall_cv, fold_scores = cio.eval_with_mode(metric_mod, y_s, p_s, f_s, eval_mode=eval_mode)
    fold_std = float(np.std(list(fold_scores.values())))
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # Diagnostic-only residual bias summary (local-autoresearch bike pattern — NEVER changes selection metric!)
    res_diag = cio.residual_diagnostics(y_s, p_s)

    # Optional source_sha256 integrity binding + docstring-invariant AST structural fingerprinting
    source_script_path_str = None
    source_sha256 = None
    structural_ast_hash = None
    duplicate_ast_of_exp_id = None
    if args.script_path:
        sp = pathlib.Path(args.script_path).resolve()
        if sp.exists():
            source_script_path_str = str(sp)
            source_sha256 = cio.sha256_file(sp)
            structural_ast_hash = cio.structural_hash_file(sp)
            if structural_ast_hash:
                duplicate_ast_of_exp_id = cio.find_duplicate_ast_hash(comp_dir, structural_ast_hash, exclude_exp_id=args.exp_id)
                cio.record_ast_hash(comp_dir, structural_ast_hash, args.exp_id)

    # Anchor baseline registration
    if args.is_anchor:
        anchor_domain = cio.domain_slice_metrics_and_check(
            y_true=y_s, base_oof=None, cand_oof=p_s,
            domain_slices=domain_slices_s, metric_fn=metric_mod.compute_metric,
            higher_is_better=higher_is_better,
        )
        report: Dict[str, Any] = {
            "timestamp_utc": now_iso,
            "exp_id": args.exp_id,
            "parent_exp_id": None,
            "action_tag": args.change_type or "anchor",
            "change_type": args.change_type or "anchor",
            "hypothesis": args.hypothesis or "Verified Tier-A public backbone anchor",
            "is_anchor": True,
            "eval_mode": eval_mode,
            "higher_is_better": higher_is_better,
            "n_search_samples": int(len(search_idx)),
            "lockbox_hidden_samples": int(len(lockbox.get("lockbox_indices", []))),
            "overall_cv": overall_cv,
            "fold_scores": fold_scores,
            "fold_std": fold_std,
            "domain_slices": anchor_domain,
            "residual_diagnostics": res_diag,
            "source_script_path": source_script_path_str,
            "source_sha256": source_sha256,
            "structural_ast_hash": structural_ast_hash,
            "oof_path": str(oof_path),
            "oof_sha256": cio.sha256_file(oof_path),
            "verdict": "ANCHOR_BASELINE",
        }
        cio.save_json(exp_dir / "eval_report.json", report)
        cio.append_jsonl(ledger_path, report)

        state["anchor_exp_id"] = args.exp_id
        state["anchor_cv"] = overall_cv
        state["anchor_oof_path"] = str(oof_path)
        state["anchor_test_path"] = verify_rep.get("test_path")
        state["best_exp_id"] = args.exp_id
        state["best_cv"] = overall_cv
        state["best_oof_path"] = str(oof_path)
        state["best_test_path"] = verify_rep.get("test_path")
        state["phase"] = "PHASE_2_AUTONOMOUS_LOOP"
        state["report_rendered_for_latest_state"] = False
        cio.save_json(state_path, state)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    # Non-anchor experiment requires an existing anchor
    if not state.get("anchor_exp_id") or not state.get("best_oof_path"):
        print("ERROR: No anchor baseline registered yet. Run evaluate.py with --is-anchor first.", file=sys.stderr)
        return 1

    best_oof = cio.load_array(pathlib.Path(state["best_oof_path"]))
    anchor_oof = cio.load_array(pathlib.Path(state["anchor_oof_path"]))
    best_cv, best_fold_scores = cio.eval_with_mode(metric_mod, y_s, best_oof[search_idx], f_s, eval_mode=eval_mode)
    anchor_cv, _ = cio.eval_with_mode(metric_mod, y_s, anchor_oof[search_idx], f_s, eval_mode=eval_mode)

    delta_vs_best = cio.signed_delta(overall_cv, best_cv, higher_is_better)
    delta_vs_anchor = cio.signed_delta(overall_cv, anchor_cv, higher_is_better)

    # Fold majority agreement
    fold_deltas = {}
    fold_wins = 0
    for fk, sc in fold_scores.items():
        fd = cio.signed_delta(sc, best_fold_scores[fk], higher_is_better)
        fold_deltas[fk] = fd
        if fd > 0.0:
            fold_wins += 1
    n_folds = len(fold_scores)
    fold_win_ratio = fold_wins / float(max(1, n_folds))

    # Multiple-testing Bonferroni looks count
    prev_trials = sum(1 for r in ledger if not r.get("is_anchor") and r.get("event") is None)
    n_looks = (prev_trials + 1) if bool(val_cfg.get("apply_bonferroni_looks", True)) else 1

    bootstrap = cio.paired_bootstrap_ci(
        y_true=y_s,
        pred_cand=p_s,
        pred_base=best_oof[search_idx],
        metric_fn=metric_mod.compute_metric,
        higher_is_better=higher_is_better,
        n_resamples=int(val_cfg.get("bootstrap_resamples", 1000)),
        alpha=float(val_cfg.get("bootstrap_alpha", 0.05)),
        n_looks=n_looks,
        seed=42 + prev_trials,
    )

    # Plateau check if tunable params exist
    plateau_info: Dict[str, Any] = {"required": bool(args.has_tunable_params), "passed": True}
    if args.has_tunable_params:
        sweep_path = exp_dir / "sweep_summary.json"
        if not sweep_path.exists():
            plateau_info = {"required": True, "passed": False, "error": "MISSING_SWEEP_SUMMARY"}
        else:
            sw = cio.load_json(sweep_path)
            plateau_info = {
                "required": True,
                "passed": bool(sw.get("plateau_passed", False)),
                "neighbor_pass_ratio": sw.get("neighbor_pass_ratio"),
                "max_fold_param_cv": sw.get("max_fold_param_cv"),
            }

    # Minimally Invasive Surgery diagnostics (ALWAYS recorded; hard-gated when --surgical-mode is set)
    surg_cfg = cfg.get("surgical", {})
    cand_test_path_str = verify_rep.get("test_path")
    best_test_path_str = state.get("best_test_path")
    cand_test_arr = cio.load_array(pathlib.Path(cand_test_path_str)) if cand_test_path_str and pathlib.Path(cand_test_path_str).exists() else None
    best_test_arr = cio.load_array(pathlib.Path(best_test_path_str)) if best_test_path_str and pathlib.Path(best_test_path_str).exists() else None
    sample_loss_fn = getattr(metric_mod, "sample_loss", None)

    surgical_info = cio.surgical_diagnostics(
        y_true=y_s,
        base_oof=best_oof[search_idx],
        cand_oof=p_s,
        base_test=best_test_arr,
        cand_test=cand_test_arr,
        change_eps=float(surg_cfg.get("change_eps", 1e-6)),
        sample_loss_fn=sample_loss_fn,
    )
    surgical_info["surgical_mode_enforced"] = bool(args.surgical_mode)
    surgical_failures: List[str] = []
    if args.surgical_mode:
        max_mod = float(surg_cfg.get("max_modification_rate", 0.05))
        min_prec = float(surg_cfg.get("min_surgical_precision", 0.70))
        min_ratio = float(surg_cfg.get("min_test_oof_mod_ratio", 0.40))
        max_ratio = float(surg_cfg.get("max_test_oof_mod_ratio", 2.50))
        min_mod_rows = int(surg_cfg.get("min_modified_rows_for_precision", 5))

        if surgical_info["modification_rate"] > max_mod:
            surgical_failures.append(
                f"SURGICAL_TOO_BROAD: modification_rate={surgical_info['modification_rate']:.4f} > max_modification_rate={max_mod}"
            )
        if surgical_info["n_modified"] >= min_mod_rows:
            prec = surgical_info.get("surgical_precision")
            if prec is None or prec < min_prec:
                surgical_failures.append(
                    f"SURGICAL_COLLATERAL_DAMAGE: precision={prec} < {min_prec} (helped={surgical_info['n_helped']}, hurt={surgical_info['n_hurt']})"
                )
        t_ratio = surgical_info.get("test_oof_mod_rate_ratio")
        if t_ratio is not None and (t_ratio < min_ratio or t_ratio > max_ratio):
            surgical_failures.append(
                f"SURGICAL_TEST_RATE_SHIFT: test_oof_mod_rate_ratio={t_ratio} outside [{min_ratio}, {max_ratio}]"
            )
    surgical_info["passed"] = len(surgical_failures) == 0
    surgical_info["failures"] = surgical_failures

    # Non-Degradation Gate (Zero Worst-Fold Regression + Quantile Slice Guard + Bootstrap Downside Cap)
    nd_cfg = cfg.get("non_degradation", {})
    dr_cfg = cfg.get("delicate_regime", {})
    delicate_active = bool(args.delicate_regime or dr_cfg.get("enabled", False))

    worst_fold_delta = min(fold_deltas.values()) if fold_deltas else 0.0
    max_wf_rel = float(dr_cfg.get("max_worst_fold_rel_drop", 0.0005)) if delicate_active else float(nd_cfg.get("max_worst_fold_rel_drop", 0.002))
    max_wf_ratio = float(nd_cfg.get("max_worst_fold_to_gain_ratio", 0.50))
    non_inf_tol = max(1e-6, 0.0002 * max(abs(best_cv), 1e-6))
    allowed_fold_drop = min(max_wf_rel * max(abs(best_cv), 1e-6), max_wf_ratio * max(delta_vs_best, 0.0)) if delta_vs_best > 0 else 0.0

    nd_failures: List[str] = []
    if bool(nd_cfg.get("enforce_worst_fold_guard", True)):
        if args.simplification_mode:
            simp_wf_tol = max(2.5 * non_inf_tol, max_wf_rel * max(abs(best_cv), 1e-6))
            if worst_fold_delta < -simp_wf_tol - 1e-12:
                nd_failures.append(
                    f"WORST_FOLD_DEGRADATION: worst_fold_delta={worst_fold_delta:.6g} < -simp_wf_tol ({-simp_wf_tol:.6g})"
                )
        elif delta_vs_best > 0 and worst_fold_delta < -allowed_fold_drop - 1e-12:
            nd_failures.append(
                f"WORST_FOLD_DEGRADATION: worst_fold_delta={worst_fold_delta:.6g} < -allowed_drop ({-allowed_fold_drop:.6g})"
            )

    slice_info = cio.slice_non_degradation(
        y_true=y_s,
        base_oof=best_oof[search_idx],
        cand_oof=p_s,
        metric_fn=metric_mod.compute_metric,
        higher_is_better=higher_is_better,
        n_slices=int(nd_cfg.get("n_quantile_slices", 5)),
        max_slice_rel_drop=float(nd_cfg.get("max_slice_rel_drop", 0.015)),
        max_degraded_slices_ratio=float(nd_cfg.get("max_degraded_slices_ratio", 0.40)),
    )
    if bool(nd_cfg.get("enforce_slice_guard", True)) and slice_info.get("evaluated") and not slice_info.get("passed", True):
        nd_failures.append(
            f"SLICE_DEGRADATION: worst_slice_rel_drop={slice_info.get('worst_slice_rel_drop')}, degraded_ratio={slice_info.get('degraded_ratio')}"
        )

    # Optional Domain-Slice Non-Degradation (only active when competition_config.json specifies slice_cols)
    domain_slice_info = cio.domain_slice_metrics_and_check(
        y_true=y_s,
        base_oof=best_oof[search_idx],
        cand_oof=p_s,
        domain_slices=domain_slices_s,
        metric_fn=metric_mod.compute_metric,
        higher_is_better=higher_is_better,
        max_slice_rel_drop=float(nd_cfg.get("max_slice_rel_drop", 0.015)),
    )
    if domain_slice_info.get("enabled") and not domain_slice_info.get("passed", True):
        bad_keys = [d["slice"] for d in domain_slice_info.get("severe_drops", [])]
        nd_failures.append(f"DOMAIN_SLICE_DEGRADATION: 业务切片明显掉分 {bad_keys}")

    max_p_deg = float(nd_cfg.get("max_bootstrap_p_degrade", 0.025))
    if not args.simplification_mode and delta_vs_best > 0 and float(bootstrap.get("p_non_improve", 1.0)) > max_p_deg:
        nd_failures.append(
            f"DOWNSIDE_RISK_TOO_HIGH: bootstrap p_non_improve={bootstrap['p_non_improve']:.4f} > {max_p_deg}"
        )

    non_degradation_info = {
        "worst_fold_delta": round(worst_fold_delta, 6),
        "allowed_fold_drop": round(allowed_fold_drop, 6),
        "slice_check": slice_info,
        "domain_slice_check": domain_slice_info,
        "bootstrap_p_degrade": bootstrap.get("p_non_improve"),
        "passed": len(nd_failures) == 0,
        "failures": nd_failures,
    }

    # Qualitative Online Probe Ruler Check (when state/lb_ruler.json is CALIBRATED)
    # No brittle numeric LB regression — only enforces non-degradation on historically LB-aligned watch_folds + advisories!
    ruler_path = comp_dir / "state" / "lb_ruler.json"
    ruler_cfg = cfg.get("lb_ruler", {})
    ruler_eval: Dict[str, Any] = {"active": False, "passed": True, "failures": [], "advisories": []}
    ruler_failures: List[str] = []
    if ruler_path.exists():
        ruler_state = cio.load_json(ruler_path)
        ruler_eval = lbr.evaluate_against_qualitative_ruler(
            ruler_state=ruler_state,
            fold_deltas_vs_best=fold_deltas,
            domain_slice_deltas=domain_slice_info.get("deltas") if domain_slice_info.get("enabled") else None,
            change_type=args.change_type,
            enforce_watch_fold=bool(ruler_cfg.get("enforce_watch_fold_non_degradation", True)),
        )
        ruler_failures = list(ruler_eval.get("failures") or [])

    # High-Anchor Delicate Regime checks (qualitative scope guard; no rigid line-count or corr cutoffs)
    diff_rep_path = exp_dir / "diff_budget_report.json"
    delicate_failures: List[str] = []
    delicate_advisories: List[str] = []
    diff_summary: Dict[str, Any] = {"present": diff_rep_path.exists()}
    if diff_rep_path.exists():
        dr_rep = cio.load_json(diff_rep_path)
        diff_summary.update({
            "passed": bool(dr_rep.get("passed", False)),
            "scope_assessment": dr_rep.get("scope_assessment"),
            "errors": dr_rep.get("errors", []),
            "advisories": dr_rep.get("advisories", []),
        })
        delicate_advisories.extend(dr_rep.get("advisories", []))
        if not dr_rep.get("passed", False):
            delicate_failures.append(f"SCOPE_CREEP_FAIL: {dr_rep.get('errors', [])}")

    adv_corr = float(dr_cfg.get("advisory_corr_with_base", 0.990))
    obs_corr = float(surgical_info.get("pearson_corr_with_base", 1.0))
    if delicate_active and obs_corr < adv_corr:
        delicate_advisories.append(
            f"预测结果与原底座相关性降至 {obs_corr:.4f}（偏离较大，请确认是刻意的多模型互补融合而非过度改造）"
        )

    delicate_info = {
        "active": delicate_active,
        "observed_corr_with_base": obs_corr,
        "diff_scope": diff_summary,
        "advisories": delicate_advisories,
        "passed": len(delicate_failures) == 0,
        "failures": delicate_failures,
    }

    # Suspicious Jump Circuit Breaker (tightened to 0.5% in delicate_regime!)
    rel_thr = float(dr_cfg.get("suspicious_jump_rel_threshold", 0.005)) if delicate_active else float(sanity_cfg.get("suspicious_jump_rel_threshold", 0.02))
    hist_mult = float(sanity_cfg.get("suspicious_jump_history_mult", 3.0))
    rel_gain = abs(delta_vs_best) / max(abs(best_cv), 1e-9) if delta_vs_best > 0 else 0.0
    hist_pos_gains = [
        float(r["delta_vs_best"])
        for r in ledger
        if r.get("verdict") in ("VERIFIED_BEST", "VERIFIED_KEEP", "VERIFIED_SIMPLIFY") and (r.get("delta_vs_best") or 0) > 0
    ]
    suspicious_reasons: List[str] = []
    if delta_vs_best > 0 and rel_gain >= rel_thr:
        suspicious_reasons.append(f"relative_gain={rel_gain:.4f} >= {rel_thr} (delicate_regime={delicate_active})")
    if delta_vs_best > 0 and len(hist_pos_gains) >= 2:
        med_hist = float(np.median(hist_pos_gains))
        if med_hist > 0 and delta_vs_best > hist_mult * med_hist:
            suspicious_reasons.append(f"delta={delta_vs_best:.6f} > {hist_mult}x median_gain ({med_hist:.6f})")
    suspicious_jump = len(suspicious_reasons) > 0

    min_abs_gain = float(dr_cfg.get("min_abs_gain", 1e-7)) if delicate_active else float(plat_cfg.get("min_abs_gain", 1e-6))
    min_fold_ratio = float(dr_cfg.get("min_fold_improve_ratio", 0.80)) if delicate_active else float(val_cfg.get("min_fold_improve_ratio", 0.60))

    reject_reasons: List[str] = []
    if args.simplification_mode:
        # Karpathy Simplicity-Win non-inferiority gate: equal/non-inferior score + simpler pipeline = WIN!
        if delta_vs_best < -non_inf_tol:
            reject_reasons.append(f"SIMPLIFY_DEGRADED: delta_vs_best ({delta_vs_best:.6g}) < -non_inf_tol ({-non_inf_tol:.6g})")
        if float(bootstrap.get("ci_low", -1.0)) < -2.5 * non_inf_tol:
            reject_reasons.append(f"SIMPLIFY_CI_NEGATIVE: bootstrap_ci_low ({bootstrap['ci_low']:.6g}) < {-2.5 * non_inf_tol:.6g}")
    else:
        if delta_vs_best <= min_abs_gain:
            reject_reasons.append(f"delta_vs_best ({delta_vs_best:.6g}) <= min_abs_gain ({min_abs_gain})")
        if fold_win_ratio < min_fold_ratio:
            reject_reasons.append(f"fold_win_ratio ({fold_wins}/{n_folds}={fold_win_ratio:.2f}) < {min_fold_ratio}")
        if not bootstrap["significant_gain"]:
            reject_reasons.append(f"bootstrap_ci_low ({bootstrap['ci_low']:.6g}) <= 0 (n_looks={n_looks})")
    if not plateau_info["passed"]:
        reject_reasons.append(f"plateau_failed ({plateau_info})")
    if surgical_failures:
        reject_reasons.extend(surgical_failures)
    if nd_failures:
        reject_reasons.extend(nd_failures)
    if ruler_failures:
        reject_reasons.extend(ruler_failures)
    if delicate_failures:
        reject_reasons.extend(delicate_failures)

    if reject_reasons:
        verdict = "REJECT"
    elif suspicious_jump:
        verdict = "SUSPICIOUS_AUDIT_REQUIRED"
    elif args.touched_pipeline:
        verdict = "AUDIT_REQUIRED"
    elif args.simplification_mode:
        verdict = "VERIFIED_SIMPLIFY"
    else:
        verdict = "VERIFIED_BEST"

    parent_exp_id = args.parent_exp or state.get("best_exp_id")
    action_tag = args.change_type or "未分类"

    # Gentle Anti-Mono-Loop Advisory (TraceML): warn softly if >=3 consecutive rejected runs share the same action_tag (NEVER hard-blocks!)
    mono_loop_advisory = ""
    if verdict == "REJECT" and action_tag != "未分类":
        recent_non_anchor = [r for r in ledger if not r.get("is_anchor") and r.get("event") is None]
        streak = 1
        for prev_r in reversed(recent_non_anchor):
            if prev_r.get("verdict") == "REJECT" and (prev_r.get("action_tag") or prev_r.get("change_type")) == action_tag:
                streak += 1
            else:
                break
        if streak >= 3:
            sh_p = comp_dir / "state" / "shelved_branches.json"
            shelved = cio.load_json(sh_p) if sh_p.exists() else []
            sh_hint = f"（暂缓分支池中还有 {len(shelved)} 个备选分支可考虑回溯）" if shelved else ""
            mono_loop_advisory = (
                f"已连续 {streak} 轮都在微调「{action_tag}」且未出可靠提升，建议切换方向或回溯此前高潜力分支{sh_hint}；"
                f"也可按需用 `python3 scripts/consult_climb.py --comp-dir \"{comp_dir}\" --stage pivot --query \"<当前瓶颈>\"` 找跨场启发（合则用，不合则弃）。"
            )

    # Sober Anti-Optimism Assessment (qualitative & certainty-based — NO rigid 0.1%/0.5% cutoffs!
    # Respects diminishing marginal returns in late/competitive stages while strictly guarding evidence boundaries.)
    ci_low_val = float(bootstrap.get("ci_low", 0.0))
    ci_tightness = (ci_low_val / delta_vs_best) if delta_vs_best > 1e-12 else 0.0
    stage_note = "后期/强底座精细阶段" if (delicate_active or len(hist_pos_gains) >= 3) else "常规推进阶段"

    if verdict == "REJECT":
        gain_tier_cn = "无有效提升（已拒绝）"
    elif verdict == "VERIFIED_SIMPLIFY":
        gain_tier_cn = "化繁为简胜出（复杂度降低且分数持平/不劣化，降低过拟合与超时风险）"
    elif suspicious_jump:
        gain_tier_cn = "异常大幅波动（高危：默认先怀疑泄漏或过拟合，核查前绝不当作有效提升）"
    elif ci_tightness < 0.25:
        gain_tier_cn = "置信区间偏宽的边缘正信号（保守下界紧贴 0，切忌夸大为确定突破）"
    elif fold_win_ratio >= 0.80 and ci_tightness >= 0.45:
        gain_tier_cn = f"高确定性本地有效提优（{stage_note}中此类稳健增益值得重视，但仍待锁箱与线上实测确认）"
    else:
        gain_tier_cn = "中等确定性本地正信号（需结合锁箱与线上实测确认，勿提前断言稳涨）"

    hist_gap_std = None
    n_probes_cur = 0
    align_grade_cur = ""
    if ruler_path.exists():
        rs_cur = cio.load_json(ruler_path)
        n_probes_cur = int(rs_cur.get("n_probes", 0))
        align_grade_cur = str(rs_cur.get("alignment_grade") or "")
        if rs_cur.get("status") == "CALIBRATED":
            gs_val = (rs_cur.get("gap_stability") or {}).get("gap_std")
            if isinstance(gs_val, (int, float)):
                hist_gap_std = float(gs_val)

    within_hist_gap_noise = bool(hist_gap_std is not None and hist_gap_std > 1e-9 and delta_vs_best > 0 and delta_vs_best < hist_gap_std)
    if n_probes_cur < int(ruler_cfg.get("min_probes_to_calibrate", 3)):
        lb_transfer_reality_check = (
            f"线上迁移尚未校准（目前仅 {n_probes_cur} 次线上出分，不足 3 次）："
            "不否定本地有效推进，但目前无法判断单次线上表现，禁止提前预测 LB 分数或断言必涨。"
        )
    elif within_hist_gap_noise:
        lb_transfer_reality_check = (
            f"线上单次波动提示：本步本地涨幅（+{delta_vs_best:.6f}）小于历史 CV-LB 分差波动（约 ±{hist_gap_std:.6f}）；"
            "在激烈赛程里小幅真提升依然有累积价值，但单次提交线上完全可能持平或微震，切勿盲目期待单步线上立竿见影。"
        )
    elif align_grade_cur and align_grade_cur != "高度一致":
        lb_transfer_reality_check = (
            f"线上复现谨慎：历史线上方向评级为「{align_grade_cur}」（存在背离先例），请以实测为准，勿盲目自信。"
        )
    else:
        lb_transfer_reality_check = (
            "线上复现参考：历史方向虽一致，单次 Public LB 仍受测试集抽样噪声与 Private 抖动影响，不提前预测具体线上分数。"
        )

    sober_assessment = {
        "gain_tier_cn": gain_tier_cn,
        "stage_context": stage_note,
        "ci_tightness_ratio": round(ci_tightness, 3),
        "conservative_gain_ci_low": round(ci_low_val, 6),
        "historical_gap_std": round(hist_gap_std, 6) if hist_gap_std is not None else None,
        "within_historical_gap_noise": within_hist_gap_noise,
        "lb_transfer_reality_check": lb_transfer_reality_check,
    }

    report = {
        "timestamp_utc": now_iso,
        "exp_id": args.exp_id,
        "parent_exp_id": parent_exp_id,
        "action_tag": action_tag,
        "hypothesis": args.hypothesis,
        "change_type": action_tag,
        "is_anchor": False,
        "has_tunable_params": bool(args.has_tunable_params),
        "touched_pipeline": bool(args.touched_pipeline),
        "simplification_mode": bool(args.simplification_mode),
        "eval_mode": eval_mode,
        "higher_is_better": higher_is_better,
        "n_search_samples": int(len(search_idx)),
        "overall_cv": overall_cv,
        "fold_scores": fold_scores,
        "fold_std": fold_std,
        "fold_deltas_vs_best": fold_deltas,
        "fold_wins": fold_wins,
        "n_folds": n_folds,
        "fold_win_ratio": round(fold_win_ratio, 4),
        "best_before_exp_id": state["best_exp_id"],
        "best_before_cv": best_cv,
        "delta_vs_best": delta_vs_best,
        "delta_vs_anchor": delta_vs_anchor,
        "bootstrap": bootstrap,
        "plateau": plateau_info,
        "surgical": surgical_info,
        "non_degradation": non_degradation_info,
        "domain_slices": domain_slice_info,
        "residual_diagnostics": res_diag,
        "delicate_regime": delicate_info,
        "lb_ruler": ruler_eval,
        "sober_assessment": sober_assessment,
        "mono_loop_advisory": mono_loop_advisory,
        "suspicious_jump": suspicious_jump,
        "suspicious_reasons": suspicious_reasons,
        "reject_reasons": reject_reasons,
        "source_script_path": source_script_path_str,
        "source_sha256": source_sha256,
        "structural_ast_hash": structural_ast_hash,
        "duplicate_ast_of_exp_id": duplicate_ast_of_exp_id,
        "oof_path": str(oof_path),
        "test_path": cand_test_path_str,
        "oof_sha256": cio.sha256_file(oof_path),
        "verdict": verdict,
    }

    cio.save_json(exp_dir / "eval_report.json", report)
    cio.append_jsonl(ledger_path, report)

    # Auto-record high-signal negative lessons so Codex never repeats the same trap
    if verdict == "REJECT" and (ruler_failures or delicate_failures or surgical_failures):
        key_msg = "; ".join((ruler_failures + delicate_failures + surgical_failures)[:2])
        hsnap.append_negative_lesson(
            comp_dir,
            f"实验 {args.exp_id} [{action_tag}] 踩坑：{args.hypothesis[:50]} → {key_msg[:120]}",
            source="auto_reject",
        )

    state["experiments_run"] = int(state.get("experiments_run", 0)) + 1
    state["mono_loop_advisory"] = mono_loop_advisory
    state["latest_sober_assessment"] = sober_assessment
    if verdict in ("VERIFIED_BEST", "VERIFIED_SIMPLIFY"):
        state["best_exp_id"] = args.exp_id
        state["best_cv"] = overall_cv
        state["best_oof_path"] = str(oof_path)
        if cand_test_path_str:
            state["best_test_path"] = cand_test_path_str
        state["consecutive_no_gain"] = 0
        state["mono_loop_advisory"] = ""
    elif verdict == "REJECT":
        state["consecutive_no_gain"] = int(state.get("consecutive_no_gain", 0)) + 1
    state["report_rendered_for_latest_state"] = False
    cio.save_json(state_path, state)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

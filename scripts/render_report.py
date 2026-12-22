#!/usr/bin/env python3
"""Machine-Only Truth Reporter (render_report.py) — Cures False Reporting ("谎报军情").

Generates an uneditable Markdown battle report & Submission Approval Dossier
directly from machine JSON/JSONL artifacts (`loop_state.json`, `experiments.jsonl`,
`verify_report.json`, `eval_report.json`, `lb_anchors.jsonl`, `final_audit.json`).

AGY MUST paste this report verbatim when reporting to the user (No Artifact, No Claim).
Marks `report_rendered_for_latest_state = true` in `state/loop_state.json`.

Usage:
  python3 scripts/render_report.py --comp-dir DIR
"""

from __future__ import annotations

import argparse
import datetime
import pathlib
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def fmt(val: Any, nd: int = 6) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.{nd}f}"
    return str(val)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render unmodified machine truth report from ledger artifacts")
    parser.add_argument("--comp-dir", required=True)
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    state_path = comp_dir / "state" / "loop_state.json"
    state = cio.load_json(state_path)
    ledger = cio.read_jsonl(comp_dir / "registry" / "experiments.jsonl")
    anchors = cio.read_jsonl(comp_dir / "registry" / "lb_anchors.jsonl")

    slug = cfg["competition_slug"]
    mode = cfg.get("competition_mode", "classic_csv")
    metric_name = cfg.get("metric_name", "unknown")
    higher = cfg.get("higher_is_better", False)
    grad_status = state.get("graduation_status", "PENDING")
    breaker = state.get("circuit_breaker_status", "NONE")

    if grad_status == "GRADUATION_PASS":
        banner = "GRADUATION_PASS — READY FOR USER SUBMISSION APPROVAL (NOT YET SUBMITTED)"
    elif breaker != "NONE":
        banner = f"HONEST STOP — {breaker} (NO FAKE CLAIMS / NOT SUBMITTED)"
    else:
        banner = f"IN PROGRESS — {state.get('phase', 'UNKNOWN')}"

    lines: List[str] = [
        f"# AGY2CDX Machine Truth Report — `{slug}`",
        "",
        f"> **STATUS**: `{banner}`",
        f"> **Generated (UTC)**: `{datetime.datetime.now(datetime.timezone.utc).isoformat()}`",
        f"> **Mode**: `{mode}` | **Metric**: `{metric_name}` (`higher_is_better={higher}`)",
        "",
        "## 1. Objective Scorecard (Anchor vs Current Best)",
        "",
        f"- **Anchor Baseline**: `{state.get('anchor_exp_id')}` → CV = `{fmt(state.get('anchor_cv'))}`",
        f"- **Verified Best**: `{state.get('best_exp_id')}` → CV = `{fmt(state.get('best_cv'))}`",
        f"- **Experiments Run**: `{state.get('experiments_run', 0)}` / `{cfg.get('budget', {}).get('max_experiments', 20)}` | **Consecutive No-Gain**: `{state.get('consecutive_no_gain', 0)}` | **Pivot Cycles**: `{state.get('pivot_cycles_used', 0)}`",
        f"- **CV-LB Broken Flag**: `{state.get('cv_broken', False)}`",
        f"- **Lockbox Result**: `{state.get('lockbox_result') if state.get('lockbox_opened') else 'Not opened / Disabled'}`",
        f"- **Final Red-Team Audit Passed**: `{state.get('final_audit_passed', False)}` (`exp_id={state.get('final_audit_exp_id')}`)",
        f"- **Unmet Graduation Checks**: `{state.get('graduation_missing_checks', [])}`",
        "",
    ]

    # Best experiment forensic breakdown
    best_id = state.get("best_exp_id")
    if best_id:
        best_eval_p = comp_dir / "experiments" / best_id / "eval_report.json"
        best_ver_p = comp_dir / "experiments" / best_id / "verify_report.json"
        if best_eval_p.exists():
            be = cio.load_json(best_eval_p)
            boot = be.get("bootstrap") or {}
            plat = be.get("plateau") or {}
            surg = be.get("surgical") or {}
            nd = be.get("non_degradation") or {}
            rl = be.get("lb_ruler") or {}
            sl = nd.get("slice_check") or {}
            lines.extend([
                f"## 2. Best Candidate Verification Details (`{best_id}`)",
                "",
                f"- **Delta vs Anchor**: `{fmt(be.get('delta_vs_anchor'))}` | **Fold Wins**: `{be.get('fold_wins', 'N/A')}/{be.get('n_folds', 'N/A')}` (`{be.get('fold_win_ratio', 'N/A')}`)",
                f"- **Per-Fold Scores**: `{be.get('fold_scores')}` (std=`{fmt(be.get('fold_std'))}`)",
                f"- **Paired Bootstrap CI**: `[{fmt(boot.get('ci_low'))}, {fmt(boot.get('ci_high'))}]` (`n_looks={boot.get('n_looks')}`, `p_degrade={fmt(boot.get('p_non_improve'), 4)}`, `significant={boot.get('significant_gain')}`)",
                f"- **Non-Degradation Guard**: `passed={nd.get('passed', 'N/A')}`, `worst_fold_delta={fmt(nd.get('worst_fold_delta'))}`, `worst_slice_rel_drop={fmt(sl.get('worst_slice_rel_drop'), 4)}` (`degraded_slices={sl.get('degraded_count', 'N/A')}/{sl.get('n_slices', 'N/A')}`)",
                f"- **Plateau Stability**: `passed={plat.get('passed')}`, `neighbor_pass_ratio={plat.get('neighbor_pass_ratio')}`, `max_fold_param_cv={plat.get('max_fold_param_cv')}`",
                f"- **Surgical Restraint**: `mod_rate={surg.get('modification_rate', 'N/A')}`, `helped={surg.get('n_helped', 'N/A')}`, `hurt={surg.get('n_hurt', 'N/A')}`, `precision={surg.get('surgical_precision', 'N/A')}`, `collateral_dmg={surg.get('collateral_damage_rate', 'N/A')}`, `test/oof_mod_ratio={surg.get('test_oof_mod_rate_ratio', 'N/A')}`",
            ])
            if rl.get("active"):
                lines.append(
                    f"- **Tight Probe-Calibrated Ruler**: `ruler={rl.get('ruler_name')}`, `ruler_delta={fmt(rl.get('ruler_delta_vs_best'))}`, `clears_lb_transfer_noise={rl.get('clears_lb_transfer_noise')}`, `diag_pred_lb={fmt(rl.get('diagnostic_predicted_lb'))} ± {fmt(rl.get('diagnostic_lb_band_plus_minus'))}`"
                )
            dr = be.get("delicate_regime") or {}
            if dr.get("active") or (dr.get("diff_budget") or {}).get("present"):
                db = dr.get("diff_budget") or {}
                lines.append(
                    f"- **High-Anchor Delicate Regime**: `active={dr.get('active')}`, `corr_with_base={dr.get('observed_corr_with_base')}`, `diff_lines={db.get('changed_logical_lines', 'N/A')}`, `diff_hunks={db.get('changed_hunks', 'N/A')}`, `passed={dr.get('passed')}`"
                )
        if best_ver_p.exists():
            bv = cio.load_json(best_ver_p)
            par = (bv.get("checks") or {}).get("inference_parity") or {}
            dist = (bv.get("checks") or {}).get("distribution_alignment") or {}
            lines.extend([
                f"- **Sanity Status**: `{bv.get('status')}` | **Inference Parity Max Diff**: `{par.get('max_abs_diff', 'N/A')}` (ok=`{par.get('ok')}`)",
                f"- **OOF vs Test KS Stat**: `{dist.get('ks_stat', 'N/A')}` (ok=`{dist.get('ok')}`) | **Warnings**: `{bv.get('warnings', [])}`",
            ])
        best_rb_p = comp_dir / "experiments" / best_id / "runtime_budget_report.json"
        if best_rb_p.exists():
            rb = cio.load_json(best_rb_p)
            proj = rb.get("projection") or {}
            csz = rb.get("code_size") or {}
            lines.append(
                f"- **Runtime / Code-Size Safety**: `{rb.get('status')}` | **Projected Kaggle Runtime**: `{proj.get('projected_total_min', 'N/A')} min` / `{round(float(proj.get('kaggle_timeout_limit_sec', 0)) / 60.0, 1)} min` (`utilization={proj.get('utilization_ratio', 'N/A')}`) | **Kernel Code Size**: `{csz.get('total_kb', 'N/A')} KB / 1024 KB` (`ok={csz.get('ok', 'N/A')}`) | `high_traps={len((rb.get('static_scan') or {}).get('high_traps', []))}`"
            )
        best_chaos_p = comp_dir / "experiments" / best_id / "chaos_test_report.json"
        if best_chaos_p.exists():
            ch = cio.load_json(best_chaos_p)
            pp = (ch.get("clean_pass") or {}).get("packaging_parity") or {}
            mem = ch.get("memory") or {}
            lines.append(
                f"- **Kernel Chaos & Packaging Parity**: `{ch.get('status')}` | **Packaging Parity Max Diff**: `{pp.get('max_abs_diff', 'N/A')}` (ok=`{pp.get('ok')}`) | **Chaos Valid**: `{(ch.get('chaos_pass') or {}).get('submission_valid')}` | **Peak RSS**: `{mem.get('peak_rss_mb', 'N/A')} MB`"
            )
        kdir = comp_dir / cfg.get("code_competition", {}).get("kernel_dir", "submission_kernel")
        if (kdir / "artifact_manifest.json").exists():
            mf = cio.load_json(kdir / "artifact_manifest.json")
            lines.append(
                f"- **Dataset Artifact Manifest Lock**: `dataset={mf.get('dataset_ref')}@{mf.get('dataset_version')}` | **Locked Files**: `{mf.get('n_files')}` (SHA-256 verified)"
            )
        lines.append("")

    # Full unedited experiment ledger (never hide failed/rejected runs!)
    lines.extend([
        "## 3. Complete Unedited Experiment Ledger (Including All Rejections)",
        "",
        "| # | Exp ID | Verdict | Nested OOF CV | Delta vs Best | Fold Wins | Boot CI Low | ModRate / Prec | Plateau | Notes / Reject Reasons |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    exp_rows = [r for r in ledger if r.get("event") is None]
    for idx, r in enumerate(exp_rows, 1):
        boot = r.get("bootstrap") or {}
        plat = r.get("plateau") or {}
        surg = r.get("surgical") or {}
        fw = f"{r.get('fold_wins')}/{r.get('n_folds')}" if r.get("fold_wins") is not None else "-"
        if surg.get("modification_rate") is not None:
            mr = f"{float(surg['modification_rate']) * 100:.1f}%"
            pr = f"{float(surg['surgical_precision']) * 100:.0f}%" if surg.get("surgical_precision") is not None else "-"
            surg_cell = f"{mr} / {pr}"
        else:
            surg_cell = "-"
        reasons = "; ".join(r.get("reject_reasons") or r.get("suspicious_reasons") or [])
        if not reasons:
            reasons = str(r.get("hypothesis") or "")[:60]
        lines.append(
            f"| {idx} | `{r.get('exp_id')}` | `{r.get('verdict')}` | `{fmt(r.get('overall_cv'))}` | "
            f"`{fmt(r.get('delta_vs_best'))}` | `{fw}` | `{fmt(boot.get('ci_low'))}` | `{surg_cell}` | "
            f"`{plat.get('passed', '-')}` | {reasons} |"
        )
    if not exp_rows:
        lines.append("| - | *(none)* | - | - | - | - | - | - | - | - |")
    lines.append("")

    # CV-LB Anchor & Tight Local Ruler Calibration section
    ruler_p = comp_dir / "state" / "lb_ruler.json"
    if anchors or ruler_p.exists():
        lines.extend([
            "## 4. CV-LB Probes & Tight Local Ruler Calibration",
            "",
        ])
        if ruler_p.exists():
            rs = cio.load_json(ruler_p)
            lines.append(
                f"- **Ruler Status**: `{rs.get('status')}` | **Active Ruler**: `{rs.get('active_ruler')}` | **Probes**: `{rs.get('n_probes')}` | **LOPO Concordance**: `{rs.get('concordance_rate', 'N/A')}` | **Kendall τ**: `{rs.get('kendall_tau', 'N/A')}` | **LOPO RMSE**: `{rs.get('lopo_residual_rmse', 'N/A')}` | **Min Transferable CV Gain**: `{rs.get('min_transferable_cv_gain', 'N/A')}`"
            )
            lines.append("")
        if anchors:
            lines.extend([
                "| Timestamp | Exp ID | Local CV | Public LB | Status |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for a in anchors:
                lines.append(
                    f"| `{a.get('timestamp_utc', '')[:19]}` | `{a.get('exp_id')}` | `{fmt(a.get('local_cv'))}` | `{fmt(a.get('public_lb'))}` | `{a.get('status')}` |"
                )
            lines.append("")

    # Submission readiness section
    if grad_status == "GRADUATION_PASS" and best_id:
        lines.extend([
            "## 5. User Approval Required to Submit",
            "",
            "All 6 Graduation Gates PASSED. Waiting for your explicit command to submit.",
            "When you approve, AGY will execute (protected by `PreToolUse force_ask`):",
            "```bash",
            f"bash scripts/submit_kaggle.sh --comp-dir \"{comp_dir}\" --exp-id \"{best_id}\" --message \"{best_id} CV={fmt(state.get('best_cv'))}\"",
            "```",
            "",
        ])

    report_md = "\n".join(lines)
    out_path = comp_dir / "state" / "truth_report_latest.md"
    out_path.write_text(report_md, encoding="utf-8")

    state["report_rendered_for_latest_state"] = True
    cio.save_json(state_path, state)

    print(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

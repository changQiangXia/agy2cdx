#!/usr/bin/env python3
"""3x-to-x Arena / Tournament Candidate Selector (arena_select.py).

Enforces the user's tournament discipline: to incubate `x` submission candidates,
at least `3 * x` distinct, verified challenger candidates MUST enter the arena,
undergo order-independent hard-gate qualification against the Anchor Baseline on
Search OOF (keeping the 10% Lockbox 100% sealed!), compete in a round-robin
paired-bootstrap tournament, and produce the top `x` winners with diversity
awareness when `x >= 2`.

Zero third-party dependencies beyond Python stdlib + NumPy.

Usage:
  python3 scripts/arena_select.py --comp-dir DIR [--target-x 2] [--min-pool-mult 3] \
      [--candidates exp1,exp2,...] [--count-anchor-in-pool]
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 1.0 if float(np.max(np.abs(a - b))) < 1e-12 else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def paired_head_to_head(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    folds: np.ndarray,
    metric_fn,
    higher_is_better: bool,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic paired bootstrap & fold-level head-to-head matchup between A and B."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        try:
            sa = float(metric_fn(yb, pred_a[idx]))
            sb = float(metric_fn(yb, pred_b[idx]))
            deltas[b] = cio.signed_delta(sa, sb, higher_is_better)
        except Exception:
            deltas[b] = 0.0

    wins_a = float(np.mean(deltas > 1e-12))
    ties = float(np.mean(np.abs(deltas) <= 1e-12))
    win_prob_a = wins_a + 0.5 * ties

    unique_folds = sorted(int(f) for f in np.unique(folds))
    fold_wins_a = 0
    fold_wins_b = 0
    for f in unique_folds:
        m = folds == f
        try:
            fa = float(metric_fn(y_true[m], pred_a[m]))
            fb = float(metric_fn(y_true[m], pred_b[m]))
            d = cio.signed_delta(fa, fb, higher_is_better)
            if d > 1e-12:
                fold_wins_a += 1
            elif d < -1e-12:
                fold_wins_b += 1
        except Exception:
            pass

    return {
        "win_prob_a_over_b": round(win_prob_a, 4),
        "mean_signed_delta_a_minus_b": round(float(np.mean(deltas)), 6),
        "fold_wins_a": fold_wins_a,
        "fold_wins_b": fold_wins_b,
        "n_folds": len(unique_folds),
        "pearson_corr": round(pearson_corr(pred_a, pred_b), 6),
        "mean_abs_diff": round(float(np.mean(np.abs(pred_a - pred_b))), 6),
    }


def resolve_oof_path(comp_dir: pathlib.Path, exp_id: str, ev: Dict[str, Any]) -> Optional[pathlib.Path]:
    raw = ev.get("oof_path")
    if raw:
        p = pathlib.Path(str(raw))
        if p.exists():
            return p
    for cand in (
        comp_dir / "experiments" / exp_id / "oof_pred.npy",
        comp_dir / "experiments" / exp_id / "oof_pred.csv",
    ):
        if cand.exists():
            return cand
    return None


def resolve_test_path(comp_dir: pathlib.Path, exp_id: str, ver: Dict[str, Any]) -> Optional[str]:
    tp = ver.get("test_path")
    if tp and pathlib.Path(str(tp)).exists():
        return str(tp)
    for cand in (
        comp_dir / "experiments" / exp_id / "test_pred.npy",
        comp_dir / "experiments" / exp_id / "test_pred.csv",
    ):
        if cand.exists():
            return str(cand.resolve())
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a 3x-to-x Arena / Tournament to select the top x verified & diverse candidates"
    )
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--target-x", type=int, default=0, help="Number of finalist candidates x to select (default from config or 1)")
    parser.add_argument("--min-pool-mult", type=int, default=0, help="Minimum pool multiplier (default 3 -> at least 3*x contenders)")
    parser.add_argument("--candidates", default="", help="Optional comma-separated exp_ids to enter the arena")
    parser.add_argument("--count-anchor-in-pool", action="store_true", help="Count anchor baseline toward the 3x pool (default: challengers only)")
    parser.add_argument("--bootstrap-resamples", type=int, default=0, help="Override bootstrap resamples for head-to-head matchups")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    state_path = comp_dir / "state" / "loop_state.json"
    state = cio.load_json(state_path)
    arena_cfg = cfg.get("arena", {})

    target_x = args.target_x if args.target_x > 0 else max(1, int(arena_cfg.get("target_x", 1)))
    min_mult = args.min_pool_mult if args.min_pool_mult > 0 else max(1, int(arena_cfg.get("min_pool_multiplier", 3)))
    min_pool = target_x * min_mult
    n_resamples = args.bootstrap_resamples if args.bootstrap_resamples > 0 else int(arena_cfg.get("bootstrap_resamples", 1000))
    tie_band = arena_cfg.get("tie_win_rate_band") or [0.25, 0.75]
    tie_lo, tie_hi = float(tie_band[0]), float(tie_band[1])
    min_distinct_diff = float(arena_cfg.get("min_distinct_oof_diff", 1e-10))

    anchor_id = state.get("anchor_exp_id")
    anchor_oof_path = state.get("anchor_oof_path")
    if not anchor_id or not anchor_oof_path or not pathlib.Path(anchor_oof_path).exists():
        err = {
            "status": "NO_ANCHOR_BASELINE",
            "passed": False,
            "error": "Anchor baseline must be locked and evaluated before running the arena.",
        }
        print(json.dumps(err, indent=2, ensure_ascii=False))
        return 1

    metric_mod = cio.load_locked_metric(comp_dir)
    higher_is_better = bool(getattr(metric_mod, "HIGHER_IS_BETTER", cfg.get("higher_is_better", False)))
    eval_mode = getattr(metric_mod, "EVAL_MODE", cfg.get("eval_mode", "overall_oof"))

    y_true, folds, _ = cio.load_folds(comp_dir, cfg)
    lockbox = cio.load_lockbox(comp_dir, len(y_true))
    search_idx = np.asarray(lockbox["search_indices"], dtype=np.int64)
    y_search = y_true[search_idx]
    folds_search = folds[search_idx]
    domain_slices_all = cio.load_domain_slices(comp_dir, cfg)
    domain_slices_search = {k: v[search_idx] for k, v in domain_slices_all.items()}

    anchor_oof_full = cio.load_array(pathlib.Path(anchor_oof_path))
    anchor_oof_s = anchor_oof_full[search_idx]
    anchor_cv, anchor_folds = cio.eval_with_mode(metric_mod, y_search, anchor_oof_s, folds_search, eval_mode)

    # Gather candidate exp_ids (latest ledger entry per exp_id, preserving chronological order)
    ledger_raw = [r for r in cio.read_jsonl(comp_dir / "registry" / "experiments.jsonl") if r.get("event") is None]
    latest_by_id: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    for row in ledger_raw:
        eid = str(row.get("exp_id") or "")
        if not eid:
            continue
        if eid not in latest_by_id:
            ordered_ids.append(eid)
        latest_by_id[eid] = row

    if args.candidates.strip():
        cand_ids = [c.strip() for c in args.candidates.split(",") if c.strip()]
    else:
        cand_ids = [eid for eid in ordered_ids if args.count_anchor_in_pool or eid != anchor_id]

    # Step 1: Valid & distinct contender screening (anti-clone & verify PASS)
    valid_contenders: List[Dict[str, Any]] = []
    invalid_or_clones: List[Dict[str, Any]] = []

    for eid in cand_ids:
        exp_dir = comp_dir / "experiments" / eid
        ev_p = exp_dir / "eval_report.json"
        vr_p = exp_dir / "verify_report.json"
        if not ev_p.exists() or not vr_p.exists():
            invalid_or_clones.append({"exp_id": eid, "reason": "MISSING_EVAL_OR_VERIFY_REPORT"})
            continue
        ev = cio.load_json(ev_p)
        vr = cio.load_json(vr_p)
        if vr.get("status") != "PASS":
            invalid_or_clones.append({"exp_id": eid, "reason": f"VERIFY_FAILED ({vr.get('status')})"})
            continue
        oof_p = resolve_oof_path(comp_dir, eid, ev)
        if oof_p is None:
            invalid_or_clones.append({"exp_id": eid, "reason": "MISSING_OOF_PRED"})
            continue
        oof_full = cio.load_array(oof_p)
        if len(oof_full) != len(y_true):
            invalid_or_clones.append({"exp_id": eid, "reason": "OOF_LENGTH_MISMATCH"})
            continue
        oof_s = oof_full[search_idx]

        # Reject no-op clones identical to anchor (unless anchor itself is explicitly included)
        if eid != anchor_id and float(np.max(np.abs(oof_s - anchor_oof_s))) <= min_distinct_diff:
            invalid_or_clones.append({"exp_id": eid, "reason": "DUPLICATE_CLONE_OF_ANCHOR"})
            continue

        # Reject duplicate clones identical to an earlier arena contender
        dup_of = None
        for prev in valid_contenders:
            if float(np.max(np.abs(oof_s - prev["_oof_s"]))) <= min_distinct_diff:
                dup_of = prev["exp_id"]
                break
        if dup_of is not None:
            invalid_or_clones.append({"exp_id": eid, "reason": f"DUPLICATE_CLONE (identical to {dup_of})"})
            continue

        valid_contenders.append({
            "exp_id": eid,
            "parent_exp_id": ev.get("parent_exp_id") or latest_by_id.get(eid, {}).get("parent_exp_id") or anchor_id,
            "action_tag": str(ev.get("action_tag") or ev.get("change_type") or latest_by_id.get(eid, {}).get("action_tag") or "未分类"),
            "hypothesis": str(ev.get("hypothesis") or ""),
            "oof_path": str(oof_p.resolve()),
            "test_path": resolve_test_path(comp_dir, eid, vr),
            "eval_report": ev,
            "verify_report": vr,
            "_oof_s": oof_s,
        })

    # Strategy diversity breakdown across valid contenders
    action_tag_counts: Dict[str, int] = {}
    for vc in valid_contenders:
        tag = vc["action_tag"]
        action_tag_counts[tag] = action_tag_counts.get(tag, 0) + 1

    # Step 2: Order-independent qualification against Anchor Baseline (Search OOF only!)
    val_cfg = cfg.get("validation", {})
    nd_cfg = cfg.get("non_degradation", {})
    dr_cfg = cfg.get("delicate_regime", {})
    plat_cfg = cfg.get("plateau", {})

    delicate_on = bool(dr_cfg.get("enabled", False))
    min_fold_ratio = float(dr_cfg.get("min_fold_improve_ratio", 0.80) if delicate_on else val_cfg.get("min_fold_improve_ratio", 0.60))
    max_wf_rel_drop = float(dr_cfg.get("max_worst_fold_rel_drop", 0.0005) if delicate_on else nd_cfg.get("max_worst_fold_rel_drop", 0.002))
    max_wf_gain_ratio = float(nd_cfg.get("max_worst_fold_to_gain_ratio", 0.50))
    min_abs_gain = float(dr_cfg.get("min_abs_gain", 1e-7) if delicate_on else plat_cfg.get("min_abs_gain", 1e-6))
    max_p_degrade = float(nd_cfg.get("max_bootstrap_p_degrade", 0.025))
    apply_bonf = bool(val_cfg.get("apply_bonferroni_looks", True))
    n_looks_arena = max(1, len(valid_contenders)) if apply_bonf else 1

    qualified: List[Dict[str, Any]] = []
    eliminated: List[Dict[str, Any]] = []

    for idx_c, vc in enumerate(valid_contenders):
        eid = vc["exp_id"]
        ev = vc["eval_report"]
        oof_s = vc["_oof_s"]
        reasons: List[str] = []

        # Inherited deterministic & audit hard gates
        if ev.get("verdict") == "REJECT_AUDIT_FAIL":
            reasons.append("REJECT_AUDIT_FAIL")
        elif ev.get("verdict") in ("SUSPICIOUS_AUDIT_REQUIRED", "AUDIT_REQUIRED"):
            reasons.append("PENDING_REDTEAM_AUDIT")
        ab_p = comp_dir / "experiments" / eid / "fixed_seed_ab_report.json"
        ab_status = "NOT_RUN"
        if ab_p.exists():
            ab_d = cio.load_json(ab_p)
            ab_status = str(ab_d.get("status") or "UNKNOWN")
            if not ab_d.get("passed", False):
                reasons.append(f"FIXED_SEED_AB_FAILED ({'; '.join(ab_d.get('failures') or ['FAIL'])})")
        diff_scope = (ev.get("delicate_regime") or {}).get("diff_scope") or {}
        if diff_scope.get("present") and diff_scope.get("passed") is False:
            reasons.append("SILENT_SCOPE_CREEP")
        if ev.get("has_tunable_params") and not bool((ev.get("plateau") or {}).get("passed", False)):
            reasons.append("plateau_failed")
        surg = ev.get("surgical") or {}
        if surg.get("passed") is False:
            reasons.extend(surg.get("reject_reasons") or ["SURGICAL_COLLATERAL_DAMAGE"])
        rl = ev.get("lb_ruler") or {}
        if rl.get("active") and rl.get("passed") is False:
            reasons.extend(rl.get("reject_reasons") or ["WATCH_FOLD_DEGRADATION"])

        # Fresh order-independent evaluation vs Anchor Baseline on Search OOF
        cand_cv, cand_folds = cio.eval_with_mode(metric_mod, y_search, oof_s, folds_search, eval_mode)
        delta_vs_anchor = cio.signed_delta(cand_cv, anchor_cv, higher_is_better)

        fold_deltas = {
            f: cio.signed_delta(cand_folds[f], anchor_folds[f], higher_is_better)
            for f in sorted(cand_folds.keys())
        }
        fold_wins = sum(1 for d in fold_deltas.values() if d > 0.0)
        n_folds = len(fold_deltas)
        fold_win_ratio = fold_wins / float(max(1, n_folds))
        worst_fold_delta = min(fold_deltas.values()) if fold_deltas else 0.0
        worst_fold_rel_drop = (-worst_fold_delta) / max(abs(anchor_cv), 1e-6) if worst_fold_delta < 0.0 else 0.0

        boot = cio.paired_bootstrap_ci(
            y_search, oof_s, anchor_oof_s,
            metric_fn=metric_mod.compute_metric,
            higher_is_better=higher_is_better,
            n_resamples=n_resamples,
            alpha=float(val_cfg.get("bootstrap_alpha", 0.05)),
            n_looks=n_looks_arena,
            seed=4200 + idx_c,
        )

        slice_check = cio.slice_non_degradation(
            y_search, anchor_oof_s, oof_s,
            metric_fn=metric_mod.compute_metric,
            higher_is_better=higher_is_better,
            n_slices=int(nd_cfg.get("n_quantile_slices", 5)),
            max_slice_rel_drop=float(nd_cfg.get("max_slice_rel_drop", 0.015)),
            max_degraded_slices_ratio=float(nd_cfg.get("max_degraded_slices_ratio", 0.40)),
        )
        dom_check = cio.domain_slice_metrics_and_check(
            y_search, anchor_oof_s, oof_s,
            domain_slices=domain_slices_search,
            metric_fn=metric_mod.compute_metric,
            higher_is_better=higher_is_better,
            max_slice_rel_drop=float(nd_cfg.get("max_slice_rel_drop", 0.015)),
        )

        if eid != anchor_id:
            if delta_vs_anchor <= min_abs_gain:
                reasons.append(f"delta_vs_anchor={delta_vs_anchor:.6f} <= {min_abs_gain}")
            if fold_win_ratio < min_fold_ratio:
                reasons.append(f"fold_win_ratio={fold_win_ratio:.3f} < {min_fold_ratio}")
            if not boot["significant_gain"]:
                reasons.append(f"bootstrap_ci_low={boot['ci_low']:.6f} <= 0 (looks={n_looks_arena})")
            if boot["p_non_improve"] > max_p_degrade:
                reasons.append(f"DOWNSIDE_RISK_TOO_HIGH (p_degrade={boot['p_non_improve']:.4f} > {max_p_degrade})")
            if nd_cfg.get("enforce_worst_fold_guard", True) and worst_fold_delta < 0.0:
                drop_mag = -worst_fold_delta
                if worst_fold_rel_drop > max_wf_rel_drop or (delta_vs_anchor > 0 and drop_mag > max_wf_gain_ratio * delta_vs_anchor):
                    reasons.append(f"WORST_FOLD_DEGRADATION (worst_fold_delta={worst_fold_delta:.6f})")
            if nd_cfg.get("enforce_slice_guard", True) and slice_check.get("evaluated") and not slice_check.get("passed"):
                reasons.append(f"SLICE_DEGRADATION (worst_rel_drop={slice_check.get('worst_slice_rel_drop')})")
            if dom_check.get("enabled") and not dom_check.get("passed"):
                bad = [d["slice"] for d in dom_check.get("severe_drops", [])]
                reasons.append(f"DOMAIN_SLICE_DEGRADATION ({', '.join(bad)})")

        entry = {
            "exp_id": eid,
            "parent_exp_id": vc["parent_exp_id"],
            "action_tag": vc["action_tag"],
            "hypothesis": vc["hypothesis"],
            "oof_path": vc["oof_path"],
            "test_path": vc["test_path"],
            "overall_cv": round(cand_cv, 6),
            "delta_vs_anchor": round(delta_vs_anchor, 6),
            "fold_wins_vs_anchor": fold_wins,
            "n_folds": n_folds,
            "fold_win_ratio_vs_anchor": round(fold_win_ratio, 4),
            "worst_fold_delta_vs_anchor": round(worst_fold_delta, 6),
            "bootstrap_vs_anchor": boot,
            "corr_with_anchor": round(pearson_corr(oof_s, anchor_oof_s), 6),
            "fixed_seed_ab_status": ab_status,
            "qualified": len(reasons) == 0,
            "elimination_reasons": reasons,
            "_oof_s": oof_s,
        }
        if len(reasons) == 0:
            qualified.append(entry)
        else:
            eliminated.append({k: v for k, v in entry.items() if not k.startswith("_")})

    # Step 3: Round-Robin Pairwise Head-to-Head Arena among qualified contenders
    pair_matrix: Dict[str, Dict[str, Dict[str, Any]]] = {q["exp_id"]: {} for q in qualified}
    matchups: List[Dict[str, Any]] = []
    for i in range(len(qualified)):
        for j in range(i + 1, len(qualified)):
            a = qualified[i]
            b = qualified[j]
            res = paired_head_to_head(
                y_search, a["_oof_s"], b["_oof_s"], folds_search,
                metric_fn=metric_mod.compute_metric,
                higher_is_better=higher_is_better,
                n_resamples=n_resamples,
                seed=7000 + i * 97 + j,
            )
            wp_a = res["win_prob_a_over_b"]
            wp_b = round(1.0 - wp_a, 4)
            pair_matrix[a["exp_id"]][b["exp_id"]] = {
                "win_prob": wp_a,
                "fold_wins": res["fold_wins_a"],
                "corr": res["pearson_corr"],
            }
            pair_matrix[b["exp_id"]][a["exp_id"]] = {
                "win_prob": wp_b,
                "fold_wins": res["fold_wins_b"],
                "corr": res["pearson_corr"],
            }
            matchups.append({
                "exp_a": a["exp_id"],
                "exp_b": b["exp_id"],
                **res,
            })

    for q in qualified:
        eid = q["exp_id"]
        opps = pair_matrix[eid]
        d_wins = sum(1 for m in opps.values() if m["win_prob"] > tie_hi)
        ties = sum(1 for m in opps.values() if tie_lo <= m["win_prob"] <= tie_hi)
        d_losses = sum(1 for m in opps.values() if m["win_prob"] < tie_lo)
        avg_wp = float(np.mean([m["win_prob"] for m in opps.values()])) if opps else 1.0
        q["decisive_wins"] = d_wins
        q["ties"] = ties
        q["decisive_losses"] = d_losses
        q["arena_points"] = round(d_wins + 0.5 * ties, 2)
        q["avg_pairwise_win_prob"] = round(avg_wp, 4)

    def rank_key(item: Dict[str, Any]) -> Tuple[float, float, float, float]:
        signed_cv = item["overall_cv"] if higher_is_better else -item["overall_cv"]
        return (
            float(item["arena_points"]),
            float(item["avg_pairwise_win_prob"]),
            float(signed_cv),
            float(item["worst_fold_delta_vs_anchor"]),
        )

    qualified.sort(key=rank_key, reverse=True)
    for rank_i, q in enumerate(qualified, 1):
        q["arena_rank"] = rank_i

    # Step 4: Enforce 3x pool floor & pick top x winners (with diversity awareness for x >= 2)
    n_valid = len(valid_contenders)
    n_qualified = len(qualified)
    shortfall = max(0, min_pool - n_valid)

    selected: List[Dict[str, Any]] = []
    advisories: List[str] = []

    if n_valid < min_pool:
        status = "POOL_INSUFFICIENT"
        passed = False
        advisories.append(
            f"擂台参赛人数不足：目标孵化 {target_x} 个候选，按至少 {min_mult}x 规则需 {min_pool} 个彼此不同且过基础核验的参赛候选，"
            f"当前仅 {n_valid} 个（还差 {shortfall} 个），请先继续孵化不同路线的候选再开赛！"
        )
        advisories.append(
            "探索视角参考（按需自选，不必死板轮询）：精细打磨现有机制 (`refine`) / 换表征或互补思路 (`reframe`) / "
            "化繁为简删冗余保分 (`simplify` + `--simplification-mode`) / 质疑隐含前提 (`question_assumption`)。"
        )
    elif n_qualified < target_x:
        status = "INSUFFICIENT_QUALIFIED"
        passed = False
        for slot_i, q in enumerate(qualified, 1):
            rec = {k: v for k, v in q.items() if not k.startswith("_")}
            rec["finalist_slot"] = slot_i
            rec["max_corr_with_prior_selected"] = None
            rec["selection_reason"] = "已通过硬核验，但达标总数尚不足目标名额（宁缺毋滥，绝不用次品凑数）"
            selected.append(rec)
        advisories.append(
            f"参赛池已达标（{n_valid}/{min_pool}），但通过全部防退化与防过拟合核验的候选仅 {n_qualified} 个，少于目标 {target_x} 个；"
            "宁缺毋滥，建议结合搁置分支或错误分析继续孵化新候选。"
        )
    else:
        status = "ARENA_PASS"
        passed = True
        remaining = list(qualified)
        selected_raw: List[Dict[str, Any]] = []

        for slot_i in range(1, target_x + 1):
            top_rem = remaining[0]
            chosen = top_rem
            max_corr_chosen: Optional[float] = None
            sel_reason = "擂台循环赛硬实力胜出"

            if slot_i == 1:
                sel_reason = "擂台循环赛综合头名（硬实力胜出）"
            else:
                selected_tags = {s["action_tag"] for s in selected_raw}

                def max_corr_vs_selected(cand: Dict[str, Any]) -> float:
                    return max(pair_matrix[cand["exp_id"]][s["exp_id"]]["corr"] for s in selected_raw)

                top_corr = max_corr_vs_selected(top_rem)
                max_corr_chosen = top_corr

                # Candidates statistically tied with top_rem in direct head-to-head
                tied_pool = [top_rem]
                for c in remaining[1:]:
                    wp_top = pair_matrix[top_rem["exp_id"]][c["exp_id"]]["win_prob"]
                    if tie_lo <= wp_top <= tie_hi:
                        tied_pool.append(c)

                if len(tied_pool) > 1:
                    best_div = top_rem
                    best_div_corr = top_corr
                    best_div_new_tag = top_rem["action_tag"] not in selected_tags
                    for c in tied_pool[1:]:
                        c_corr = max_corr_vs_selected(c)
                        c_new_tag = c["action_tag"] not in selected_tags
                        meaningfully_more_diverse = (
                            (c_new_tag and not best_div_new_tag and c_corr <= best_div_corr + 0.005)
                            or (c_corr < best_div_corr - 0.002 and (c_new_tag or not best_div_new_tag))
                        )
                        if meaningfully_more_diverse:
                            best_div = c
                            best_div_corr = c_corr
                            best_div_new_tag = c_new_tag
                    if best_div["exp_id"] != top_rem["exp_id"]:
                        chosen = best_div
                        max_corr_chosen = best_div_corr
                        sel_reason = (
                            f"与 {top_rem['exp_id']} 两两对决在伯仲之间，"
                            f"因策略路线（{chosen['action_tag']}）或预测更具差异性入选（防同质化）"
                        )
                    else:
                        max_corr_chosen = top_corr
                        sel_reason = "擂台循环赛硬实力胜出"

            selected_raw.append(chosen)
            remaining = [r for r in remaining if r["exp_id"] != chosen["exp_id"]]

            rec = {k: v for k, v in chosen.items() if not k.startswith("_")}
            rec["finalist_slot"] = slot_i
            rec["max_corr_with_prior_selected"] = round(max_corr_chosen, 6) if max_corr_chosen is not None else None
            rec["selection_reason"] = sel_reason
            selected.append(rec)

        if target_x >= 2:
            pair_corrs = [
                pair_matrix[selected[i]["exp_id"]][selected[j]["exp_id"]]["corr"]
                for i in range(len(selected))
                for j in range(i + 1, len(selected))
            ]
            if pair_corrs and max(pair_corrs) > 0.998:
                advisories.append(
                    f"注意：出线的 {target_x} 个候选预测相关度极高（最高 {max(pair_corrs):.4f}），"
                    "若希望最终双提交更具互补性，可考虑再补做一条不同模型家族/特征路线的候选重新开赛。"
                )

    # Shelved branches hint when not passed
    sh_path = comp_dir / "state" / "shelved_branches.json"
    shelved = cio.load_json(sh_path) if sh_path.exists() else []
    if not passed and shelved:
        advisories.append(f"提示：当前搁置分支池有 {len(shelved)} 条暂缓路线，可直接挑一条重启以丰富擂台多样性。")

    selected_ids = [s["exp_id"] for s in selected]
    leaderboard_clean = [{k: v for k, v in q.items() if not k.startswith("_")} for q in qualified]

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": status,
        "passed": passed,
        "target_x": target_x,
        "min_pool_multiplier": min_mult,
        "min_pool_required": min_pool,
        "anchor_exp_id": anchor_id,
        "anchor_cv": round(anchor_cv, 6),
        "n_valid_challengers": n_valid,
        "n_qualified": n_qualified,
        "shortfall": shortfall,
        "bonferroni_looks_applied": n_looks_arena,
        "action_tag_distribution": action_tag_counts,
        "selected_exp_ids": selected_ids,
        "selected_finalists": selected,
        "qualified_leaderboard": leaderboard_clean,
        "eliminated_contenders": eliminated,
        "invalid_or_clone_contenders": invalid_or_clones,
        "head_to_head_matchups": matchups,
        "advisories": advisories,
    }

    cio.save_json(comp_dir / "state" / "arena_report.json", report)

    # Update machine loop_state.json cleanly
    state["arena"] = {
        "enabled": True,
        "target_x": target_x,
        "min_pool_multiplier": min_mult,
        "min_pool_required": min_pool,
        "n_valid_challengers": n_valid,
        "n_qualified": n_qualified,
        "shortfall": shortfall,
        "status": status,
        "passed": passed,
        "selected_exp_ids": selected_ids,
        "champion_exp_id": selected_ids[0] if selected_ids else None,
        "advisories": advisories,
    }
    if passed and selected:
        champ = selected[0]
        state["best_exp_id"] = champ["exp_id"]
        state["best_cv"] = champ["overall_cv"]
        if champ.get("oof_path"):
            state["best_oof_path"] = champ["oof_path"]
        if champ.get("test_path"):
            state["best_test_path"] = champ["test_path"]

    state["report_rendered_for_latest_state"] = False
    cio.save_json(state_path, state)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

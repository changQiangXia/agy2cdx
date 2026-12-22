#!/usr/bin/env python3
"""Probe-Calibrated Tight Local Ruler (lb_ruler.py).

Once we accumulate M >= 3 user-approved online Kaggle submissions with real Public LB
scores in `registry/lb_anchors.jsonl`, treat those historical submissions as PROBES
to calibrate a tight, LOPO-verified local ruler (`state/lb_ruler.json`) so local gains
maximize probability of online LB improvement — WITHOUT overfitting Public LB!

How overfitting the M probes is prevented:
  1. Every candidate ruler is evaluated strictly via Leave-One-Probe-Out (LOPO) CV.
  2. Candidate rulers include:
     - `uniform_oof` (standard unweighted overall OOF)
     - `mean_fold` (unweighted fold average)
     - `variance_penalized_lcb` (penalizes fold_std so unstable gains lose)
     - `adversarial_density_weighted` (0-DOF test-density reweighting if locked/test_density_weights.npy exists)
     - `regularized_fold_weighted` (ONLY when M >= 4; heavily L2-shrunk toward uniform on bounded simplex
       with min_weight >= 0.05; selected ONLY if it strictly beats `uniform_oof` in LOPO!)
  3. Computes `min_transferable_cv_gain` (CV-LB transfer noise floor) and pairwise concordance / Kendall tau.
  4. `evaluate.py` enforces Dual-Ruler Agreement whenever `state/lb_ruler.json` is CALIBRATED.

Usage:
  python3 scripts/lb_ruler.py --comp-dir DIR --calibrate
  python3 scripts/lb_ruler.py --comp-dir DIR --status
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def project_bounded_simplex(w: np.ndarray, min_w: float = 0.05) -> np.ndarray:
    """Project weight vector onto {w >= min_w, sum(w) == 1}."""
    k = len(w)
    if k == 0:
        return w
    floor = min(min_w, 1.0 / k)
    rem = 1.0 - k * floor
    v = np.maximum(w - floor, 0.0)
    s = float(np.sum(v))
    if s <= 1e-12:
        return np.full(k, 1.0 / k, dtype=np.float64)
    return floor + rem * (v / s)


def fit_monotone_linear(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Fit LB_hat = a * x + b with non-negative directional slope a >= 0 (same metric orientation)."""
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    denom = float(np.sum(dx * dx))
    if denom <= 1e-15:
        return 1.0, ym - xm
    a = float(np.sum(dx * dy) / denom)
    if a < 0.0:
        a = 0.0
    b = ym - a * xm
    return a, b


def fit_regularized_fold_weights(
    fold_matrix: np.ndarray,
    lb_vec: np.ndarray,
    l2_reg: float = 0.50,
    min_w: float = 0.05,
) -> np.ndarray:
    """Fit fold weights w shrunk toward uniform 1/K minimizing ||(F w - mean) - (lb - mean)||^2 + reg*||w - u||^2."""
    m, k = fold_matrix.shape
    u = np.full(k, 1.0 / k, dtype=np.float64)
    if m < 3 or k < 2:
        return u

    # Center across probes so intercept cancels out cleanly
    Fc = fold_matrix - np.mean(fold_matrix, axis=0, keepdims=True)
    yc = lb_vec - float(np.mean(lb_vec))

    # Scale regularization relative to trace(Fc^T Fc) so it is metric-scale invariant
    scale = max(float(np.trace(Fc.T @ Fc)) / float(k), 1e-9)
    lam = float(l2_reg) * scale
    A = Fc.T @ Fc + lam * np.eye(k)
    rhs = Fc.T @ yc + lam * u
    try:
        w_raw = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        w_raw = u
    return project_bounded_simplex(w_raw, min_w=min_w)


def evaluate_lopo_scalar_ruler(scores: np.ndarray, lbs: np.ndarray) -> Dict[str, Any]:
    """Leave-One-Probe-Out evaluation for a fixed (0-DOF) local ruler."""
    m = len(scores)
    preds = np.empty(m, dtype=np.float64)
    for i in range(m):
        mask = np.ones(m, dtype=bool)
        mask[i] = False
        a, b = fit_monotone_linear(scores[mask], lbs[mask])
        preds[i] = a * scores[i] + b
    resid = lbs - preds
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    a_full, b_full = fit_monotone_linear(scores, lbs)
    kt = cio.kendall_tau_concordance(scores, lbs)
    sp = cio.spearman_rho(scores, lbs)
    return {
        "lopo_residual_rmse": round(rmse, 6),
        "kendall_tau": kt["kendall_tau"],
        "concordance_rate": kt["concordance_rate"],
        "spearman_rho": sp,
        "slope": round(a_full, 6),
        "intercept": round(b_full, 6),
        "lopo_predictions": [round(float(v), 6) for v in preds],
    }


def evaluate_lopo_fold_weighted_ruler(
    fold_matrix: np.ndarray,
    lbs: np.ndarray,
    l2_reg: float = 0.50,
    min_w: float = 0.05,
) -> Dict[str, Any]:
    """Strict Leave-One-Probe-Out evaluation where fold weights are fitted ONLY on the M-1 training probes."""
    m = len(lbs)
    lopo_scores = np.empty(m, dtype=np.float64)
    preds = np.empty(m, dtype=np.float64)
    for i in range(m):
        mask = np.ones(m, dtype=bool)
        mask[i] = False
        w_i = fit_regularized_fold_weights(fold_matrix[mask], lbs[mask], l2_reg=l2_reg, min_w=min_w)
        tr_scores = fold_matrix[mask] @ w_i
        va_score = float(fold_matrix[i] @ w_i)
        a, b = fit_monotone_linear(tr_scores, lbs[mask])
        lopo_scores[i] = va_score
        preds[i] = a * va_score + b

    resid = lbs - preds
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    w_full = fit_regularized_fold_weights(fold_matrix, lbs, l2_reg=l2_reg, min_w=min_w)
    full_scores = fold_matrix @ w_full
    a_full, b_full = fit_monotone_linear(full_scores, lbs)
    # Report LOPO concordance (using honest out-of-probe predicted LB order) to prevent optimistic bias!
    kt = cio.kendall_tau_concordance(preds, lbs)
    sp = cio.spearman_rho(preds, lbs)
    return {
        "lopo_residual_rmse": round(rmse, 6),
        "kendall_tau": kt["kendall_tau"],
        "concordance_rate": kt["concordance_rate"],
        "spearman_rho": sp,
        "slope": round(a_full, 6),
        "intercept": round(b_full, 6),
        "fold_weights": [round(float(v), 6) for v in w_full],
        "lopo_predictions": [round(float(v), 6) for v in preds],
    }


def compute_density_weighted_score(
    y_s: np.ndarray,
    p_s: np.ndarray,
    weights_s: np.ndarray,
    higher_is_better: bool,
    metric_mod,
) -> float:
    """Compute test-density-weighted OOF score (uses metric_mod.weighted_metric if present, else weighted RMSE/MAE)."""
    w = np.asarray(weights_s, dtype=np.float64)
    w = np.maximum(w, 1e-6)
    w = w / float(np.sum(w))
    if hasattr(metric_mod, "compute_weighted_metric"):
        return float(metric_mod.compute_weighted_metric(y_s, p_s, w))
    name = str(getattr(metric_mod, "METRIC_NAME", "rmse")).lower()
    if name == "mae":
        return float(np.sum(w * np.abs(y_s - p_s)))
    if name == "logloss":
        p = np.clip(p_s, 1e-15, 1.0 - 1e-15)
        return float(-np.sum(w * (y_s * np.log(p) + (1.0 - y_s) * np.log(1.0 - p))))
    return float(math.sqrt(float(np.sum(w * ((y_s - p_s) ** 2)))))


def score_with_ruler(
    ruler_state: Dict[str, Any],
    overall_cv: float,
    fold_scores: Dict[str, float],
    fold_std: float,
    higher_is_better: bool,
    y_s: Optional[np.ndarray] = None,
    p_s: Optional[np.ndarray] = None,
    density_weights_s: Optional[np.ndarray] = None,
    metric_mod=None,
) -> Dict[str, Any]:
    """Compute a candidate's Tight Local Ruler score and diagnostic predicted LB interval."""
    name = ruler_state.get("active_ruler", "uniform_oof")
    fold_keys = ruler_state.get("fold_keys") or sorted(fold_scores.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))

    if name == "mean_fold":
        val = float(np.mean([float(fold_scores[k]) for k in fold_keys]))
    elif name == "variance_penalized_lcb":
        lam = float(ruler_state.get("lcb_lambda", 0.5))
        val = float(overall_cv - lam * fold_std) if higher_is_better else float(overall_cv + lam * fold_std)
    elif name == "regularized_fold_weighted" and ruler_state.get("fold_weights"):
        weights = ruler_state["fold_weights"]
        val = float(sum(float(w) * float(fold_scores[k]) for w, k in zip(weights, fold_keys)))
    elif name == "adversarial_density_weighted" and y_s is not None and p_s is not None and density_weights_s is not None and metric_mod is not None:
        val = compute_density_weighted_score(y_s, p_s, density_weights_s, higher_is_better, metric_mod)
    else:
        val = float(overall_cv)

    slope = float(ruler_state.get("slope", 1.0))
    intercept = float(ruler_state.get("intercept", 0.0))
    rmse = float(ruler_state.get("lopo_residual_rmse", 0.0))
    pred_lb = slope * val + intercept
    return {
        "ruler_name": name,
        "ruler_score": round(val, 6),
        "diagnostic_predicted_lb": round(pred_lb, 6),
        "diagnostic_lb_band_plus_minus": round(1.5 * rmse, 6),
    }


def calibrate(comp_dir: pathlib.Path) -> Dict[str, Any]:
    cfg = cio.load_json(comp_dir / "competition_config.json")
    ruler_cfg = cfg.get("lb_ruler", {})
    min_probes = int(ruler_cfg.get("min_probes_to_calibrate", 3))
    min_probes_fw = int(ruler_cfg.get("min_probes_for_fold_weights", 4))
    l2_reg = float(ruler_cfg.get("fold_weight_l2_reg", 0.50))
    min_w = float(ruler_cfg.get("min_fold_weight", 0.05))
    noise_mult = float(ruler_cfg.get("transfer_noise_multiplier", 1.25))

    metric_mod = cio.load_locked_metric(comp_dir)
    higher_is_better = bool(getattr(metric_mod, "HIGHER_IS_BETTER", cfg.get("higher_is_better", False)))

    anchors_raw = cio.read_jsonl(comp_dir / "registry" / "lb_anchors.jsonl")
    # Keep latest scored LB per exp_id
    by_exp: Dict[str, Dict[str, Any]] = {}
    for a in anchors_raw:
        if a.get("public_lb") is not None and a.get("exp_id"):
            by_exp[str(a["exp_id"])] = a

    probes: List[Dict[str, Any]] = []
    for exp_id, anchor in by_exp.items():
        eval_p = comp_dir / "experiments" / exp_id / "eval_report.json"
        if not eval_p.exists():
            continue
        ev = cio.load_json(eval_p)
        if not ev.get("fold_scores"):
            continue
        probes.append({
            "exp_id": exp_id,
            "public_lb": float(anchor["public_lb"]),
            "overall_cv": float(ev["overall_cv"]),
            "fold_scores": ev["fold_scores"],
            "fold_std": float(ev.get("fold_std", 0.0)),
            "oof_path": ev.get("oof_path"),
        })

    out_path = comp_dir / "state" / "lb_ruler.json"
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    if len(probes) < min_probes:
        payload = {
            "timestamp_utc": now_iso,
            "status": "INSUFFICIENT_PROBES",
            "n_probes": len(probes),
            "min_probes_required": min_probes,
            "active_ruler": "uniform_oof",
            "note": f"Need at least {min_probes} user-approved scored LB probes (have {len(probes)}) to calibrate a tight local ruler.",
        }
        cio.save_json(out_path, payload)
        return payload

    fold_keys = sorted(probes[0]["fold_scores"].keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
    lbs = np.asarray([p["public_lb"] for p in probes], dtype=np.float64)
    uniform_scores = np.asarray([p["overall_cv"] for p in probes], dtype=np.float64)
    fold_matrix = np.asarray([[float(p["fold_scores"][k]) for k in fold_keys] for p in probes], dtype=np.float64)
    mean_fold_scores = np.mean(fold_matrix, axis=1)
    fold_stds = np.asarray([p["fold_std"] for p in probes], dtype=np.float64)
    lcb_lambda = 0.5
    lcb_scores = (uniform_scores - lcb_lambda * fold_stds) if higher_is_better else (uniform_scores + lcb_lambda * fold_stds)

    candidates: Dict[str, Dict[str, Any]] = {
        "uniform_oof": evaluate_lopo_scalar_ruler(uniform_scores, lbs),
        "mean_fold": evaluate_lopo_scalar_ruler(mean_fold_scores, lbs),
        "variance_penalized_lcb": evaluate_lopo_scalar_ruler(lcb_scores, lbs),
    }

    # Optional 0-DOF Adversarial Validation test-density weighted ruler
    dw_path = comp_dir / "locked" / "test_density_weights.npy"
    if dw_path.exists():
        y_true, _, _ = cio.load_folds(comp_dir, cfg)
        lb_idx = cio.load_lockbox(comp_dir, len(y_true))
        s_idx = np.asarray(lb_idx["search_indices"], dtype=np.int64)
        dw = cio.load_array(dw_path)
        if len(dw) == len(y_true):
            dw_scores = []
            valid_dw = True
            for p in probes:
                if p.get("oof_path") and pathlib.Path(p["oof_path"]).exists():
                    oof = cio.load_array(pathlib.Path(p["oof_path"]))
                    dw_scores.append(compute_density_weighted_score(y_true[s_idx], oof[s_idx], dw[s_idx], higher_is_better, metric_mod))
                else:
                    valid_dw = False
                    break
            if valid_dw:
                candidates["adversarial_density_weighted"] = evaluate_lopo_scalar_ruler(np.asarray(dw_scores, dtype=np.float64), lbs)

    # Regularized fold-weighted ruler ONLY when M >= min_probes_for_fold_weights (default 4)
    if len(probes) >= min_probes_fw:
        candidates["regularized_fold_weighted"] = evaluate_lopo_fold_weighted_ruler(
            fold_matrix, lbs, l2_reg=l2_reg, min_w=min_w
        )

    # Select winner strictly by LOPO quality: prefer higher concordance/Kendall tau, then lowest LOPO RMSE.
    # Conservative tie-breaker: only beat `uniform_oof` if LOPO RMSE strictly improves by >= 5% AND concordance >= uniform!
    base_c = candidates["uniform_oof"]
    best_name = "uniform_oof"
    best_c = base_c
    for cname, cdata in candidates.items():
        if cname == "uniform_oof":
            continue
        better_order = cdata["concordance_rate"] >= best_c["concordance_rate"] - 1e-9
        tighter_rmse = cdata["lopo_residual_rmse"] < best_c["lopo_residual_rmse"] * 0.95
        strictly_better_order = cdata["concordance_rate"] > best_c["concordance_rate"] + 0.05 and cdata["lopo_residual_rmse"] <= best_c["lopo_residual_rmse"] * 1.05
        if (better_order and tighter_rmse) or strictly_better_order:
            best_name = cname
            best_c = cdata

    slope_abs = max(abs(float(best_c["slope"])), 1e-6)
    min_transfer_cv_gain = float(noise_mult * float(best_c["lopo_residual_rmse"]) / slope_abs)

    payload = {
        "timestamp_utc": now_iso,
        "status": "CALIBRATED",
        "n_probes": len(probes),
        "probe_exp_ids": [p["exp_id"] for p in probes],
        "active_ruler": best_name,
        "fold_keys": fold_keys,
        "lcb_lambda": lcb_lambda,
        "fold_weights": best_c.get("fold_weights"),
        "lopo_residual_rmse": best_c["lopo_residual_rmse"],
        "concordance_rate": best_c["concordance_rate"],
        "kendall_tau": best_c["kendall_tau"],
        "spearman_rho": best_c["spearman_rho"],
        "slope": best_c["slope"],
        "intercept": best_c["intercept"],
        "min_transferable_cv_gain": round(min_transfer_cv_gain, 6),
        "uniform_baseline_lopo_rmse": base_c["lopo_residual_rmse"],
        "uniform_baseline_concordance": base_c["concordance_rate"],
        "all_candidates": candidates,
    }
    cio.save_json(out_path, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate or inspect Probe-Calibrated Tight Local Ruler")
    parser.add_argument("--comp-dir", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--calibrate", action="store_true")
    group.add_argument("--status", action="store_true")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    if args.calibrate:
        res = calibrate(comp_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    ruler_path = comp_dir / "state" / "lb_ruler.json"
    if not ruler_path.exists():
        print(json.dumps({"status": "NOT_CALIBRATED"}))
        return 0
    print(ruler_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Four-Stage Parameter Verification Engine (Zero Magic Numbers & Anti-Overfit).

Stages enforced on ALL tunable post-processing / blending parameters:
  Stage 1: Coarse Scan across full search space (strictly inside Nested K-Fold CV)
  Stage 2: Fine Search zoom around each inner-fold coarse optimum (fit on K-1, eval on fold k)
  Stage 3: Plateau & Fold-Parameter Stability Check:
           - Perturb each fold's optimal param by +/-5% and +/-10% on held-out fold k;
             reject isolated sharp-spike overfitters (`neighbor_pass_ratio < 0.75`).
           - Measure fold-to-fold parameter Coefficient of Variation (`fold_param_cv <= 0.35`).
  Stage 4: Leave-One-Out (LOO) Ablation for multi-step post-processing chains:
           - Drop each step one-by-one; prune any step whose removal does not hurt Nested CV.

Can be imported directly by Codex experiment scripts OR run from CLI on any 1D/multi-D
param module or ablation manifest.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import pathlib
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def _make_grid(spec: Dict[str, Any], fine_center: Optional[float] = None, coarse_step: Optional[float] = None) -> List[float]:
    low = float(spec["low"])
    high = float(spec["high"])
    scale = spec.get("scale", "linear")
    steps = int(spec.get("steps", 11))

    if fine_center is not None and coarse_step is not None:
        f_low = max(low, fine_center - coarse_step)
        f_high = min(high, fine_center + coarse_step)
        f_steps = int(spec.get("fine_steps", 11))
        return [float(x) for x in np.linspace(f_low, f_high, max(3, f_steps))]

    if scale == "log":
        return [float(x) for x in np.geomspace(low, high, max(3, steps))]
    return [float(x) for x in np.linspace(low, high, max(3, steps))]


def _param_combinations(grids: Dict[str, List[float]]) -> List[Dict[str, float]]:
    keys = sorted(grids.keys())
    combos = []
    for vals in itertools.product(*(grids[k] for k in keys)):
        combos.append({k: float(v) for k, v in zip(keys, vals)})
    return combos


def nested_param_sweep(
    base_oof: np.ndarray,
    base_test: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    transform_fn: Callable[[np.ndarray, Dict[str, float]], np.ndarray],
    search_space: Dict[str, Dict[str, Any]],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    higher_is_better: bool,
    search_indices: Optional[Sequence[int]] = None,
    perturb_fractions: Sequence[float] = (0.05, 0.10),
    min_neighbor_pass_ratio: float = 0.75,
    max_fold_param_cv: float = 0.35,
    min_abs_gain: float = 1e-6,
) -> Dict[str, Any]:
    """Run Stages 1-3 strictly inside Nested K-Fold CV on search_indices ONLY."""
    n = len(y_true)
    if search_indices is None:
        s_idx = np.arange(n, dtype=np.int64)
    else:
        s_idx = np.asarray(search_indices, dtype=np.int64)

    y_s = y_true[s_idx]
    f_s = folds[s_idx]
    base_s = base_oof[s_idx]
    unique_folds = sorted(int(f) for f in np.unique(f_s))

    # Full-length nested OOF output (lockbox slots remain base or get median fold param applied safely without fitting on lockbox!)
    nested_oof = np.array(base_oof, dtype=np.float64, copy=True)

    coarse_grids = {k: _make_grid(v) for k, v in search_space.items()}
    coarse_steps = {}
    for k, g in coarse_grids.items():
        coarse_steps[k] = abs(g[1] - g[0]) if len(g) > 1 else 0.0
    coarse_combos = _param_combinations(coarse_grids)

    fold_best_params: Dict[str, Dict[str, float]] = {}
    fold_details: Dict[str, Dict[str, Any]] = {}
    neighbor_total = 0
    neighbor_passed = 0

    for f in unique_folds:
        val_mask = f_s == f
        tr_mask = ~val_mask

        y_tr, p_tr = y_s[tr_mask], base_s[tr_mask]
        y_va, p_va = y_s[val_mask], base_s[val_mask]
        base_va_score = float(metric_fn(y_va, p_va))

        # Stage 1: Coarse Scan on K-1 training folds ONLY
        best_coarse_param = coarse_combos[0]
        best_coarse_score = -math.inf if higher_is_better else math.inf
        for params in coarse_combos:
            pred_tr = np.asarray(transform_fn(p_tr, params), dtype=np.float64)
            sc = float(metric_fn(y_tr, pred_tr))
            if (sc > best_coarse_score) if higher_is_better else (sc < best_coarse_score):
                best_coarse_score = sc
                best_coarse_param = params

        # Stage 2: Fine Search around coarse winner on K-1 training folds ONLY
        fine_grids = {
            k: _make_grid(search_space[k], fine_center=best_coarse_param[k], coarse_step=coarse_steps[k])
            for k in search_space
        }
        fine_combos = _param_combinations(fine_grids)
        best_fine_param = best_coarse_param
        best_fine_score = best_coarse_score
        for params in fine_combos:
            pred_tr = np.asarray(transform_fn(p_tr, params), dtype=np.float64)
            sc = float(metric_fn(y_tr, pred_tr))
            if (sc > best_fine_score) if higher_is_better else (sc < best_fine_score):
                best_fine_score = sc
                best_fine_param = params

        # Evaluate out-of-fold on held-out fold f
        pred_va = np.asarray(transform_fn(p_va, best_fine_param), dtype=np.float64)
        nested_oof[s_idx[val_mask]] = pred_va
        cand_va_score = float(metric_fn(y_va, pred_va))
        fold_gain = cio.signed_delta(cand_va_score, base_va_score, higher_is_better)

        # Stage 3: Plateau Perturbation Check on held-out fold f
        fold_nb_checks = []
        for k, val in best_fine_param.items():
            low = float(search_space[k]["low"])
            high = float(search_space[k]["high"])
            span = max(high - low, 1e-9)
            for frac in perturb_fractions:
                step = max(abs(val) * float(frac), span * float(frac) * 0.5)
                for sign in (-1.0, 1.0):
                    cand_v = min(high, max(low, val + sign * step))
                    if abs(cand_v - val) < 1e-12:
                        continue
                    nb_params = dict(best_fine_param)
                    nb_params[k] = cand_v
                    nb_pred_va = np.asarray(transform_fn(p_va, nb_params), dtype=np.float64)
                    nb_sc = float(metric_fn(y_va, nb_pred_va))
                    nb_gain = cio.signed_delta(nb_sc, base_va_score, higher_is_better)
                    passed = nb_gain > min_abs_gain
                    neighbor_total += 1
                    if passed:
                        neighbor_passed += 1
                    fold_nb_checks.append({
                        "param": k,
                        "perturbed_value": cand_v,
                        "gain_vs_base": nb_gain,
                        "passed": passed,
                    })

        fold_best_params[str(f)] = best_fine_param
        fold_details[str(f)] = {
            "coarse_best": best_coarse_param,
            "fine_best": best_fine_param,
            "base_val_score": base_va_score,
            "cand_val_score": cand_va_score,
            "fold_gain": fold_gain,
            "neighbor_checks": fold_nb_checks,
        }

    # Aggregate median params across folds for deterministic test inference (and untouched lockbox rows!)
    final_params: Dict[str, float] = {}
    fold_param_cv: Dict[str, float] = {}
    for k in sorted(search_space.keys()):
        vals = [fold_best_params[str(f)][k] for f in unique_folds]
        med = float(np.median(vals))
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        span = max(float(search_space[k]["high"]) - float(search_space[k]["low"]), 1e-9)
        # Use scale-aware CV (normalize by max(|mean|, 0.25*span)) so params near 0 don't divide by ~0
        denom = max(abs(mean_v), 0.25 * span, 1e-9)
        fold_param_cv[k] = float(std_v / denom)
        final_params[k] = med

    # Apply final_params to non-search (lockbox) rows cleanly using ONLY fold-fitted median params (zero lockbox fit!)
    lockbox_mask = np.ones(n, dtype=bool)
    lockbox_mask[s_idx] = False
    if np.any(lockbox_mask):
        nested_oof[lockbox_mask] = np.asarray(transform_fn(base_oof[lockbox_mask], final_params), dtype=np.float64)

    # Test prediction using exact final_params
    transformed_test = np.asarray(transform_fn(base_test, final_params), dtype=np.float64)

    # Parity check subset: pick first search fold and pass through exact test transform_fn(final_params)
    # Note: for parity verification against nested OOF, verify fold-specific transform matches identically
    parity_fold = unique_folds[0]
    parity_indices = s_idx[f_s == parity_fold]
    parity_val_pred = np.asarray(
        transform_fn(base_oof[parity_indices], fold_best_params[str(parity_fold)]),
        dtype=np.float64,
    )

    neighbor_pass_ratio = (neighbor_passed / float(neighbor_total)) if neighbor_total > 0 else 0.0
    max_param_cv_observed = max(fold_param_cv.values()) if fold_param_cv else 0.0

    base_search_score = float(metric_fn(y_s, base_s))
    nested_search_score = float(metric_fn(y_s, nested_oof[s_idx]))
    overall_gain = cio.signed_delta(nested_search_score, base_search_score, higher_is_better)

    plateau_passed = bool(
        overall_gain > min_abs_gain
        and neighbor_pass_ratio >= min_neighbor_pass_ratio
        and max_param_cv_observed <= max_fold_param_cv
    )

    summary = {
        "search_space": search_space,
        "coarse_grid_size": len(coarse_combos),
        "n_folds": len(unique_folds),
        "base_search_score": base_search_score,
        "nested_search_score": nested_search_score,
        "nested_gain": overall_gain,
        "final_test_params_median": final_params,
        "fold_best_params": fold_best_params,
        "fold_param_cv": fold_param_cv,
        "max_fold_param_cv": max_param_cv_observed,
        "max_fold_param_cv_limit": max_fold_param_cv,
        "neighbor_passed": neighbor_passed,
        "neighbor_total": neighbor_total,
        "neighbor_pass_ratio": neighbor_pass_ratio,
        "min_neighbor_pass_ratio": min_neighbor_pass_ratio,
        "plateau_passed": plateau_passed,
        "fold_details": fold_details,
    }

    return {
        "nested_oof": nested_oof,
        "transformed_test": transformed_test,
        "parity_val_indices": parity_indices,
        "parity_val_pred": parity_val_pred,
        "summary": summary,
    }


def leave_one_out_ablation(
    step_names: Sequence[str],
    eval_chain_fn: Callable[[Sequence[str]], float],
    higher_is_better: bool,
    min_abs_gain: float = 1e-6,
) -> Dict[str, Any]:
    """Stage 4: Leave-One-Out ablation on a multi-step post-processing chain."""
    full_names = list(step_names)
    full_score = float(eval_chain_fn(full_names))
    results = []
    redundant_steps = []

    for i, name in enumerate(full_names):
        reduced = full_names[:i] + full_names[i + 1 :]
        reduced_score = float(eval_chain_fn(reduced))
        # Contribution of keeping `name` = signed_delta(full, reduced)
        contribution = cio.signed_delta(full_score, reduced_score, higher_is_better)
        keep = contribution > min_abs_gain
        if not keep:
            redundant_steps.append(name)
        results.append({
            "step": name,
            "score_without_step": reduced_score,
            "contribution_of_step": contribution,
            "keep": keep,
        })

    return {
        "full_chain": full_names,
        "full_score": full_score,
        "step_ablations": results,
        "redundant_steps": redundant_steps,
        "ablation_clean": len(redundant_steps) == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect sweep_summary.json plateau status or run LOO summary check")
    parser.add_argument("--sweep-json", required=True, help="Path to sweep_summary.json")
    args = parser.parse_args()
    data = cio.load_json(pathlib.Path(args.sweep_json))
    ok = bool(data.get("plateau_passed", False))
    print(json.dumps({
        "plateau_passed": ok,
        "nested_gain": data.get("nested_gain"),
        "neighbor_pass_ratio": data.get("neighbor_pass_ratio"),
        "max_fold_param_cv": data.get("max_fold_param_cv"),
    }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Shared zero-bloat I/O, metric loading, and statistical primitives for agy2cdx.

Uses Python stdlib + NumPy (no SciPy/PyYAML/scikit-learn required).
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import pathlib
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(json.loads(s))
    return out


def append_jsonl(path: pathlib.Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_locked_metric(comp_dir: pathlib.Path):
    metric_path = comp_dir / "locked" / "metric.py"
    if not metric_path.exists():
        raise FileNotFoundError(f"Locked metric not found: {metric_path}")
    spec = importlib.util.spec_from_file_location("agy2cdx_locked_metric", str(metric_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load metric module from {metric_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_locked_seal(comp_dir: pathlib.Path) -> Tuple[bool, List[Dict[str, Any]]]:
    locked_dir = comp_dir / "locked"
    seal_file = locked_dir / ".sealed"
    if not seal_file.exists():
        return False, [{"file": ".sealed", "error": "UNSEALED"}]
    payload = load_json(seal_file)
    expected: Dict[str, str] = payload.get("hashes") or {}
    mismatches = []
    for name, exp_hash in expected.items():
        p = locked_dir / name
        if not p.exists():
            mismatches.append({"file": name, "error": "MISSING"})
        else:
            actual = sha256_file(p)
            if actual != exp_hash:
                mismatches.append({"file": name, "error": "HASH_MISMATCH", "expected": exp_hash, "actual": actual})
    return len(mismatches) == 0, mismatches


def load_folds(comp_dir: pathlib.Path, cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Return (y_true, folds, groups_or_None) from locked/folds.csv."""
    folds_rel = cfg.get("locked_files", {}).get("folds", "locked/folds.csv")
    folds_path = comp_dir / folds_rel
    if not folds_path.exists():
        raise FileNotFoundError(f"Folds file not found: {folds_path}")

    target_col = cfg.get("target_col", "target")
    fold_col = cfg.get("fold_col", "fold")
    group_col = cfg.get("group_col")

    y_list: List[float] = []
    f_list: List[int] = []
    g_list: List[str] = []

    if folds_path.suffix == ".csv":
        with folds_path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                y_list.append(float(row[target_col]))
                f_list.append(int(float(row[fold_col])))
                if group_col and group_col in row:
                    g_list.append(str(row[group_col]))
    elif folds_path.suffix == ".json":
        obj = load_json(folds_path)
        y_list = [float(v) for v in obj[target_col]]
        f_list = [int(v) for v in obj[fold_col]]
        if group_col and group_col in obj:
            g_list = [str(v) for v in obj[group_col]]
    else:
        raise ValueError(f"Unsupported folds format (use .csv or .json): {folds_path}")

    y_arr = np.asarray(y_list, dtype=np.float64)
    f_arr = np.asarray(f_list, dtype=np.int64)
    g_arr = np.asarray(g_list) if g_list else None
    return y_arr, f_arr, g_arr


def load_array(path: pathlib.Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.asarray(np.load(path), dtype=np.float64).reshape(-1)
    if path.suffix == ".csv":
        vals = []
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            col_idx = -1 if header and len(header) > 1 else 0
            for row in reader:
                if row:
                    vals.append(float(row[col_idx]))
        return np.asarray(vals, dtype=np.float64)
    raise ValueError(f"Unsupported array format: {path}")


def load_lockbox(comp_dir: pathlib.Path, n_samples: int) -> Dict[str, Any]:
    lb_path = comp_dir / "locked" / "lockbox_idx.json"
    if not lb_path.exists():
        return {
            "enabled": False,
            "search_indices": list(range(n_samples)),
            "lockbox_indices": [],
        }
    return load_json(lb_path)


def eval_with_mode(
    metric_mod,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    folds: np.ndarray,
    eval_mode: Optional[str] = None,
) -> Tuple[float, Dict[str, float]]:
    """Compute overall CV (respecting EVAL_MODE) and per-fold scores."""
    mode = eval_mode or getattr(metric_mod, "EVAL_MODE", "overall_oof")
    unique_folds = sorted(int(f) for f in np.unique(folds))
    fold_scores: Dict[str, float] = {}
    for f in unique_folds:
        mask = folds == f
        fold_scores[str(f)] = float(metric_mod.compute_metric(y_true[mask], y_pred[mask]))

    if mode == "mean_fold":
        overall = float(np.mean(list(fold_scores.values())))
    else:
        overall = float(metric_mod.compute_metric(y_true, y_pred))
    return overall, fold_scores


def signed_delta(candidate: float, baseline: float, higher_is_better: bool) -> float:
    return (candidate - baseline) if higher_is_better else (baseline - candidate)


def ks_2samp_stat(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic using pure NumPy."""
    a_s = np.sort(np.asarray(a, dtype=np.float64).reshape(-1))
    b_s = np.sort(np.asarray(b, dtype=np.float64).reshape(-1))
    if len(a_s) == 0 or len(b_s) == 0:
        return 1.0
    combined = np.concatenate([a_s, b_s])
    cdf_a = np.searchsorted(a_s, combined, side="right") / float(len(a_s))
    cdf_b = np.searchsorted(b_s, combined, side="right") / float(len(b_s))
    return float(np.max(np.abs(cdf_a - cdf_b)))


def paired_bootstrap_ci(
    y_true: np.ndarray,
    pred_cand: np.ndarray,
    pred_base: np.ndarray,
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    higher_is_better: bool,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    n_looks: int = 1,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI on signed gain (candidate vs baseline), with Bonferroni --looks adjustment."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    eff_alpha = max(1e-4, min(0.5, alpha / max(1, int(n_looks))))

    deltas = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        # Guard against single-class resample for classification metrics like ROC AUC
        try:
            s_c = float(metric_fn(y_b, pred_cand[idx]))
            s_b = float(metric_fn(y_b, pred_base[idx]))
            deltas[b] = signed_delta(s_c, s_b, higher_is_better)
        except Exception:
            deltas[b] = 0.0

    ci_low = float(np.quantile(deltas, eff_alpha / 2.0))
    ci_high = float(np.quantile(deltas, 1.0 - eff_alpha / 2.0))
    p_non_improve = float(np.mean(deltas <= 0.0))
    return {
        "mean_delta": float(np.mean(deltas)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "effective_alpha": eff_alpha,
        "n_looks": int(n_looks),
        "p_non_improve": p_non_improve,
        "significant_gain": bool(ci_low > 0.0),
    }


def distribution_summary(arr: np.ndarray) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    return {
        "count": int(len(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "p05": float(np.quantile(a, 0.05)),
        "p50": float(np.quantile(a, 0.50)),
        "p95": float(np.quantile(a, 0.95)),
        "max": float(np.max(a)),
    }


def surgical_diagnostics(
    y_true: np.ndarray,
    base_oof: np.ndarray,
    cand_oof: np.ndarray,
    base_test: Optional[np.ndarray] = None,
    cand_test: Optional[np.ndarray] = None,
    change_eps: float = 1e-6,
    sample_loss_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Measure Minimally Invasive Surgery restraint & collateral damage.

    Computes modification_rate, helped vs hurt counts, surgical_precision
    (`n_helped / (n_helped + n_hurt)`), collateral_damage_rate, shift magnitude,
    and OOF-vs-Test modification rate consistency.
    """
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    b = np.asarray(base_oof, dtype=np.float64).reshape(-1)
    c = np.asarray(cand_oof, dtype=np.float64).reshape(-1)

    diff = np.abs(c - b)
    mod_mask = diff > change_eps
    n_total = int(len(y))
    n_modified = int(np.sum(mod_mask))
    mod_rate = float(n_modified / max(1, n_total))

    if sample_loss_fn is not None:
        base_err = np.asarray(sample_loss_fn(y, b), dtype=np.float64).reshape(-1)
        cand_err = np.asarray(sample_loss_fn(y, c), dtype=np.float64).reshape(-1)
    else:
        base_err = np.abs(y - b)
        cand_err = np.abs(y - c)

    err_delta = cand_err - base_err  # negative means candidate helped (lower error)
    n_helped = int(np.sum(mod_mask & (err_delta < -1e-12)))
    n_hurt = int(np.sum(mod_mask & (err_delta > 1e-12)))
    n_neutral = int(n_modified - n_helped - n_hurt)
    n_decisive = n_helped + n_hurt

    surgical_precision = (float(n_helped) / float(n_decisive)) if n_decisive > 0 else None
    collateral_damage_rate = (float(n_hurt) / float(n_decisive)) if n_decisive > 0 else None
    win_loss_ratio = (float(n_helped) / float(max(1, n_hurt))) if n_decisive > 0 else None

    if float(np.std(b)) > 1e-12 and float(np.std(c)) > 1e-12:
        corr = float(np.corrcoef(b, c)[0, 1])
    else:
        corr = 1.0 if n_modified == 0 else 0.0

    out: Dict[str, Any] = {
        "change_eps": change_eps,
        "n_total": n_total,
        "n_modified": n_modified,
        "modification_rate": round(mod_rate, 6),
        "n_helped": n_helped,
        "n_hurt": n_hurt,
        "n_neutral": n_neutral,
        "surgical_precision": round(surgical_precision, 6) if surgical_precision is not None else None,
        "collateral_damage_rate": round(collateral_damage_rate, 6) if collateral_damage_rate is not None else None,
        "win_loss_ratio": round(win_loss_ratio, 4) if win_loss_ratio is not None else None,
        "mean_abs_shift": float(np.mean(diff)),
        "p99_abs_shift": float(np.quantile(diff, 0.99)),
        "max_abs_shift": float(np.max(diff)),
        "pearson_corr_with_base": round(corr, 6),
    }

    if base_test is not None and cand_test is not None:
        bt = np.asarray(base_test, dtype=np.float64).reshape(-1)
        ct = np.asarray(cand_test, dtype=np.float64).reshape(-1)
        if len(bt) == len(ct) and len(bt) > 0:
            test_mod_mask = np.abs(ct - bt) > change_eps
            test_mod_rate = float(np.sum(test_mod_mask) / len(bt))
            out["test_n_modified"] = int(np.sum(test_mod_mask))
            out["test_modification_rate"] = round(test_mod_rate, 6)
            if mod_rate > 1e-9:
                out["test_oof_mod_rate_ratio"] = round(test_mod_rate / mod_rate, 4)
            else:
                out["test_oof_mod_rate_ratio"] = 1.0 if test_mod_rate <= 1e-9 else float("inf")
    return out

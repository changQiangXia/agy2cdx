#!/usr/bin/env python3
"""Immutable Official Competition Metric Template (locked/metric.py).

Instructions for Phase 0:
1. Implement `compute_metric(y_true, y_pred)` matching the EXACT official Kaggle metric.
2. Set `HIGHER_IS_BETTER` and `EVAL_MODE` ('overall_oof' or 'mean_fold').
3. Implement `run_unit_tests()` with official examples and edge cases.
4. Run `python3 locked/metric.py --self-test`.
5. Lock the file (`chmod a-w locked/metric.py`) and record its SHA-256 in competition_config.json.
   After Phase 0, PreToolUse Hook forbids editing locked/*!
"""

from __future__ import annotations

import math
import sys
from typing import Sequence

METRIC_NAME = "rmse"
HIGHER_IS_BETTER = False  # Set True for AUC/F1/Accuracy/QWK/R2; False for RMSE/MAE/LogLoss
EVAL_MODE = "overall_oof"  # 'overall_oof' or 'mean_fold'


def compute_metric(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute official competition metric. Replace with exact Kaggle implementation."""
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)}, len(y_pred)={len(y_pred)}")
    if METRIC_NAME == "rmse":
        return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(y_true, y_pred)) / n)
    if METRIC_NAME == "mae":
        return sum(abs(float(a) - float(b)) for a, b in zip(y_true, y_pred)) / n
    if METRIC_NAME == "logloss":
        eps = 1e-15
        total = 0.0
        for a, b in zip(y_true, y_pred):
            p = min(max(float(b), eps), 1.0 - eps)
            y = float(a)
            total += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
        return total / n
    if METRIC_NAME == "roc_auc":
        pairs = sorted(zip((float(p) for p in y_pred), (float(y) for y in y_true)), key=lambda t: t[0])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[k] = avg_rank
            i = j + 1
        n_pos = sum(1 for _, y in pairs if y >= 0.5)
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError("ROC AUC undefined with single class")
        pos_rank_sum = sum(r for r, (_, y) in zip(ranks, pairs) if y >= 0.5)
        return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    raise NotImplementedError(f"Implement official metric '{METRIC_NAME}' before locking.")


def is_better(candidate: float, baseline: float) -> bool:
    return (candidate > baseline) if HIGHER_IS_BETTER else (candidate < baseline)


def signed_improvement(candidate: float, baseline: float) -> float:
    """Positive always means candidate improved over baseline."""
    return (candidate - baseline) if HIGHER_IS_BETTER else (baseline - candidate)


def run_unit_tests() -> None:
    if METRIC_NAME == "rmse":
        assert abs(compute_metric([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) - 0.0) < 1e-12
        assert abs(compute_metric([0.0, 2.0], [1.0, 1.0]) - 1.0) < 1e-12
    elif METRIC_NAME == "roc_auc":
        assert abs(compute_metric([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-12
        assert abs(compute_metric([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-12
    print(f"metric_self_test PASSED ({METRIC_NAME}, higher_is_better={HIGHER_IS_BETTER})")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_unit_tests()
    else:
        print(f"Metric={METRIC_NAME} higher_is_better={HIGHER_IS_BETTER} eval_mode={EVAL_MODE}")

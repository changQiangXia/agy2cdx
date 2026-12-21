#!/usr/bin/env python3
"""Reusable Nested-CV Trick Module Contract.

Every promoted module in `tricks_vault/lib/` MUST follow this interface:
- Define `TRICK_META` (metadata & applicable metrics/tasks)
- Define `SEARCH_SPACE` (never hardcode single-competition magic numbers)
- Implement `fit_transform_nested` or `fit(preds_train, y_train, metric_fn, higher_is_better)` + `transform(preds, params)`
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Sequence

TRICK_META = {
    "trick_id": "example_trick",
    "category": "postprocess",
    "applicable_metrics": ["rmse"],
    "applicable_tasks": ["all"],
}

SEARCH_SPACE: Dict[str, Any] = {
    # Example: "alpha": {"type": "linear", "low": 0.5, "high": 1.5, "steps": 21}
}


def fit(
    preds_train: Sequence[float],
    y_train: Sequence[float],
    metric_fn: Callable[[Sequence[float], Sequence[float]], float],
    higher_is_better: bool,
    search_space: Dict[str, Any] | None = None,
) -> Dict[str, float]:
    """Fit parameters STRICTLY on training-fold OOF predictions (K-1 folds)."""
    raise NotImplementedError("Implement fit() using search_space without hardcoded magic constants.")


def transform(preds: Sequence[float], params: Dict[str, float]) -> list[float]:
    """Apply fitted parameters deterministically to held-out val or test predictions."""
    raise NotImplementedError("Implement transform() deterministically.")

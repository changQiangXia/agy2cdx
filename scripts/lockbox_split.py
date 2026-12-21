#!/usr/bin/env python3
"""Create Phase-0 Read-Only 10% OOF Lockbox Holdout Index (locked/lockbox_idx.json).

When n_samples >= lockbox_min_samples (default 5000), deterministically holds out
10% of rows (balanced across folds, and group-respecting if group_col is present)
as a SEALED Lockbox. All experiment iteration & parameter searches operate ONLY on
the remaining 90% search_indices. The Lockbox is opened AT MOST ONCE at Graduation
Gate to catch multiple-hypothesis overfitting (Winner's Curse), even on zero-training
reconstructed OOFs!

Usage:
  python3 scripts/lockbox_split.py --comp-dir <comp_dir> [--seed 202604]
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import pathlib
import random
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Create Phase-0 OOF Lockbox split")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--seed", type=int, default=202604)
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    val_cfg = cfg.get("validation", {})
    min_samples = int(val_cfg.get("lockbox_min_samples", 5000))
    frac = float(val_cfg.get("lockbox_fraction", 0.10))
    max_opens = int(val_cfg.get("lockbox_max_opens", 1))

    y_true, folds, groups = cio.load_folds(comp_dir, cfg)
    n = len(y_true)
    rng = random.Random(args.seed)

    if n < min_samples:
        payload = {
            "enabled": False,
            "reason": f"n_samples ({n}) < lockbox_min_samples ({min_samples}); use full Nested OOF + tightened Bootstrap CI.",
            "n_samples": n,
            "search_indices": list(range(n)),
            "lockbox_indices": [],
            "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "max_opens": max_opens,
        }
    else:
        lockbox_idx: list[int] = []
        search_idx: list[int] = []

        if groups is not None:
            # Group-safe holdout per fold
            fold_to_groups: dict[int, dict[str, list[int]]] = collections.defaultdict(
                lambda: collections.defaultdict(list)
            )
            for i in range(n):
                fold_to_groups[int(folds[i])][str(groups[i])].append(i)
            for f in sorted(fold_to_groups):
                g_keys = sorted(fold_to_groups[f].keys())
                rng.shuffle(g_keys)
                target_cnt = max(1, int(round(sum(len(v) for v in fold_to_groups[f].values()) * frac)))
                cur_cnt = 0
                for gk in g_keys:
                    idxs = fold_to_groups[f][gk]
                    if cur_cnt < target_cnt:
                        lockbox_idx.extend(idxs)
                        cur_cnt += len(idxs)
                    else:
                        search_idx.extend(idxs)
        else:
            fold_to_idx: dict[int, list[int]] = collections.defaultdict(list)
            for i in range(n):
                fold_to_idx[int(folds[i])].append(i)
            for f in sorted(fold_to_idx):
                idxs = list(fold_to_idx[f])
                rng.shuffle(idxs)
                k = max(1, int(round(len(idxs) * frac)))
                lockbox_idx.extend(idxs[:k])
                search_idx.extend(idxs[k:])

        lockbox_idx.sort()
        search_idx.sort()
        payload = {
            "enabled": True,
            "seed": args.seed,
            "n_samples": n,
            "lockbox_fraction_actual": round(len(lockbox_idx) / float(n), 5),
            "n_search": len(search_idx),
            "n_lockbox": len(lockbox_idx),
            "group_safe": groups is not None,
            "search_indices": search_idx,
            "lockbox_indices": lockbox_idx,
            "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "max_opens": max_opens,
        }

    out_path = comp_dir / "locked" / "lockbox_idx.json"
    cio.save_json(out_path, payload)
    summary = {k: v for k, v in payload.items() if k not in ("search_indices", "lockbox_indices")}
    summary["output_path"] = str(out_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

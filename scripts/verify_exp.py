#!/usr/bin/env python3
"""Deterministic Sanity, Leakage, Inference Parity & Distribution Gate (verify_exp.py).

Checks every experiment artifact BEFORE evaluate.py accepts it:
  1. Sealed locked/ SHA-256 integrity (zero tampering)
  2. oof_pred & test_pred existence, shape, zero NaN/Inf, non-degenerate variance
  3. Inference Parity Probe: max(|oof[parity_idx] - parity_val_pred|) <= 1e-5
  4. OOF vs Test distribution alignment (2-sample KS test + quantiles)
  5. Lockbox contamination static scan across experiments/<exp_id>/*.py
  6. Optional CSV submission guard (columns, row count, ID alignment, zero NaNs)

Usage:
  python3 scripts/verify_exp.py --comp-dir DIR --exp-id ID \
      --oof PATH --test PATH \
      [--parity-pred PATH --parity-idx PATH] \
      [--submission-csv PATH] [--skip-parity-for-anchor]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import re
import sys
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


LOCKBOX_REF_RE = re.compile(r"\blockbox_idx\b|\blockbox_indices\b")


def check_submission_csv(sub_path: pathlib.Path, sample_path: pathlib.Path) -> Dict[str, Any]:
    errors: List[str] = []
    if not sub_path.exists():
        return {"ok": False, "errors": [f"Submission file missing: {sub_path}"]}
    if not sample_path.exists():
        return {"ok": True, "warnings": [f"sample_submission.csv not found at {sample_path}; skipped exact schema match."]}

    with sub_path.open(newline="", encoding="utf-8-sig") as fh:
        sub_rows = list(csv.reader(fh))
    with sample_path.open(newline="", encoding="utf-8-sig") as fh:
        smp_rows = list(csv.reader(fh))

    if not sub_rows or not smp_rows:
        return {"ok": False, "errors": ["Empty submission or sample_submission CSV."]}
    if sub_rows[0] != smp_rows[0]:
        errors.append(f"Header mismatch: got {sub_rows[0]}, expected {smp_rows[0]}")
    if len(sub_rows) != len(smp_rows):
        errors.append(f"Row count mismatch: got {len(sub_rows)-1}, expected {len(smp_rows)-1}")
    else:
        for i in range(1, len(sub_rows)):
            if sub_rows[i][0] != smp_rows[i][0]:
                errors.append(f"ID mismatch at row {i}: got {sub_rows[i][0]}, expected {smp_rows[i][0]}")
                break
            for val in sub_rows[i][1:]:
                try:
                    fv = float(val)
                    if not np.isfinite(fv):
                        errors.append(f"Non-finite value at row {i}: {val}")
                        break
                except ValueError:
                    errors.append(f"Non-numeric prediction at row {i}: {val}")
                    break
            if errors:
                break

    return {"ok": len(errors) == 0, "errors": errors, "rows_checked": max(0, len(sub_rows) - 1)}


def scan_lockbox_contamination(exp_dir: pathlib.Path) -> List[str]:
    hits = []
    if not exp_dir.exists():
        return hits
    for py_file in sorted(exp_dir.rglob("*.py")):
        txt = py_file.read_text(encoding="utf-8", errors="replace")
        if LOCKBOX_REF_RE.search(txt):
            hits.append(str(py_file.name))
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify experiment artifacts, parity, distribution, and lockbox safety")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--parity-pred", default="")
    parser.add_argument("--parity-idx", default="")
    parser.add_argument("--submission-csv", default="")
    parser.add_argument("--skip-parity-for-anchor", action="store_true")
    parser.add_argument("--base-test", default="", help="Optional baseline test_pred.npy to verify test_modification_rate consistency")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    sanity_cfg = cfg.get("sanity", {})
    parity_atol = float(sanity_cfg.get("inference_parity_atol", 1e-5))
    ks_warn = float(sanity_cfg.get("ks_shift_warn_threshold", 0.10))
    ks_fail = float(sanity_cfg.get("ks_shift_fail_threshold", 0.25))

    exp_dir = comp_dir / "experiments" / args.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    oof_path = pathlib.Path(args.oof).resolve()
    test_path = pathlib.Path(args.test).resolve()

    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. Locked seal verification
    seal_ok, seal_mismatches = cio.verify_locked_seal(comp_dir)
    checks["locked_seal"] = {"ok": seal_ok, "mismatches": seal_mismatches}
    if not seal_ok:
        errors.append(f"LOCKED_TAMPER_OR_UNSEALED: {seal_mismatches}")

    # 2. Load folds & arrays
    y_true, folds, _ = cio.load_folds(comp_dir, cfg)
    if not oof_path.exists():
        errors.append(f"OOF file missing: {oof_path}")
        oof = np.array([])
    else:
        oof = cio.load_array(oof_path)
    if not test_path.exists():
        errors.append(f"Test pred file missing: {test_path}")
        test_pred = np.array([])
    else:
        test_pred = cio.load_array(test_path)

    # 3. Shape, finite, variance checks
    if len(oof) > 0:
        if len(oof) != len(y_true):
            errors.append(f"OOF length mismatch: got {len(oof)}, expected {len(y_true)}")
        if not np.all(np.isfinite(oof)):
            errors.append(f"OOF contains {int(np.sum(~np.isfinite(oof)))} NaN/Inf values")
        if float(np.std(oof)) < 1e-12:
            errors.append("OOF predictions are constant (std == 0)")

    if len(test_pred) > 0:
        if not np.all(np.isfinite(test_pred)):
            errors.append(f"Test predictions contain {int(np.sum(~np.isfinite(test_pred)))} NaN/Inf values")
        if float(np.std(test_pred)) < 1e-12:
            errors.append("Test predictions are constant (std == 0)")

    checks["oof_sha256"] = cio.sha256_file(oof_path) if oof_path.exists() else None
    checks["test_sha256"] = cio.sha256_file(test_path) if test_path.exists() else None

    # 4. Inference Parity Probe (< 1e-5)
    if args.parity_pred and args.parity_idx:
        pp_path = pathlib.Path(args.parity_pred).resolve()
        pi_path = pathlib.Path(args.parity_idx).resolve()
        if not pp_path.exists() or not pi_path.exists():
            errors.append("Parity files specified but missing.")
            checks["inference_parity"] = {"ok": False}
        else:
            p_pred = cio.load_array(pp_path)
            p_idx = np.asarray(np.load(pi_path), dtype=np.int64).reshape(-1)
            if len(p_pred) != len(p_idx) or len(p_idx) == 0:
                errors.append("Parity array length mismatch or empty.")
                checks["inference_parity"] = {"ok": False}
            else:
                max_diff = float(np.max(np.abs(oof[p_idx] - p_pred)))
                parity_ok = max_diff <= parity_atol
                checks["inference_parity"] = {
                    "ok": parity_ok,
                    "n_checked": int(len(p_idx)),
                    "max_abs_diff": max_diff,
                    "atol": parity_atol,
                }
                if not parity_ok:
                    errors.append(
                        f"INFERENCE_PARITY_FAIL: max(|oof - test_fn(val)|) = {max_diff:.3e} > {parity_atol:.1e}"
                    )
    elif args.skip_parity_for_anchor:
        checks["inference_parity"] = {"ok": True, "skipped": "anchor_public_oof"}
    else:
        errors.append("INFERENCE_PARITY_MISSING: Must provide --parity-pred and --parity-idx (mandatory for all non-anchor experiments).")
        checks["inference_parity"] = {"ok": False, "missing": True}

    # 5. OOF vs Test Distribution KS Check
    if len(oof) > 0 and len(test_pred) > 0 and np.all(np.isfinite(oof)) and np.all(np.isfinite(test_pred)):
        ks_stat = cio.ks_2samp_stat(oof, test_pred)
        dist_ok = ks_stat < ks_fail
        checks["distribution_alignment"] = {
            "ok": dist_ok,
            "ks_stat": round(ks_stat, 6),
            "ks_warn_threshold": ks_warn,
            "ks_fail_threshold": ks_fail,
            "oof_summary": cio.distribution_summary(oof),
            "test_summary": cio.distribution_summary(test_pred),
        }
        if ks_stat >= ks_fail:
            errors.append(f"OOF_TEST_DISTRIBUTION_FAIL: KS={ks_stat:.4f} >= {ks_fail} (likely inference/scaling bug or severe shift).")
        elif ks_stat >= ks_warn:
            warnings.append(f"OOF_TEST_DISTRIBUTION_WARN: KS={ks_stat:.4f} >= {ks_warn}; inspect shift carefully.")

    # 6. Lockbox contamination static scan
    lb_hits = scan_lockbox_contamination(exp_dir)
    checks["lockbox_static_scan"] = {"ok": len(lb_hits) == 0, "flagged_files": lb_hits}
    if lb_hits:
        errors.append(f"LOCKBOX_CONTAMINATION: Experiment code references lockbox_idx in {lb_hits}")

    # 7. Optional Submission CSV Check
    if args.submission_csv:
        sub_res = check_submission_csv(
            pathlib.Path(args.submission_csv).resolve(),
            pathlib.Path(cfg.get("sample_submission_path", "")),
        )
        checks["submission_csv"] = sub_res
        if not sub_res.get("ok", False):
            errors.extend(sub_res.get("errors", ["Submission CSV check failed"]))

    # 8. Optional Test-vs-Base Modification Rate Check (detects silent over-triggering on test)
    if args.base_test and len(test_pred) > 0:
        bt_path = pathlib.Path(args.base_test).resolve()
        if bt_path.exists():
            bt = cio.load_array(bt_path)
            if len(bt) == len(test_pred):
                eps = float(cfg.get("surgical", {}).get("change_eps", 1e-6))
                t_mod = int(np.sum(np.abs(test_pred - bt) > eps))
                checks["test_modification"] = {
                    "ok": True,
                    "n_modified": t_mod,
                    "n_total": int(len(test_pred)),
                    "test_modification_rate": round(t_mod / float(len(test_pred)), 6),
                }

    status = "PASS" if len(errors) == 0 else "FAIL"
    report = {
        "exp_id": args.exp_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": status,
        "oof_path": str(oof_path),
        "test_path": str(test_path),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
    }
    out_path = exp_dir / "verify_report.json"
    cio.save_json(out_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

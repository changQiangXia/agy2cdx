#!/usr/bin/env python3
"""End-to-End Submission Kernel Packaging Parity & Chaos Stress Test (kernel_chaos_test.py).

Catches the #1 causes of Kaggle `Submission Scoring Error` / `Notebook Threw Exception`
BEFORE spending a daily submission slot:
  1. Offline Environment Enforcement: scrubs HTTP/HTTPS proxies & Kaggle credentials so
     accidental online dependencies fail immediately locally.
  2. Packaging Parity Test (Clean Public Test): runs the actual packaged `submission_kernel/`
     entrypoint on the real public test data, validates `submission.csv` schema/IDs/finiteness,
     and asserts `max(|sub_pred - best_test_pred|) <= 1e-5` (catches silent drift between
     `experiments/<best>/` and `submission_kernel/`!).
  3. Synthetic Chaos Stress Test (Hidden-Test Emulation): builds a mutated chaos `test.csv`
     with injected NaNs (numeric & text), unseen categories, extreme values, shuffled IDs,
     and expanded row count (`--chaos-scale`, default 3x), runs the packaged kernel on it,
     and verifies exit code 0, valid non-NaN `submission.csv`, exact shuffled ID alignment,
     and peak RSS RAM within Kaggle's limit (default 30 GB).

Supported kernel invocation interface:
  The packaged script/command (`--kernel-cmd`) receives two environment variables:
    `AGY2CDX_TEST_CSV`   -> path to test CSV (real public test in Pass 1, chaos test in Pass 2)
    `AGY2CDX_OUT_CSV`    -> path where the kernel must write `submission.csv`
    `AGY2CDX_SAMPLE_CSV` -> path to matching sample_submission.csv

Usage:
  python3 scripts/kernel_chaos_test.py --comp-dir DIR --exp-id ID \
      --kernel-cmd "python3 submission_kernel/infer.py" \
      --test-csv data/test.csv --best-test-pred experiments/exp_004/test_pred.npy \
      [--chaos-scale 3] [--ram-limit-gb 30.0]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import pathlib
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def read_csv_rows(path: pathlib.Path) -> Tuple[List[str], List[List[str]]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows[0], rows[1:]


def validate_submission_against_sample(sub_path: pathlib.Path, sample_path: pathlib.Path) -> Tuple[bool, List[str], np.ndarray]:
    errors: List[str] = []
    if not sub_path.exists():
        return False, [f"Output submission not created: {sub_path}"], np.array([])
    sub_hdr, sub_rows = read_csv_rows(sub_path)
    smp_hdr, smp_rows = read_csv_rows(sample_path)
    if sub_hdr != smp_hdr:
        errors.append(f"Header mismatch: got {sub_hdr}, expected {smp_hdr}")
    if len(sub_rows) != len(smp_rows):
        errors.append(f"Row count mismatch: got {len(sub_rows)}, expected {len(smp_rows)}")
        return False, errors, np.array([])

    preds: List[float] = []
    for i, (sr, mr) in enumerate(zip(sub_rows, smp_rows)):
        if len(sr) != len(smp_hdr):
            errors.append(f"Column count mismatch at row {i}")
            break
        if sr[0] != mr[0]:
            errors.append(f"ID alignment mismatch at row {i}: got '{sr[0]}', expected '{mr[0]}'")
            break
        try:
            v = float(sr[-1])
            if not np.isfinite(v):
                errors.append(f"Non-finite prediction at row {i}: '{sr[-1]}'")
                break
            preds.append(v)
        except ValueError:
            errors.append(f"Non-numeric prediction at row {i}: '{sr[-1]}'")
            break
    return len(errors) == 0, errors, np.asarray(preds, dtype=np.float64)


def build_chaos_dataset(
    test_csv: pathlib.Path,
    sample_csv: pathlib.Path,
    out_test_csv: pathlib.Path,
    out_sample_csv: pathlib.Path,
    scale: int = 3,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Mutate test.csv into a hostile hidden-test simulation (NaNs, unseen tokens, extremes, shuffled IDs, scale x)."""
    rng = random.Random(seed)
    t_hdr, t_rows = read_csv_rows(test_csv)
    s_hdr, s_rows = read_csv_rows(sample_csv)
    n_orig = len(t_rows)
    if n_orig == 0:
        raise ValueError("test.csv has 0 rows")

    # Classify each non-ID column as numeric vs string
    col_is_num = [False] * len(t_hdr)
    col_stats: Dict[int, Tuple[float, float]] = {}
    for c in range(1, len(t_hdr)):
        nums = []
        for r in t_rows[: min(500, n_orig)]:
            if c < len(r) and r[c].strip() != "":
                try:
                    nums.append(float(r[c]))
                except ValueError:
                    nums = []
                    break
        if nums:
            col_is_num[c] = True
            col_stats[c] = (min(nums), max(nums))

    expanded_t: List[List[str]] = []
    expanded_s: List[List[str]] = []
    n_nan_injected = 0
    n_unseen_injected = 0
    n_extreme_injected = 0

    for rep in range(max(1, scale)):
        for i in range(n_orig):
            row = list(t_rows[i])
            s_row = list(s_rows[i]) if i < len(s_rows) else [row[0]] + ["0.0"] * (len(s_hdr) - 1)
            new_id = f"chaos_{rep}_{row[0]}"
            row[0] = new_id
            s_row[0] = new_id

            # Inject controlled chaos into 15% of repeated rows
            if rep > 0 or (i % 7 == 0):
                for c in range(1, len(row)):
                    roll = rng.random()
                    if roll < 0.08:
                        row[c] = ""  # Missing / NaN cell
                        n_nan_injected += 1
                    elif col_is_num[c] and roll < 0.13:
                        lo, hi = col_stats[c]
                        span = max(abs(hi - lo), 1.0)
                        row[c] = f"{hi + 5.0 * span:.6f}"
                        n_extreme_injected += 1
                    elif (not col_is_num[c]) and roll < 0.15:
                        row[c] = "__UNSEEN_CHAOS_TOKEN_999__" if (i % 2 == 0) else ""
                        n_unseen_injected += 1

            expanded_t.append(row)
            expanded_s.append(s_row)

    # Shuffle row order to guarantee kernel does not assume sorted IDs or positional index matching
    perm = list(range(len(expanded_t)))
    rng.shuffle(perm)
    shuffled_t = [expanded_t[p] for p in perm]
    shuffled_s = [expanded_s[p] for p in perm]

    with out_test_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(t_hdr)
        w.writerows(shuffled_t)
    with out_sample_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(s_hdr)
        w.writerows(shuffled_s)

    return {
        "orig_rows": n_orig,
        "chaos_rows": len(shuffled_t),
        "scale": scale,
        "shuffled": True,
        "n_nan_injected": n_nan_injected,
        "n_unseen_tokens_injected": n_unseen_injected,
        "n_extreme_values_injected": n_extreme_injected,
    }


def run_offline_kernel(
    kernel_cmd: str,
    cwd: pathlib.Path,
    test_csv: pathlib.Path,
    sample_csv: pathlib.Path,
    out_csv: pathlib.Path,
    timeout_sec: int = 600,
) -> Dict[str, Any]:
    """Run packaged kernel in scrubbed offline env and capture wall time + child peak RSS."""
    env = dict(os.environ)
    for secret in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(secret, None)
    env["AGY2CDX_TEST_CSV"] = str(test_csv)
    env["AGY2CDX_SAMPLE_CSV"] = str(sample_csv)
    env["AGY2CDX_OUT_CSV"] = str(out_csv)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    before_ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            kernel_cmd,
            shell=True,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        elapsed = time.monotonic() - t0
        after_ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        # macOS reports ru_maxrss in bytes; Linux reports kilobytes
        peak_raw = max(before_ru, after_ru)
        peak_mb = (peak_raw / (1024.0 * 1024.0)) if sys.platform == "darwin" else (peak_raw / 1024.0)
        return {
            "returncode": proc.returncode,
            "elapsed_sec": round(elapsed, 4),
            "peak_rss_mb": round(peak_mb, 2),
            "stdout_tail": proc.stdout[-600:],
            "stderr_tail": proc.stderr[-800:],
            "timed_out": False,
        }
    except subprocess.TimeoutExpired:
        return {
            "returncode": 124,
            "elapsed_sec": float(timeout_sec),
            "peak_rss_mb": None,
            "stdout_tail": "",
            "stderr_tail": f"Kernel timed out after {timeout_sec}s",
            "timed_out": True,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end packaging parity & chaos stress test for submission_kernel/")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--kernel-cmd", required=True, help="Shell command executing packaged submission kernel")
    parser.add_argument("--test-csv", required=True, help="Path to public test.csv")
    parser.add_argument("--sample-csv", default="", help="Path to sample_submission.csv (defaults to competition_config)")
    parser.add_argument("--best-test-pred", required=True, help="Path to verified experiments/<exp_id>/test_pred.npy")
    parser.add_argument("--chaos-scale", type=int, default=3, help="Row expansion multiplier for chaos stress pass")
    parser.add_argument("--ram-limit-gb", type=float, default=30.0, help="Kaggle CPU RAM limit in GB (default 30 GB)")
    parser.add_argument("--timeout-sec", type=int, default=600)
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    atol = float(cfg.get("sanity", {}).get("inference_parity_atol", 1e-5))
    test_csv = pathlib.Path(args.test_csv).resolve()
    sample_csv = pathlib.Path(args.sample_csv).resolve() if args.sample_csv else pathlib.Path(cfg["sample_submission_path"]).resolve()
    best_test_arr = cio.load_array(pathlib.Path(args.best_test_pred).resolve())

    errors: List[str] = []
    warnings: List[str] = []

    with tempfile.TemporaryDirectory(prefix="agy2cdx_chaos_") as td:
        tdir = pathlib.Path(td)

        # Pass 1: Clean Public Test Packaging Parity
        clean_out = tdir / "clean_submission.csv"
        clean_run = run_offline_kernel(args.kernel_cmd, comp_dir, test_csv, sample_csv, clean_out, timeout_sec=args.timeout_sec)
        parity_info: Dict[str, Any] = {"ok": False}
        if clean_run["returncode"] != 0:
            errors.append(f"CLEAN_KERNEL_CRASH (rc={clean_run['returncode']}): {clean_run['stderr_tail']}")
        else:
            ok_fmt, fmt_errs, sub_preds = validate_submission_against_sample(clean_out, sample_csv)
            if not ok_fmt:
                errors.extend([f"CLEAN_SUB_FORMAT: {e}" for e in fmt_errs])
            elif len(sub_preds) != len(best_test_arr):
                errors.append(f"PACKAGING_PARITY_LEN_MISMATCH: sub={len(sub_preds)} vs best_test={len(best_test_arr)}")
            else:
                max_diff = float(np.max(np.abs(sub_preds - best_test_arr)))
                par_ok = max_diff <= atol
                parity_info = {"ok": par_ok, "max_abs_diff": max_diff, "atol": atol, "n_rows": int(len(sub_preds))}
                if not par_ok:
                    errors.append(f"PACKAGING_PARITY_DRIFT: max(|kernel_sub - best_test_pred|) = {max_diff:.3e} > {atol:.1e}")

        # Pass 2: Synthetic Hostile Chaos Stress Test
        chaos_test = tdir / "chaos_test.csv"
        chaos_sample = tdir / "chaos_sample.csv"
        chaos_out = tdir / "chaos_submission.csv"
        chaos_meta = build_chaos_dataset(test_csv, sample_csv, chaos_test, chaos_sample, scale=args.chaos_scale)
        chaos_run = run_offline_kernel(args.kernel_cmd, comp_dir, chaos_test, chaos_sample, chaos_out, timeout_sec=args.timeout_sec)

        chaos_valid_ok = False
        if chaos_run["returncode"] != 0:
            errors.append(f"CHAOS_KERNEL_CRASH (rc={chaos_run['returncode']}): {chaos_run['stderr_tail']}")
        else:
            ok_c, c_errs, _ = validate_submission_against_sample(chaos_out, chaos_sample)
            chaos_valid_ok = ok_c
            if not ok_c:
                errors.extend([f"CHAOS_SUB_INVALID: {e}" for e in c_errs])

        # Peak RSS RAM guard
        peak_mb = max(clean_run.get("peak_rss_mb") or 0.0, chaos_run.get("peak_rss_mb") or 0.0)
        ram_limit_mb = args.ram_limit_gb * 1024.0
        ram_util = peak_mb / max(ram_limit_mb, 1.0)
        if ram_util > 0.90:
            errors.append(f"PEAK_RAM_OOM_RISK: {peak_mb:.1f} MB > 90% of {args.ram_limit_gb:.1f} GB limit")
        elif ram_util > 0.75:
            warnings.append(f"PEAK_RAM_WARN: {peak_mb:.1f} MB > 75% of {args.ram_limit_gb:.1f} GB limit")

    passed = len(errors) == 0
    report = {
        "exp_id": args.exp_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "kernel_cmd": args.kernel_cmd,
        "clean_pass": {
            "run": clean_run,
            "packaging_parity": parity_info,
        },
        "chaos_pass": {
            "mutation": chaos_meta,
            "run": chaos_run,
            "submission_valid": chaos_valid_ok,
        },
        "memory": {
            "peak_rss_mb": round(peak_mb, 2),
            "ram_limit_gb": args.ram_limit_gb,
            "ram_utilization_ratio": round(ram_util, 4),
        },
        "errors": errors,
        "warnings": warnings,
    }

    exp_dir = comp_dir / "experiments" / args.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_path = exp_dir / "chaos_test_report.json"
    cio.save_json(out_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

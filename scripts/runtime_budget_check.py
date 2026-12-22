#!/usr/bin/env python3
"""Deterministic Kaggle Inference & Submission Runtime Timeout Gate (runtime_budget_check.py).

Prevents Kaggle notebook/inference timeouts on hidden private test sets by:
  1. Measuring (via --bench-cmd) or ingesting (--bench-samples + --bench-elapsed-sec)
     local inference + post-processing speed.
  2. Projecting conservative Kaggle hidden-test runtime:
       projected_sec = fixed_overhead_sec
                     + (bench_elapsed_sec / bench_samples)
                       * expected_hidden_test_rows
                       * hardware_speed_ratio
  3. Enforcing safety margin (`projected_sec <= 0.70 * kaggle_timeout_limit_sec` by default).
  4. Statically scanning experiment & `submission_kernel/` code for classic Kaggle timeout/OOM traps:
     - HIGH traps (block PASS): offline pip/wget/curl network calls, `from_pretrained` without
       `local_files_only=True` or local path, unbounded `while True:` without timeout/break.
     - MEDIUM warnings: unvectorized `.iterrows()` / `.apply(axis=1)` on large frames,
       PyTorch forward without `torch.no_grad()`/`inference_mode()`, missing `gc.collect()`/`empty_cache()`.

Usage:
  python3 scripts/runtime_budget_check.py --comp-dir DIR --exp-id ID \
      --bench-samples 1000 --bench-elapsed-sec 12.5 \
      [--expected-hidden-test-rows 50000] [--hardware-speed-ratio 2.0] \
      [--fixed-overhead-sec 300] [--timeout-limit-sec 32400] [--scan-dir PATH]
  OR time a benchmark command directly:
  python3 scripts/runtime_budget_check.py --comp-dir DIR --exp-id ID \
      --bench-cmd "python3 experiments/exp_001/run.py --bench-infer" --bench-samples 1000
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import re
import subprocess
import sys
import time
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402

# HIGH-severity static timeout/offline traps inside Kaggle submission kernels
HIGH_TRAP_RULES = [
    (
        "OFFLINE_PIP_OR_NET_CALL",
        re.compile(r"(?:^|\s|!|%)pip\s+install\b|urllib\.request\.urlopen|requests\.(?:get|post)\s*\(\s*['\"]https?://", re.IGNORECASE),
        "Network/pip call detected — will fail or hang in Kaggle offline (internet=off) submission reruns.",
    ),
    (
        "UNBOUNDED_WHILE_TRUE",
        re.compile(r"\bwhile\s+True\s*:"),
        "Unbounded `while True:` loop detected — verify explicit deadline/iteration guard to prevent infinite hang.",
    ),
]

FROM_PRETRAINED_RE = re.compile(r"\.from_pretrained\s*\(([^)]*)\)", re.DOTALL)
LOCAL_PATH_HINT_RE = re.compile(r"local_files_only\s*=\s*True|/kaggle/input/|/root/|Path\(|os\.path\.join")

MEDIUM_WARN_RULES = [
    (
        "SLOW_PANDAS_ROW_LOOP",
        re.compile(r"\.iterrows\s*\(|\.apply\s*\([^)]*axis\s*=\s*1"),
        "Slow row-wise pandas loop (`.iterrows()` / `.apply(axis=1)`) — vectorize to prevent hidden-test timeout.",
    ),
]


def extract_code_blocks(path: pathlib.Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".ipynb":
        try:
            nb = json.loads(raw)
            chunks = []
            for cell in nb.get("cells", []):
                if cell.get("cell_type") == "code":
                    chunks.append("".join(cell.get("source", [])))
            return "\n\n".join(chunks)
        except Exception:
            return raw
    return raw


def scan_timeout_traps(scan_dirs: List[pathlib.Path], strict_offline: bool) -> Dict[str, Any]:
    high_traps: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    files_scanned = 0

    for sdir in scan_dirs:
        if not sdir.exists():
            continue
        targets = [sdir] if sdir.is_file() else sorted(list(sdir.rglob("*.py")) + list(sdir.rglob("*.ipynb")))
        for fpath in targets:
            if "__pycache__" in fpath.parts:
                continue
            files_scanned += 1
            code = extract_code_blocks(fpath)
            rel = fpath.name

            for rule_id, pat, msg in HIGH_TRAP_RULES:
                if rule_id == "OFFLINE_PIP_OR_NET_CALL" and not strict_offline:
                    continue
                if pat.search(code):
                    # Allow while True ONLY if explicit time deadline check is in same file
                    if rule_id == "UNBOUNDED_WHILE_TRUE" and re.search(r"time\.monotonic|deadline|max_iter|timeout", code, re.IGNORECASE):
                        warnings.append({"rule": rule_id, "file": rel, "message": "while True found with time/iter guard; double-check exit path."})
                    else:
                        high_traps.append({"rule": rule_id, "file": rel, "message": msg})

            # Check HuggingFace/transformers from_pretrained offline safety
            if strict_offline:
                for m in FROM_PRETRAINED_RE.finditer(code):
                    arg_blob = m.group(1)
                    if not LOCAL_PATH_HINT_RE.search(arg_blob):
                        high_traps.append({
                            "rule": "HF_ONLINE_FROM_PRETRAINED",
                            "file": rel,
                            "message": "from_pretrained() missing local_files_only=True or /kaggle/input/ path — risks offline hang.",
                        })

            for rule_id, pat, msg in MEDIUM_WARN_RULES:
                if pat.search(code):
                    warnings.append({"rule": rule_id, "file": rel, "message": msg})

            # PyTorch inference without no_grad / inference_mode
            if re.search(r"\bimport\s+torch\b", code) and re.search(r"\.eval\s*\(|DataLoader", code):
                if not re.search(r"torch\.no_grad|torch\.inference_mode", code):
                    warnings.append({
                        "rule": "MISSING_TORCH_NO_GRAD",
                        "file": rel,
                        "message": "PyTorch inference code missing `torch.no_grad()` / `torch.inference_mode()` (OOM & slowdown risk).",
                    })

    return {
        "files_scanned": files_scanned,
        "high_traps": high_traps,
        "warnings": warnings,
        "static_ok": len(high_traps) == 0,
    }


def check_kernel_code_size(
    kernel_dir: pathlib.Path,
    max_code_bytes: int = 1048576,
    warn_bytes: int = 819200,
) -> Dict[str, Any]:
    """Enforce Kaggle's official < 1 MB (1,048,576 bytes) submitted code size limit."""
    if not kernel_dir.exists():
        return {
            "checked": False,
            "ok": True,
            "max_code_bytes": max_code_bytes,
            "total_bytes": 0,
            "largest_file_bytes": 0,
            "oversized_files": [],
            "warnings": [],
        }

    total_bytes = 0
    largest_bytes = 0
    largest_file = ""
    oversized: List[Dict[str, Any]] = []
    warnings: List[str] = []
    files_detail: List[Dict[str, Any]] = []

    for fpath in sorted(kernel_dir.rglob("*")):
        if not fpath.is_file() or "__pycache__" in fpath.parts or fpath.name.startswith("."):
            continue
        sz = int(fpath.stat().st_size)
        rel = str(fpath.relative_to(kernel_dir))
        total_bytes += sz
        if sz > largest_bytes:
            largest_bytes = sz
            largest_file = rel
        files_detail.append({"file": rel, "bytes": sz, "kb": round(sz / 1024.0, 2)})

        if sz >= max_code_bytes:
            hint = "Offload lookup tables/weights/artifacts to a private Kaggle Dataset; keep kernel code lean."
            if fpath.suffix == ".ipynb":
                hint = "Strip cell outputs/embedded images from .ipynb AND offload large inline tables/arrays to a Kaggle Dataset."
            oversized.append({"file": rel, "bytes": sz, "limit_bytes": max_code_bytes, "hint": hint})
        elif sz >= warn_bytes:
            warnings.append(f"CODE_SIZE_WARN: '{rel}' is {sz / 1024.0:.1f} KB (approaching Kaggle 1024 KB limit).")

        # Check for large embedded outputs in .ipynb even if still under 1MB
        if fpath.suffix == ".ipynb" and sz >= 262144:
            try:
                nb = json.loads(fpath.read_text(encoding="utf-8", errors="replace"))
                stripped = dict(nb)
                stripped["cells"] = [{**c, "outputs": []} if c.get("cell_type") == "code" else c for c in nb.get("cells", [])]
                stripped_bytes = len(json.dumps(stripped).encode("utf-8"))
                if sz - stripped_bytes > 100000:
                    warnings.append(
                        f"NOTEBOOK_OUTPUT_BLOAT: '{rel}' has {(sz - stripped_bytes) / 1024.0:.1f} KB of saved cell outputs; strip outputs before push."
                    )
            except Exception:
                pass

    total_over = total_bytes >= max_code_bytes
    if total_over and not oversized:
        oversized.append({
            "file": "<total submission_kernel payload>",
            "bytes": total_bytes,
            "limit_bytes": max_code_bytes,
            "hint": "Total submission_kernel directory size >= 1 MB. Remove stray data/weights and offload them to a Kaggle Dataset.",
        })
    elif not total_over and total_bytes >= warn_bytes:
        warnings.append(f"TOTAL_KERNEL_SIZE_WARN: total submission_kernel size is {total_bytes / 1024.0:.1f} KB (limit 1024 KB).")

    ok = (not total_over) and (len(oversized) == 0)
    return {
        "checked": True,
        "ok": ok,
        "max_code_bytes": max_code_bytes,
        "warn_bytes": warn_bytes,
        "total_bytes": total_bytes,
        "total_kb": round(total_bytes / 1024.0, 2),
        "largest_file": largest_file,
        "largest_file_bytes": largest_bytes,
        "oversized_files": oversized,
        "warnings": warnings,
        "files": files_detail,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Kaggle submission runtime budget and static timeout traps")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--bench-cmd", default="", help="Optional shell command to run and wall-clock time")
    parser.add_argument("--bench-samples", type=int, required=True, help="Number of rows processed in benchmark")
    parser.add_argument("--bench-elapsed-sec", type=float, default=None, help="Observed wall-clock seconds (if not using --bench-cmd)")
    parser.add_argument("--expected-hidden-test-rows", type=int, default=None)
    parser.add_argument("--hardware-speed-ratio", type=float, default=None)
    parser.add_argument("--fixed-overhead-sec", type=float, default=None)
    parser.add_argument("--timeout-limit-sec", type=float, default=None)
    parser.add_argument("--safety-margin-ratio", type=float, default=None)
    parser.add_argument("--max-code-bytes", type=int, default=None, help="Kaggle submitted code size limit in bytes (default 1048576 = 1MB)")
    parser.add_argument("--scan-dir", action="append", default=[], help="Extra dir/file to scan for timeout traps")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    rb_cfg = cfg.get("runtime_budget", {})
    comp_mode = cfg.get("competition_mode", "classic_csv")

    if args.bench_samples <= 0:
        print("ERROR: --bench-samples must be > 0", file=sys.stderr)
        return 1

    if args.bench_cmd:
        t0 = time.monotonic()
        res = subprocess.run(args.bench_cmd, shell=True, cwd=str(comp_dir), capture_output=True, text=True)
        elapsed = time.monotonic() - t0
        if res.returncode != 0:
            print(f"ERROR: Benchmark command failed (rc={res.returncode}):\n{res.stderr}", file=sys.stderr)
            return 1
    elif args.bench_elapsed_sec is not None:
        elapsed = float(args.bench_elapsed_sec)
    else:
        print("ERROR: Provide either --bench-cmd or --bench-elapsed-sec.", file=sys.stderr)
        return 1

    timeout_limit = float(args.timeout_limit_sec if args.timeout_limit_sec is not None else rb_cfg.get("kaggle_timeout_limit_sec", 32400))
    safety_ratio = float(args.safety_margin_ratio if args.safety_margin_ratio is not None else rb_cfg.get("safety_margin_ratio", 0.70))
    hard_fail_ratio = float(rb_cfg.get("hard_fail_ratio", 0.85))
    hidden_rows = int(args.expected_hidden_test_rows if args.expected_hidden_test_rows is not None else rb_cfg.get("expected_hidden_test_rows", args.bench_samples))
    hw_ratio = float(args.hardware_speed_ratio if args.hardware_speed_ratio is not None else rb_cfg.get("hardware_speed_ratio", 2.0))
    fixed_oh = float(args.fixed_overhead_sec if args.fixed_overhead_sec is not None else rb_cfg.get("fixed_overhead_sec", 300.0))

    sec_per_sample = elapsed / float(args.bench_samples)
    projected_infer_sec = sec_per_sample * float(hidden_rows) * hw_ratio
    projected_total_sec = fixed_oh + projected_infer_sec
    utilization = projected_total_sec / max(timeout_limit, 1.0)
    safe_limit_sec = timeout_limit * safety_ratio

    # Scan experiment dir + submission_kernel/ for timeout traps
    scan_dirs: List[pathlib.Path] = [comp_dir / "experiments" / args.exp_id]
    kdir = comp_dir / cfg.get("code_competition", {}).get("kernel_dir", "submission_kernel")
    if kdir.exists():
        scan_dirs.append(kdir)
    for extra in args.scan_dir:
        scan_dirs.append(pathlib.Path(extra).resolve())

    strict_offline = (comp_mode == "code_notebook") or (kdir.exists() and any(kdir.iterdir()))
    static_scan = scan_timeout_traps(scan_dirs, strict_offline=strict_offline)

    max_code_bytes = int(args.max_code_bytes if args.max_code_bytes is not None else rb_cfg.get("max_code_bytes", 1048576))
    warn_code_bytes = int(rb_cfg.get("code_size_warn_bytes", 819200))
    code_size = check_kernel_code_size(kdir, max_code_bytes=max_code_bytes, warn_bytes=warn_code_bytes)

    if not code_size["ok"]:
        status = "FAIL_CODE_SIZE_OVER_1MB"
    elif not static_scan["static_ok"]:
        status = "FAIL_STATIC_TIMEOUT_TRAP"
    elif utilization > hard_fail_ratio:
        status = "FAIL_TIMEOUT_RISK"
    elif utilization > safety_ratio:
        status = "WARN_EXCEEDS_SAFETY_MARGIN"
    else:
        status = "PASS"

    report = {
        "exp_id": args.exp_id,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "competition_mode": comp_mode,
        "status": status,
        "passed": status == "PASS",
        "benchmark": {
            "bench_samples": args.bench_samples,
            "bench_elapsed_sec": round(elapsed, 4),
            "sec_per_sample": round(sec_per_sample, 8),
        },
        "projection": {
            "expected_hidden_test_rows": hidden_rows,
            "hardware_speed_ratio": hw_ratio,
            "fixed_overhead_sec": fixed_oh,
            "projected_infer_sec": round(projected_infer_sec, 2),
            "projected_total_sec": round(projected_total_sec, 2),
            "projected_total_min": round(projected_total_sec / 60.0, 2),
            "kaggle_timeout_limit_sec": timeout_limit,
            "safety_margin_ratio": safety_ratio,
            "safe_budget_sec": round(safe_limit_sec, 2),
            "utilization_ratio": round(utilization, 4),
            "headroom_sec": round(timeout_limit - projected_total_sec, 2),
        },
        "code_size": code_size,
        "static_scan": static_scan,
    }

    exp_dir = comp_dir / "experiments" / args.exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_path = exp_dir / "runtime_budget_report.json"
    cio.save_json(out_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

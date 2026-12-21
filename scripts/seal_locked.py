#!/usr/bin/env python3
"""Seal or verify Phase-0 immutable locked/ files (metric.py, folds, lockbox).

Usage:
  Seal after Phase 0 setup:
    python3 scripts/seal_locked.py --comp-dir <comp_dir> --seal
  Verify integrity (called by evaluate.py / check_graduation.py):
    python3 scripts/seal_locked.py --comp-dir <comp_dir> --verify
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import stat
import subprocess
import sys
from typing import Dict


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_locked_files(locked_dir: pathlib.Path) -> Dict[str, pathlib.Path]:
    files: Dict[str, pathlib.Path] = {}
    for p in sorted(locked_dir.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            files[p.name] = p
    return files


def seal(comp_dir: pathlib.Path) -> int:
    locked_dir = comp_dir / "locked"
    cfg_path = comp_dir / "competition_config.json"
    if not cfg_path.exists():
        print(f"ERROR: Missing {cfg_path}", file=sys.stderr)
        return 1

    metric_py = locked_dir / "metric.py"
    if not metric_py.exists():
        print(f"ERROR: Missing {metric_py}", file=sys.stderr)
        return 1

    # 1. Run official metric unit tests before sealing
    res = subprocess.run([sys.executable, str(metric_py), "--self-test"], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR: locked/metric.py --self-test failed:\n{res.stdout}\n{res.stderr}", file=sys.stderr)
        return 1

    # 2. Ensure a folds file exists
    has_folds = any((locked_dir / name).exists() for name in ("folds.csv", "folds.parquet", "folds.json"))
    if not has_folds:
        print("ERROR: No folds file found in locked/ (expected folds.csv, folds.parquet, or folds.json).", file=sys.stderr)
        return 1

    # 3. Compute SHA-256 hashes & make files read-only
    files = collect_locked_files(locked_dir)
    hashes: Dict[str, str] = {}
    for name, path in files.items():
        hashes[name] = sha256_file(path)
        mode = path.stat().st_mode
        os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))

    seal_payload = {
        "sealed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hashes": hashes,
    }
    seal_file = locked_dir / ".sealed"
    if seal_file.exists():
        os.chmod(seal_file, stat.S_IRUSR | stat.S_IWUSR)
    seal_file.write_text(json.dumps(seal_payload, indent=2) + "\n", encoding="utf-8")
    os.chmod(seal_file, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.setdefault("locked_files", {})["hashes"] = hashes
    cfg["locked_files"]["sealed"] = True
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({"status": "SEALED", "files": hashes}, indent=2))
    return 0


def verify(comp_dir: pathlib.Path) -> int:
    locked_dir = comp_dir / "locked"
    seal_file = locked_dir / ".sealed"
    if not seal_file.exists():
        print(json.dumps({"status": "UNSEALED", "ok": False, "error": "locked/.sealed does not exist"}))
        return 1

    seal_payload = json.loads(seal_file.read_text(encoding="utf-8"))
    expected: Dict[str, str] = seal_payload.get("hashes") or {}
    mismatches = []
    for name, exp_hash in expected.items():
        p = locked_dir / name
        if not p.exists():
            mismatches.append({"file": name, "error": "MISSING"})
            continue
        actual = sha256_file(p)
        if actual != exp_hash:
            mismatches.append({"file": name, "error": "HASH_MISMATCH", "expected": exp_hash, "actual": actual})

    ok = len(mismatches) == 0
    print(json.dumps({"status": "VERIFIED" if ok else "TAMPERED", "ok": ok, "mismatches": mismatches}, indent=2))
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Seal or verify immutable locked/ Phase-0 files")
    parser.add_argument("--comp-dir", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seal", action="store_true")
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    if args.seal:
        return seal(comp_dir)
    return verify(comp_dir)


if __name__ == "__main__":
    raise SystemExit(main())

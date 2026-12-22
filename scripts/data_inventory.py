#!/usr/bin/env python3
"""Phase-0 Data Inventory & Auxiliary File Usage Audit (data_inventory.py).

Grounded in MLE-STAR (arXiv:2506.15692) & Silent Failures (arXiv:2610.14115):
Agents routinely read only `train.csv` and silently ignore auxiliary tables, metadata,
lookup files, or secondary modality directories shipped in Kaggle competitions.

Scans `data/` cleanly, classifies primary vs auxiliary files, extracts lightweight
column headers for CSVs, and writes `state/data_inventory.json` so Phase 0 EDA
explicitly accounts for every file (`used` vs `intentionally_skipped`).

Usage:
  python3 scripts/data_inventory.py --comp-dir DIR [--data-dir PATH]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402

PRIMARY_NAMES = {"train.csv", "test.csv", "sample_submission.csv", "train.parquet", "test.parquet"}


def preview_csv_columns(path: pathlib.Path) -> List[str]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            header = next(reader, [])
            return header[:40]
    except Exception:
        return []


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit all files in competition data/ to prevent overlooking auxiliary tables")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--data-dir", default="")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    data_dir = pathlib.Path(args.data_dir).resolve() if args.data_dir else pathlib.Path(cfg.get("data_dir", str(comp_dir / "data"))).resolve()

    if not data_dir.exists():
        print(json.dumps({"ok": False, "error": f"Data directory not found: {data_dir}"}))
        return 1

    primary_files: List[Dict[str, Any]] = []
    auxiliary_files: List[Dict[str, Any]] = []
    subdir_counts: Dict[str, int] = {}

    for p in sorted(data_dir.rglob("*")):
        if p.name.startswith("."):
            continue
        if p.is_file():
            rel = str(p.relative_to(data_dir)).replace("\\", "/")
            if "/" in rel:
                top_sub = rel.split("/", 1)[0]
                subdir_counts[top_sub] = subdir_counts.get(top_sub, 0) + 1
                continue
            item: Dict[str, Any] = {
                "file": rel,
                "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 3),
                "ext": p.suffix.lower(),
            }
            if p.suffix.lower() == ".csv":
                item["columns_preview"] = preview_csv_columns(p)
            if rel.lower() in PRIMARY_NAMES:
                primary_files.append(item)
            else:
                auxiliary_files.append(item)

    advisories: List[str] = []
    if auxiliary_files:
        names = [a["file"] for a in auxiliary_files]
        advisories.append(
            f"发现 {len(auxiliary_files)} 个比赛附带辅助文件 ({', '.join(names[:8])})：Phase 0 必须明确评估是否蕴含增益信息，切勿只看 train.csv 而遗漏！"
        )
    if subdir_counts:
        advisories.append(
            f"发现 {len(subdir_counts)} 个数据子目录 ({subdir_counts})：确认多模态/附件路径已被正确纳入流程。"
        )

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "primary_files": primary_files,
        "auxiliary_files": auxiliary_files,
        "subdirectories": subdir_counts,
        "has_auxiliary_assets": bool(auxiliary_files or subdir_counts),
        "advisories": advisories,
    }
    cio.save_json(comp_dir / "state" / "data_inventory.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Hardened JSON extractor for Codex / DeepSeek Flash max reasoning outputs.

Defeats common reasoning-model output quirks:
  1. Strips `<think>...</think>` and `<reasoning>...</reasoning>` blocks (case-insensitive)
     so stray `{...}` snippets inside chain-of-thought never break parsing.
  2. Extracts candidate JSON objects from markdown code fences (last-to-first), then
     falls back to scanning ALL balanced `{...}` spans via `json.JSONDecoder().raw_decode`
     (last-to-first).
  3. Validates mode-specific required schema keys and enforces safety invariants
     (e.g. `high_severity_count > 0` forces `verdict = "AUDIT_FAIL"`).

Usage:
  python3 scripts/extract_codex_json.py --raw RAW_TXT --out OUT_JSON --mode MODE
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional

THINK_BLOCK_RE = re.compile(r"<(?:think|reasoning)\b[^>]*>.*?</(?:think|reasoning)>", flags=re.IGNORECASE | re.DOTALL)
UNCLOSED_THINK_RE = re.compile(r"^.*?<(?:think|reasoning)\b[^>]*>.*?(?=```|\{)", flags=re.IGNORECASE | re.DOTALL)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.IGNORECASE | re.DOTALL)

REQUIRED_KEYS_BY_MODE = {
    "notebook_blind_audit": {"kernel_ref", "audit_verdict_tier", "oof_acquisition_mode"},
    "pre_exec_leakage": {"exp_id", "verdict", "high_severity_count"},
    "suspicious_jump": {"exp_id", "verdict", "high_severity_count"},
    "pipeline_change": {"exp_id", "verdict", "high_severity_count"},
    "final_graduation": {"exp_id", "verdict", "high_severity_count"},
    "brainstorm": {"orthogonal_ideas", "summary"},
    "smoke_test": {"smoke_ok"},
}


def strip_reasoning_tags(text: str) -> str:
    cleaned = THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        # Handle unmatched leading thinking text ending with </think>
        cleaned = re.sub(r"^.*?</think>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if "</reasoning>" in cleaned.lower():
        cleaned = re.sub(r"^.*?</reasoning>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    return cleaned.strip()


def extract_all_json_objects(text: str) -> List[Dict[str, Any]]:
    decoder = json.JSONDecoder()
    found: List[Dict[str, Any]] = []
    idx = 0
    n = len(text)
    while idx < n:
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                found.append(obj)
            idx = max(pos + 1, end)
        except json.JSONDecodeError:
            idx = pos + 1
    return found


def matches_mode_schema(obj: Dict[str, Any], mode: str) -> bool:
    req = REQUIRED_KEYS_BY_MODE.get(mode)
    if not req:
        return True
    if not req.issubset(obj.keys()):
        return False
    if mode == "notebook_blind_audit":
        if obj.get("audit_verdict_tier") not in ("TIER_A", "TIER_B", "TIER_C"):
            return False
    elif mode in ("pre_exec_leakage", "suspicious_jump", "pipeline_change", "final_graduation"):
        if obj.get("verdict") not in ("AUDIT_PASS", "AUDIT_FAIL", "AUDIT_NEEDS_TEST"):
            return False
    elif mode == "brainstorm":
        if not isinstance(obj.get("orthogonal_ideas"), list) or len(obj.get("orthogonal_ideas")) == 0:
            return False
    return True


def extract_schema_json(raw_text: str, mode: str) -> Dict[str, Any]:
    cleaned = strip_reasoning_tags(raw_text)

    # 1. Check fenced blocks from last to first
    fenced_blocks = FENCE_RE.findall(cleaned)
    for block in reversed(fenced_blocks):
        objs = extract_all_json_objects(block)
        for obj in reversed(objs):
            if matches_mode_schema(obj, mode):
                return obj

    # 2. Scan all balanced JSON objects in cleaned text from last to first
    all_objs = extract_all_json_objects(cleaned)
    for obj in reversed(all_objs):
        if matches_mode_schema(obj, mode):
            return obj

    # 3. Last resort: if raw text had JSON inside an unclosed block, try raw_text too
    if cleaned != raw_text:
        for obj in reversed(extract_all_json_objects(raw_text)):
            if matches_mode_schema(obj, mode):
                return obj

    raise ValueError(
        f"No valid JSON object matching schema for mode='{mode}' "
        f"(required keys: {sorted(REQUIRED_KEYS_BY_MODE.get(mode, set()))}) found in Codex output."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract schema-validated JSON from DeepSeek/Codex output")
    parser.add_argument("--raw", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mode", required=True)
    args = parser.parse_args()

    raw_text = pathlib.Path(args.raw).read_text(encoding="utf-8", errors="replace")
    obj = extract_schema_json(raw_text, args.mode)

    # Hard safety invariant: never allow AUDIT_PASS when high_severity_count > 0
    if args.mode in ("pre_exec_leakage", "suspicious_jump", "pipeline_change", "final_graduation"):
        if obj.get("verdict") == "AUDIT_PASS" and int(obj.get("high_severity_count", 0)) > 0:
            obj["verdict"] = "AUDIT_FAIL"

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(obj, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

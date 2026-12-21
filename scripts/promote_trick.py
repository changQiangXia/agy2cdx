#!/usr/bin/env python3
"""Promote a battle-tested, audited trick into the persistent tricks_vault/.

Enforces strict admission gates so unverified boilerplate NEVER pollutes tricks_vault/:
  1. Source exp_id has eval_report.json verdict in (VERIFIED_BEST, VERIFIED_KEEP)
  2. Source exp_id has verify_report.json status == PASS
  3. Source exp_id has plateau passed (if parametric)
  4. Source exp_id has Codex audit JSON verdict == AUDIT_PASS and high_severity_count == 0
  5. Python module AST-verified to define TRICK_META, SEARCH_SPACE, fit(), and transform()

Usage:
  python3 scripts/promote_trick.py --comp-dir DIR --exp-id ID --trick-id NAME \
      --category postprocess --module-src PATH --card-src PATH --audit-json PATH
"""

from __future__ import annotations

import argparse
import ast
import datetime
import json
import pathlib
import shutil
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def verify_module_contract(mod_path: pathlib.Path) -> list[str]:
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    assigns = set()
    funcs = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigns.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assigns.add(node.target.id)
        elif isinstance(node, ast.FunctionDef):
            funcs.add(node.name)

    missing = []
    for sym in ("TRICK_META", "SEARCH_SPACE"):
        if sym not in assigns:
            missing.append(f"missing top-level constant `{sym}`")
    for fn in ("fit", "transform"):
        if fn not in funcs:
            missing.append(f"missing top-level function `{fn}()`")
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Promote a verified trick into tricks_vault/")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--trick-id", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--module-src", required=True)
    parser.add_argument("--card-src", required=True)
    parser.add_argument("--audit-json", required=True)
    parser.add_argument("--vault-root", default=str(REPO_ROOT / "tricks_vault"))
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    exp_dir = comp_dir / "experiments" / args.exp_id
    cfg = cio.load_json(comp_dir / "competition_config.json")
    eval_rep = cio.load_json(exp_dir / "eval_report.json")
    verify_rep = cio.load_json(exp_dir / "verify_report.json")
    audit_rep = cio.load_json(pathlib.Path(args.audit_json).resolve())

    errors = []
    if eval_rep.get("verdict") not in ("VERIFIED_BEST", "VERIFIED_KEEP"):
        errors.append(f"eval verdict is {eval_rep.get('verdict')} (must be VERIFIED_BEST/VERIFIED_KEEP)")
    if verify_rep.get("status") != "PASS":
        errors.append(f"verify status is {verify_rep.get('status')}")
    if eval_rep.get("has_tunable_params") and not (eval_rep.get("plateau") or {}).get("passed"):
        errors.append("plateau check did not pass")
    if audit_rep.get("verdict") != "AUDIT_PASS" or int(audit_rep.get("high_severity_count", 1)) != 0:
        errors.append(f"audit failed: verdict={audit_rep.get('verdict')}, high={audit_rep.get('high_severity_count')}")

    mod_src = pathlib.Path(args.module_src).resolve()
    card_src = pathlib.Path(args.card_src).resolve()
    if not mod_src.exists():
        errors.append(f"module_src missing: {mod_src}")
    else:
        contract_issues = verify_module_contract(mod_src)
        errors.extend(contract_issues)
    if not card_src.exists():
        errors.append(f"card_src missing: {card_src}")

    if errors:
        print(json.dumps({"promoted": False, "errors": errors}, indent=2, ensure_ascii=False))
        return 1

    vault_root = pathlib.Path(args.vault_root).resolve()
    lib_dst = vault_root / "lib" / f"{args.trick_id}.py"
    card_dst = vault_root / "cards" / f"{args.trick_id}.md"
    lib_dst.parent.mkdir(parents=True, exist_ok=True)
    card_dst.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(mod_src, lib_dst)
    shutil.copy2(card_src, card_dst)

    entry = {
        "promoted_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "trick_id": args.trick_id,
        "category": args.category,
        "source_competition": cfg.get("competition_slug"),
        "source_exp_id": args.exp_id,
        "metric_name": cfg.get("metric_name"),
        "task_type": cfg.get("task_type"),
        "delta_vs_anchor": eval_rep.get("delta_vs_anchor"),
        "fold_win_ratio": eval_rep.get("fold_win_ratio"),
        "bootstrap_ci_low": (eval_rep.get("bootstrap") or {}).get("ci_low"),
        "module_path": str(lib_dst.relative_to(vault_root)),
        "card_path": str(card_dst.relative_to(vault_root)),
        "module_sha256": cio.sha256_file(lib_dst),
    }
    cio.append_jsonl(vault_root / "vault_index.jsonl", entry)

    state_path = comp_dir / "state" / "loop_state.json"
    if state_path.exists():
        st = cio.load_json(state_path)
        st.setdefault("tricks_promoted", [])
        if args.trick_id not in st["tricks_promoted"]:
            st["tricks_promoted"].append(args.trick_id)
        cio.save_json(state_path, st)

    print(json.dumps({"promoted": True, "entry": entry}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

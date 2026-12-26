#!/usr/bin/env python3
"""Selectively Scoped Memory Handoff, Shelved-Branch Archive & Every-5-Rounds Context-Reset Snapshot.

Grounded in 2025-2026 empirical agentic MLE findings:
  - HMA (arXiv:2610.13494): Hard context resets every k=5 accepted experiments eliminate
    30%-45% long-horizon output decay.
  - TraceML (arXiv:2608.26086): Shelving promising non-adjacent branches and reopening
    them beats the current best 78% of the time when a linear track stalls.
  - ML-Master & CSIRO Gold Medal: Passing Codex ONLY parent + sibling diffs/scores +
    a compact negative pitfall blacklist (`lessons_negative.md`) outperforms full history dumps.

Usage:
  1) Build compact scoped context for dispatch_codex.sh:
     python3 scripts/handoff_snapshot.py --comp-dir DIR --build-codex-context [--parent-exp ID]
  2) Write human/agent Context-Reset handoff snapshot (`state/handoff_snapshot.md`):
     python3 scripts/handoff_snapshot.py --comp-dir DIR --write-handoff
  3) Shelve a promising branch for later backtracking:
     python3 scripts/handoff_snapshot.py --comp-dir DIR --shelve --exp-id ID --reason "..."
  4) Append a concise negative lesson ("什么曾失败或拉低线上分"):
     python3 scripts/handoff_snapshot.py --comp-dir DIR --add-negative "不要对高分概率做强硬阈值截断（线上掉分）"
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def append_negative_lesson(comp_dir: pathlib.Path, lesson: str, source: str = "manual") -> pathlib.Path:
    neg_path = comp_dir / "registry" / "lessons_negative.md"
    neg_path.parent.mkdir(parents=True, exist_ok=True)
    if not neg_path.exists():
        neg_path.write_text(
            "# 负向踩坑黑名单（什么操作曾失败 / 过拟合 / 拉低线上分）\n\n"
            "> 每次派发任务给 Codex 时会自动注入本清单尾部，严禁重复踩同一个坑。\n\n",
            encoding="utf-8",
        )
    existing = neg_path.read_text(encoding="utf-8")
    clean = lesson.strip().replace("\n", " ")
    if clean and clean not in existing:
        ts = datetime.datetime.now().strftime("%m-%d %H:%M")
        with neg_path.open("a", encoding="utf-8") as fh:
            fh.write(f"- `[{ts} | {source}]` {clean}\n")
    return neg_path


def shelve_branch(comp_dir: pathlib.Path, exp_id: str, reason: str, action_tag: str = "") -> Dict[str, Any]:
    sh_path = comp_dir / "state" / "shelved_branches.json"
    items: List[Dict[str, Any]] = cio.load_json(sh_path) if sh_path.exists() else []
    if not isinstance(items, list):
        items = []

    eval_p = comp_dir / "experiments" / exp_id / "eval_report.json"
    cv = None
    parent = None
    if eval_p.exists():
        ev = cio.load_json(eval_p)
        cv = ev.get("overall_cv")
        parent = ev.get("parent_exp_id")
        if not action_tag:
            action_tag = str(ev.get("action_tag") or ev.get("change_type") or "")

    rec = {
        "shelved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "exp_id": exp_id,
        "parent_exp_id": parent,
        "action_tag": action_tag or "未分类",
        "overall_cv": cv,
        "reason": reason.strip(),
        "reopened": False,
    }
    items = [x for x in items if x.get("exp_id") != exp_id]
    items.append(rec)
    cio.save_json(sh_path, items)
    return rec


def build_codex_scoped_context(comp_dir: pathlib.Path, parent_exp_id: str = "") -> str:
    """Emit a crisp ~400-600 token scoped memory pack: parent + sibling attempts + negative lessons."""
    state = cio.load_json(comp_dir / "state" / "loop_state.json")
    ledger = [r for r in cio.read_jsonl(comp_dir / "registry" / "experiments.jsonl") if r.get("event") is None]
    parent_id = parent_exp_id or str(state.get("best_exp_id") or state.get("anchor_exp_id") or "")

    lines: List[str] = [
        "### SCOPED MEMORY PACK (Auto-Injected from Machine Ledger — Parent + Siblings + Negative Lessons)",
        f"- Current verified best: `{state.get('best_exp_id')}` (CV=`{state.get('best_cv')}`) | Anchor: `{state.get('anchor_exp_id')}` (CV=`{state.get('anchor_cv')}`)",
        f"- Target parent branch: `{parent_id or 'anchor'}` | Experiments run so far: `{state.get('experiments_run', 0)}`",
    ]

    # Immediate siblings sharing the same parent_exp_id (last 6 max)
    siblings = [r for r in ledger if r.get("parent_exp_id") == parent_id][-6:]
    if siblings:
        lines.append("- Recent sibling experiments on this same parent (DO NOT repeat failed ones):")
        for s in siblings:
            reasons = "; ".join(s.get("reject_reasons") or s.get("suspicious_reasons") or [])
            lines.append(
                f"  - `{s.get('exp_id')}` [{s.get('action_tag') or s.get('change_type', '-')}] -> `{s.get('verdict')}` "
                f"(CV={s.get('overall_cv')}, delta={s.get('delta_vs_best')}): {reasons or s.get('hypothesis', '')}"
            )
    elif ledger:
        lines.append("- Latest experiments:")
        for s in ledger[-4:]:
            lines.append(f"  - `{s.get('exp_id')}` -> `{s.get('verdict')}` (CV={s.get('overall_cv')})")

    # Qualitative LB ruler summary (if calibrated)
    ruler_p = comp_dir / "state" / "lb_ruler.json"
    if ruler_p.exists():
        rs = cio.load_json(ruler_p)
        if rs.get("status") == "CALIBRATED" and rs.get("qualitative_guidance"):
            lines.append(f"- Qualitative online probe ruler: {rs['qualitative_guidance']}")

    # Diagnostic-only residual bias summary of target parent / best (local-autoresearch bike pattern — never alters metric!)
    best_or_parent = parent_id or str(state.get("best_exp_id") or "")
    if best_or_parent:
        ev_bp = comp_dir / "experiments" / best_or_parent / "eval_report.json"
        if ev_bp.exists():
            rd = (cio.load_json(ev_bp).get("residual_diagnostics") or {})
            if rd.get("bias_direction"):
                lines.append(
                    f"- Residual Diagnostics (diagnostic-only on `{best_or_parent}`, Search OOF): "
                    f"{rd.get('bias_direction')} (signed_mean_err={rd.get('signed_mean_error')}, "
                    f"overpredict_ratio={rd.get('overpredict_ratio')}, "
                    f"low_tail_bias={rd.get('low_tail_signed_bias')}, high_tail_bias={rd.get('high_tail_signed_bias')})"
                )

    # Negative pitfall blacklist (last 10 bullets)
    neg_p = comp_dir / "registry" / "lessons_negative.md"
    if neg_p.exists():
        neg_bullets = [ln.strip() for ln in neg_p.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("- ")]
        if neg_bullets:
            lines.append("- Negative Pitfall Blacklist (NEVER repeat these):")
            for b in neg_bullets[-10:]:
                lines.append(f"  {b}")

    return "\n".join(lines) + "\n"


def write_handoff_snapshot(comp_dir: pathlib.Path) -> pathlib.Path:
    """Write a clean plain-Chinese context-reset handoff snapshot (every k=5 experiments or on demand)."""
    cfg = cio.load_json(comp_dir / "competition_config.json")
    state = cio.load_json(comp_dir / "state" / "loop_state.json")
    ledger = [r for r in cio.read_jsonl(comp_dir / "registry" / "experiments.jsonl") if r.get("event") is None]
    sh_p = comp_dir / "state" / "shelved_branches.json"
    shelved = cio.load_json(sh_p) if sh_p.exists() else []
    neg_p = comp_dir / "registry" / "lessons_negative.md"
    neg_bullets = [ln.strip() for ln in neg_p.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("- ")] if neg_p.exists() else []

    now_local = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: List[str] = [
        f"# 会话上下文重置交接快照 — `{cfg.get('competition_slug')}`",
        "",
        f"> 生成时间：`{now_local}` ｜ 已跑实验：`{state.get('experiments_run', 0)}` 轮 ｜ 建议每 5 轮或长会话变慢时执行 `/compact` 或开新会话并先读本文件防退化。",
        "",
        "## 1. 当前核心状态",
        f"- **初始强基线**：`{state.get('anchor_exp_id')}`（本地分 `{state.get('anchor_cv')}`）",
        f"- **当前最优方案**：`{state.get('best_exp_id')}`（本地分 `{state.get('best_cv')}`）",
        f"- **连续无提升轮次**：`{state.get('consecutive_no_gain', 0)}` ｜ **策略转向次数**：`{state.get('pivot_cycles_used', 0)}`",
        f"- **同质动作提醒**：{state.get('mono_loop_advisory') or '暂无（动作分布健康）'}",
        "",
        "## 2. 最近 6 轮实验谱系",
    ]
    for r in ledger[-6:]:
        lines.append(
            f"- `{r.get('exp_id')}`（基于 `{r.get('parent_exp_id') or 'anchor'}` ｜ 类型 `{r.get('action_tag') or r.get('change_type', '-')}`）→ `{r.get('verdict')}`，本地分 `{r.get('overall_cv')}`，变化 `{r.get('delta_vs_best')}`"
        )
    if not ledger:
        lines.append("- （暂无实验记录）")

    lines.extend(["", "## 3. 暂缓搁置分支池（卡分时优先考虑回溯重启）"])
    if shelved:
        for s in shelved[-8:]:
            lines.append(
                f"- `{s.get('exp_id')}`（基于 `{s.get('parent_exp_id')}` ｜ 类型 `{s.get('action_tag')}` ｜ CV=`{s.get('overall_cv')}`）：{s.get('reason')}"
            )
    else:
        lines.append("- （暂无搁置分支）")

    lines.extend(["", "## 4. 负向踩坑黑名单（绝对不要重踩）"])
    if neg_bullets:
        lines.extend(neg_bullets[-12:])
    else:
        lines.append("- （暂无记录）")

    ruler_p = comp_dir / "state" / "lb_ruler.json"
    if ruler_p.exists():
        rs = cio.load_json(ruler_p)
        if rs.get("qualitative_guidance"):
            lines.extend(["", "## 5. 线上探针定性标尺", f"- {rs['qualitative_guidance']}"])

    out_path = comp_dir / "state" / "handoff_snapshot.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Scoped Codex memory builder, shelved-branch archive, and context-reset snapshot")
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--build-codex-context", action="store_true")
    parser.add_argument("--parent-exp", default="")
    parser.add_argument("--write-handoff", action="store_true")
    parser.add_argument("--shelve", action="store_true")
    parser.add_argument("--exp-id", default="")
    parser.add_argument("--reason", default="")
    parser.add_argument("--action-tag", default="")
    parser.add_argument("--add-negative", default="")
    parser.add_argument("--source", default="manual")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()

    if args.add_negative:
        p = append_negative_lesson(comp_dir, args.add_negative, source=args.source)
        print(json.dumps({"added": True, "path": str(p)}, ensure_ascii=False))
        return 0

    if args.shelve:
        if not args.exp_id or not args.reason:
            print("ERROR: --shelve requires --exp-id and --reason", file=sys.stderr)
            return 1
        rec = shelve_branch(comp_dir, args.exp_id, args.reason, args.action_tag)
        print(json.dumps({"shelved": True, "record": rec}, indent=2, ensure_ascii=False))
        return 0

    if args.build_codex_context:
        sys.stdout.write(build_codex_scoped_context(comp_dir, parent_exp_id=args.parent_exp))
        return 0

    if args.write_handoff:
        out = write_handoff_snapshot(comp_dir)
        print(json.dumps({"written": True, "path": str(out)}, ensure_ascii=False))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

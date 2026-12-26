#!/usr/bin/env python3
"""Antigravity PreInvocation Sober Reality Anchor for agy2cdx.

Directly counteracts LLM optimism bias ("小涨一点就吹成突破 / 对线上 LB 太自信")
by injecting a compact, strictly factual cold-water anchor ONCE at the start of
each user turn (`invocationNum == 0`) inside an active Kaggle competition workspace.

Contract & Safety:
  - Strictly follows Antigravity `PreInvocationHookResult` schema
    (`{"injectSteps": [...], "terminationBehavior": ""}`, zero unknown keys).
  - Fires ONLY when `invocationNum == 0` (never repeats across tool-call loops).
  - Completely silent (empty `injectSteps`) outside Kaggle workspaces, on `/btw`
    side branches, and in non-owner conversations.
  - Pure Python stdlib only; fails open silently on any error.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional

BTW_RE = re.compile(r"(?:^|\s)/btw\b", flags=re.IGNORECASE)


def emit(inject_msg: Optional[str] = None) -> None:
    if inject_msg:
        payload = {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": inject_msg,
                    }
                }
            ],
            "terminationBehavior": "",
        }
    else:
        payload = {
            "injectSteps": [],
            "terminationBehavior": "",
        }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def find_active_comp_dir(cwd: str, workspace_paths: List[str]) -> Optional[pathlib.Path]:
    candidates: List[pathlib.Path] = []
    if cwd:
        candidates.append(pathlib.Path(cwd))
    for wp in workspace_paths:
        if wp:
            candidates.append(pathlib.Path(wp))

    for base in candidates:
        if (base / "state" / "loop_state.json").exists():
            return base
        ptr = base / ".agy2cdx_active_comp"
        if ptr.exists():
            try:
                target = pathlib.Path(ptr.read_text(encoding="utf-8").strip())
                if (target / "state" / "loop_state.json").exists():
                    return target
            except OSError:
                pass
    return None


def is_btw_branch(last_user_input: str, transcript_path: str) -> bool:
    if last_user_input and BTW_RE.search(last_user_input):
        return True
    if transcript_path:
        p = pathlib.Path(transcript_path)
        if p.exists():
            try:
                with p.open("r", encoding="utf-8", errors="ignore") as fh:
                    for idx, line in enumerate(fh):
                        if idx >= 4:
                            break
                        if "/btw" in line.lower():
                            return True
            except OSError:
                pass
    return False


def main() -> int:
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            emit()
            return 0
        payload = json.loads(raw)
    except Exception:
        emit()
        return 0

    # Gate strictly to turn start (`invocationNum == 0`) so we never spam across tool loops!
    if int(payload.get("invocationNum", 0)) != 0:
        emit()
        return 0

    last_user_input = str(payload.get("lastUserInput") or "")
    transcript_path = str(payload.get("transcriptPath") or "")
    if is_btw_branch(last_user_input, transcript_path):
        emit()
        return 0

    cwd = str(payload.get("cwd") or "")
    workspace_paths = [str(p) for p in (payload.get("workspacePaths") or [])]
    comp_dir = find_active_comp_dir(cwd, workspace_paths)
    if comp_dir is None:
        emit()
        return 0

    # Enforce same owner-conversation isolation as Stop hook
    conv_id = str(payload.get("conversationId") or "").strip()
    owner_file = comp_dir / "state" / "loop_owner.json"
    if owner_file.exists() and conv_id:
        try:
            owner_id = str(json.loads(owner_file.read_text(encoding="utf-8")).get("owner_conversation_id") or "").strip()
            if owner_id and owner_id != conv_id:
                emit()
                return 0
        except Exception:
            pass

    try:
        state = json.loads((comp_dir / "state" / "loop_state.json").read_text(encoding="utf-8"))
    except Exception:
        emit()
        return 0

    # Compute real historical hit rate straight from machine ledger
    n_total = 0
    n_accepted = 0
    n_rejected = 0
    ledger_p = comp_dir / "registry" / "experiments.jsonl"
    if ledger_p.exists():
        for ln in ledger_p.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                r = json.loads(s)
            except Exception:
                continue
            if r.get("event") is not None or r.get("is_anchor"):
                continue
            n_total += 1
            v = str(r.get("verdict") or "")
            if v in ("VERIFIED_BEST", "VERIFIED_KEEP"):
                n_accepted += 1
            elif v.startswith("REJECT"):
                n_rejected += 1

    hit_rate_str = f"{(100.0 * n_accepted / n_total):.0f}%" if n_total > 0 else "-"
    cons_no_gain = int(state.get("consecutive_no_gain", 0))
    lockbox_str = "已通过10%锁箱" if state.get("lockbox_passed") else "尚未过10%留存锁箱"

    sober_latest = state.get("latest_sober_assessment") or {}
    gain_tier = str(sober_latest.get("gain_tier_cn") or "尚未产生可靠净提升")
    ci_low = sober_latest.get("conservative_gain_ci_low")
    ci_str = f"，保守下界 ci_low={ci_low:+.6f}" if isinstance(ci_low, (int, float)) else ""

    # Online LB reality check
    lb_p = comp_dir / "state" / "lb_ruler.json"
    lb_note = "线上探针不足 3 次（尚无统计证据证明本地涨分能复现到线上，严禁预测线上必涨）"
    if lb_p.exists():
        try:
            rs = json.loads(lb_p.read_text(encoding="utf-8"))
            if rs.get("status") == "CALIBRATED":
                gs = rs.get("gap_stability") or {}
                gstd = gs.get("gap_std")
                gstd_str = f"，历史分差自然波动约 ±{float(gstd):.6f}" if isinstance(gstd, (int, float)) else ""
                lb_note = (
                    f"已校准 {rs.get('n_probes')} 次线上探针：方向「{rs.get('alignment_grade')}」"
                    f"（{rs.get('overall_concordant_pairs')}/{rs.get('overall_n_pairs')} 对同向{gstd_str}）；"
                    f"单次线上提交仍受 Public LB 抽样噪声影响"
                )
            else:
                lb_note = f"当前仅 {rs.get('n_probes', 0)} 次线上出分（不足 3 次），本地涨分能否复现到线上毫无把握"
        except Exception:
            pass

    # Active reminder if kaggle-score-climb (264-case experience DB + 364 GM claims) hasn't been consulted yet or stalled!
    climb_info = state.get("climb") or {}
    climb_consulted = bool(climb_info.get("consulted")) or (comp_dir / "state" / "climb_brief_latest.json").exists()
    climb_last_exp = int(climb_info.get("last_experiments_run", -1))
    exp_run_now = int(state.get("experiments_run", 0))
    climb_nudge = ""
    if not climb_consulted:
        climb_nudge = (
            f"\n- 经验库未调用提醒：本赛尚未检索 `kaggle-score-climb`（264 场战例 + 364 条 GM 断言 + 技法反例）！"
            f"请优先执行 `python3 scripts/consult_climb.py --comp-dir \"{comp_dir}\" --stage phase0` 获取结构类比与高复现技法，切勿凭感觉闭门造车。"
        )
    elif cons_no_gain >= 2 and (exp_run_now - climb_last_exp) >= 2:
        climb_nudge = (
            f"\n- 卡分查库提醒：已连续 {cons_no_gain} 轮无提升，请立刻带着当前瓶颈/错例关键词重查 `kaggle-score-climb`："
            f"`python3 scripts/consult_climb.py --comp-dir \"{comp_dir}\" --stage pivot --query \"<当前痛点关键词>\"`，从 264 场历史战例与技法反例里找破局点！"
        )

    anchor_msg = (
        "[AGY2CDX 冷静校准 — 事实锚定，严守证据边界]\n"
        f"- 机器真实战绩：非基线实验 {n_total} 轮（采纳 {n_accepted} / 拒绝 {n_rejected}，真实命中率 {hit_rate_str}），"
        f"连续无提升 {cons_no_gain} 轮，状态：{lockbox_str}。\n"
        f"- 最新确定性定级：{gain_tier}{ci_str}。\n"
        f"- 线上 LB 现实：{lb_note}。{climb_nudge}\n"
        "- 平衡铁律：按比赛激烈度与当前阶段客观看待涨幅价值（后期边缘效应强，高确定性小幅稳健提优同样珍贵）；"
        "但严守证据边界——绝不把宽区间/未验证的涨分吹成“突破/稳涨”，严禁预测具体线上 LB 分数或担保单次必涨；"
        "先报不确定性、失败项与最差折，再报机器原数；线上掉分先查过拟合/泄漏/推理差异，不许直接甩锅给 LB 噪声。"
    )
    emit(anchor_msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

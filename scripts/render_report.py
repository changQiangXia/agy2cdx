#!/usr/bin/env python3
"""终审提交审批单与客观战报生成器 (render_report.py) — 全中文、少黑话、机器直出防谎报。

所有数据均直接从机器只读账本与检验报告读取（`loop_state.json`、`experiments.jsonl`、
`verify_report.json`、`eval_report.json`、`runtime_budget_report.json`、`chaos_test_report.json`、
`lb_anchors.jsonl`、`lb_ruler.json`），AGY 必须原样贴出，严禁篡改或隐瞒失败记录。

用法:
  python3 scripts/render_report.py --comp-dir DIR
"""

from __future__ import annotations

import argparse
import datetime
import pathlib
import sys
from typing import Any, Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


VERDICT_CN = {
    "ANCHOR_BASELINE": "初始基线",
    "VERIFIED_BEST": "已采纳（当前最佳）",
    "VERIFIED_SIMPLIFY": "已采纳（化繁为简胜出）",
    "VERIFIED_KEEP": "已验证有效",
    "REJECT": "未采纳",
    "REJECT_AUDIT_FAIL": "复审未通过（已退回）",
    "SUSPICIOUS_AUDIT_REQUIRED": "涨幅偏大（待挑错复审）",
    "AUDIT_REQUIRED": "涉及核心流程（待挑错复审）",
}

MISSING_CHECK_CN = {
    "anchor_backbone_verified": "尚未锁定可靠的初始基线",
    "verified_improvement_over_anchor": "尚未跑出相对基线的可靠净提升",
    "plateau_and_loo_verified": "尚未完成参数稳健性或多余步骤清理检查",
    "sanity_and_parity_verified": "尚未通过本地与线上预测一致性检查",
    "final_redteam_audit_passed": "尚未通过提交前的独立代码挑错复审",
    "lockbox_and_cv_lb_aligned": "尚未通过 10% 留存样本终审，或存在本地与线上方向背离",
    "runtime_budget_verified": "尚未通过防超时、代码体积 <1MB 或乱序/缺失值压测",
    "arena_selection_passed": "尚未完成至少 3x 选 x 的擂台赛淘汰与择优",
    "fixed_seed_ab_verified": "尚未通过本地完整端到端固定种子 A/B 验收",
}

BREAKER_CN = {
    "CV_BROKEN": "本地验证涨分但线上实测掉分，已暂停继续调参，需先排查偏差原因",
    "NO_VERIFIED_IMPROVEMENT_LOCKBOX_REJECTED": "方案在搜索样本上看着涨分，但在从未看过的 10% 留存样本上掉分（确认过拟合，已诚实退回）",
    "NO_VERIFIED_IMPROVEMENT_MAX_EXPERIMENTS": "已跑满本轮实验次数上限，未找到满足全部核验标准的可靠提升",
    "NO_VERIFIED_IMPROVEMENT_MAX_HOURS": "已达到本轮时间上限，未找到满足全部核验标准的可靠提升",
    "NO_VERIFIED_IMPROVEMENT_SATURATED": "连续多轮尝试并转向排查后仍无可靠提升，已诚实收口",
}


def fmt(val: Any, nd: int = 6) -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.{nd}f}"
    return str(val)


def fmt_signed(val: Any, nd: int = 6) -> str:
    if val is None:
        return "-"
    fv = float(val)
    sign = "+" if fv > 0 else ""
    return f"{sign}{fv:.{nd}f}"


def translate_reason(raw: str) -> str:
    s = str(raw)
    if "WORST_FOLD_DEGRADATION" in s:
        return "某单折明显掉分（不允许拆东墙补西墙）"
    if "DOMAIN_SLICE_DEGRADATION" in s:
        return "特定业务切片明显掉分"
    if "SLICE_DEGRADATION" in s:
        return "部分分数段明显掉分"
    if "DOWNSIDE_RISK_TOO_HIGH" in s:
        return "重复抽样下变差的风险偏高"
    if "SURGICAL_TOO_BROAD" in s:
        return "改动样本比例过大，不够克制"
    if "SURGICAL_COLLATERAL_DAMAGE" in s:
        return "改动的样本里误伤过多（改对率不达标）"
    if "SURGICAL_TEST_RATE_SHIFT" in s:
        return "测试集触发改动的比例与本地偏差过大"
    if "WATCH_SLICE_DEGRADATION" in s:
        return "与历史线上最同频的业务切片掉分（线上风险偏高）"
    if "WATCH_FOLD_DEGRADATION" in s or "RULER_DISAGREEMENT" in s:
        return "与历史线上最同频的参考折出现掉分（线上风险偏高）"
    if "SCOPE_CREEP_FAIL" in s or "SILENT_SCOPE_CREEP" in s:
        return "后处理阶段违规改了随机种子、折划分或模型超参"
    if "REJECT_AUDIT_FAIL" in s:
        return "未通过独立代码挑错复审"
    if "PENDING_REDTEAM_AUDIT" in s:
        return "涨幅偏大或改动核心流程，尚未完成独立挑错复审"
    if "FIXED_SEED_AB_FAILED" in s:
        return "本地完整端到端固定种子 A/B 验收未通过"
    if "E2E_OOF_PARITY_DRIFT" in s or "E2E_TEST_PARITY_DRIFT" in s:
        return "完整端到端全链路结果与单独实验不一致（疑似集成/随机流漂移）"
    if "SOURCE_SHA256_MISMATCH" in s:
        return "提交前代码文件指纹与当时评估的版本不一致（疑似事后暗改代码）"
    if "MISSING_SOURCE_SCRIPT" in s:
        return "缺少与评估记录绑定的源码脚本，无法核验代码一致性"
    if "SIMPLIFY_DEGRADED" in s or "SIMPLIFY_CI_NEGATIVE" in s:
        return "精简代码/步骤后分数出现明显回撤（未满足不劣化前提）"
    if "DUPLICATE_CLONE" in s:
        return "与已有候选预测完全相同（无效重复凑数）"
    if "plateau_failed" in s:
        return "参数不够稳健（微调即崩或各折参数波动大，疑似过拟合）"
    if "bootstrap_ci_low" in s:
        return "提升幅度未超过随机波动，把握不足"
    if "fold_win_ratio" in s:
        return "变好的折数比例不够高"
    if "delta_vs_anchor" in s:
        return "相对初始基线没有达到可靠净提升"
    if "delta_vs_best" in s:
        return "分数没有超过当前最佳方案"
    if "relative_gain=" in s or "median_gain" in s:
        return "单步涨幅异常偏大，已自动拦下等待独立挑错复查"
    return s


def main() -> int:
    parser = argparse.ArgumentParser(description="生成全中文、少黑话的机器直出终审提交审批单")
    parser.add_argument("--comp-dir", required=True)
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    state_path = comp_dir / "state" / "loop_state.json"
    state = cio.load_json(state_path)
    ledger = cio.read_jsonl(comp_dir / "registry" / "experiments.jsonl")
    anchors = cio.read_jsonl(comp_dir / "registry" / "lb_anchors.jsonl")

    slug = cfg["competition_slug"]
    mode = cfg.get("competition_mode", "classic_csv")
    mode_cn = "代码离线重跑赛（Notebook 提交）" if mode == "code_notebook" else "结果文件提交赛（CSV 提交）"
    metric_name = cfg.get("metric_name", "未知指标")
    higher = bool(cfg.get("higher_is_better", False))
    direction_cn = "越高越好" if higher else "越低越好"
    grad_status = state.get("graduation_status", "PENDING")
    breaker = state.get("circuit_breaker_status", "NONE")

    if grad_status == "GRADUATION_PASS":
        banner = "✅ 已通过全部核验，可以提交（尚未提交，等你确认）"
    elif breaker != "NONE":
        breaker_desc = BREAKER_CN.get(breaker, breaker)
        banner = f"🛡️ 诚实停机 · 原封不动明哲保身（未提交）：{breaker_desc}"
    else:
        banner = f"⏳ 自动迭代进行中（当前阶段：{state.get('phase', '未知')}）"

    now_local = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    missing_raw = state.get("graduation_missing_checks") or []
    missing_cn = [MISSING_CHECK_CN.get(m, m) for m in missing_raw]

    lines: List[str] = [
        f"# 终审提交审批单 — `{slug}`",
        "",
        f"> **当前结论**：{banner}",
        f"> **生成时间**：`{now_local}`（由核验程序从本地账本自动直出，禁止模型手工修改）",
        f"> **比赛类型**：{mode_cn} ｜ **评价指标**：`{metric_name}`（{direction_cn}）",
        "",
        "## 一、核心战绩一览",
        "",
        f"- **初始强基线**：`{state.get('anchor_exp_id') or '暂无'}` → 本地验证分 **`{fmt(state.get('anchor_cv'))}`**",
        f"- **当前最优方案**：`{state.get('best_exp_id') or '暂无'}` → 本地验证分 **`{fmt(state.get('best_cv'))}`**",
        f"- **本轮迭代进度**：已做 `{state.get('experiments_run', 0)}` / `{cfg.get('budget', {}).get('max_experiments', 20)}` 轮实验，连续无提升 `{state.get('consecutive_no_gain', 0)}` 轮，策略转向 `{state.get('pivot_cycles_used', 0)}` 次",
        f"- **本地与线上方向是否正常**：{'⚠️ 发现方向背离（已冻结调参）' if state.get('cv_broken') else '正常（未发现背离）'}",
    ]

    if state.get("lockbox_opened"):
        lres = state.get("lockbox_result") or {}
        lb_pass_cn = "✅ 通过" if lres.get("passed") else "❌ 未通过（确认过拟合）"
        lines.append(
            f"- **10% 独立留存样本终审**（全程未参与调参）：{lb_pass_cn}（基线 `{fmt(lres.get('lockbox_anchor_score'))}` → 当前 `{fmt(lres.get('lockbox_best_score'))}`，独立净提升 `{fmt_signed(lres.get('lockbox_delta_vs_anchor'))}`）"
        )
    else:
        lines.append("- **10% 独立留存样本终审**：尚未开箱（或样本量较小未启用）")

    audit_cn = "✅ 通过（0 个高危问题）" if state.get("final_audit_passed") else "未完成或未通过"
    lines.append(f"- **提交前独立代码挑错复审**：{audit_cn}")
    if state.get("rolled_back_overfit_exp_id"):
        lines.append(
            f"- **防弄巧成拙自动回退**：已自动撤回未过留存样本终审的方案 `{state.get('rolled_back_overfit_exp_id')}`，完好退回原底座 `{state.get('safe_preserved_exp_id') or state.get('anchor_exp_id')}`"
        )
    elif breaker != "NONE":
        lines.append(
            f"- **防弄巧成拙保障**：所有未通过核验的尝试均已丢弃，完整保留安全底座 `{state.get('safe_preserved_exp_id') or state.get('anchor_exp_id')}` 原貌"
        )
    if state.get("mono_loop_advisory"):
        lines.append(f"- **同质动作温和提醒**：{state.get('mono_loop_advisory')}")
    climb_st = state.get("climb") or {}
    if climb_st.get("consulted"):
        st_list = "、".join(climb_st.get("stages_consulted") or [])
        lines.append(f"- **历史经验库参考（`kaggle-score-climb`）**：已参考 `{climb_st.get('consult_count', 1)}` 次（阶段：{st_list or '-'}，仅供启发与避坑）")
    else:
        lines.append("- **历史经验库参考（`kaggle-score-climb`）**：本次未调用（按赛题需要可随时用 `scripts/consult_climb.py` 查阅启发）")
    shelved_p = comp_dir / "state" / "shelved_branches.json"
    if shelved_p.exists():
        shelved_list = cio.load_json(shelved_p)
        if isinstance(shelved_list, list) and shelved_list:
            lines.append(f"- **暂缓搁置分支池**：已归档 `{len(shelved_list)}` 条有潜力的备用路线（卡分时可随时回溯重启）")
    if missing_cn:
        lines.append(f"- **尚未满足的放行条件**：{'；'.join(missing_cn)}")
    else:
        lines.append("- **放行条件**：全部达标 ✅")
    lines.append("")

    # Section 2: Best candidate detailed plain-Chinese breakdown
    best_id = state.get("best_exp_id")
    if best_id:
        best_eval_p = comp_dir / "experiments" / best_id / "eval_report.json"
        best_ver_p = comp_dir / "experiments" / best_id / "verify_report.json"
        lines.extend([
            f"## 二、最优方案体检详情（`{best_id}`）",
            "",
        ])
        if best_eval_p.exists():
            be = cio.load_json(best_eval_p)
            boot = be.get("bootstrap") or {}
            plat = be.get("plateau") or {}
            surg = be.get("surgical") or {}
            nd = be.get("non_degradation") or {}
            sl = nd.get("slice_check") or {}
            rl = be.get("lb_ruler") or {}
            dr = be.get("delicate_regime") or {}
            sa = be.get("sober_assessment") or {}

            lines.append(f"- **相比初始基线净提升**：`{fmt_signed(be.get('delta_vs_anchor'))}`")
            if sa:
                ci_low_s = fmt_signed(sa.get("conservative_gain_ci_low"))
                lines.append(
                    f"- **确定性冷静定级**：**{sa.get('gain_tier_cn', '-')}**（重复抽样保守下界 `ci_low = {ci_low_s}`，下界占点估计比例 `{float(sa.get('ci_tightness_ratio') or 0) * 100:.0f}%`）"
                )
                if sa.get("lb_transfer_reality_check"):
                    lines.append(f"- **线上复现冷静评估**：{sa.get('lb_transfer_reality_check')}")
            if be.get("fold_wins") is not None:
                lines.append(
                    f"- **各折交叉验证表现**：`{be.get('fold_wins')}/{be.get('n_folds')}` 折变好，最差一折变化 `{fmt_signed(nd.get('worst_fold_delta'))}`（{'✅ 没有拆东墙补西墙' if nd.get('passed', True) else '⚠️ 存在局部掉分'}）"
                )
            if sl.get("evaluated"):
                lines.append(
                    f"- **高/中/低 5 个分数段检查**：{'✅ 全部稳健' if sl.get('passed') else '⚠️ 有分段明显掉分'}（掉分段数 `{sl.get('degraded_count')}/{sl.get('n_slices')}`，最差段相对回撤 `{float(sl.get('worst_slice_rel_drop', 0))*100:.2f}%`）"
                )
            dsl = nd.get("domain_slice_check") or {}
            if dsl.get("enabled"):
                bad_d = [x.get("slice") for x in (dsl.get("severe_drops") or [])]
                bad_d_str = f"（掉分切片：{', '.join(str(x) for x in bad_d)}）" if bad_d else ""
                lines.append(
                    f"- **业务切片防退化检查**：{'✅ 全部稳健' if dsl.get('passed') else '⚠️ 存在业务切片掉分'}（共检查 `{dsl.get('n_slices')}` 个切片）{bad_d_str}"
                )
            rd = be.get("residual_diagnostics") or {}
            if rd.get("bias_direction"):
                over_pct = float(rd.get("overpredict_ratio") or 0.0) * 100.0
                lines.append(
                    f"- **残差偏差诊断（仅辅助排错，不改官方指标）**：{rd.get('bias_direction')}（平均偏差 `{fmt_signed(rd.get('signed_mean_error'))}`，高估样本占比 `{over_pct:.1f}%`，低值段偏差 `{fmt_signed(rd.get('low_tail_signed_bias'))}`，高值段偏差 `{fmt_signed(rd.get('high_tail_signed_bias'))}`）"
                )
            if boot:
                p_deg = float(boot.get("p_non_improve", 1.0)) * 100.0
                lines.append(
                    f"- **重复抽样稳定性（防碰运气）**：{'✅ 显著可靠' if boot.get('significant_gain') else '❌ 把握不足'}（抽样变差概率 `{p_deg:.2f}%`，已按累计试探 `{boot.get('n_looks', 1)}` 次自动收紧标准）"
                )
            if plat.get("required"):
                nb_pct = float(plat.get("neighbor_pass_ratio") or 0.0) * 100.0
                lines.append(
                    f"- **参数稳健性（防硬凑数字）**：{'✅ 稳健' if plat.get('passed') else '❌ 疑似凑数过拟合'}（参数左右微调 5%~10% 仍有 `{nb_pct:.0f}%` 高于基线，各折找出的参数波动度 `{fmt(plat.get('max_fold_param_cv'), 3)}`）"
                )
            if surg.get("modification_rate") is not None:
                mr_pct = float(surg["modification_rate"]) * 100.0
                prec = surg.get("surgical_precision")
                prec_str = f"{float(prec) * 100:.1f}%" if prec is not None else "-"
                ratio = surg.get("test_oof_mod_rate_ratio")
                ratio_str = f"，测试集与本地触发倍率 `{ratio}×`" if ratio is not None else ""
                lines.append(
                    f"- **改动克制与防误伤**：改动了 `{mr_pct:.2f}%` 的样本，其中 **变好 `{surg.get('n_helped')}` 条、变差 `{surg.get('n_hurt')}` 条**（改对率 `{prec_str}`{ratio_str}）"
                )
            if dr.get("active") or (dr.get("diff_scope") or {}).get("present"):
                ds = dr.get("diff_scope") or {}
                scope_map = {"focused": "改动集中克制", "broad_review_recommended": "改动较分散（需关注是否夹带无关修改）", "unchanged": "无实质代码变化"}
                scope_cn = scope_map.get(str(ds.get("scope_assessment") or ""), "正常")
                lines.append(
                    f"- **强底座精细改法检查**：`{scope_cn}`，与原底座预测相关度 `{fmt(dr.get('observed_corr_with_base'), 4)}`（{'✅ 未暗改底层模型与种子' if dr.get('passed', True) else '❌ 发现违规越界修改'}）"
                )
                for adv in dr.get("advisories") or []:
                    lines.append(f"  - *提醒*：{adv}")
            if rl.get("active"):
                wf = rl.get("watch_folds") or []
                ws = rl.get("watch_slices") or []
                wf_deltas = rl.get("watch_fold_deltas") or {}
                ws_deltas = rl.get("watch_slice_deltas") or {}
                wf_str = f"重点参考折 {wf} 变化 `{wf_deltas}`" if wf else "按全局方向核对"
                ws_str = f"｜重点业务切片 {ws} 变化 `{ws_deltas}`" if ws else ""
                lines.append(
                    f"- **历史线上探针定性核对**：历史方向「{rl.get('alignment_grade', '-')}」，{wf_str}{ws_str}（{'✅ 重点参考区未掉分' if rl.get('passed') else '❌ 重点参考区掉分'}）"
                )
                for adv in rl.get("advisories") or []:
                    lines.append(f"  - *提醒*：{adv}")

        if best_ver_p.exists():
            bv = cio.load_json(best_ver_p)
            par = (bv.get("checks") or {}).get("inference_parity") or {}
            dist = (bv.get("checks") or {}).get("distribution_alignment") or {}
            lines.append(
                f"- **线上推理一致性与分布检查**：{'✅ 通过' if bv.get('status') == 'PASS' else '❌ 未通过'}（本地与线上推理最大误差 `{par.get('max_abs_diff', '无')}`；训练与测试预测分布差异度 `{dist.get('ks_stat', '-')}`，越接近 0 越一致）"
            )

        best_rb_p = comp_dir / "experiments" / best_id / "runtime_budget_report.json"
        if best_rb_p.exists():
            rb = cio.load_json(best_rb_p)
            proj = rb.get("projection") or {}
            csz = rb.get("code_size") or {}
            util_pct = float(proj.get("utilization_ratio") or 0.0) * 100.0
            limit_min = round(float(proj.get("kaggle_timeout_limit_sec") or 0.0) / 60.0, 1)
            rb_st_map = {
                "FAIL_CODE_SIZE_OVER_1MB": "代码超过 1 MB 官方上限",
                "FAIL_TIMEOUT_RISK": "存在超时风险",
                "WARN_EXCEEDS_SAFETY_MARGIN": "耗时超过 70% 安全红线",
                "FAIL_STATIC_TIMEOUT_TRAP": "存在离线联网或死循环隐患",
            }
            rb_st_cn = "✅ 安全通过" if rb.get("passed") else f"❌ 未通过（{rb_st_map.get(str(rb.get('status')), str(rb.get('status')))}）"
            high_traps_n = len((rb.get("static_scan") or {}).get("high_traps", []))
            lines.append(
                f"- **防超时与代码体积检查**：{rb_st_cn}｜预计线上运行 `{proj.get('projected_total_min', '-')} 分钟 / {limit_min} 分钟上限`（占比 `{util_pct:.1f}%`）｜提交代码体积 `{csz.get('total_kb', '-')} KB / 1024 KB 上限`｜高危卡死隐患 `{high_traps_n}` 项"
            )

        best_chaos_p = comp_dir / "experiments" / best_id / "chaos_test_report.json"
        if best_chaos_p.exists():
            ch = cio.load_json(best_chaos_p)
            pp = (ch.get("clean_pass") or {}).get("packaging_parity") or {}
            mem = ch.get("memory") or {}
            lines.append(
                f"- **提交包断网乱序/缺失值压测**：{'✅ 通过' if ch.get('passed') else '❌ 失败'}（打包前后预测误差 `{pp.get('max_abs_diff', '-')}`，峰值内存 `{mem.get('peak_rss_mb', '-')} MB`）"
            )

        best_ab_p = comp_dir / "experiments" / best_id / "fixed_seed_ab_report.json"
        if best_ab_p.exists():
            ab = cio.load_json(best_ab_p)
            if ab.get("skipped"):
                lines.append(
                    f"- **本地完整端到端固定种子 A/B**：⚠️ 条件受限未运行（原因：{ab.get('skip_reason')}）"
                )
            else:
                abm = ab.get("metrics") or {}
                abp = ab.get("parity_vs_modular") or {}
                ex = ab.get("execution") or {}
                t_a = (ex.get("run_a") or {}).get("elapsed_sec")
                t_b = (ex.get("run_b") or {}).get("elapsed_sec")
                t_str = f"，端到端耗时 A=`{t_a}s` / B=`{t_b}s`" if (t_a is not None and t_b is not None) else ""
                p_str = f"，与模块化结果最大误差 `{abp.get('oof_max_abs_diff')}`" if abp.get("checked") else ""
                ab_ok_cn = "✅ 通过" if ab.get("passed") else f"❌ 未通过（{'；'.join(translate_reason(x) for x in (ab.get('failures') or []))}）"
                lines.append(
                    f"- **本地完整端到端固定种子 A/B**（种子 `{ab.get('seed')}`）：{ab_ok_cn}｜端到端 A `{fmt(abm.get('score_a'))}` → B `{fmt(abm.get('score_b'))}`（净提升 `{fmt_signed(abm.get('delta_b_vs_a'))}`，赢折 `{abm.get('fold_wins')}/{abm.get('n_folds')}`{p_str}{t_str}）"
                )

        kdir = comp_dir / cfg.get("code_competition", {}).get("kernel_dir", "submission_kernel")
        if (kdir / "artifact_manifest.json").exists():
            mf = cio.load_json(kdir / "artifact_manifest.json")
            lines.append(
                f"- **外挂模型权重防旧版本核对**：✅ 已锁定 `{mf.get('dataset_ref')}@{mf.get('dataset_version')}`（共 `{mf.get('n_files')}` 个文件，启动时自动核对文件指纹）"
            )
        lines.append("")

    # Optional Arena section (3x -> x Tournament Selection)
    arena_p = comp_dir / "state" / "arena_report.json"
    arena_data = cio.load_json(arena_p) if arena_p.exists() else None
    if arena_data:
        ar_st = str(arena_data.get("status") or "")
        ar_st_cn = {
            "ARENA_PASS": "✅ 擂台赛达标完成",
            "POOL_INSUFFICIENT": "⏳ 参赛候选数量不足（尚未满足至少 3x 门槛）",
            "INSUFFICIENT_QUALIFIED": "⚠️ 达标入围人数不足目标名额（宁缺毋滥，未用次品凑数）",
        }.get(ar_st, ar_st)
        lines.extend([
            "## 擂台赛淘汰与择优结果（至少 3x 选 x）",
            "",
            f"- **赛制状态**：{ar_st_cn}｜目标挑出 **`{arena_data.get('target_x')}`** 个候选（最低参赛门槛 **`{arena_data.get('min_pool_required')}`** 个，实际有效参赛 **`{arena_data.get('n_valid_challengers')}`** 个，通过硬核验入围 **`{arena_data.get('n_qualified')}`** 个）",
            f"- **参赛路线分布**：`{arena_data.get('action_tag_distribution')}`",
            "",
        ])
        sels = arena_data.get("selected_finalists") or []
        if sels:
            lines.extend([
                "| 名次 | 出线候选 | 策略路线 | 本地验证分 | 相比基线提升 | 循环赛积分 / 平均对决胜率 | 与前序入选最大相关度 | 入选理由 |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for s in sels:
                avg_wp = f"{float(s.get('avg_pairwise_win_prob', 0.0)) * 100:.1f}%"
                mcorr = fmt(s.get("max_corr_with_prior_selected"), 4)
                lines.append(
                    f"| #{s.get('finalist_slot')} | `{s.get('exp_id')}` | {s.get('action_tag')} | `{fmt(s.get('overall_cv'))}` | "
                    f"`{fmt_signed(s.get('delta_vs_anchor'))}` | `{s.get('arena_points')} / {avg_wp}` | `{mcorr}` | {s.get('selection_reason')} |"
                )
            lines.append("")
        elims = arena_data.get("eliminated_contenders") or []
        clones = arena_data.get("invalid_or_clone_contenders") or []
        if elims or clones:
            lines.append("- **被淘汰 / 无效参赛候选**：")
            for e in elims:
                r_cn = "；".join(translate_reason(x) for x in (e.get("elimination_reasons") or []))
                lines.append(f"  - `{e.get('exp_id')}`（{e.get('action_tag')}，本地分 `{fmt(e.get('overall_cv'))}`）：{r_cn}")
            for cl in clones:
                lines.append(f"  - `{cl.get('exp_id')}`：{translate_reason(str(cl.get('reason') or ''))}")
            lines.append("")
        for adv in arena_data.get("advisories") or []:
            lines.append(f"- *擂台提示*：{adv}")
        lines.append("")

    # Section 3: Complete unedited ledger in plain Chinese
    lines.extend([
        "## 三、全部实验流水账（包含所有失败与被拒记录，绝不隐瞒）",
        "",
        "| 轮次 | 实验编号 | 结论 | 本地验证分 | 相比最佳变化 | 赢折数 | 改动占比 / 改对率 | 参数稳健 | 说明 / 未采纳原因 |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    exp_rows = [r for r in ledger if r.get("event") is None]
    for idx, r in enumerate(exp_rows, 1):
        plat = r.get("plateau") or {}
        surg = r.get("surgical") or {}
        fw = f"{r.get('fold_wins')}/{r.get('n_folds')}" if r.get("fold_wins") is not None else "-"
        if surg.get("modification_rate") is not None:
            mr = f"{float(surg['modification_rate']) * 100:.1f}%"
            pr = f"{float(surg['surgical_precision']) * 100:.0f}%" if surg.get("surgical_precision") is not None else "-"
            surg_cell = f"{mr} / {pr}"
        else:
            surg_cell = "-"
        plat_cell = "稳健" if plat.get("passed") is True else ("不稳" if plat.get("required") else "-")
        verdict_cn = VERDICT_CN.get(str(r.get("verdict")), str(r.get("verdict")))
        raw_reasons = r.get("reject_reasons") or r.get("suspicious_reasons") or []
        if raw_reasons:
            note = "；".join(translate_reason(x) for x in raw_reasons)
        else:
            note = str(r.get("hypothesis") or "")[:60]
        lines.append(
            f"| {idx} | `{r.get('exp_id')}` | {verdict_cn} | `{fmt(r.get('overall_cv'))}` | "
            f"`{fmt_signed(r.get('delta_vs_best'))}` | `{fw}` | `{surg_cell}` | {plat_cell} | {note} |"
        )
    if not exp_rows:
        lines.append("| - | *（暂无实验记录）* | - | - | - | - | - | - | - |")
    lines.append("")

    # Section 4: Historical LB probes & qualitative ruler
    ruler_p = comp_dir / "state" / "lb_ruler.json"
    if anchors or ruler_p.exists():
        lines.extend([
            "## 四、历史线上提交与定性参考标尺",
            "",
        ])
        if ruler_p.exists():
            rs = cio.load_json(ruler_p)
            if rs.get("status") == "CALIBRATED":
                conc_pct = float(rs.get("overall_concordance_rate") or 0.0) * 100.0
                gap_grade = (rs.get("gap_stability") or {}).get("grade", "-")
                wf = rs.get("watch_folds") or []
                pats = rs.get("change_patterns") or {}
                lines.append(
                    f"- **定性总评**：基于 `{rs.get('n_probes')}` 次历史线上提交，本地与线上方向 **`{rs.get('alignment_grade')}`**（历史 `{rs.get('overall_concordant_pairs')}/{rs.get('overall_n_pairs')}` 对同向，同向率 `{conc_pct:.0f}%`）｜分差走势：{gap_grade}"
                )
                if wf:
                    lines.append(f"- **重点参考折**：第 `{', '.join(wf)}` 折与历史线上最同频（优化时重点确保不掉分）")
                ws_list = rs.get("watch_slices") or []
                if ws_list:
                    lines.append(f"- **重点业务切片**：`{', '.join(ws_list)}` 与历史线上高度同频（优化时重点守住不掉分）")
                if pats.get("effective_patterns"):
                    lines.append(f"- **历史线上有效方向**：{'；'.join(pats['effective_patterns'])}")
                if pats.get("risky_patterns"):
                    lines.append(f"- **历史线上易翻车方向**：{'；'.join(pats['risky_patterns'])}")
                if rs.get("qualitative_guidance"):
                    lines.append(f"- **定性实战结论**：{rs.get('qualitative_guidance')}")
            else:
                lines.append(
                    f"- **定性标尺状态**：暂未启用（当前已有 `{rs.get('n_probes', 0)}` 次线上提交，满 `{rs.get('min_probes_required', 3)}` 次后自动归纳定性参考标尺）"
                )
            lines.append("")
        if anchors:
            lines.extend([
                "| 提交时间 | 实验编号 | 本地验证分 | 线上实测分 | 状态 |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            st_map = {"SCORED": "已出分", "SUBMITTED_PENDING_LB": "已提交待出分", "DRY_RUN": "模拟演练"}
            for a in anchors:
                lines.append(
                    f"| `{a.get('timestamp_utc', '')[:19]}` | `{a.get('exp_id')}` | `{fmt(a.get('local_cv'))}` | `{fmt(a.get('public_lb'))}` | {st_map.get(str(a.get('status')), str(a.get('status')))} |"
                )
            lines.append("")

    # Section 5: Clear human approval prompt
    if grad_status == "GRADUATION_PASS" and best_id:
        ar_sel = (arena_data or {}).get("selected_finalists") or []
        if arena_data and arena_data.get("passed") and len(ar_sel) > 1:
            lines.extend([
                "## 五、等你拍板即可提交（擂台优胜多候选）",
                "",
                f"以上全部核验已通过，擂台赛挑出的 **`{len(ar_sel)}`** 个优胜候选当前均**尚未提交**。你可以直接回复 **“提交 #1”** 或 **“全部提交”**，我将立刻执行对应的提交指令（每次提交仍会弹出一次确认框，点同意即可丝滑提交）：",
                "```bash",
            ])
            for fin in ar_sel:
                fid = fin.get("exp_id")
                fcv = fmt(fin.get("overall_cv"))
                slot = fin.get("finalist_slot")
                lines.append(f"# 擂台 #{slot}（{fin.get('action_tag')}）")
                lines.append(
                    f"bash scripts/submit_kaggle.sh --comp-dir \"{comp_dir}\" --exp-id \"{fid}\" --message \"arena#{slot} {fid} CV={fcv}\""
                )
            lines.extend(["```", ""])
        else:
            lines.extend([
                "## 五、等你拍板即可提交",
                "",
                "以上全部核验已通过，当前**尚未提交**。如果你认可这份报告，只需直接回复 **“可以，提交吧”**，我将立刻执行下面这条提交指令（执行时还会弹出一次确认框，点同意即可丝滑提交）：",
                "```bash",
                f"bash scripts/submit_kaggle.sh --comp-dir \"{comp_dir}\" --exp-id \"{best_id}\" --message \"{best_id} CV={fmt(state.get('best_cv'))}\"",
                "```",
                "",
            ])

    report_md = "\n".join(lines)
    out_path = comp_dir / "state" / "truth_report_latest.md"
    out_path.write_text(report_md, encoding="utf-8")

    state["report_rendered_for_latest_state"] = True
    cio.save_json(state_path, state)

    print(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

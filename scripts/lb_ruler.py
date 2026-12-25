#!/usr/bin/env python3
"""Qualitative Online Probe Ruler (lb_ruler.py) — 定性线上探针标尺（不做脆弱的定量拟合）。

Core Philosophy:
Trying to fit exact numerical fold weights or `LB = a*CV + b` linear regression from
4–6 noisy online submissions is brittle and misleading. Instead, once we have M >= 3
user-approved online submissions (`registry/lb_anchors.jsonl`), treat them as
QUALITATIVE PROBES to answer 4 practical questions:

  1. 方向一致度定性评级 (`alignment_grade`):
     Across all historical pairs, how reliably did "local up -> online LB up" hold?
     (`高度一致` / `大体一致` / `存在分歧（需谨慎）`)
  2. 哪几折最贴合线上 (`watch_folds`):
     Which fold(s) showed the strongest pairwise directional agreement with Public LB?
     (NO numeric fold weights fitted — simply flagged as high-trust reference folds
     that future optimizations must NOT degrade!)
  3. 本地与线上分差走势 (`gap_stability`):
     Is `LB - CV` staying roughly stable, or widening as local CV rises (warning sign
     of local overfitting)?
  4. 哪类改动历史上线上管用 vs 易翻车 (`effective_patterns` / `risky_patterns`):
     Qualitative summary by `change_type` (e.g., `postprocess`, `ensemble`, `surgical`)
     showing what reliably transferred online vs what backfired.

Outputs `state/lb_ruler.json`.

Usage:
  python3 scripts/lb_ruler.py --comp-dir DIR --calibrate
  python3 scripts/lb_ruler.py --comp-dir DIR --status
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import pathlib
import sys
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def assess_gap_stability(probes: List[Dict[str, Any]], higher_is_better: bool) -> Dict[str, Any]:
    """Qualitative assessment of whether the CV-LB gap is stable or widening over time."""
    # Order chronologically by anchor timestamp
    gaps = [float(p["public_lb"]) - float(p["local_cv"]) for p in probes]
    if len(gaps) < 3:
        return {"grade": "样本较少暂不判断", "gaps": [round(g, 6) for g in gaps]}

    # Signed gap where larger positive means LB is falling behind CV
    # higher_is_better: gap_lag = CV - LB (larger => LB lags more behind CV)
    # lower_is_better:  gap_lag = LB - CV (larger => LB is worse/higher than CV)
    lags = [
        (float(p["local_cv"]) - float(p["public_lb"])) if higher_is_better
        else (float(p["public_lb"]) - float(p["local_cv"]))
        for p in probes
    ]
    lag_std = float(np.std(lags))
    cv_span = max(float(np.max([p["local_cv"] for p in probes]) - np.min([p["local_cv"] for p in probes])), 1e-6)
    drift = lags[-1] - lags[0]

    if drift > max(0.5 * cv_span, 1.5 * lag_std) and lags[-1] > float(np.mean(lags[:-1])):
        grade = "分差有扩大趋势（警惕本地过拟合）"
    elif lag_std <= 0.35 * cv_span:
        grade = "分差大体稳定（本地可信度较好）"
    else:
        grade = "分差存在一定波动（小幅改动需更谨慎）"

    return {
        "grade": grade,
        "gap_std": round(lag_std, 6),
        "latest_gap_lb_minus_cv": round(gaps[-1], 6),
        "first_gap_lb_minus_cv": round(gaps[0], 6),
    }


def summarize_change_patterns(probes: List[Dict[str, Any]], higher_is_better: bool) -> Dict[str, Any]:
    """Qualitative summary of which change types transferred positively online vs backfired."""
    if len(probes) < 2:
        return {"effective_patterns": [], "risky_patterns": [], "by_type": {}}

    stats: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: {"helped_online": 0, "hurt_online": 0, "flat": 0})
    for i in range(1, len(probes)):
        prev = probes[i - 1]
        cur = probes[i]
        ctype = str(cur.get("change_type") or "未分类")
        cv_d = cio.signed_delta(float(cur["local_cv"]), float(prev["local_cv"]), higher_is_better)
        lb_d = cio.signed_delta(float(cur["public_lb"]), float(prev["public_lb"]), higher_is_better)
        if cv_d > 1e-7:
            if lb_d > 1e-7:
                stats[ctype]["helped_online"] += 1
            elif lb_d < -1e-7:
                stats[ctype]["hurt_online"] += 1
            else:
                stats[ctype]["flat"] += 1

    effective = []
    risky = []
    for ctype, s in sorted(stats.items()):
        if s["helped_online"] > 0 and s["hurt_online"] == 0:
            effective.append(f"{ctype}（{s['helped_online']} 次本地涨→线上同涨）")
        elif s["hurt_online"] > 0:
            risky.append(f"{ctype}（出现 {s['hurt_online']} 次本地涨但线上掉）")

    return {
        "effective_patterns": effective,
        "risky_patterns": risky,
        "by_type": dict(stats),
    }


def evaluate_against_qualitative_ruler(
    ruler_state: Dict[str, Any],
    fold_deltas_vs_best: Dict[str, float],
    domain_slice_deltas: Dict[str, float] | None = None,
    change_type: str = "",
    enforce_watch_fold: bool = True,
) -> Dict[str, Any]:
    """Qualitative check of a new candidate against calibrated probe takeaways (no numeric LB formulas)."""
    if ruler_state.get("status") != "CALIBRATED":
        return {"active": False, "passed": True, "failures": [], "advisories": []}

    watch_folds = [str(f) for f in (ruler_state.get("watch_folds") or [])]
    degraded_watch: Dict[str, float] = {}
    for wf in watch_folds:
        if wf in fold_deltas_vs_best and float(fold_deltas_vs_best[wf]) < -1e-6:
            degraded_watch[wf] = round(float(fold_deltas_vs_best[wf]), 6)

    watch_slices = [str(s) for s in (ruler_state.get("watch_slices") or [])]
    ds_deltas = domain_slice_deltas or {}
    degraded_slices: Dict[str, float] = {}
    for ws in watch_slices:
        if ws in ds_deltas and float(ds_deltas[ws]) < -1e-6:
            degraded_slices[ws] = round(float(ds_deltas[ws]), 6)

    failures: List[str] = []
    advisories: List[str] = []

    if enforce_watch_fold and degraded_watch:
        failures.append(
            f"WATCH_FOLD_DEGRADATION: 与历史线上最同频的参考折 {list(degraded_watch.keys())} 出现掉分 ({degraded_watch})"
        )
    if enforce_watch_fold and degraded_slices:
        failures.append(
            f"WATCH_SLICE_DEGRADATION: 与历史线上最同频的业务切片 {list(degraded_slices.keys())} 出现掉分 ({degraded_slices})"
        )

    risky_by_type = (ruler_state.get("change_patterns") or {}).get("by_type") or {}
    if change_type and (risky_by_type.get(change_type) or {}).get("hurt_online", 0) > 0:
        advisories.append(
            f"历史上「{change_type}」类改动曾出现本地涨但线上掉分的情况，建议红队重点核查线上可复现性。"
        )

    if ruler_state.get("alignment_grade") == "存在分歧（需谨慎）":
        advisories.append("历史线上探针整体方向存在分歧，单靠微弱本地涨幅难以保证线上复现，建议更保守。")

    return {
        "active": True,
        "alignment_grade": ruler_state.get("alignment_grade"),
        "watch_folds": watch_folds,
        "watch_fold_deltas": {wf: round(float(fold_deltas_vs_best[wf]), 6) for wf in watch_folds if wf in fold_deltas_vs_best},
        "degraded_watch_folds": degraded_watch,
        "watch_slices": watch_slices,
        "watch_slice_deltas": {ws: round(float(ds_deltas[ws]), 6) for ws in watch_slices if ws in ds_deltas},
        "degraded_watch_slices": degraded_slices,
        "passed": len(failures) == 0,
        "failures": failures,
        "advisories": advisories,
    }


def calibrate(comp_dir: pathlib.Path) -> Dict[str, Any]:
    cfg = cio.load_json(comp_dir / "competition_config.json")
    ruler_cfg = cfg.get("lb_ruler", {})
    min_probes = int(ruler_cfg.get("min_probes_to_calibrate", 3))
    wf_min_conc = float(ruler_cfg.get("watch_fold_min_concordance", 0.85))

    metric_mod = cio.load_locked_metric(comp_dir)
    higher_is_better = bool(getattr(metric_mod, "HIGHER_IS_BETTER", cfg.get("higher_is_better", False)))

    anchors_raw = cio.read_jsonl(comp_dir / "registry" / "lb_anchors.jsonl")
    # Preserve chronological order while keeping latest LB per exp_id
    by_exp: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for a in anchors_raw:
        if a.get("public_lb") is not None and a.get("exp_id"):
            eid = str(a["exp_id"])
            if eid not in by_exp:
                order.append(eid)
            by_exp[eid] = a

    probes: List[Dict[str, Any]] = []
    for exp_id in order:
        anchor = by_exp[exp_id]
        eval_p = comp_dir / "experiments" / exp_id / "eval_report.json"
        if not eval_p.exists():
            continue
        ev = cio.load_json(eval_p)
        if not ev.get("fold_scores"):
            continue
        probes.append({
            "exp_id": exp_id,
            "public_lb": float(anchor["public_lb"]),
            "local_cv": float(ev["overall_cv"]),
            "fold_scores": ev["fold_scores"],
            "domain_slice_scores": (ev.get("domain_slices") or {}).get("scores") or {},
            "change_type": anchor.get("change_type") or ev.get("change_type") or "未分类",
            "note": anchor.get("note") or ev.get("hypothesis") or "",
        })

    out_path = comp_dir / "state" / "lb_ruler.json"
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    if len(probes) < min_probes:
        payload = {
            "timestamp_utc": now_iso,
            "status": "INSUFFICIENT_PROBES",
            "n_probes": len(probes),
            "min_probes_required": min_probes,
            "alignment_grade": "探针不足",
            "watch_folds": [],
            "qualitative_guidance": f"当前仅有 {len(probes)} 次线上出分记录，满 {min_probes} 次后自动生成定性线上参考标尺。",
        }
        cio.save_json(out_path, payload)
        return payload

    lbs = [p["public_lb"] for p in probes]
    cvs = [p["local_cv"] for p in probes]
    overall_kt = cio.kendall_tau_concordance(cvs, lbs)
    overall_conc = float(overall_kt["concordance_rate"])

    # Qualitative alignment grade
    if overall_conc >= 0.85:
        alignment_grade = "高度一致"
    elif overall_conc >= 0.65:
        alignment_grade = "大体一致"
    else:
        alignment_grade = "存在分歧（需谨慎）"

    # Per-fold qualitative directional alignment (NO numeric weight fitting!)
    fold_keys = sorted(probes[0]["fold_scores"].keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
    fold_alignment: Dict[str, Dict[str, Any]] = {}
    for fk in fold_keys:
        f_vals = [float(p["fold_scores"][fk]) for p in probes]
        kt = cio.kendall_tau_concordance(f_vals, lbs)
        c_rate = float(kt["concordance_rate"])
        if c_rate >= 0.85:
            tag = "高度同频（重点参考）"
        elif c_rate >= 0.65:
            tag = "基本同向"
        else:
            tag = "与线上常背离（弱参考）"
        fold_alignment[fk] = {
            "concordance_rate": c_rate,
            "concordant_pairs": kt["concordant_pairs"],
            "n_pairs": kt["n_pairs"],
            "qualitative_tag": tag,
        }

    # Select high-trust watch_folds qualitatively:
    # ONLY highlight specific folds that strictly outperform the weaker folds and clear wf_min_conc
    # (if all folds are tied at the same concordance, no special subset is singled out — rely on global non-degradation!)
    conc_values = [fold_alignment[fk]["concordance_rate"] for fk in fold_keys]
    best_fold_conc = max(conc_values)
    worst_fold_conc = min(conc_values)
    watch_folds: List[str] = []
    if best_fold_conc >= wf_min_conc:
        if best_fold_conc - worst_fold_conc >= 0.15:
            # Distinctly stronger LB-aligned fold(s) exist!
            watch_folds = [fk for fk in fold_keys if fold_alignment[fk]["concordance_rate"] >= max(wf_min_conc, best_fold_conc - 0.05)]
        else:
            # All folds are uniformly aligned with LB
            watch_folds = list(fold_keys)

    # Optional per-domain-slice qualitative alignment (CSIRO pattern — skipped if no slice_cols configured)
    common_slice_keys = sorted(
        set.intersection(*(set(p["domain_slice_scores"].keys()) for p in probes))
    ) if all(p.get("domain_slice_scores") for p in probes) else []
    slice_alignment: Dict[str, Dict[str, Any]] = {}
    watch_slices: List[str] = []
    if common_slice_keys:
        for sk in common_slice_keys:
            s_vals = [float(p["domain_slice_scores"][sk]) for p in probes]
            kt = cio.kendall_tau_concordance(s_vals, lbs)
            c_rate = float(kt["concordance_rate"])
            slice_alignment[sk] = {
                "concordance_rate": c_rate,
                "concordant_pairs": kt["concordant_pairs"],
                "n_pairs": kt["n_pairs"],
                "qualitative_tag": "高度同频（重点业务切片）" if c_rate >= 0.85 else ("基本同向" if c_rate >= 0.65 else "弱参考"),
            }
        s_concs = [slice_alignment[sk]["concordance_rate"] for sk in common_slice_keys]
        if max(s_concs) >= wf_min_conc and (max(s_concs) - min(s_concs) >= 0.15 or len(common_slice_keys) <= 3):
            watch_slices = [sk for sk in common_slice_keys if slice_alignment[sk]["concordance_rate"] >= max(wf_min_conc, max(s_concs) - 0.05)]

    gap_info = assess_gap_stability(probes, higher_is_better)
    patterns = summarize_change_patterns(probes, higher_is_better)

    guidance_parts = [f"基于 {len(probes)} 次历史线上探针，本地与线上方向「{alignment_grade}」（{overall_kt['concordant_pairs']}/{overall_kt['n_pairs']} 对同向），{gap_info['grade']}。"]
    if watch_folds and len(watch_folds) < len(fold_keys):
        guidance_parts.append(f"重点盯紧第 {', '.join(watch_folds)} 折（与历史线上最同频），后续优化绝不能让这几折掉分。")
    elif watch_folds:
        guidance_parts.append("各折与线上都保持高度同向，继续坚持全折稳步不劣化即可。")
    if watch_slices:
        guidance_parts.append(f"重点业务切片：{', '.join(watch_slices)} 与线上高度同频，务必盯紧别掉分。")
    if patterns["risky_patterns"]:
        guidance_parts.append(f"历史高危雷区：{'；'.join(patterns['risky_patterns'])}。")

    payload = {
        "timestamp_utc": now_iso,
        "status": "CALIBRATED",
        "mode": "qualitative",
        "n_probes": len(probes),
        "probe_exp_ids": [p["exp_id"] for p in probes],
        "alignment_grade": alignment_grade,
        "overall_concordance_rate": overall_conc,
        "overall_concordant_pairs": overall_kt["concordant_pairs"],
        "overall_n_pairs": overall_kt["n_pairs"],
        "watch_folds": watch_folds,
        "fold_alignment": fold_alignment,
        "watch_slices": watch_slices,
        "slice_alignment": slice_alignment,
        "gap_stability": gap_info,
        "change_patterns": patterns,
        "qualitative_guidance": " ".join(guidance_parts),
    }
    cio.save_json(out_path, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="生成或查看基于历史线上提交的定性参考标尺")
    parser.add_argument("--comp-dir", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--calibrate", action="store_true")
    group.add_argument("--status", action="store_true")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    if args.calibrate:
        res = calibrate(comp_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    ruler_path = comp_dir / "state" / "lb_ruler.json"
    if not ruler_path.exists():
        print(json.dumps({"status": "NOT_CALIBRATED"}))
        return 0
    print(ruler_path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Active 1-Command Bridge for `kaggle-score-climb` (KExperienceSkill).

Eliminates agent laziness / CLI-friction so AGY & Codex actively tap the 264 verified
Kaggle cases, 364 GM claims, technique counterexamples, and 4768 champion links at
Phase 0, during ideation/brainstorming, and whenever stuck (`consecutive_no_gain >= 2`).

Obeys KExperienceSkill's progressive-disclosure token budget:
  - Uses `recommend.py`, `case_search.py --deep`, `gm_claim_search.py --strict-units 2`,
    and optional `technique_lookup.py` / `case_card.py` (NEVER dumps whole case-books!).
  - Persists structured results into `state/climb_brief_latest.json` and crisp readable
    markdown into `state/climb_brief_latest.md` (auto-injected into `brainstorm_codex.sh`!).
  - Tracks consultation history in `state/loop_state.json["climb"]`.

Zero third-party dependencies beyond Python stdlib.

Usage:
  Phase 0 initial routing & analogy lookup:
    python3 scripts/consult_climb.py --comp-dir DIR --stage phase0 [--task "..."] [--tags "..."] [--query "..."]
  Pivot / stalled-loop / error-symptom lookup:
    python3 scripts/consult_climb.py --comp-dir DIR --stage pivot --query "postprocess calibration tail" [--technique "isotonic"]
  Inspect specific case card:
    python3 scripts/consult_climb.py --comp-dir DIR --stage case_deep_dive --case <slug>
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
import common_io as cio  # noqa: E402


def discover_climb_dir(explicit: str = "") -> Optional[pathlib.Path]:
    if explicit:
        p = pathlib.Path(os.path.expanduser(explicit)).resolve()
        if (p / "scripts").exists():
            return p
    ext_cfg = cio.load_json(REPO_ROOT / "config" / "external_skills.json")
    spec = ext_cfg["skills"]["experience_climb"]
    candidates = [spec["canonical_name"]] + list(spec.get("aliases") or [])
    for raw_root in ext_cfg.get("search_roots") or []:
        root = pathlib.Path(os.path.expanduser(raw_root))
        if not root.exists():
            continue
        for cand in candidates:
            for probe in (root / cand, root / cand / "skills" / spec["canonical_name"]):
                if (probe / "SKILL.md").exists() and (probe / "scripts").exists():
                    return probe.resolve()
    return None


def infer_theme_and_domain(task_type: str) -> Tuple[str, str]:
    t = (task_type or "").lower()
    if any(k in t for k in ("image", "vision", "cv", "detect", "segment")):
        return "cv", "cv"
    if any(k in t for k in ("nlp", "text", "llm", "prompt", "essay")):
        return "nlp", "nlp"
    if any(k in t for k in ("audio", "speech", "sound")):
        return "audio", "audio"
    if any(k in t for k in ("time", "forecast", "series", "ts_")):
        return "tabular", "ts"
    if any(k in t for k in ("bio", "chem", "mol", "science", "physics", "protein")):
        return "science", "science"
    if any(k in t for k in ("sim", "agent", "rl", "game")):
        return "sim-agent", "rl"
    if any(k in t for k in ("tab", "binary", "multiclass", "regress", "rank")):
        return "tabular", "tabular"
    return "", ""


def run_climb_script(
    climb_dir: pathlib.Path,
    script_name: str,
    cli_args: List[str],
    expect_json: bool = False,
    timeout_sec: int = 30,
) -> Dict[str, Any]:
    sp = climb_dir / "scripts" / script_name
    if not sp.exists():
        return {"ok": False, "script": script_name, "error": f"script not found: {sp}"}
    cmd = [sys.executable, str(sp)] + cli_args
    try:
        r = subprocess.run(cmd, cwd=str(climb_dir), capture_output=True, text=True, timeout=timeout_sec)
    except Exception as exc:
        return {"ok": False, "script": script_name, "error": str(exc)}
    out = (r.stdout or "").strip()
    err = (r.stderr or "").strip()
    parsed = None
    if expect_json and out:
        try:
            parsed = json.loads(out)
        except Exception:
            parsed = None
    return {
        "ok": r.returncode == 0,
        "script": script_name,
        "args": cli_args,
        "returncode": r.returncode,
        "parsed": parsed,
        "stdout": out[:12000],
        "stderr": err[:1000],
    }


def render_brief_md(report: Dict[str, Any]) -> str:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: List[str] = [
        f"# `kaggle-score-climb` 经验库检索简报 — `{report.get('competition_slug')}`",
        "",
        f"> 检索时间：`{now}` ｜ 阶段：`{report.get('stage')}` ｜ 检索词：`{report.get('query') or '(自动按赛题配置)'}` ｜ 路径：`{report.get('climb_dir')}`",
        "",
    ]

    def add_section(title: str, res: Optional[Dict[str, Any]], max_chars: int = 4000) -> None:
        if not res:
            return
        lines.append(f"## {title}")
        if not res.get("ok"):
            lines.append(f"- *调用失败*：`{res.get('error') or res.get('stderr')}`")
            lines.append("")
            return
        if res.get("parsed") is not None:
            txt = json.dumps(res["parsed"], indent=2, ensure_ascii=False)
        else:
            txt = str(res.get("stdout") or "").strip()
        if len(txt) > max_chars:
            txt = txt[:max_chars] + f"\n... [已按 token 预算截断，完整内容见 state/climb_brief_latest.json]"
        lines.extend(["```", txt or "(无匹配结果)", "```", ""])

    add_section("1. 统一路由推荐 (`recommend.py`)", report.get("recommend"), 4500)
    add_section("2. 264 场历史深案例检索 (`case_search.py --deep`)", report.get("case_search"), 3500)
    add_section("3. 高复现 GM 决策断言 (`gm_claim_search.py --strict-units 2`)", report.get("gm_claims"), 3500)
    if report.get("technique_lookup"):
        add_section("4. 技法支持/反例核查 (`technique_lookup.py`)", report.get("technique_lookup"), 3000)
    if report.get("case_card"):
        add_section("5. 指定案例深卡 (`case_card.py`)", report.get("case_card"), 4000)

    lines.extend([
        "## 使用原则（启发与避坑为主，严禁生搬硬套）",
        "- 历史战例与 GM 断言仅供灵感启发和排查反例/失效侧，**绝不可照搬硬套**；不同赛题数据分布与指标机理不同，不适配本题的经验直接果断舍弃。",
        "- 一切以本题的数据诊断、错例分析与本地 Nested-CV 实测为准；若采纳某条启发，保留来源 `slug` / `claim_id` 并按单变量证伪。",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="One-command active bridge to consult kaggle-score-climb (KExperienceSkill) and persist concise evidence"
    )
    parser.add_argument("--comp-dir", required=True)
    parser.add_argument("--stage", default="phase0", help="Workflow stage (phase0 / ideation / pivot / brainstorm / case_deep_dive)")
    parser.add_argument("--task", default="", help="Override task description for recommend.py")
    parser.add_argument("--metric", default="", help="Override metric name (defaults to competition_config.json)")
    parser.add_argument("--theme", default="", help="Override theme (tabular/cv/nlp/science/sim-agent/audio/other)")
    parser.add_argument("--domain", default="", help="Override GM claim domain (tabular/cv/nlp/ts/audio/bio/rl/science)")
    parser.add_argument("--tags", default="", help="Optional comma-separated tags for recommend.py")
    parser.add_argument("--notes", default="", help="Optional extra diagnostic notes for recommend.py")
    parser.add_argument("--query", default="", help="Keywords for case_search.py & gm_claim_search.py (e.g. error symptom)")
    parser.add_argument("--technique", default="", help="Optional technique keyword to inspect via technique_lookup.py")
    parser.add_argument("--case", default="", help="Optional case slug to inspect via case_card.py")
    parser.add_argument("--climb-dir", default="", help="Optional explicit path to kaggle-score-climb repo")
    args = parser.parse_args()

    comp_dir = pathlib.Path(args.comp_dir).resolve()
    cfg = cio.load_json(comp_dir / "competition_config.json")
    state_path = comp_dir / "state" / "loop_state.json"
    state = cio.load_json(state_path)

    climb_dir = discover_climb_dir(args.climb_dir)
    if climb_dir is None:
        out = {
            "found": False,
            "error": "kaggle-score-climb (KExperienceSkill) not found in configured search_roots. Install it or pass --climb-dir.",
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 1

    slug = str(cfg.get("competition_slug") or "")
    metric = args.metric or str(cfg.get("metric_name") or "")
    task_type = str(cfg.get("task_type") or "")
    auto_theme, auto_domain = infer_theme_and_domain(task_type)
    theme = args.theme or auto_theme
    domain = args.domain or auto_domain
    task_desc = args.task or f"{task_type.replace('_', ' ')} {metric}".strip()

    # 1. recommend.py (0-2 min unified router)
    rec_args = ["--task", task_desc, "--top-cases", "5", "--top-docs", "4", "--top-techniques", "5", "--top-claims", "3", "--json"]
    if metric:
        rec_args += ["--metric", metric]
    if theme:
        rec_args += ["--theme", theme]
    if args.tags:
        rec_args += ["--tags", args.tags]
    if args.notes or args.query:
        rec_args += ["--notes", (args.notes + " " + args.query).strip()]
    if slug:
        rec_args += ["--exclude-slug", slug]
    rec_res = run_climb_script(climb_dir, "recommend.py", rec_args, expect_json=True)

    # 2. case_search.py --deep
    cs_args = ["--deep", "--limit", "5", "--json"]
    if args.query:
        cs_args += ["--query", args.query]
    if metric:
        cs_args += ["--metric", metric]
    if theme:
        cs_args += ["--theme", theme]
    cs_res = run_climb_script(climb_dir, "case_search.py", cs_args, expect_json=True)

    # 3. gm_claim_search.py --strict-units 2 (fallback to min-units 2 if strict returns empty)
    gm_args = ["--strict-units", "2", "--limit", "6", "--json"]
    if domain:
        gm_args += ["--domain", domain]
    if args.query:
        gm_args += ["--query", args.query]
    gm_res = run_climb_script(climb_dir, "gm_claim_search.py", gm_args, expect_json=True)

    # 4. Optional technique_lookup.py
    tech_res = None
    if args.technique:
        tech_res = run_climb_script(climb_dir, "technique_lookup.py", ["--query", args.technique], expect_json=False)

    # 5. Optional case_card.py
    card_res = None
    if args.case:
        card_res = run_climb_script(climb_dir, "case_card.py", [args.case], expect_json=False)

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report = {
        "timestamp_utc": now_iso,
        "found": True,
        "climb_dir": str(climb_dir),
        "competition_slug": slug,
        "stage": args.stage,
        "task": task_desc,
        "metric": metric,
        "theme": theme,
        "domain": domain,
        "query": args.query,
        "technique": args.technique,
        "case": args.case,
        "recommend": rec_res,
        "case_search": cs_res,
        "gm_claims": gm_res,
        "technique_lookup": tech_res,
        "case_card": card_res,
    }

    brief_json_p = comp_dir / "state" / "climb_brief_latest.json"
    brief_md_p = comp_dir / "state" / "climb_brief_latest.md"
    cio.save_json(brief_json_p, report)
    brief_md = render_brief_md(report)
    brief_md_p.write_text(brief_md, encoding="utf-8")

    # Update loop_state.json consultation tracking so hooks & reports know climb was genuinely consulted!
    climb_state = dict(state.get("climb") or {})
    stages = list(climb_state.get("stages_consulted") or [])
    if args.stage not in stages:
        stages.append(args.stage)
    climb_state.update({
        "consulted": True,
        "consult_count": int(climb_state.get("consult_count", 0)) + 1,
        "last_consulted_at_utc": now_iso,
        "last_stage": args.stage,
        "last_query": args.query,
        "last_experiments_run": int(state.get("experiments_run", 0)),
        "stages_consulted": stages,
        "brief_md_path": str(brief_md_p),
    })
    state["climb"] = climb_state
    cio.save_json(state_path, state)

    print(brief_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

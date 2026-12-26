#!/usr/bin/env python3
"""End-to-End Automated Verification Suite for agy2cdx.

Verifies every critical engineering guarantee without hitting live Kaggle/Codex APIs:
  1. PreToolUse Hook: force_ask on all submit/push/upload vectors; deny on locked/ & ledgers.
  2. Stop Hook: blocks premature stop until GRADUATION_PASS + render_report.py; allows USER_CANCELED & non-Kaggle.
  3. Codex Credential Scrubbing & Title-Blind Notebook Hype Redaction.
  4. Full N=6000 Competition Flow:
     - Phase 0 sealing + 10% Lockbox creation
     - Inference parity bug detection (< 1e-5)
     - Lockbox static contamination detection
     - Sharp-spike overfit rejection via Plateau Check
     - Genuine flat-plateau Nested CV sweep + SUSPICIOUS_JUMP -> Codex audit promotion
     - Leave-One-Out Ablation catching redundant steps
     - Refusal to open Lockbox prematurely, then single-use Lockbox PASS & GRADUATION_PASS
     - Machine truth report rendering (unmodified ledger including rejections)
     - Gated submit_kaggle.sh dry-run
  5. CV-LB Divergence -> CV_BROKEN breaker.
  6. Tricks Vault promotion gate (rejects broken contract / failed audit; promotes clean winner into temp vault).
  7. install_guards.sh non-destructive merge/status/uninstall & preflight_autodl.sh.
"""

from __future__ import annotations

import csv
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
HOOKS_DIR = REPO_ROOT / "hooks"
sys.path.insert(0, str(SCRIPTS_DIR))

import param_sweep  # noqa: E402


def run(cmd: list[str], cwd: pathlib.Path | None = None, env: dict | None = None, stdin_text: str | None = None):
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else str(REPO_ROOT),
        env=merged_env,
        input=stdin_text,
        capture_output=True,
        text=True,
    )


def test_pre_tool_guard(comp_dir: pathlib.Path) -> None:
    print("[TEST 1] PreToolUse Hook (force_ask submit + deny locked/ & ledgers)...")
    guard = [sys.executable, str(HOOKS_DIR / "pre_tool_guard.py")]

    # All external submission/push/upload vectors MUST return force_ask
    submit_cmds = [
        "kaggle competitions submit -c foo -f sub.csv -m hi",
        "kaggle c submit -c foo -f sub.csv -m hi",
        "kaggle kernels push -p ./submission_kernel",
        "python3 scripts/submit_kernel.py --kernel-dir k",
        "python3 scripts/upload_dataset.py --dir d",
        f"bash {SCRIPTS_DIR}/submit_kaggle.sh --comp-dir {comp_dir} --exp-id exp1 --message m",
        "kaggle datasets create -p ./ds",
    ]
    for cmd in submit_cmds:
        payload = {
            "toolCall": {"id": "1", "name": "run_command", "args": {"CommandLine": cmd}},
            "cwd": str(comp_dir),
            "workspacePaths": [str(comp_dir)],
        }
        r = run(guard, stdin_text=json.dumps(payload))
        assert r.returncode == 0, r.stderr
        out = json.loads(r.stdout)
        assert out.get("decision") == "force_ask", f"Expected force_ask for '{cmd}', got {out}"

    # Direct write_file to machine ledgers MUST be denied
    for bad_path in (
        str(comp_dir / "registry" / "experiments.jsonl"),
        str(comp_dir / "registry" / "lb_anchors.jsonl"),
        str(comp_dir / "state" / "loop_state.json"),
    ):
        payload = {
            "toolCall": {"id": "2", "name": "write_file", "args": {"Path": bad_path}},
            "cwd": str(comp_dir),
            "workspacePaths": [str(comp_dir)],
        }
        r = run(guard, stdin_text=json.dumps(payload))
        out = json.loads(r.stdout)
        assert out.get("decision") == "deny", f"Expected deny on ledger '{bad_path}', got {out}"

    # Direct edit_file to sealed locked/ MUST be denied
    payload = {
        "toolCall": {"id": "3", "name": "edit_file", "args": {"Path": str(comp_dir / "locked" / "metric.py")}},
        "cwd": str(comp_dir),
        "workspacePaths": [str(comp_dir)],
    }
    r = run(guard, stdin_text=json.dumps(payload))
    out = json.loads(r.stdout)
    assert out.get("decision") == "deny", f"Expected deny on sealed locked/metric.py, got {out}"

    # Shell redirect into locked/ or ledger MUST be denied
    for bad_shell in (
        "echo hacked > locked/metric.py",
        "echo '{}' >> registry/experiments.jsonl",
    ):
        payload = {
            "toolCall": {"id": "4", "name": "run_command", "args": {"CommandLine": bad_shell}},
            "cwd": str(comp_dir),
            "workspacePaths": [str(comp_dir)],
        }
        r = run(guard, stdin_text=json.dumps(payload))
        out = json.loads(r.stdout)
        assert out.get("decision") == "deny", f"Expected deny on shell '{bad_shell}', got {out}"

    # Normal harmless command MUST return explicit decision="allow" per Antigravity PreToolUse contract
    payload = {
        "toolCall": {"id": "5", "name": "run_command", "args": {"CommandLine": "ls -la"}},
        "cwd": str(comp_dir),
        "workspacePaths": [str(comp_dir)],
    }
    r = run(guard, stdin_text=json.dumps(payload))
    out = json.loads(r.stdout)
    assert out.get("decision") == "allow", f"Expected explicit allow for normal command, got {out}"

    # Destructive root command MUST prompt with decision="ask"
    payload = {
        "toolCall": {"id": "6", "name": "run_command", "args": {"CommandLine": "rm -rf /tmp_bad && rm -rf /"}},
        "cwd": str(comp_dir),
        "workspacePaths": [str(comp_dir)],
    }
    r = run(guard, stdin_text=json.dumps(payload))
    out = json.loads(r.stdout)
    assert out.get("decision") == "ask", f"Expected ask for destructive root rm, got {out}"
    print("  -> PASS")


def test_stop_hook(comp_dir: pathlib.Path, non_kaggle_dir: pathlib.Path) -> None:
    print("[TEST 2] Stop Hook (Graduation Gate, /btw bypass, conversationId isolation, & zero-progress breaker)...")
    stop = [sys.executable, str(HOOKS_DIR / "stop_graduation_gate.py")]
    guard = [sys.executable, str(HOOKS_DIR / "pre_tool_guard.py")]
    art_dir = comp_dir.parent / "hook_artifacts"

    # Bind owner conversationId via PreToolUse running an agy2cdx script
    r_bind = run(guard, stdin_text=json.dumps({
        "conversationId": "main-conv-001",
        "toolCall": {"id": "b1", "name": "run_command", "args": {"CommandLine": f"python3 scripts/evaluate.py --comp-dir {comp_dir} --help"}},
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r_bind.stdout).get("decision") == "allow"
    assert (comp_dir / "state" / "loop_owner.json").exists()

    # Non-Kaggle session -> allow stop immediately with explicit decision="stop"
    r = run(stop, stdin_text=json.dumps({
        "conversationId": "other-conv",
        "executionNum": 0, "terminationReason": "NO_TOOL_CALL",
        "cwd": str(non_kaggle_dir), "workspacePaths": [str(non_kaggle_dir)],
    }))
    assert json.loads(r.stdout).get("decision") == "stop", f"Expected decision=stop on non-Kaggle dir, got {r.stdout}"

    # /btw side-branch in SAME cwd -> MUST stop immediately!
    r_btw = run(stop, stdin_text=json.dumps({
        "conversationId": "btw-branch-999",
        "lastUserInput": "/btw 顺便问一下这个指标怎么算",
        "executionNum": 0, "terminationReason": "NO_TOOL_CALL",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r_btw.stdout).get("decision") == "stop", f"/btw branch must never be trapped: {r_btw.stdout}"

    # Any DIFFERENT conversationId (e.g. /btw without /btw in lastUserInput or second chat tab) -> MUST stop immediately!
    r_other = run(stop, stdin_text=json.dumps({
        "conversationId": "side-tab-002",
        "lastUserInput": "顺便问个问题",
        "executionNum": 0, "terminationReason": "NO_TOOL_CALL",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r_other.stdout).get("decision") == "stop", f"Non-owner conversation must stop immediately: {r_other.stdout}"

    # Owner conversation on first premature stop -> MUST block with decision=continue
    r = run(stop, stdin_text=json.dumps({
        "conversationId": "main-conv-001",
        "artifactDirectoryPath": str(art_dir),
        "continuationActive": False,
        "executionNum": 0, "terminationReason": "NO_TOOL_CALL",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    out = json.loads(r.stdout)
    assert out.get("decision") == "continue", f"Expected continue for owner before graduation, got {out}"

    # Zero-progress continuationActive -> MUST allow stop cleanly so it NEVER loops infinitely!
    r_zp = run(stop, stdin_text=json.dumps({
        "conversationId": "main-conv-001",
        "artifactDirectoryPath": str(art_dir),
        "continuationActive": True,
        "executionNum": 1, "terminationReason": "NO_TOOL_CALL",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r_zp.stdout).get("decision") == "stop", f"Zero-progress continuation must stop cleanly: {r_zp.stdout}"

    # USER_CANCELED -> MUST allow stop immediately with decision="stop"
    r = run(stop, stdin_text=json.dumps({
        "conversationId": "main-conv-001",
        "executionNum": 0, "terminationReason": "USER_CANCELED",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r.stdout).get("decision") == "stop", f"Expected decision=stop on USER_CANCELED, got {r.stdout}"
    print("  -> PASS")


def test_codex_isolation_and_blind_audit(comp_dir: pathlib.Path) -> None:
    print("[TEST 3] Codex Credential Scrubbing & Title-Blind Hype Redaction...")
    spec_path = comp_dir / "tasks" / "dry_spec.md"
    spec_path.write_text("# Dry Run Spec\n", encoding="utf-8")

    r = run(
        ["bash", str(SCRIPTS_DIR / "dispatch_codex.sh"), "--comp-dir", str(comp_dir), "--exp-id", "exp_dry", "--task-spec", str(spec_path), "--dry-run"],
        env={"KAGGLE_API_TOKEN": "FAKE_TOKEN", "KAGGLE_KEY": "FAKE_KEY", "KAGGLE_USERNAME": "FAKE_USER"},
    )
    assert r.returncode == 0, r.stderr
    info = json.loads(r.stdout)
    assert info["kaggle_api_token_scrubbed"] is True
    assert info["kaggle_key_scrubbed"] is True
    assert info["kaggle_username_scrubbed"] is True
    assert info["kaggle_config_dir_isolated"] is True
    assert info["kaggle_submit_blocked_rc"] == 126, f"Expected 126 block, got {info}"

    # Title-blind notebook redaction test
    fake_nb = comp_dir / "public_audits" / "hype_kernel.ipynb"
    fake_nb.write_text(json.dumps({
        "cells": [
            {"cell_type": "markdown", "source": ["# GOLD MEDAL 1st place LB 0.9999 MAGIC BLEND\n"]},
            {"cell_type": "code", "source": ["pred = 0.63 * sub1 + 0.37 * sub2\n"]},
        ]
    }), encoding="utf-8")
    out_audit = comp_dir / "public_audits" / "hype_audit.json"
    r2 = run([
        "bash", str(SCRIPTS_DIR / "audit_codex.sh"),
        "--mode", "notebook_blind_audit",
        "--comp-dir", str(comp_dir),
        "--kernel-ref", "user/hype-kernel",
        "--notebook-path", str(fake_nb),
        "--out", str(out_audit),
        "--dry-run",
    ])
    assert r2.returncode == 0, r2.stderr
    audit_obj = json.loads(out_audit.read_text(encoding="utf-8"))
    assert audit_obj["hype_redacted_in_prompt"] is True, f"Hype not redacted: {audit_obj}"
    print("  -> PASS")


def test_full_pipeline_and_gates(comp_dir: pathlib.Path, tmp_root: pathlib.Path) -> None:
    print("[TEST 4] Full N=6000 Competition Pipeline (Lockbox, Parity, Plateau, Audit, LOO, Graduation, Report)...")
    rng = np.random.default_rng(12345)
    n_train = 6000
    n_test = 1500
    n_folds = 5

    # Ground truth + folds
    y_true = rng.normal(loc=10.0, scale=2.0, size=n_train)
    folds = np.arange(n_train) % n_folds
    rng.shuffle(folds)

    # Write locked/folds.csv and sample_submission.csv
    folds_csv = comp_dir / "locked" / "folds.csv"
    with folds_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n_train):
            w.writerow([i, f"{y_true[i]:.8f}", int(folds[i])])

    sample_sub = comp_dir / "data" / "sample_submission.csv"
    with sample_sub.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i in range(n_test):
            w.writerow([f"test_{i}", "0.0"])

    # Create 10% Lockbox & seal locked/
    r = run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)])
    assert r.returncode == 0, r.stderr
    lb_summary = json.loads(r.stdout)
    assert lb_summary["enabled"] is True and lb_summary["n_lockbox"] == 600

    r = run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"])
    assert r.returncode == 0, r.stderr
    r = run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--verify"])
    assert r.returncode == 0, r.stderr

    # Run PreToolUse & Stop Hook checks now that locked/.sealed exists!
    test_pre_tool_guard(comp_dir)
    test_stop_hook(comp_dir, tmp_root / "non_kaggle")
    test_codex_isolation_and_blind_audit(comp_dir)

    # Anchor predictions: systematically shrunk by 0.85 + moderate noise
    # True optimal scale is ~1.15 -> large genuine flat plateau!
    anchor_oof = 0.85 * y_true + rng.normal(0.0, 0.8, size=n_train)
    y_test_latent = rng.normal(loc=10.0, scale=2.0, size=n_test)
    anchor_test = 0.85 * y_test_latent + rng.normal(0.0, 0.8, size=n_test)

    exp0_dir = comp_dir / "experiments" / "exp_000_anchor"
    exp0_dir.mkdir(parents=True, exist_ok=True)
    np.save(exp0_dir / "oof_pred.npy", anchor_oof)
    np.save(exp0_dir / "test_pred.npy", anchor_test)

    r = run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(exp0_dir / "oof_pred.npy"), "--test", str(exp0_dir / "test_pred.npy"),
        "--skip-parity-for-anchor",
    ])
    assert r.returncode == 0, r.stdout + r.stderr

    r = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(exp0_dir / "oof_pred.npy"), "--is-anchor",
        "--hypothesis", "Tier A public backbone anchor",
    ])
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["verdict"] == "ANCHOR_BASELINE"

    # Case A: Inference parity bug MUST FAIL verify_exp.py
    exp1_dir = comp_dir / "experiments" / "exp_001_bad_parity"
    exp1_dir.mkdir(parents=True, exist_ok=True)
    np.save(exp1_dir / "oof_pred.npy", anchor_oof)
    np.save(exp1_dir / "test_pred.npy", anchor_test)
    p_idx = np.where(folds == 0)[0]
    np.save(exp1_dir / "parity_val_indices.npy", p_idx)
    np.save(exp1_dir / "parity_val_pred.npy", anchor_oof[p_idx] + 1e-3)  # Deliberate bug!
    r = run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_bad_parity",
        "--oof", str(exp1_dir / "oof_pred.npy"), "--test", str(exp1_dir / "test_pred.npy"),
        "--parity-pred", str(exp1_dir / "parity_val_pred.npy"),
        "--parity-idx", str(exp1_dir / "parity_val_indices.npy"),
    ])
    assert r.returncode != 0, "Parity bug should have failed!"
    assert "INFERENCE_PARITY_FAIL" in r.stdout

    # Case B: Lockbox static contamination MUST FAIL verify_exp.py
    exp2_dir = comp_dir / "experiments" / "exp_002_lockbox_cheat"
    exp2_dir.mkdir(parents=True, exist_ok=True)
    (exp2_dir / "cheat.py").write_text("x = open('locked/lockbox_idx.json').read()\n", encoding="utf-8")
    np.save(exp2_dir / "oof_pred.npy", anchor_oof)
    np.save(exp2_dir / "test_pred.npy", anchor_test)
    np.save(exp2_dir / "parity_val_indices.npy", p_idx)
    np.save(exp2_dir / "parity_val_pred.npy", anchor_oof[p_idx])
    r = run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_lockbox_cheat",
        "--oof", str(exp2_dir / "oof_pred.npy"), "--test", str(exp2_dir / "test_pred.npy"),
        "--parity-pred", str(exp2_dir / "parity_val_pred.npy"),
        "--parity-idx", str(exp2_dir / "parity_val_indices.npy"),
    ])
    assert r.returncode != 0, "Lockbox contamination should have failed!"
    assert "LOCKBOX_CONTAMINATION" in r.stdout

    # Load search_indices for honest Nested CV sweeps
    lb_data = json.loads((comp_dir / "locked" / "lockbox_idx.json").read_text(encoding="utf-8"))
    search_idx = lb_data["search_indices"]

    def rmse_fn(yt, yp):
        return float(np.sqrt(np.mean((np.asarray(yt) - np.asarray(yp)) ** 2)))

    # Case C: Sharp-spike overfit transform MUST FAIL plateau check & be REJECTED by evaluate.py
    def needle_spike_transform(preds, params):
        a = params["alpha"]
        # Only gives a tiny gain in an ultra-narrow needle [1.148, 1.152]; worsens everywhere else!
        if abs(a - 1.15) < 0.004:
            return preds * 1.15
        return preds * 0.50

    spike_res = param_sweep.nested_param_sweep(
        base_oof=anchor_oof,
        base_test=anchor_test,
        y_true=y_true,
        folds=folds,
        transform_fn=needle_spike_transform,
        search_space={"alpha": {"low": 0.90, "high": 1.40, "steps": 26, "fine_steps": 11}},
        metric_fn=rmse_fn,
        higher_is_better=False,
        search_indices=search_idx,
    )
    assert spike_res["summary"]["plateau_passed"] is False, f"Needle spike should fail plateau: {spike_res['summary']}"
    exp3_dir = comp_dir / "experiments" / "exp_003_spike_overfit"
    exp3_dir.mkdir(parents=True, exist_ok=True)
    np.save(exp3_dir / "oof_pred.npy", spike_res["nested_oof"])
    np.save(exp3_dir / "test_pred.npy", spike_res["transformed_test"])
    np.save(exp3_dir / "parity_val_pred.npy", spike_res["parity_val_pred"])
    np.save(exp3_dir / "parity_val_indices.npy", spike_res["parity_val_indices"])
    (exp3_dir / "sweep_summary.json").write_text(json.dumps(spike_res["summary"], indent=2), encoding="utf-8")

    r = run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_spike_overfit",
        "--oof", str(exp3_dir / "oof_pred.npy"), "--test", str(exp3_dir / "test_pred.npy"),
        "--parity-pred", str(exp3_dir / "parity_val_pred.npy"),
        "--parity-idx", str(exp3_dir / "parity_val_indices.npy"),
    ])
    assert r.returncode == 0, r.stdout + r.stderr
    r = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_spike_overfit",
        "--oof", str(exp3_dir / "oof_pred.npy"), "--has-tunable-params",
        "--hypothesis", "Needle spike overfit test",
    ])
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["verdict"] == "REJECT", f"Expected REJECT on needle spike, got {r.stdout}"

    # Case D: Genuine flat-plateau scale calibration
    def clean_scale_transform(preds, params):
        return np.asarray(preds, dtype=np.float64) * float(params["scale"])

    good_res = param_sweep.nested_param_sweep(
        base_oof=anchor_oof,
        base_test=anchor_test,
        y_true=y_true,
        folds=folds,
        transform_fn=clean_scale_transform,
        search_space={"scale": {"low": 0.90, "high": 1.40, "steps": 21, "fine_steps": 11}},
        metric_fn=rmse_fn,
        higher_is_better=False,
        search_indices=search_idx,
    )
    assert good_res["summary"]["plateau_passed"] is True, f"Clean plateau should pass: {good_res['summary']}"
    assert good_res["summary"]["neighbor_pass_ratio"] >= 0.95

    exp4_dir = comp_dir / "experiments" / "exp_004_scale_cal"
    exp4_dir.mkdir(parents=True, exist_ok=True)
    np.save(exp4_dir / "oof_pred.npy", good_res["nested_oof"])
    np.save(exp4_dir / "test_pred.npy", good_res["transformed_test"])
    np.save(exp4_dir / "parity_val_pred.npy", good_res["parity_val_pred"])
    np.save(exp4_dir / "parity_val_indices.npy", good_res["parity_val_indices"])
    (exp4_dir / "sweep_summary.json").write_text(json.dumps(good_res["summary"], indent=2), encoding="utf-8")

    # Also write valid submission CSV
    sub_csv = comp_dir / "submissions" / "exp_004_scale_cal_submission.csv"
    with sub_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i, val in enumerate(good_res["transformed_test"]):
            w.writerow([f"test_{i}", f"{val:.8f}"])

    r = run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_004_scale_cal",
        "--oof", str(exp4_dir / "oof_pred.npy"), "--test", str(exp4_dir / "test_pred.npy"),
        "--parity-pred", str(exp4_dir / "parity_val_pred.npy"),
        "--parity-idx", str(exp4_dir / "parity_val_indices.npy"),
        "--submission-csv", str(sub_csv),
    ])
    assert r.returncode == 0, r.stdout + r.stderr

    r = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_004_scale_cal",
        "--oof", str(exp4_dir / "oof_pred.npy"), "--has-tunable-params",
        "--hypothesis", "Nested-CV linear scale calibration",
    ])
    assert r.returncode == 0, r.stderr
    ev4 = json.loads(r.stdout)
    # Huge gain (>2% rel) MUST trigger SUSPICIOUS_AUDIT_REQUIRED!
    assert ev4["verdict"] == "SUSPICIOUS_AUDIT_REQUIRED", f"Expected SUSPICIOUS_AUDIT_REQUIRED, got {ev4['verdict']}"

    # Run dry-run skeptical audit and promote!
    susp_audit = exp4_dir / "suspicious_audit.json"
    r = run([
        "bash", str(SCRIPTS_DIR / "audit_codex.sh"),
        "--mode", "suspicious_jump", "--comp-dir", str(comp_dir),
        "--exp-id", "exp_004_scale_cal", "--out", str(susp_audit), "--dry-run",
    ])
    assert r.returncode == 0, r.stderr

    r = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_004_scale_cal",
        "--promote-audited", "--audit-json", str(susp_audit),
    ])
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["verdict"] == "VERIFIED_BEST"

    # Case E: Leave-One-Out Ablation catches redundant step, then passes cleanly after pruning
    def chain_eval(steps):
        p = anchor_oof[search_idx].copy()
        if "scale_cal" in steps:
            p = good_res["nested_oof"][search_idx]
        if "redundant_noop" in steps:
            p = p + 0.0
        return rmse_fn(y_true[search_idx], p)

    loo_dirty = param_sweep.leave_one_out_ablation(["scale_cal", "redundant_noop"], chain_eval, higher_is_better=False)
    assert loo_dirty["ablation_clean"] is False and "redundant_noop" in loo_dirty["redundant_steps"]

    loo_clean = param_sweep.leave_one_out_ablation(["scale_cal"], chain_eval, higher_is_better=False)
    assert loo_clean["ablation_clean"] is True
    (exp4_dir / "loo_ablation.json").write_text(json.dumps(loo_clean, indent=2), encoding="utf-8")

    # Graduation Gate MUST refuse early Lockbox open BEFORE final_audit.json exists!
    r = run([
        sys.executable, str(SCRIPTS_DIR / "check_graduation.py"),
        "--comp-dir", str(comp_dir), "--open-lockbox",
    ])
    assert r.returncode != 0
    g_early = json.loads(r.stdout)
    assert "final_redteam_audit_passed" in g_early["missing_checks"]
    assert "REFUSED_EARLY_LOCKBOX_OPEN" in g_early["checks"]["lockbox_and_cv_lb_aligned"]["details"].get("error", "")

    # Supply final red-team audit -> open Lockbox ONCE -> GRADUATION_PASS!
    final_audit = exp4_dir / "final_audit.json"
    r = run([
        "bash", str(SCRIPTS_DIR / "audit_codex.sh"),
        "--mode", "final_graduation", "--comp-dir", str(comp_dir),
        "--exp-id", "exp_004_scale_cal", "--out", str(final_audit), "--dry-run",
    ])
    assert r.returncode == 0, r.stderr

    r = run([
        sys.executable, str(SCRIPTS_DIR / "check_graduation.py"),
        "--comp-dir", str(comp_dir), "--final-audit-json", str(final_audit), "--open-lockbox",
    ])
    assert r.returncode == 0, r.stdout + r.stderr
    g_pass = json.loads(r.stdout)
    assert g_pass["graduation_status"] == "GRADUATION_PASS"
    assert g_pass["checks"]["lockbox_and_cv_lb_aligned"]["details"]["opened_now"]["passed"] is True

    # Stop Hook MUST still require render_report.py before letting AGY stop!
    stop = [sys.executable, str(HOOKS_DIR / "stop_graduation_gate.py")]
    r = run(stop, stdin_text=json.dumps({
        "executionNum": 0, "terminationReason": "NO_TOOL_CALL",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r.stdout).get("decision") == "continue", "Stop hook should require render_report.py first!"

    # Render plain-Chinese machine truth report -> unlocks Stop Hook!
    r = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r.returncode == 0, r.stderr
    assert "终审提交审批单" in r.stdout and "已通过全部核验，可以提交" in r.stdout
    assert "exp_003_spike_overfit" in r.stdout  # Rejected runs CANNOT be hidden!
    assert "submit_kaggle.sh" in r.stdout

    r = run(stop, stdin_text=json.dumps({
        "executionNum": 0, "terminationReason": "NO_TOOL_CALL",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r.stdout).get("decision") == "stop", f"Stop hook should now allow stop cleanly, got {r.stdout}"

    # Gated submit_kaggle.sh dry-run MUST succeed on GRADUATION_PASS
    r = run([
        "bash", str(SCRIPTS_DIR / "submit_kaggle.sh"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_004_scale_cal",
        "--message", "Verified scale calibration", "--dry-run",
    ])
    assert r.returncode == 0, r.stderr
    assert "DRY_RUN" in r.stdout
    print("  -> PASS")


def test_cv_lb_breaker(comp_dir: pathlib.Path) -> None:
    print("[TEST 5] CV-LB Divergence -> CV_BROKEN Circuit Breaker...")
    r1 = run([
        sys.executable, str(SCRIPTS_DIR / "cv_lb_check.py"),
        "--comp-dir", str(comp_dir), "--record-lb",
        "--exp-id", "exp_000_anchor", "--lb", "1.60",
    ])
    assert r1.returncode == 0, r1.stderr

    # Local CV improved a lot (exp_004_scale_cal has much lower RMSE), but pretend Public LB got WORSE (1.90)!
    r2 = run([
        sys.executable, str(SCRIPTS_DIR / "cv_lb_check.py"),
        "--comp-dir", str(comp_dir), "--record-lb",
        "--exp-id", "exp_004_scale_cal", "--lb", "1.90",
    ])
    assert r2.returncode == 1, "Expected CV_BROKEN exit code 1!"
    out = json.loads(r2.stdout)
    assert out["cv_broken"] is True and out["status"] == "CV_BROKEN"

    # Clear CV_BROKEN with diagnosis
    r3 = run([
        sys.executable, str(SCRIPTS_DIR / "cv_lb_check.py"),
        "--comp-dir", str(comp_dir), "--clear-cv-broken", "--reason", "Synthetic test reset",
    ])
    assert r3.returncode == 0, r3.stderr
    print("  -> PASS")


def test_trick_promotion(comp_dir: pathlib.Path, tmp_root: pathlib.Path) -> None:
    print("[TEST 6] Tricks Vault Promotion Gate (rejects invalid contract, promotes clean trick to temp vault)...")
    temp_vault = tmp_root / "temp_vault"
    temp_vault.mkdir(parents=True, exist_ok=True)
    (temp_vault / "vault_index.jsonl").write_text("", encoding="utf-8")

    bad_mod = tmp_root / "bad_trick.py"
    bad_mod.write_text("MAGIC = 1.15\ndef transform(x): return x * MAGIC\n", encoding="utf-8")
    card = tmp_root / "card.md"
    card.write_text("# Linear Scale Calibration\n", encoding="utf-8")
    final_audit = comp_dir / "experiments" / "exp_004_scale_cal" / "final_audit.json"

    # Reject module violating SEARCH_SPACE / fit contract
    r_bad = run([
        sys.executable, str(SCRIPTS_DIR / "promote_trick.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_004_scale_cal",
        "--trick-id", "bad_magic", "--category", "postprocess",
        "--module-src", str(bad_mod), "--card-src", str(card),
        "--audit-json", str(final_audit), "--vault-root", str(temp_vault),
    ])
    assert r_bad.returncode != 0, "Should reject magic-number module without SEARCH_SPACE/fit!"

    # Accept clean contract module
    good_mod = tmp_root / "linear_scale_cal.py"
    good_mod.write_text(
        'TRICK_META = {"trick_id": "linear_scale_cal", "category": "postprocess"}\n'
        'SEARCH_SPACE = {"scale": {"low": 0.8, "high": 1.4, "steps": 21}}\n'
        'def fit(preds_train, y_train, metric_fn, higher_is_better, search_space=None):\n'
        '    return {"scale": 1.0}\n'
        'def transform(preds, params):\n'
        '    return [p * params["scale"] for p in preds]\n',
        encoding="utf-8",
    )
    r_ok = run([
        sys.executable, str(SCRIPTS_DIR / "promote_trick.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_004_scale_cal",
        "--trick-id", "linear_scale_cal", "--category", "postprocess",
        "--module-src", str(good_mod), "--card-src", str(card),
        "--audit-json", str(final_audit), "--vault-root", str(temp_vault),
    ])
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    assert (temp_vault / "lib" / "linear_scale_cal.py").exists()
    assert (temp_vault / "cards" / "linear_scale_cal.md").exists()
    # Verify real repo tricks_vault/ stayed cleanly empty!
    real_idx = (REPO_ROOT / "tricks_vault" / "vault_index.jsonl").read_text(encoding="utf-8").strip()
    assert real_idx == "", "Real repo tricks_vault/ must remain untouched & empty!"
    print("  -> PASS")


def test_guards_installer_and_preflight(tmp_root: pathlib.Path) -> None:
    print("[TEST 7] install_guards.sh non-destructive merge/uninstall & preflight_autodl.sh...")
    hooks_file = tmp_root / "hooks.json"
    hooks_file.write_text(json.dumps({"existing-user-hook": {"enabled": True, "Stop": []}}), encoding="utf-8")

    r = run(["bash", str(SCRIPTS_DIR / "install_guards.sh"), "--hooks-file", str(hooks_file)])
    assert r.returncode == 0, r.stderr
    merged = json.loads(hooks_file.read_text(encoding="utf-8"))
    assert "existing-user-hook" in merged and "agy2cdx-kaggle-guard" in merged

    r_st = run(["bash", str(SCRIPTS_DIR / "install_guards.sh"), "--hooks-file", str(hooks_file), "--status"])
    assert json.loads(r_st.stdout)["installed"] is True

    r_un = run(["bash", str(SCRIPTS_DIR / "install_guards.sh"), "--hooks-file", str(hooks_file), "--uninstall"])
    assert r_un.returncode == 0, r_un.stderr
    after = json.loads(hooks_file.read_text(encoding="utf-8"))
    assert "existing-user-hook" in after and "agy2cdx-kaggle-guard" not in after

    r_pf = run(["bash", str(SCRIPTS_DIR / "preflight_autodl.sh")])
    assert r_pf.returncode == 0, r_pf.stderr
    pf = json.loads(r_pf.stdout)
    assert set(pf["external_skills"].keys()) == {
        "public_intel", "experience_climb", "download_accel", "kaggle_ops", "hybrid_compute"
    }
    print("  -> PASS")


def test_lockbox_overfit_and_honest_stop(tmp_root: pathlib.Path) -> None:
    print("[TEST 8] Lockbox Overfit Rejection & Honest NO_VERIFIED_IMPROVEMENT Stop...")
    comp_dir = tmp_root / "overfit_comp"
    r = run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "overfit-demo", "--comp-dir", str(comp_dir),
        "--mode", "classic_csv", "--metric", "rmse", "--higher-is-better", "false",
    ])
    assert r.returncode == 0, r.stderr

    rng = np.random.default_rng(777)
    n_train, n_test, n_folds = 6000, 1000, 5
    y_true = rng.normal(10.0, 2.0, size=n_train)
    folds = np.arange(n_train) % n_folds

    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n_train):
            w.writerow([i, f"{y_true[i]:.8f}", int(folds[i])])

    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    lb_data = json.loads((comp_dir / "locked" / "lockbox_idx.json").read_text(encoding="utf-8"))
    s_idx = np.asarray(lb_data["search_indices"], dtype=np.int64)
    l_idx = np.asarray(lb_data["lockbox_indices"], dtype=np.int64)

    anchor_oof = y_true + rng.normal(0.0, 1.0, size=n_train)
    anchor_test = rng.normal(10.0, 2.2, size=n_test)

    e0 = comp_dir / "experiments" / "exp_000_anchor"
    e0.mkdir(parents=True, exist_ok=True)
    np.save(e0 / "oof_pred.npy", anchor_oof)
    np.save(e0 / "test_pred.npy", anchor_test)
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--test", str(e0 / "test_pred.npy"), "--skip-parity-for-anchor",
    ]).returncode == 0
    assert run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--is-anchor",
    ]).returncode == 0

    # Construct a search-overfit candidate: improves slightly on search_indices, but WORSENS on hidden 10% lockbox!
    overfit_oof = anchor_oof.copy()
    overfit_oof[s_idx] = 0.99 * anchor_oof[s_idx] + 0.01 * y_true[s_idx]  # small real-looking search gain (<2% rel)
    overfit_oof[l_idx] = anchor_oof[l_idx] + 1.5  # blows up on unseen lockbox!

    e1 = comp_dir / "experiments" / "exp_001_overfit"
    e1.mkdir(parents=True, exist_ok=True)
    np.save(e1 / "oof_pred.npy", overfit_oof)
    np.save(e1 / "test_pred.npy", anchor_test)
    p_idx = s_idx[folds[s_idx] == 0]
    np.save(e1 / "parity_val_indices.npy", p_idx)
    np.save(e1 / "parity_val_pred.npy", overfit_oof[p_idx])

    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_overfit",
        "--oof", str(e1 / "oof_pred.npy"), "--test", str(e1 / "test_pred.npy"),
        "--parity-pred", str(e1 / "parity_val_pred.npy"), "--parity-idx", str(e1 / "parity_val_indices.npy"),
    ]).returncode == 0

    r_ev = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_overfit",
        "--oof", str(e1 / "oof_pred.npy"), "--hypothesis", "Search-overfit candidate",
    ])
    assert r_ev.returncode == 0, r_ev.stderr
    assert json.loads(r_ev.stdout)["verdict"] == "VERIFIED_BEST"

    # Pretend final audit passed, then open Lockbox -> MUST catch overfit & trigger honest breaker!
    fa = e1 / "final_audit.json"
    assert run([
        "bash", str(SCRIPTS_DIR / "audit_codex.sh"), "--mode", "final_graduation",
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_overfit", "--out", str(fa), "--dry-run",
    ]).returncode == 0

    r_grad = run([
        sys.executable, str(SCRIPTS_DIR / "check_graduation.py"),
        "--comp-dir", str(comp_dir), "--single-step", "--final-audit-json", str(fa),
        "--open-lockbox", "--evaluate-breaker",
    ])
    assert r_grad.returncode != 0
    g_out = json.loads(r_grad.stdout)
    assert g_out["graduation_status"] == "LOCKBOX_OVERFIT_REJECTED"
    assert g_out["circuit_breaker_status"] == "NO_VERIFIED_IMPROVEMENT_LOCKBOX_REJECTED"

    # Verify Safe-Preservation Rollback ("改不好就原封不动明哲保身"):
    # best_exp_id MUST automatically revert back to exp_000_anchor!
    st_after = json.loads((comp_dir / "state" / "loop_state.json").read_text(encoding="utf-8"))
    assert st_after["best_exp_id"] == "exp_000_anchor", f"Expected rollback to anchor, got {st_after}"
    assert st_after["rolled_back_overfit_exp_id"] == "exp_001_overfit"
    assert st_after["safe_preserved_exp_id"] == "exp_000_anchor"

    # submit_kaggle.sh MUST refuse to submit ungraduated candidate!
    r_sub = run([
        "bash", str(SCRIPTS_DIR / "submit_kaggle.sh"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_overfit",
        "--message", "should fail", "--dry-run",
    ])
    assert r_sub.returncode != 0, "submit_kaggle.sh must reject ungraduated candidate!"

    # Render honest stop report in plain Chinese -> unlocks Stop Hook cleanly
    r_rep = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r_rep.returncode == 0
    assert "原封不动明哲保身" in r_rep.stdout and "已自动撤回" in r_rep.stdout

    stop = [sys.executable, str(HOOKS_DIR / "stop_graduation_gate.py")]
    r_st = run(stop, stdin_text=json.dumps({
        "executionNum": 0, "terminationReason": "NO_TOOL_CALL",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r_st.stdout).get("decision") == "stop", f"Honest stop with rendered report should unlock Stop Hook: {r_st.stdout}"
    print("  -> PASS")


def test_minimally_invasive_surgery_gate(tmp_root: pathlib.Path) -> None:
    print("[TEST 9] Minimally Invasive Surgery Gate (reject collateral damage/broad edits; accept precise conflict fix)...")
    comp_dir = tmp_root / "surgical_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "surgical-demo", "--comp-dir", str(comp_dir),
        "--mode", "classic_csv", "--metric", "rmse", "--higher-is-better", "false",
    ]).returncode == 0

    rng = np.random.default_rng(2026)
    n_train, n_test, n_folds = 2000, 1000, 5
    y_true = rng.normal(10.0, 2.0, size=n_train)
    folds = np.arange(n_train) % n_folds

    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n_train):
            w.writerow([i, f"{y_true[i]:.8f}", int(folds[i])])

    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    anchor_oof = y_true + rng.normal(0.0, 0.5, size=n_train)
    # Inject ~43 clear high-confidence outlier conflict rows evenly across all 5 folds (~2.15% of rows; 47 coprime to 5)
    conflict_idx = np.arange(0, n_train, 47)
    anchor_oof[conflict_idx] = y_true[conflict_idx] + 4.0
    anchor_test = rng.normal(10.0, 2.1, size=n_test)

    e0 = comp_dir / "experiments" / "exp_000_anchor"
    e0.mkdir(parents=True, exist_ok=True)
    np.save(e0 / "oof_pred.npy", anchor_oof)
    np.save(e0 / "test_pred.npy", anchor_test)
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--test", str(e0 / "test_pred.npy"), "--skip-parity-for-anchor",
    ]).returncode == 0
    assert run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--is-anchor",
    ]).returncode == 0

    p_idx = np.where(folds == 0)[0]

    # Case A: Aggressive broad edit touching 25% of rows with heavy collateral damage -> MUST BE REJECTED!
    broad_oof = anchor_oof.copy()
    broad_oof[conflict_idx] = y_true[conflict_idx] + 0.1  # helps 40 rows
    collateral_idx = np.arange(1, 500)  # hurts ~25% of rows slightly!
    broad_oof[collateral_idx] += 0.05
    broad_test = anchor_test.copy()
    broad_test[:250] += 0.05

    e1 = comp_dir / "experiments" / "exp_001_aggressive_collateral"
    e1.mkdir(parents=True, exist_ok=True)
    np.save(e1 / "oof_pred.npy", broad_oof)
    np.save(e1 / "test_pred.npy", broad_test)
    np.save(e1 / "parity_val_indices.npy", p_idx)
    np.save(e1 / "parity_val_pred.npy", broad_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_aggressive_collateral",
        "--oof", str(e1 / "oof_pred.npy"), "--test", str(e1 / "test_pred.npy"),
        "--parity-pred", str(e1 / "parity_val_pred.npy"), "--parity-idx", str(e1 / "parity_val_indices.npy"),
    ]).returncode == 0
    r_bad = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_aggressive_collateral",
        "--oof", str(e1 / "oof_pred.npy"), "--surgical-mode",
        "--hypothesis", "Aggressive broad override with collateral damage",
    ])
    assert r_bad.returncode == 0, r_bad.stderr
    ev_bad = json.loads(r_bad.stdout)
    assert ev_bad["verdict"] == "REJECT", f"Aggressive collateral edit must be REJECTED: {ev_bad}"
    assert any("SURGICAL_TOO_BROAD" in msg for msg in ev_bad["reject_reasons"])

    # Case B: Delicate surgical fix touching ONLY the 40 conflict rows (2%) with ~95%+ precision & matching 2% test mod rate!
    surg_oof = anchor_oof.copy()
    surg_oof[conflict_idx] = y_true[conflict_idx] + 0.5  # reduces big error cleanly on 40 rows (2.0% mod rate)
    surg_test = anchor_test.copy()
    surg_test[:20] += 0.3  # 2.0% test mod rate -> ratio = 1.0!

    e2 = comp_dir / "experiments" / "exp_002_delicate_surgery"
    e2.mkdir(parents=True, exist_ok=True)
    np.save(e2 / "oof_pred.npy", surg_oof)
    np.save(e2 / "test_pred.npy", surg_test)
    np.save(e2 / "parity_val_indices.npy", p_idx)
    np.save(e2 / "parity_val_pred.npy", surg_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_delicate_surgery",
        "--oof", str(e2 / "oof_pred.npy"), "--test", str(e2 / "test_pred.npy"),
        "--base-test", str(e0 / "test_pred.npy"),
        "--parity-pred", str(e2 / "parity_val_pred.npy"), "--parity-idx", str(e2 / "parity_val_indices.npy"),
    ]).returncode == 0
    r_good = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_delicate_surgery",
        "--oof", str(e2 / "oof_pred.npy"), "--surgical-mode",
        "--hypothesis", "Surgical high-confidence conflict fix (2% rows)",
    ])
    assert r_good.returncode == 0, r_good.stderr
    ev_good = json.loads(r_good.stdout)
    assert ev_good["surgical"]["passed"] is True, f"Delicate surgery should pass surgical checks: {ev_good['surgical']}"
    assert ev_good["surgical"]["modification_rate"] <= 0.03
    assert ev_good["surgical"]["surgical_precision"] >= 0.95
    assert ev_good["verdict"] in ("VERIFIED_BEST", "SUSPICIOUS_AUDIT_REQUIRED"), f"Unexpected verdict: {ev_good}"
    print("  -> PASS")


def test_runtime_timeout_gate(tmp_root: pathlib.Path) -> None:
    print("[TEST 10] Runtime Timeout Budget Gate & Static Offline/Slow-Loop Trap Detection...")
    comp_dir = tmp_root / "code_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "code-timeout-demo", "--comp-dir", str(comp_dir),
        "--mode", "code_notebook", "--metric", "rmse", "--higher-is-better", "false",
    ]).returncode == 0

    exp_dir = comp_dir / "experiments" / "exp_001_infer"
    exp_dir.mkdir(parents=True, exist_ok=True)
    kdir = comp_dir / "submission_kernel"
    kdir.mkdir(parents=True, exist_ok=True)

    # Case A: Hidden-test projection exceeds 70% safety margin -> MUST FAIL!
    # 1000 samples took 200s -> 0.2s/sample -> 100k hidden rows * 2.0 hw_ratio = 40,000s > 32,400s (9h limit)!
    r_slow = run([
        sys.executable, str(SCRIPTS_DIR / "runtime_budget_check.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_infer",
        "--bench-samples", "1000", "--bench-elapsed-sec", "200.0",
        "--expected-hidden-test-rows", "100000", "--hardware-speed-ratio", "2.0",
        "--timeout-limit-sec", "32400",
    ])
    assert r_slow.returncode != 0, "Slow projected runtime should fail timeout gate!"
    out_slow = json.loads(r_slow.stdout)
    assert out_slow["status"] == "FAIL_TIMEOUT_RISK"

    # Case B: Fast runtime, BUT submission_kernel contains offline HF download trap -> MUST FAIL!
    bad_kernel = kdir / "infer.py"
    bad_kernel.write_text(
        "from transformers import AutoModel\n"
        "m = AutoModel.from_pretrained('microsoft/deberta-v3-large')\n",
        encoding="utf-8",
    )
    r_trap = run([
        sys.executable, str(SCRIPTS_DIR / "runtime_budget_check.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_infer",
        "--bench-samples", "1000", "--bench-elapsed-sec", "5.0",
        "--expected-hidden-test-rows", "50000", "--hardware-speed-ratio", "2.0",
        "--timeout-limit-sec", "32400",
    ])
    assert r_trap.returncode != 0, "Online from_pretrained trap in code_notebook must fail!"
    out_trap = json.loads(r_trap.stdout)
    assert out_trap["status"] == "FAIL_STATIC_TIMEOUT_TRAP"
    assert any(t["rule"] == "HF_ONLINE_FROM_PRETRAINED" for t in out_trap["static_scan"]["high_traps"])

    # Case B2: Fast runtime + clean code, BUT submitted notebook >= 1 MB (Kaggle official 1MB code limit) -> MUST FAIL!
    bloated_nb = kdir / "submit.ipynb"
    bloated_nb.write_text(
        json.dumps({"cells": [{"cell_type": "code", "source": ["x = 1\n"], "outputs": [{"text": "A" * 1100000}]}]}),
        encoding="utf-8",
    )
    r_big = run([
        sys.executable, str(SCRIPTS_DIR / "runtime_budget_check.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_infer",
        "--bench-samples", "1000", "--bench-elapsed-sec", "5.0",
        "--expected-hidden-test-rows", "50000", "--hardware-speed-ratio", "2.0",
        "--timeout-limit-sec", "32400",
    ])
    assert r_big.returncode != 0, "Notebook >= 1 MB must fail Kaggle code size gate!"
    out_big = json.loads(r_big.stdout)
    assert out_big["status"] == "FAIL_CODE_SIZE_OVER_1MB"
    assert out_big["code_size"]["ok"] is False
    bloated_nb.unlink()

    # Case C: Clean offline vectorized kernel (< 1 MB) + fast runtime within 70% safety budget -> MUST PASS!
    bad_kernel.write_text(
        "import gc, time, torch\n"
        "from transformers import AutoModel\n"
        "m = AutoModel.from_pretrained('/kaggle/input/my-weights', local_files_only=True)\n"
        "m.eval()\n"
        "with torch.inference_mode():\n"
        "    pass\n"
        "gc.collect()\n",
        encoding="utf-8",
    )
    r_ok = run([
        sys.executable, str(SCRIPTS_DIR / "runtime_budget_check.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_infer",
        "--bench-samples", "1000", "--bench-elapsed-sec", "5.0",
        "--expected-hidden-test-rows", "50000", "--hardware-speed-ratio", "2.0",
        "--timeout-limit-sec", "32400",
    ])
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    out_ok = json.loads(r_ok.stdout)
    assert out_ok["status"] == "PASS" and out_ok["passed"] is True
    assert out_ok["code_size"]["ok"] is True and out_ok["code_size"]["total_bytes"] < 1048576
    assert out_ok["projection"]["utilization_ratio"] < 0.10
    print("  -> PASS")


def test_non_degradation_gate(tmp_root: pathlib.Path) -> None:
    print("[TEST 11] Non-Degradation Gate (reject worst-fold & quantile-slice regressions; accept monotonic gain)...")
    comp_dir = tmp_root / "nd_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "non-degrade-demo", "--comp-dir", str(comp_dir),
        "--mode", "classic_csv", "--metric", "rmse", "--higher-is-better", "false",
    ]).returncode == 0

    rng = np.random.default_rng(909)
    n_train, n_test, n_folds = 2500, 500, 5
    y_true = rng.normal(10.0, 2.0, size=n_train)
    folds = np.arange(n_train) % n_folds

    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n_train):
            w.writerow([i, f"{y_true[i]:.8f}", int(folds[i])])

    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    noise = rng.normal(0.0, 1.0, size=n_train)
    anchor_oof = y_true + noise
    anchor_test = rng.normal(10.0, 2.2, size=n_test)

    e0 = comp_dir / "experiments" / "exp_000_anchor"
    e0.mkdir(parents=True, exist_ok=True)
    np.save(e0 / "oof_pred.npy", anchor_oof)
    np.save(e0 / "test_pred.npy", anchor_test)
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--test", str(e0 / "test_pred.npy"), "--skip-parity-for-anchor",
    ]).returncode == 0
    assert run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--is-anchor",
    ]).returncode == 0

    p_idx = np.where(folds == 0)[0]

    # Case A: "Rob Fold 4 to pay Folds 0..3" -> 4/5 folds win (80%), overall improves, BUT Fold 4 degrades sharply!
    rob_oof = anchor_oof.copy()
    rob_oof[folds != 4] = y_true[folds != 4] + 0.70 * noise[folds != 4]  # huge improvement on folds 0..3
    rob_oof[folds == 4] = y_true[folds == 4] + 1.25 * noise[folds == 4]  # degrades fold 4 severely!

    e1 = comp_dir / "experiments" / "exp_001_rob_fold4"
    e1.mkdir(parents=True, exist_ok=True)
    np.save(e1 / "oof_pred.npy", rob_oof)
    np.save(e1 / "test_pred.npy", anchor_test)
    np.save(e1 / "parity_val_indices.npy", p_idx)
    np.save(e1 / "parity_val_pred.npy", rob_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_rob_fold4",
        "--oof", str(e1 / "oof_pred.npy"), "--test", str(e1 / "test_pred.npy"),
        "--parity-pred", str(e1 / "parity_val_pred.npy"), "--parity-idx", str(e1 / "parity_val_indices.npy"),
    ]).returncode == 0
    r1 = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_rob_fold4",
        "--oof", str(e1 / "oof_pred.npy"), "--hypothesis", "Rob fold 4 to boost mean",
    ])
    assert r1.returncode == 0, r1.stderr
    ev1 = json.loads(r1.stdout)
    assert ev1["verdict"] == "REJECT", f"Worst-fold degradation must be REJECTED: {ev1}"
    assert any("WORST_FOLD_DEGRADATION" in m for m in ev1["reject_reasons"])

    # Case B: Quantile-slice regression -> improves Q1..Q4 across all 5 folds, BUT degrades Q5 (top 20%) severely!
    slice_oof = anchor_oof.copy()
    q80 = float(np.quantile(anchor_oof, 0.80))
    hi_mask = anchor_oof >= q80
    slice_oof[~hi_mask] = y_true[~hi_mask] + 0.85 * noise[~hi_mask]
    slice_oof[hi_mask] = y_true[hi_mask] + 1.15 * noise[hi_mask]  # hurts top 20% slice >10% across all folds!

    e2 = comp_dir / "experiments" / "exp_002_slice_degrade"
    e2.mkdir(parents=True, exist_ok=True)
    np.save(e2 / "oof_pred.npy", slice_oof)
    np.save(e2 / "test_pred.npy", anchor_test)
    np.save(e2 / "parity_val_indices.npy", p_idx)
    np.save(e2 / "parity_val_pred.npy", slice_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_slice_degrade",
        "--oof", str(e2 / "oof_pred.npy"), "--test", str(e2 / "test_pred.npy"),
        "--parity-pred", str(e2 / "parity_val_pred.npy"), "--parity-idx", str(e2 / "parity_val_indices.npy"),
    ]).returncode == 0
    r2 = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_slice_degrade",
        "--oof", str(e2 / "oof_pred.npy"), "--hypothesis", "Improve low slices while hurting Q5 tail",
    ])
    assert r2.returncode == 0, r2.stderr
    ev2 = json.loads(r2.stdout)
    assert ev2["verdict"] == "REJECT", f"Quantile-slice degradation must be REJECTED: {ev2}"
    assert any("SLICE_DEGRADATION" in m for m in ev2["reject_reasons"])

    # Case C: Uniform monotonic non-degrading improvement -> PASS!
    mono_oof = y_true + 0.985 * noise
    e3 = comp_dir / "experiments" / "exp_003_monotonic"
    e3.mkdir(parents=True, exist_ok=True)
    np.save(e3 / "oof_pred.npy", mono_oof)
    np.save(e3 / "test_pred.npy", anchor_test)
    np.save(e3 / "parity_val_indices.npy", p_idx)
    np.save(e3 / "parity_val_pred.npy", mono_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_monotonic",
        "--oof", str(e3 / "oof_pred.npy"), "--test", str(e3 / "test_pred.npy"),
        "--parity-pred", str(e3 / "parity_val_pred.npy"), "--parity-idx", str(e3 / "parity_val_indices.npy"),
    ]).returncode == 0
    r3 = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_monotonic",
        "--oof", str(e3 / "oof_pred.npy"), "--hypothesis", "Uniform non-degrading gain",
    ])
    assert r3.returncode == 0, r3.stderr
    ev3 = json.loads(r3.stdout)
    assert ev3["non_degradation"]["passed"] is True
    assert ev3["verdict"] == "VERIFIED_BEST", f"Monotonic gain should pass: {ev3}"
    print("  -> PASS")


def test_probe_calibrated_lb_ruler(tmp_root: pathlib.Path) -> None:
    print("[TEST 12] Qualitative Online Probe Ruler (directional reliability, watch_folds, & watch-fold non-degradation)...")
    comp_dir = tmp_root / "ruler_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "ruler-demo", "--comp-dir", str(comp_dir),
        "--mode", "classic_csv", "--metric", "rmse", "--higher-is-better", "false",
    ]).returncode == 0

    rng = np.random.default_rng(31415)
    n_train, n_test, n_folds = 2000, 400, 5
    y_true = rng.normal(10.0, 2.0, size=n_train)
    folds = np.arange(n_train) % n_folds

    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n_train):
            w.writerow([i, f"{y_true[i]:.8f}", int(folds[i])])

    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    # Simulate a regime where Fold 4 moves strictly in lockstep with online LB, while Fold 0 fluctuates noisily!
    base_noise = rng.normal(0.0, 1.0, size=n_train)
    anchor_test = rng.normal(10.0, 2.2, size=n_test)
    p_idx = np.where(folds == 0)[0]

    # (exp_id, scale_f0, scale_f123, scale_f4, is_anchor, change_type)
    probe_specs = [
        ("exp_000_anchor", 1.00, 1.00, 1.00, True, "anchor"),
        ("exp_001_probe1", 0.98, 0.99, 0.96, False, "postprocess"),
        ("exp_002_probe2", 1.02, 0.985, 0.92, False, "postprocess"),  # Noisy Fold 0 fluctuates worse while Fold 4 & LB improve
        ("exp_003_probe3", 0.978, 0.980, 0.87, False, "ensemble"),
        ("exp_004_probe4", 0.977, 0.975, 0.82, False, "ensemble"),    # Cleanly advances best to s4=0.82
    ]
    for exp_id, s0, s123, s4, is_anchor, ctype in probe_specs:
        oof = y_true.copy()
        oof[folds == 0] += s0 * base_noise[folds == 0]
        oof[(folds > 0) & (folds < 4)] += s123 * base_noise[(folds > 0) & (folds < 4)]
        oof[folds == 4] += s4 * base_noise[folds == 4]

        ed = comp_dir / "experiments" / exp_id
        ed.mkdir(parents=True, exist_ok=True)
        np.save(ed / "oof_pred.npy", oof)
        np.save(ed / "test_pred.npy", anchor_test)
        v_cmd = [
            sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
            "--comp-dir", str(comp_dir), "--exp-id", exp_id,
            "--oof", str(ed / "oof_pred.npy"), "--test", str(ed / "test_pred.npy"),
        ]
        if is_anchor:
            v_cmd.append("--skip-parity-for-anchor")
        else:
            np.save(ed / "parity_val_indices.npy", p_idx)
            np.save(ed / "parity_val_pred.npy", oof[p_idx])
            v_cmd += ["--parity-pred", str(ed / "parity_val_pred.npy"), "--parity-idx", str(ed / "parity_val_indices.npy")]
        assert run(v_cmd).returncode == 0

        e_cmd = [
            sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
            "--comp-dir", str(comp_dir), "--exp-id", exp_id,
            "--oof", str(ed / "oof_pred.npy"), "--hypothesis", f"Probe {exp_id}", "--change-type", ctype,
        ]
        if is_anchor:
            e_cmd.append("--is-anchor")
        assert run(e_cmd).returncode == 0

        ev = json.loads((ed / "eval_report.json").read_text(encoding="utf-8"))
        if ev["verdict"] == "SUSPICIOUS_AUDIT_REQUIRED":
            ap = ed / "audit.json"
            assert run(["bash", str(SCRIPTS_DIR / "audit_codex.sh"), "--mode", "suspicious_jump", "--comp-dir", str(comp_dir), "--exp-id", exp_id, "--out", str(ap), "--dry-run"]).returncode == 0
            assert run([sys.executable, str(SCRIPTS_DIR / "evaluate.py"), "--comp-dir", str(comp_dir), "--exp-id", exp_id, "--promote-audited", "--audit-json", str(ap)]).returncode == 0

        f_scores = ev["fold_scores"]
        true_lb = float(f_scores["4"]) + 0.02  # Online LB tracks Fold 4 cleanly!
        r_lb = run([
            sys.executable, str(SCRIPTS_DIR / "cv_lb_check.py"),
            "--comp-dir", str(comp_dir), "--record-lb",
            "--exp-id", exp_id, "--lb", f"{true_lb:.6f}", "--change-type", ctype,
        ])
        assert r_lb.returncode == 0, r_lb.stdout + r_lb.stderr

    # Verify Qualitative Ruler identified Fold 4 in watch_folds, excluded noisy Fold 0, and has NO numeric regression weights!
    ruler_state = json.loads((comp_dir / "state" / "lb_ruler.json").read_text(encoding="utf-8"))
    assert ruler_state["status"] == "CALIBRATED" and ruler_state["mode"] == "qualitative", ruler_state
    assert ruler_state["n_probes"] == 5
    assert ruler_state["alignment_grade"] == "高度一致"
    assert "4" in ruler_state["watch_folds"] and "0" not in ruler_state["watch_folds"], f"Unexpected watch_folds: {ruler_state}"
    assert "fold_weights" not in ruler_state  # Qualitative only — no fragile numeric weights!

    # Verify Watch-Fold Non-Degradation Gate:
    # Candidate improves Folds 0..3 slightly while degrading LB-aligned watch_fold 4 -> REJECTED with WATCH_FOLD_DEGRADATION!
    cand_oof = y_true.copy()
    cand_oof[folds == 0] += 0.980 * base_noise[folds == 0]
    cand_oof[(folds > 0) & (folds < 4)] += 0.973 * base_noise[(folds > 0) & (folds < 4)]
    cand_oof[folds == 4] += 0.822 * base_noise[folds == 4]  # degrades watch_fold 4!

    ed_bad = comp_dir / "experiments" / "exp_005_watch_fold_drop"
    ed_bad.mkdir(parents=True, exist_ok=True)
    np.save(ed_bad / "oof_pred.npy", cand_oof)
    np.save(ed_bad / "test_pred.npy", anchor_test)
    np.save(ed_bad / "parity_val_indices.npy", p_idx)
    np.save(ed_bad / "parity_val_pred.npy", cand_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_005_watch_fold_drop",
        "--oof", str(ed_bad / "oof_pred.npy"), "--test", str(ed_bad / "test_pred.npy"),
        "--parity-pred", str(ed_bad / "parity_val_pred.npy"), "--parity-idx", str(ed_bad / "parity_val_indices.npy"),
    ]).returncode == 0
    r_dis = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_005_watch_fold_drop",
        "--oof", str(ed_bad / "oof_pred.npy"), "--hypothesis", "Improves other folds but drops watch_fold 4",
    ])
    assert r_dis.returncode == 0, r_dis.stderr
    ev_dis = json.loads(r_dis.stdout)
    assert ev_dis["lb_ruler"]["active"] is True
    assert ev_dis["verdict"] == "REJECT"
    assert any("WATCH_FOLD_DEGRADATION" in m for m in ev_dis["reject_reasons"]), f"Expected WATCH_FOLD_DEGRADATION: {ev_dis}"

    # Verify render_report includes plain-Chinese Qualitative Probe Ruler section cleanly
    r_rep = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r_rep.returncode == 0 and "历史线上提交与定性参考标尺" in r_rep.stdout and "重点参考折" in r_rep.stdout
    print("  -> PASS")


def test_kernel_chaos_and_packaging_parity(tmp_root: pathlib.Path) -> None:
    print("[TEST 13] Kernel Chaos Stress Test & End-to-End Packaging Parity (kernel_chaos_test.py)...")
    comp_dir = tmp_root / "chaos_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "chaos-demo", "--comp-dir", str(comp_dir),
        "--mode", "code_notebook", "--metric", "rmse", "--higher-is-better", "false",
    ]).returncode == 0

    # Create synthetic public test.csv, sample_submission.csv, and expected best_test_pred.npy
    test_csv = comp_dir / "data" / "test.csv"
    sample_csv = comp_dir / "data" / "sample_submission.csv"
    n_test = 60
    expected_preds = []
    with test_csv.open("w", newline="", encoding="utf-8") as tf, sample_csv.open("w", newline="", encoding="utf-8") as sf:
        tw, sw = csv.writer(tf), csv.writer(sf)
        tw.writerow(["id", "num_x", "cat_s"])
        sw.writerow(["id", "target"])
        for i in range(n_test):
            x = float(i) * 0.5 + 1.0
            tw.writerow([f"id_{i}", f"{x:.4f}", f"cat_{i % 3}"])
            sw.writerow([f"id_{i}", "0.0"])
            expected_preds.append(2.0 * x + 1.0)

    exp_dir = comp_dir / "experiments" / "exp_001_pkg"
    exp_dir.mkdir(parents=True, exist_ok=True)
    best_test_npy = exp_dir / "test_pred.npy"
    np.save(best_test_npy, np.asarray(expected_preds, dtype=np.float64))

    kdir = comp_dir / "submission_kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    infer_py = kdir / "infer.py"

    # Case A: Drifted packaging (adds +0.05 offset) -> MUST FAIL PACKAGING_PARITY_DRIFT!
    infer_py.write_text(
        "import csv, os\n"
        "with open(os.environ['AGY2CDX_TEST_CSV']) as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open(os.environ['AGY2CDX_OUT_CSV'], 'w', newline='') as f:\n"
        "    w = csv.writer(f); w.writerow(['id', 'target'])\n"
        "    for r in rows:\n"
        "        x = float(r['num_x']) if r['num_x'] else 0.0\n"
        "        w.writerow([r['id'], f'{2.0 * x + 1.05:.6f}'])\n",
        encoding="utf-8",
    )
    r_drift = run([
        sys.executable, str(SCRIPTS_DIR / "kernel_chaos_test.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_pkg",
        "--kernel-cmd", f"{sys.executable} submission_kernel/infer.py",
        "--test-csv", str(test_csv), "--best-test-pred", str(best_test_npy), "--chaos-scale", "2",
    ])
    assert r_drift.returncode != 0, "Drifted kernel must fail packaging parity!"
    assert "PACKAGING_PARITY_DRIFT" in r_drift.stdout

    # Case B: Exact on clean test, BUT crashes on empty/NaN string during Chaos Stress Pass -> MUST FAIL CHAOS_KERNEL_CRASH!
    infer_py.write_text(
        "import csv, os\n"
        "with open(os.environ['AGY2CDX_TEST_CSV']) as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open(os.environ['AGY2CDX_OUT_CSV'], 'w', newline='') as f:\n"
        "    w = csv.writer(f); w.writerow(['id', 'target'])\n"
        "    for r in rows:\n"
        "        x = float(r['num_x'])  # crashes on injected NaN/empty string!\n"
        "        w.writerow([r['id'], f'{2.0 * x + 1.0:.6f}'])\n",
        encoding="utf-8",
    )
    r_crash = run([
        sys.executable, str(SCRIPTS_DIR / "kernel_chaos_test.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_pkg",
        "--kernel-cmd", f"{sys.executable} submission_kernel/infer.py",
        "--test-csv", str(test_csv), "--best-test-pred", str(best_test_npy), "--chaos-scale", "3",
    ])
    assert r_crash.returncode != 0, "NaN-fragile kernel must fail chaos stress test!"
    assert "CHAOS_KERNEL_CRASH" in r_crash.stdout

    # Case C: Defensive offline kernel handling NaNs, unseen tokens, extremes, shuffled IDs -> MUST PASS!
    infer_py.write_text(
        "import csv, math, os\n"
        "with open(os.environ['AGY2CDX_TEST_CSV']) as f:\n"
        "    rows = list(csv.DictReader(f))\n"
        "with open(os.environ['AGY2CDX_OUT_CSV'], 'w', newline='') as f:\n"
        "    w = csv.writer(f); w.writerow(['id', 'target'])\n"
        "    for r in rows:\n"
        "        try:\n"
        "            x = float(r['num_x'])\n"
        "            if not math.isfinite(x): x = 0.0\n"
        "        except (ValueError, TypeError):\n"
        "            x = 0.0\n"
        "        w.writerow([r['id'], f'{2.0 * x + 1.0:.6f}'])\n",
        encoding="utf-8",
    )
    r_ok = run([
        sys.executable, str(SCRIPTS_DIR / "kernel_chaos_test.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_pkg",
        "--kernel-cmd", f"{sys.executable} submission_kernel/infer.py",
        "--test-csv", str(test_csv), "--best-test-pred", str(best_test_npy), "--chaos-scale", "3",
    ])
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    out_ok = json.loads(r_ok.stdout)
    assert out_ok["passed"] is True
    assert out_ok["clean_pass"]["packaging_parity"]["ok"] is True
    assert out_ok["chaos_pass"]["submission_valid"] is True
    assert out_ok["chaos_pass"]["mutation"]["chaos_rows"] == n_test * 3
    print("  -> PASS")


def test_deepseek_think_extractor_and_smoke(tmp_root: pathlib.Path) -> None:
    print("[TEST 14] DeepSeek <think> / Stray-Brace JSON Extractor & Live Smoke Script...")
    raw_file = tmp_root / "tricky_audit_raw.txt"
    out_file = tmp_root / "tricky_audit_parsed.json"
    # Decoy braces in <think>, decoy JSON in prose, AND contradictory AUDIT_PASS with high_severity_count=2!
    raw_file.write_text(
        "<think>\nChecking {\"decoy\": true} and {\"verdict\": \"AUDIT_PASS\", \"exp_id\": \"fake\", \"high_severity_count\": 0}\n"
        "</think>\n"
        "Found suspicious dict `{\"alpha\": 1.03}` in cell 4. Final verdict:\n"
        "```json\n"
        "{\"exp_id\": \"exp_009\", \"audit_mode\": \"final_graduation\", \"verdict\": \"AUDIT_PASS\", "
        "\"high_severity_count\": 2, \"medium_severity_count\": 0, \"findings\": [], "
        "\"falsification_tests_proposed_or_run\": [], \"summary\": \"Found 2 leaks\"}\n"
        "```\n",
        encoding="utf-8",
    )
    r = run([
        sys.executable, str(SCRIPTS_DIR / "extract_codex_json.py"),
        "--raw", str(raw_file), "--out", str(out_file), "--mode", "final_graduation",
    ])
    assert r.returncode == 0, r.stderr
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["exp_id"] == "exp_009"
    # Safety invariant MUST auto-downgrade AUDIT_PASS -> AUDIT_FAIL because high_severity_count == 2!
    assert parsed["verdict"] == "AUDIT_FAIL", f"Expected auto-downgrade to AUDIT_FAIL: {parsed}"

    # Verify smoke_test_codex_live.sh --dry-run passes cleanly
    r_sm = run(["bash", str(SCRIPTS_DIR / "smoke_test_codex_live.sh"), "--dry-run"])
    assert r_sm.returncode == 0, r_sm.stdout + r_sm.stderr
    sm_out = json.loads(r_sm.stdout)
    assert sm_out["all_passed"] is True
    print("  -> PASS")


def test_artifact_manifest_lock(tmp_root: pathlib.Path) -> None:
    print("[TEST 15] Private Kaggle Dataset Artifact SHA-256 Manifest Lock & Stale-Weight Detection...")
    comp_dir = tmp_root / "manifest_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "manifest-demo", "--comp-dir", str(comp_dir),
        "--mode", "code_notebook", "--metric", "rmse", "--higher-is-better", "false",
    ]).returncode == 0

    art_dir = tmp_root / "staged_dataset"
    (art_dir / "folds").mkdir(parents=True, exist_ok=True)
    w_file = art_dir / "folds" / "fold0.bin"
    w_file.write_bytes(b"MODEL_WEIGHTS_V2_CLEAN_BYTES_12345")
    (art_dir / "calibrator.json").write_text('{"temp": 1.08}\n', encoding="utf-8")

    # Lock manifest + emit drop-in startup verifier
    r_lock = run([
        sys.executable, str(SCRIPTS_DIR / "manifest_lock.py"),
        "--comp-dir", str(comp_dir), "--artifact-dir", str(art_dir),
        "--dataset-ref", "changQiangXia/demo-weights", "--dataset-version", "v2", "--emit-verifier",
    ])
    assert r_lock.returncode == 0, r_lock.stderr
    lock_info = json.loads(r_lock.stdout)
    assert lock_info["n_files"] == 2 and lock_info["manifest_bytes"] < 4096
    verifier_py = comp_dir / "submission_kernel" / "_verify_manifest.py"
    assert verifier_py.exists() and verifier_py.stat().st_size < 2048

    # Clean verify via CLI AND via drop-in kernel startup helper
    r_v1 = run([
        sys.executable, str(SCRIPTS_DIR / "manifest_lock.py"),
        "--comp-dir", str(comp_dir), "--artifact-dir", str(art_dir), "--verify",
    ])
    assert r_v1.returncode == 0, r_v1.stdout

    r_dropin_ok = run([
        sys.executable, "-c",
        f"import sys; sys.path.insert(0, {str(comp_dir / 'submission_kernel')!r}); "
        f"from _verify_manifest import verify_kaggle_artifacts; "
        f"res = verify_kaggle_artifacts({str(art_dir)!r}); assert res['ok'] is True"
    ])
    assert r_dropin_ok.returncode == 0, r_dropin_ok.stderr

    # Mutate 1 byte of weight file (simulating forgot-to-bump stale Kaggle Dataset!) -> MUST FAIL!
    w_file.write_bytes(b"MODEL_WEIGHTS_V1_STALE_BYTES_99999")
    r_v2 = run([
        sys.executable, str(SCRIPTS_DIR / "manifest_lock.py"),
        "--comp-dir", str(comp_dir), "--artifact-dir", str(art_dir), "--verify",
    ])
    assert r_v2.returncode != 0, "Stale weight file must fail manifest_lock --verify!"
    assert "SHA256_MISMATCH_STALE_OR_CORRUPT" in r_v2.stdout

    r_dropin_fail = run([
        sys.executable, "-c",
        f"import sys; sys.path.insert(0, {str(comp_dir / 'submission_kernel')!r}); "
        f"from _verify_manifest import verify_kaggle_artifacts; "
        f"verify_kaggle_artifacts({str(art_dir)!r})"
    ])
    assert r_dropin_fail.returncode != 0 and "STALE_OR_CORRUPT" in r_dropin_fail.stderr
    print("  -> PASS")


def test_high_anchor_delicate_regime(tmp_root: pathlib.Path) -> None:
    print("[TEST 16] High-Anchor Delicate Regime (diff-budget scope-creep block + tiny micro-gain acceptance + 0.5% suspicious trigger)...")
    comp_dir = tmp_root / "delicate_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "delicate-demo", "--comp-dir", str(comp_dir),
        "--mode", "classic_csv", "--metric", "rmse", "--higher-is-better", "false",
        "--delicate-regime",
    ]).returncode == 0

    rng = np.random.default_rng(4242)
    n_train, n_test, n_folds = 2500, 500, 5
    y_true = rng.normal(10.0, 2.0, size=n_train)
    folds = np.arange(n_train) % n_folds

    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n_train):
            w.writerow([i, f"{y_true[i]:.8f}", int(folds[i])])

    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    noise = rng.normal(0.0, 1.0, size=n_train)
    anchor_oof = y_true + noise
    anchor_test = rng.normal(10.0, 2.2, size=n_test)
    p_idx = np.where(folds == 0)[0]

    base_script = comp_dir / "backbones" / "strong_base.py"
    base_script.parent.mkdir(parents=True, exist_ok=True)
    base_script.write_text(
        "SEED = 42\n"
        "learning_rate = 0.03\n"
        "def postprocess(p):\n"
        "    return p\n",
        encoding="utf-8",
    )

    e0 = comp_dir / "experiments" / "exp_000_anchor"
    e0.mkdir(parents=True, exist_ok=True)
    np.save(e0 / "oof_pred.npy", anchor_oof)
    np.save(e0 / "test_pred.npy", anchor_test)
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--test", str(e0 / "test_pred.npy"), "--skip-parity-for-anchor",
    ]).returncode == 0
    assert run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--is-anchor",
    ]).returncode == 0

    # Case A: Silent scope creep (editing learning_rate & SEED during postprocess) -> MUST FAIL diff_budget_guard AND evaluate!
    e1 = comp_dir / "experiments" / "exp_001_scope_creep"
    e1.mkdir(parents=True, exist_ok=True)
    bad_cand = e1 / "run.py"
    bad_cand.write_text(
        "SEED = 999\n"
        "learning_rate = 0.05\n"
        "def postprocess(p):\n"
        "    return p * 0.999\n",
        encoding="utf-8",
    )
    r_db_bad = run([
        sys.executable, str(SCRIPTS_DIR / "diff_budget_guard.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_scope_creep",
        "--base-file", str(base_script), "--cand-file", str(bad_cand), "--mode", "postprocess",
    ])
    assert r_db_bad.returncode != 0, "Silent seed/hparam edit during postprocess must fail scope guard!"
    db_bad_out = json.loads(r_db_bad.stdout)
    assert any("SILENT_SCOPE_CREEP" in e for e in db_bad_out["errors"])

    # Even if OOF improves cleanly, evaluate.py MUST reject because scope guard FAILED!
    tiny_good_oof = y_true + 0.9985 * noise  # ~0.15% genuine tiny gain across all 5 folds
    np.save(e1 / "oof_pred.npy", tiny_good_oof)
    np.save(e1 / "test_pred.npy", anchor_test)
    np.save(e1 / "parity_val_indices.npy", p_idx)
    np.save(e1 / "parity_val_pred.npy", tiny_good_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_scope_creep",
        "--oof", str(e1 / "oof_pred.npy"), "--test", str(e1 / "test_pred.npy"),
        "--parity-pred", str(e1 / "parity_val_pred.npy"), "--parity-idx", str(e1 / "parity_val_indices.npy"),
    ]).returncode == 0
    r_ev1 = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_scope_creep",
        "--oof", str(e1 / "oof_pred.npy"), "--hypothesis", "Silent seed/hparam scope-creep edit",
    ])
    assert r_ev1.returncode == 0
    ev1 = json.loads(r_ev1.stdout)
    assert ev1["verdict"] == "REJECT" and any("SCOPE_CREEP_FAIL" in m for m in ev1["reject_reasons"])

    # Case B: Clean 110-line single-variable postprocess helper (NO silent seed/hparam edits!) -> MUST NOT be rejected by rigid line count, and tiny +0.0015 micro-gain across 5/5 folds is ACCEPTED as VERIFIED_BEST!
    e2 = comp_dir / "experiments" / "exp_002_micro_gain"
    e2.mkdir(parents=True, exist_ok=True)
    good_cand = e2 / "run.py"
    good_cand.write_text(
        "SEED = 42\n"
        "learning_rate = 0.03\n"
        + "\n".join(f"_helper_const_{i} = {i}" for i in range(105))
        + "\ndef postprocess(p):\n    return 0.9985 * p + 0.0015 * 10.0\n",
        encoding="utf-8",
    )
    r_db_ok = run([
        sys.executable, str(SCRIPTS_DIR / "diff_budget_guard.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_micro_gain",
        "--base-file", str(base_script), "--cand-file", str(good_cand), "--mode", "postprocess",
    ])
    assert r_db_ok.returncode == 0, f"Clean 105-line single-variable helper must NOT be rigidly blocked: {r_db_ok.stdout}"
    np.save(e2 / "oof_pred.npy", tiny_good_oof)
    np.save(e2 / "test_pred.npy", anchor_test)
    np.save(e2 / "parity_val_indices.npy", p_idx)
    np.save(e2 / "parity_val_pred.npy", tiny_good_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_micro_gain",
        "--oof", str(e2 / "oof_pred.npy"), "--test", str(e2 / "test_pred.npy"),
        "--parity-pred", str(e2 / "parity_val_pred.npy"), "--parity-idx", str(e2 / "parity_val_indices.npy"),
    ]).returncode == 0
    r_ev2 = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_micro_gain",
        "--oof", str(e2 / "oof_pred.npy"), "--hypothesis", "Delicate 2-line micro-gain",
    ])
    assert r_ev2.returncode == 0, r_ev2.stderr
    ev2 = json.loads(r_ev2.stdout)
    assert ev2["verdict"] == "VERIFIED_BEST", f"Clean verified micro-gain should be VERIFIED_BEST: {ev2}"
    assert ev2["delicate_regime"]["active"] is True and ev2["delicate_regime"]["passed"] is True

    # Case C: Sudden 0.8% jump in delicate_regime (< 2% normal threshold, >= 0.5% delicate threshold) -> MUST trigger SUSPICIOUS_AUDIT_REQUIRED!
    e3 = comp_dir / "experiments" / "exp_003_big_jump_suspicious"
    e3.mkdir(parents=True, exist_ok=True)
    jump_oof = y_true + 0.990 * noise  # ~0.85% drop in RMSE -> suspicious on an already-strong notebook!
    np.save(e3 / "oof_pred.npy", jump_oof)
    np.save(e3 / "test_pred.npy", anchor_test)
    np.save(e3 / "parity_val_indices.npy", p_idx)
    np.save(e3 / "parity_val_pred.npy", jump_oof[p_idx])
    assert run([
        sys.executable, str(SCRIPTS_DIR / "verify_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_big_jump_suspicious",
        "--oof", str(e3 / "oof_pred.npy"), "--test", str(e3 / "test_pred.npy"),
        "--parity-pred", str(e3 / "parity_val_pred.npy"), "--parity-idx", str(e3 / "parity_val_indices.npy"),
    ]).returncode == 0
    r_ev3 = run([
        sys.executable, str(SCRIPTS_DIR / "evaluate.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_big_jump_suspicious",
        "--oof", str(e3 / "oof_pred.npy"), "--hypothesis", "0.85% jump on strong anchor",
    ])
    assert r_ev3.returncode == 0, r_ev3.stderr
    ev3 = json.loads(r_ev3.stdout)
    assert ev3["verdict"] == "SUSPICIOUS_AUDIT_REQUIRED", f"0.85% jump must trigger red-team audit in delicate_regime: {ev3}"
    print("  -> PASS")


def test_unified_gate_genealogy_memory_and_handoff(tmp_root: pathlib.Path) -> None:
    print("[TEST 17] Unified gate_exp.py, Genealogy, Gentle Mono-Loop Advisory, Shelved Branches & k=5 Handoff...")
    comp_dir = tmp_root / "v3_gate_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "v3-gate-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    rng = np.random.default_rng(701)
    n = 1500
    y_true = rng.normal(10.0, 2.0, size=n)
    folds = np.arange(n) % 5
    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n):
            w.writerow([i, f"{y_true[i]:.6f}", int(folds[i])])
    with (comp_dir / "data" / "sample_submission.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i in range(200):
            w.writerow([i, 0.0])
    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    noise = rng.normal(0.0, 1.0, size=n)
    anchor_oof = y_true + noise
    anchor_test = rng.normal(10.0, 2.0, size=200)
    p_idx = np.arange(50, dtype=np.int64)

    def run_gated(exp_id: str, oof: np.ndarray, action_tag: str, parent: str = "", is_anchor: bool = False):
        ed = comp_dir / "experiments" / exp_id
        ed.mkdir(parents=True, exist_ok=True)
        np.save(ed / "oof_pred.npy", oof)
        np.save(ed / "test_pred.npy", anchor_test)
        np.save(ed / "parity_val_indices.npy", p_idx)
        np.save(ed / "parity_val_pred.npy", oof[p_idx])
        cmd = [
            sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
            "--comp-dir", str(comp_dir), "--exp-id", exp_id,
            "--oof", str(ed / "oof_pred.npy"), "--test", str(ed / "test_pred.npy"),
            "--action-tag", action_tag, "--hypothesis", f"test {exp_id}",
        ]
        if is_anchor:
            cmd.append("--is-anchor")
        else:
            cmd += ["--parity-pred", str(ed / "parity_val_pred.npy"), "--parity-idx", str(ed / "parity_val_indices.npy")]
        if parent:
            cmd += ["--parent-exp", parent]
        r = run(cmd)
        assert r.returncode == 0, f"gate_exp failed for {exp_id}: {r.stdout}\n{r.stderr}"
        return json.loads(r.stdout)

    # Anchor + 5 experiments (triggers k=5 handoff snapshot automatically on the 5th!)
    run_gated("exp_000_anchor", anchor_oof, "anchor", is_anchor=True)
    g1 = run_gated("exp_001_good", y_true + 0.992 * noise, "postprocess", parent="exp_000_anchor")
    assert g1["final_verdict"] == "VERIFIED_BEST"

    # 3 consecutive rejected postprocess attempts (one with worst-fold degradation -> auto-logged to lessons_negative.md!)
    bad_fold_oof = (y_true + 0.992 * noise).copy()
    bad_fold_oof[folds == 0] += 0.35 * noise[folds == 0]
    g2 = run_gated("exp_002_rej_wf", bad_fold_oof, "postprocess", parent="exp_001_good")
    assert g2["final_verdict"] == "REJECT"
    g3 = run_gated("exp_003_rej_2", y_true + 1.01 * noise, "postprocess", parent="exp_001_good")
    assert g3["final_verdict"] == "REJECT"
    g4 = run_gated("exp_004_rej_3", y_true + 1.02 * noise, "postprocess", parent="exp_001_good")
    assert g4["final_verdict"] == "REJECT"
    assert g4.get("mono_loop_advisory"), f"Expected gentle mono_loop_advisory after 3 consecutive rejected postprocess runs: {g4}"

    # Shelve a branch + add manual negative lesson
    r_sh = run([
        sys.executable, str(SCRIPTS_DIR / "handoff_snapshot.py"),
        "--comp-dir", str(comp_dir), "--shelve", "--exp-id", "exp_001_good", "--reason", "备选轻量后处理分支",
    ])
    assert r_sh.returncode == 0, r_sh.stderr
    r_neg = run([
        sys.executable, str(SCRIPTS_DIR / "handoff_snapshot.py"),
        "--comp-dir", str(comp_dir), "--add-negative", "硬截断尾部概率会导致单折退化",
    ])
    assert r_neg.returncode == 0

    # 5th experiment via gate_exp.py -> MUST auto-refresh state/handoff_snapshot.md (and NOT hard-block despite mono_loop_advisory!)
    g5 = run_gated("exp_005_ensemble", y_true + 0.985 * noise, "ensemble", parent="exp_001_good")
    assert g5["final_verdict"] == "VERIFIED_BEST"
    assert g5.get("handoff_snapshot_refreshed") is True
    handoff_p = comp_dir / "state" / "handoff_snapshot.md"
    assert handoff_p.exists() and "备选轻量后处理分支" in handoff_p.read_text(encoding="utf-8")

    # Verify dispatch_codex.sh --dry-run injects scoped memory pack + lessons_negative.md
    spec_p = comp_dir / "tasks" / "spec_006.md"
    spec_p.write_text("# Next experiment spec\n", encoding="utf-8")
    r_disp = run([
        "bash", str(SCRIPTS_DIR / "dispatch_codex.sh"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_006_next",
        "--task-spec", str(spec_p), "--parent-exp", "exp_001_good", "--dry-run",
    ])
    assert r_disp.returncode == 0, r_disp.stderr
    disp_out = json.loads(r_disp.stdout)
    assert disp_out["scoped_memory_injected"] is True
    prompt_txt = pathlib.Path(disp_out["prompt_file"]).read_text(encoding="utf-8")
    assert "exp_002_rej_wf" in prompt_txt and "硬截断尾部概率会导致单折退化" in prompt_txt
    print("  -> PASS")


def test_optional_domain_slices_and_watch_slices(tmp_root: pathlib.Path) -> None:
    print("[TEST 18] Optional Domain-Slice Non-Degradation & Qualitative watch_slices...")
    comp_dir = tmp_root / "domain_slice_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "domain-slice-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    cfg_p = comp_dir / "competition_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["slice_cols"] = ["season"]
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    rng = np.random.default_rng(802)
    n = 1500
    y_true = rng.normal(10.0, 2.0, size=n)
    folds = np.arange(n) % 5
    seasons = np.array(["spring", "summer", "winter"])[np.arange(n) % 3]
    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold", "season"])
        for i in range(n):
            w.writerow([i, f"{y_true[i]:.6f}", int(folds[i]), seasons[i]])
    with (comp_dir / "data" / "sample_submission.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i in range(200):
            w.writerow([i, 0.0])
    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    noise = rng.normal(0.0, 1.0, size=n)
    anchor_oof = y_true + noise
    anchor_test = rng.normal(10.0, 2.0, size=200)
    p_idx = np.arange(50, dtype=np.int64)

    def eval_exp(eid: str, oof: np.ndarray, is_anchor: bool = False):
        ed = comp_dir / "experiments" / eid
        ed.mkdir(parents=True, exist_ok=True)
        np.save(ed / "oof_pred.npy", oof)
        np.save(ed / "test_pred.npy", anchor_test)
        np.save(ed / "parity_val_indices.npy", p_idx)
        np.save(ed / "parity_val_pred.npy", oof[p_idx])
        cmd = [
            sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
            "--comp-dir", str(comp_dir), "--exp-id", eid,
            "--oof", str(ed / "oof_pred.npy"), "--test", str(ed / "test_pred.npy"),
            "--action-tag", "postprocess", "--hypothesis", eid,
        ]
        if is_anchor:
            cmd.append("--is-anchor")
        else:
            cmd += ["--parity-pred", str(ed / "parity_val_pred.npy"), "--parity-idx", str(ed / "parity_val_indices.npy")]
        r = run(cmd)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)["steps"]["evaluate"]["output"]

    eval_exp("exp_000_anchor", anchor_oof, is_anchor=True)

    # Case A: Candidate improves summer & winter strongly, but severely degrades season=spring (>1.5%) -> DOMAIN_SLICE_DEGRADATION!
    bad_spring = anchor_oof.copy()
    bad_spring[seasons != "spring"] = y_true[seasons != "spring"] + 0.90 * noise[seasons != "spring"]
    bad_spring[seasons == "spring"] = y_true[seasons == "spring"] + 1.08 * noise[seasons == "spring"]
    ev_bad = eval_exp("exp_001_bad_spring", bad_spring)
    assert ev_bad["verdict"] == "REJECT"
    assert any("DOMAIN_SLICE_DEGRADATION" in r for r in ev_bad["reject_reasons"]), f"Expected DOMAIN_SLICE_DEGRADATION: {ev_bad}"

    # Case B: Log 4 historical LB probes where public_lb tracks season=spring perfectly -> watch_slices MUST detect season=spring!
    anchors_p = comp_dir / "registry" / "lb_anchors.jsonl"
    probe_scales = [
        ("probe_1", 1.00, 0.95, 1.00),
        ("probe_2", 0.96, 1.00, 0.96),
        ("probe_3", 0.92, 0.90, 0.92),
        ("probe_4", 0.88, 1.05, 0.88),
    ]
    for pid, sp_s, su_s, lb_val in probe_scales:
        poof = anchor_oof.copy()
        poof[seasons == "spring"] = y_true[seasons == "spring"] + sp_s * noise[seasons == "spring"]
        poof[seasons == "summer"] = y_true[seasons == "summer"] + su_s * noise[seasons == "summer"]
        ed = comp_dir / "experiments" / pid
        ed.mkdir(parents=True, exist_ok=True)
        np.save(ed / "oof_pred.npy", poof)
        np.save(ed / "test_pred.npy", anchor_test)
        # Write minimal eval_report with fold_scores and domain_slice_scores via evaluate
        np.save(ed / "parity_val_indices.npy", p_idx)
        np.save(ed / "parity_val_pred.npy", poof[p_idx])
        eval_exp(pid, poof)
        ev_p = json.loads((ed / "eval_report.json").read_text(encoding="utf-8"))
        rec = {
            "timestamp_utc": "2026-12-23T00:00:00+00:00",
            "exp_id": pid,
            "local_cv": ev_p["overall_cv"],
            "public_lb": lb_val,
            "status": "SCORED",
        }
        with anchors_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    r_cal = run([sys.executable, str(SCRIPTS_DIR / "lb_ruler.py"), "--comp-dir", str(comp_dir), "--calibrate"])
    assert r_cal.returncode == 0, r_cal.stderr
    ruler = json.loads(r_cal.stdout)
    assert ruler["status"] == "CALIBRATED"
    assert "season=spring" in (ruler.get("watch_slices") or []), f"Expected season=spring in watch_slices: {ruler}"

    # Candidate that slightly degrades watch_slice season=spring (+0.8% RMSE vs best_oof_cur, below 1.5% general cap) while improving summer/winter -> WATCH_SLICE_DEGRADATION!
    state = json.loads((comp_dir / "state" / "loop_state.json").read_text(encoding="utf-8"))
    best_oof_cur = np.load(state["best_oof_path"])
    ws_bad = best_oof_cur.copy()
    ws_bad[seasons != "spring"] = y_true[seasons != "spring"] + 0.70 * noise[seasons != "spring"]
    ws_bad[seasons == "spring"] = y_true[seasons == "spring"] + 1.008 * (best_oof_cur[seasons == "spring"] - y_true[seasons == "spring"])
    ev_ws = eval_exp("exp_002_watch_slice_drop", ws_bad)
    assert ev_ws["verdict"] == "REJECT"
    assert any("WATCH_SLICE_DEGRADATION" in r for r in ev_ws["reject_reasons"]), f"Expected WATCH_SLICE_DEGRADATION: {ev_ws}"

    r_rep = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r_rep.returncode == 0, r_rep.stderr
    assert "重点业务切片" in r_rep.stdout and "特定业务切片明显掉分" in r_rep.stdout
    print("  -> PASS")


def test_data_inventory_and_pre_exec_leakage(tmp_root: pathlib.Path) -> None:
    print("[TEST 19] Phase-0 data_inventory.py & pre_exec_leakage Audit Mode...")
    comp_dir = tmp_root / "inv_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "inv-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    data_dir = comp_dir / "data"
    (data_dir / "train.csv").write_text("id,f1,target\n0,1.0,2.0\n", encoding="utf-8")
    (data_dir / "test.csv").write_text("id,f1\n0,1.1\n", encoding="utf-8")
    (data_dir / "sample_submission.csv").write_text("id,target\n0,0.0\n", encoding="utf-8")
    (data_dir / "store_metadata.csv").write_text("store_id,region,size\n1,north,100\n", encoding="utf-8")
    (data_dir / "extra_lookup.parquet").write_bytes(b"PAR1dummy")
    (data_dir / "images").mkdir(exist_ok=True)
    (data_dir / "images" / "a.png").write_bytes(b"png")

    r_inv = run([sys.executable, str(SCRIPTS_DIR / "data_inventory.py"), "--comp-dir", str(comp_dir)])
    assert r_inv.returncode == 0, r_inv.stderr
    inv = json.loads(r_inv.stdout)
    assert inv["has_auxiliary_assets"] is True
    aux_names = {a["file"] for a in inv["auxiliary_files"]}
    assert "store_metadata.csv" in aux_names and "extra_lookup.parquet" in aux_names
    meta_entry = [a for a in inv["auxiliary_files"] if a["file"] == "store_metadata.csv"][0]
    assert meta_entry["columns_preview"] == ["store_id", "region", "size"]
    assert inv["subdirectories"].get("images") == 1

    # Test audit_codex.sh --mode pre_exec_leakage --dry-run
    train_py = comp_dir / "experiments" / "exp_pipe" / "train.py"
    train_py.parent.mkdir(parents=True, exist_ok=True)
    train_py.write_text("import numpy as np\n# dummy training pipeline\n", encoding="utf-8")
    out_aud = train_py.parent / "pre_leak.json"
    r_aud = run([
        "bash", str(SCRIPTS_DIR / "audit_codex.sh"),
        "--mode", "pre_exec_leakage", "--comp-dir", str(comp_dir),
        "--exp-id", "exp_pipe", "--script-path", str(train_py),
        "--out", str(out_aud), "--dry-run",
    ])
    assert r_aud.returncode == 0, r_aud.stderr
    aud_obj = json.loads(out_aud.read_text(encoding="utf-8"))
    assert aud_obj["audit_mode"] == "pre_exec_leakage" and aud_obj["verdict"] == "AUDIT_PASS"

    # Verify extract_codex_json.py handles pre_exec_leakage & enforces high_severity > 0 -> AUDIT_FAIL
    raw_txt = tmp_root / "raw_pre_leak.txt"
    raw_txt.write_text(
        "<think>Found scaler fit before split!</think>\n"
        "```json\n"
        '{"exp_id": "exp_pipe", "audit_mode": "pre_exec_leakage", "verdict": "AUDIT_PASS", "high_severity_count": 1, "medium_severity_count": 0, "findings": [], "falsification_tests_proposed_or_run": [], "summary": "leak"}\n'
        "```\n",
        encoding="utf-8",
    )
    ext_out = tmp_root / "ext_pre_leak.json"
    r_ext = run([
        sys.executable, str(SCRIPTS_DIR / "extract_codex_json.py"),
        "--raw", str(raw_txt), "--out", str(ext_out), "--mode", "pre_exec_leakage",
    ])
    assert r_ext.returncode == 0, r_ext.stderr
    ext_obj = json.loads(ext_out.read_text(encoding="utf-8"))
    assert ext_obj["verdict"] == "AUDIT_FAIL", f"Expected high_severity > 0 downgrade to AUDIT_FAIL: {ext_obj}"
    print("  -> PASS")


def test_3x_to_x_arena_tournament_and_multi_finalist_graduation(tmp_root: pathlib.Path) -> None:
    print("[TEST 20] 3x-to-x Arena Tournament (Pool Check, Anti-Clone, Diversity Tie-Break & Multi-Finalist Graduation)...")
    comp_dir = tmp_root / "arena_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "arena-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
        "--target-candidates", "2",
    ]).returncode == 0

    rng = np.random.default_rng(909)
    n = 6000  # enables 10% Lockbox!
    y_true = rng.normal(10.0, 2.0, size=n)
    folds = np.arange(n) % 5
    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n):
            w.writerow([i, f"{y_true[i]:.6f}", int(folds[i])])
    with (comp_dir / "data" / "sample_submission.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i in range(300):
            w.writerow([i, 0.0])
    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    noise1 = rng.normal(0.0, 1.0, size=n)
    noise2 = rng.normal(0.0, 1.0, size=n)  # orthogonal residual source for diverse ensemble contender
    anchor_oof = y_true + noise1
    anchor_test = rng.normal(10.0, 2.0, size=300)
    p_idx = np.arange(80, dtype=np.int64)

    def register(eid: str, oof: np.ndarray, action_tag: str, is_anchor: bool = False):
        ed = comp_dir / "experiments" / eid
        ed.mkdir(parents=True, exist_ok=True)
        np.save(ed / "oof_pred.npy", oof)
        np.save(ed / "test_pred.npy", anchor_test)
        np.save(ed / "parity_val_indices.npy", p_idx)
        np.save(ed / "parity_val_pred.npy", oof[p_idx])
        cmd = [
            sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
            "--comp-dir", str(comp_dir), "--exp-id", eid,
            "--oof", str(ed / "oof_pred.npy"), "--test", str(ed / "test_pred.npy"),
            "--action-tag", action_tag, "--hypothesis", eid,
        ]
        if is_anchor:
            cmd.append("--is-anchor")
        else:
            cmd += ["--parity-pred", str(ed / "parity_val_pred.npy"), "--parity-idx", str(ed / "parity_val_indices.npy")]
        r = run(cmd)
        assert r.returncode == 0, f"gate_exp failed for {eid}: {r.stdout}\n{r.stderr}"

    register("exp_000_anchor", anchor_oof, "anchor", is_anchor=True)

    # First 3 challengers + 1 exact duplicate clone -> pool has only 3 valid (< 3*2 = 6)!
    # Realistic <2% gains (avoiding suspicious-jump flag) with c2 vs c3 tied in RMSE (~0.990) while c3 is much more diverse!
    oof_c1 = y_true + 0.982 * noise1  # #1 clear champion (postprocess, ~1.8% gain)
    oof_c2 = y_true + 0.986 * noise1  # #2a same family as c1 (corr = 1.0000 with c1)
    oof_c3 = y_true + 0.960 * noise1 + 0.225 * noise2  # #2b diverse ensemble (~same RMSE ~0.986 as c2, z>4 vs anchor, lower corr ~0.9949 with c1!)
    register("exp_001_pp_champ", oof_c1, "postprocess")
    register("exp_002_pp_similar", oof_c2, "postprocess")
    register("exp_003_ens_diverse", oof_c3, "ensemble")
    register("exp_dup_clone", oof_c1.copy(), "postprocess")  # exact clone of c1 -> must NOT count toward 6!

    r_insuff = run([sys.executable, str(SCRIPTS_DIR / "arena_select.py"), "--comp-dir", str(comp_dir), "--target-x", "2"])
    assert r_insuff.returncode != 0
    ar_insuff = json.loads(r_insuff.stdout)
    assert ar_insuff["status"] == "POOL_INSUFFICIENT"
    assert ar_insuff["n_valid_challengers"] == 3 and ar_insuff["shortfall"] == 3
    assert any(x["exp_id"] == "exp_dup_clone" and "DUPLICATE_CLONE" in x["reason"] for x in ar_insuff["invalid_or_clone_contenders"])

    # Incubate 3 more distinct challengers to reach 6 valid contenders (>= 3*2)!
    bad_fold = (y_true + 0.990 * noise1).copy()
    bad_fold[folds == 0] = y_true[folds == 0] + 1.06 * noise1[folds == 0]  # degrades Fold 0 -> ELIMINATED
    oof_c5 = y_true + 0.993 * noise1  # beats anchor cleanly, weaker than c1/c2/c3
    oof_c6 = y_true + 1.03 * noise1  # worse than anchor -> ELIMINATED
    register("exp_004_bad_fold", bad_fold, "surgical")
    register("exp_005_calib", oof_c5, "calibration")
    register("exp_006_no_gain", oof_c6, "feature")

    r_arena = run([sys.executable, str(SCRIPTS_DIR / "arena_select.py"), "--comp-dir", str(comp_dir), "--target-x", "2"])
    assert r_arena.returncode == 0, f"Arena should pass with 6 valid challengers: {r_arena.stdout}\n{r_arena.stderr}"
    ar = json.loads(r_arena.stdout)
    assert ar["status"] == "ARENA_PASS" and ar["passed"] is True
    assert ar["n_valid_challengers"] == 6 and ar["n_qualified"] == 4
    assert ar["selected_exp_ids"][0] == "exp_001_pp_champ", f"Expected c1 as #1 Champion: {ar['selected_exp_ids']}"
    assert ar["selected_exp_ids"][1] == "exp_003_ens_diverse", (
        f"Expected diverse ensemble c3 to win Slot #2 tie-break over near-clone c2: {ar['selected_finalists']}"
    )
    elim_ids = {e["exp_id"] for e in ar["eliminated_contenders"]}
    assert "exp_004_bad_fold" in elim_ids and "exp_006_no_gain" in elim_ids

    # Check multi-finalist graduation: MUST fail if only #1 has final_audit.json!
    for eid in ("exp_001_pp_champ",):
        (comp_dir / "experiments" / eid / "final_audit.json").write_text(json.dumps({
            "exp_id": eid, "audit_mode": "final_graduation", "verdict": "AUDIT_PASS",
            "high_severity_count": 0, "medium_severity_count": 0, "findings": [],
            "falsification_tests_proposed_or_run": ["ok"], "summary": "clean",
        }), encoding="utf-8")
    r_g_fail = run([
        sys.executable, str(SCRIPTS_DIR / "check_graduation.py"),
        "--comp-dir", str(comp_dir), "--single-step", "--open-lockbox",
    ])
    assert r_g_fail.returncode != 0
    gf = json.loads(r_g_fail.stdout)
    assert "final_redteam_audit_passed" in gf["missing_checks"], f"Missing 2nd finalist audit must block graduation: {gf}"

    # Now audit 2nd finalist too -> single-shot Lockbox opens ONCE, validates BOTH finalists, and reaches GRADUATION_PASS!
    (comp_dir / "experiments" / "exp_003_ens_diverse" / "final_audit.json").write_text(json.dumps({
        "exp_id": "exp_003_ens_diverse", "audit_mode": "final_graduation", "verdict": "AUDIT_PASS",
        "high_severity_count": 0, "medium_severity_count": 0, "findings": [],
        "falsification_tests_proposed_or_run": ["ok"], "summary": "clean",
    }), encoding="utf-8")
    r_g_pass = run([
        sys.executable, str(SCRIPTS_DIR / "check_graduation.py"),
        "--comp-dir", str(comp_dir), "--single-step", "--open-lockbox",
    ])
    assert r_g_pass.returncode == 0, f"Multi-finalist graduation should pass: {r_g_pass.stdout}\n{r_g_pass.stderr}"
    gp = json.loads(r_g_pass.stdout)
    assert gp["graduation_status"] == "GRADUATION_PASS"
    lb_per_fin = gp["checks"]["lockbox_and_cv_lb_aligned"]["details"]["opened_now"]["per_finalist"]
    assert lb_per_fin["exp_001_pp_champ"]["passed"] is True and lb_per_fin["exp_003_ens_diverse"]["passed"] is True

    # Plain-Chinese approval report must display Arena section + BOTH finalists' submit commands!
    r_rep = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r_rep.returncode == 0, r_rep.stderr
    assert "擂台赛淘汰与择优结果（至少 3x 选 x）" in r_rep.stdout
    assert "等你拍板即可提交（擂台优胜多候选）" in r_rep.stdout
    assert "exp_001_pp_champ" in r_rep.stdout and "exp_003_ens_diverse" in r_rep.stdout
    print("  -> PASS")


def test_overnight_submission_lease_and_anti_bypass(tmp_root: pathlib.Path) -> None:
    print("[TEST 21] Overnight Commit+Scoring Submission Lease (Zero-Click Quota, Anti-Replay & Auto-Relock)...")
    comp_dir = tmp_root / "lease_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "lease-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "code_notebook",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    guard = [sys.executable, str(HOOKS_DIR / "pre_tool_guard.py")]
    post_hook = [sys.executable, str(HOOKS_DIR / "post_tool_lease_settle.py")]
    call_counter = [0]

    def ask_guard(cmd: str, user_input: str = "", conv_id: str = "conv-sleep-1", call_id: str | None = None, extra_env: dict | None = None) -> tuple[dict, str]:
        call_counter[0] += 1
        cid = call_id or f"call_{call_counter[0]}"
        payload = {
            "conversationId": conv_id,
            "lastUserInput": user_input,
            "toolCall": {"id": cid, "name": "run_command", "args": {"CommandLine": cmd}},
            "cwd": str(comp_dir),
            "workspacePaths": [str(comp_dir)],
        }
        env = {"AGY2CDX_NO_LIVE_KAGGLE": "1"}
        if extra_env:
            env.update(extra_env)
        r = run(guard, stdin_text=json.dumps(payload), env=env)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout), cid

    def settle_post(cmd: str, call_id: str, error: str = "") -> None:
        payload = {
            "toolCall": {"id": call_id, "name": "run_command", "args": {"CommandLine": cmd}},
            "error": error,
            "cwd": str(comp_dir),
            "workspacePaths": [str(comp_dir)],
        }
        r = run(post_hook, stdin_text=json.dumps(payload))
        assert r.returncode == 0, r.stderr

    # 1. Negation / questions / normal prompts MUST stay force_ask!
    for non_grant in (
        "",
        "继续优化本地 CV，未经允许严禁提交",
        "请问 Kaggle 每天可以提交几次？",
        "帮我看看上次提交的日志为什么报错",
        "别提交，先本地跑完验证",
    ):
        assert ask_guard("kaggle kernels push -p ./submission_kernel", non_grant)[0]["decision"] == "force_ask", non_grant
        assert ask_guard("kaggle competitions submit -c lease-comp -k u/k -f submission.csv -m x", non_grant)[0]["decision"] == "force_ask", non_grant

    # 2. Direct write_file tampering on submit_lease.json or submit_lease_prompts.json MUST be denied!
    for bad_p in (comp_dir / "state" / "submit_lease.json", comp_dir / "state" / "submit_lease_prompts.json"):
        r_tamper = run(guard, stdin_text=json.dumps({
            "toolCall": {"id": "t2", "name": "write_file", "args": {"Path": str(bad_p)}},
            "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
        }))
        assert json.loads(r_tamper.stdout)["decision"] == "deny"

    # 3. Verify expiry aligns strictly to nearest upcoming Beijing 08:00 (UTC 00:00, Kaggle daily reset)!
    import datetime as _dt
    import submit_lease as _sl
    bj = _dt.timezone(_dt.timedelta(hours=8))
    t_02 = _dt.datetime(2026, 12, 23, 2, 0, 0, tzinfo=bj)
    e_02 = _sl.next_beijing_8am(t_02.astimezone(_dt.timezone.utc))
    assert e_02 == _dt.datetime(2026, 12, 23, 8, 0, 0, tzinfo=bj) and (e_02 - t_02).total_seconds() == 6 * 3600
    t_22 = _dt.datetime(2026, 12, 22, 22, 0, 0, tzinfo=bj)
    e_22 = _sl.next_beijing_8am(t_22.astimezone(_dt.timezone.utc))
    assert e_22 == _dt.datetime(2026, 12, 23, 8, 0, 0, tzinfo=bj) and (e_22 - t_22).total_seconds() == 10 * 3600
    t_08 = _dt.datetime(2026, 12, 23, 8, 0, 0, tzinfo=bj)
    e_08 = _sl.next_beijing_8am(t_08.astimezone(_dt.timezone.utc))
    assert e_08 == _dt.datetime(2026, 12, 24, 8, 0, 0, tzinfo=bj) and (e_08 - t_08).total_seconds() == 24 * 3600
    t_14 = _dt.datetime(2026, 12, 23, 14, 30, 0, tzinfo=bj)
    e_14 = _sl.next_beijing_8am(t_14.astimezone(_dt.timezone.utc))
    assert e_14 == _dt.datetime(2026, 12, 24, 8, 0, 0, tzinfo=bj) and (e_14 - t_14).total_seconds() == 17.5 * 3600

    # 4. Commit-only finished-only accounting ("给你 2 次 commit 机会，失败了可以修改再推，成功 finish 才算 1 次，先不要提交 scoring")
    commit_prompt = "给你 2 次 commit 机会，失败了可以修改后再推，成功 finish 才算 1 次，先不要提交 scoring"
    cmd_cw = f"bash {SCRIPTS_DIR}/submit_kaggle.sh --comp-dir {comp_dir} --exp-id exp1 --message try --commit-only --wait"
    # Failed commit attempt #1 & #2 -> ZERO commit quota consumed!
    for fail_i in range(2):
        d_f, cid_f = ask_guard(cmd_cw, commit_prompt)
        assert d_f["decision"] == "allow", f"Failed retry #{fail_i+1} must be allowed: {d_f}"
        settle_post(cmd_cw, cid_f, error="exit status 3")
        ls = json.loads((comp_dir / "state" / "submit_lease.json").read_text(encoding="utf-8"))
        assert ls["commits_finished"] == 0 and ls["max_commits"] == 2 and ls["commit_attempts"] == fail_i + 1
    # Scoring MUST remain force_ask under commit-only grant!
    assert ask_guard("kaggle competitions submit -c lease-comp -k u/k -f submission.csv -m x", commit_prompt)[0]["decision"] == "force_ask"
    # Attempt #3 succeeds (COMPLETE -> exit 0) -> commits_finished becomes 1/2!
    d_ok1, cid_ok1 = ask_guard(cmd_cw, commit_prompt)
    assert d_ok1["decision"] == "allow"
    settle_post(cmd_cw, cid_ok1, error="")
    assert json.loads((comp_dir / "state" / "submit_lease.json").read_text(encoding="utf-8"))["commits_finished"] == 1
    # Attempt #4 fails -> still 1/2!
    d_f3, cid_f3 = ask_guard(cmd_cw, commit_prompt)
    assert d_f3["decision"] == "allow"
    settle_post(cmd_cw, cid_f3, error="exit status 3")
    assert json.loads((comp_dir / "state" / "submit_lease.json").read_text(encoding="utf-8"))["commits_finished"] == 1
    # Attempt #5 succeeds (COMPLETE) -> commits_finished == 2/2 -> EXHAUSTED!
    d_ok2, cid_ok2 = ask_guard(cmd_cw, commit_prompt)
    assert d_ok2["decision"] == "allow"
    settle_post(cmd_cw, cid_ok2, error="")
    ls_done = json.loads((comp_dir / "state" / "submit_lease.json").read_text(encoding="utf-8"))
    assert ls_done["commits_finished"] == 2 and ls_done["status"] == "EXHAUSTED"
    # Attempt #6 after 2 finished commits -> MUST snap back to force_ask!
    assert ask_guard(cmd_cw, commit_prompt)[0]["decision"] == "force_ask"

    # 5. Async raw `kaggle kernels push` + submit_lease.py --check-kaggle-status (fake kaggle CLI in PATH)
    kdir = comp_dir / "submission_kernel"
    kdir.mkdir(exist_ok=True)
    (kdir / "kernel-metadata.json").write_text(json.dumps({"id": "user/demo-kernel"}), encoding="utf-8")
    (kdir / "run.py").write_text("print('ok')\n", encoding="utf-8")
    assert run([
        sys.executable, str(SCRIPTS_DIR / "submit_lease.py"),
        "--comp-dir", str(comp_dir), "--grant", "--commit-only", "--max-commits", "1",
    ]).returncode == 0
    fake_bin = tmp_root / "fake_kaggle_bin"
    fake_bin.mkdir(exist_ok=True)
    fake_kaggle = fake_bin / "kaggle"
    # First async push -> Kaggle kernel finishes ERROR -> 0 consumed!
    d_ap1, cid_ap1 = ask_guard(f"kaggle kernels push -p {kdir}", "")
    assert d_ap1["decision"] == "allow"
    settle_post(f"kaggle kernels push -p {kdir}", cid_ap1, error="")
    fake_kaggle.write_text('#!/usr/bin/env bash\necho \'user/demo-kernel has status "error"\'\n', encoding="utf-8")
    fake_kaggle.chmod(0o755)
    r_chk_err = run(
        [sys.executable, str(SCRIPTS_DIR / "submit_lease.py"), "--comp-dir", str(comp_dir), "--check-kaggle-status", "--kernel-slug", "user/demo-kernel"],
        env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
    )
    assert r_chk_err.returncode == 0
    chk_err = json.loads(r_chk_err.stdout)
    assert chk_err["settled_outcome"] == "FAILED_NOT_CONSUMED" and chk_err["lease"]["commits_finished"] == 0
    # Second async push after fix -> Kaggle kernel finishes COMPLETE -> 1/1 consumed -> EXHAUSTED!
    d_ap2, cid_ap2 = ask_guard(f"kaggle kernels push -p {kdir}", "")
    assert d_ap2["decision"] == "allow"
    settle_post(f"kaggle kernels push -p {kdir}", cid_ap2, error="")
    fake_kaggle.write_text('#!/usr/bin/env bash\necho \'user/demo-kernel has status "complete"\'\n', encoding="utf-8")
    r_chk_ok = run(
        [sys.executable, str(SCRIPTS_DIR / "submit_lease.py"), "--comp-dir", str(comp_dir), "--check-kaggle-status", "--kernel-slug", "user/demo-kernel"],
        env={"PATH": f"{fake_bin}:{os.environ.get('PATH', '')}"},
    )
    assert r_chk_ok.returncode == 0
    chk_ok = json.loads(r_chk_ok.stdout)
    assert chk_ok["settled_outcome"] == "COMPLETE" and chk_ok["lease"]["commits_finished"] == 1 and chk_ok["lease"]["status"] == "EXHAUSTED"
    assert ask_guard(f"kaggle kernels push -p {kdir}", "")[0]["decision"] == "force_ask"

    # 6. Overnight commit + scoring lease (2 scoring submits): failed --wait-and-score refunds 100%, 2 successes exhaust & lock!
    sleep_prompt = "我准备去睡觉了，今晚给你 2 次提交额度，允许 commit 和 commit 成功后自动提交 scoring，跳过确认"
    cmd_ws = f"bash {SCRIPTS_DIR}/submit_kaggle.sh --comp-dir {comp_dir} --exp-id exp1 --message m --wait-and-score"
    # Dataset upload does NOT consume commit or scoring quota!
    d_up, cid_up = ask_guard("kaggle datasets version -p ./weights -m v2", sleep_prompt)
    assert d_up["decision"] == "allow"
    settle_post("kaggle datasets version -p ./weights -m v2", cid_up, error="")
    lease_1 = json.loads((comp_dir / "state" / "submit_lease.json").read_text(encoding="utf-8"))
    assert lease_1["submits_finished"] == 0 and lease_1["commits_finished"] == 0 and lease_1["max_submits"] == 2
    assert lease_1["expiry_policy"] == "next_beijing_08_00"
    assert "T08:00:00+08:00" in lease_1["expires_at_beijing"] and "T00:00:00+00:00" in lease_1["expires_at_utc"]

    # Failed --wait-and-score (kernel errored before scoring!) -> 0 scoring consumed!
    d_ws_fail, cid_ws_fail = ask_guard(cmd_ws, sleep_prompt)
    assert d_ws_fail["decision"] == "allow"
    settle_post(cmd_ws, cid_ws_fail, error="exit status 3")
    assert json.loads((comp_dir / "state" / "submit_lease.json").read_text(encoding="utf-8"))["submits_finished"] == 0

    # Scoring #1 succeeds -> 1/2
    d_s1, cid_s1 = ask_guard("kaggle competitions submit -c lease-comp -k u/k -f submission.csv -m run1", sleep_prompt)
    assert d_s1["decision"] == "allow"
    settle_post("kaggle competitions submit -c lease-comp -k u/k -f submission.csv -m run1", cid_s1, error="")
    assert json.loads((comp_dir / "state" / "submit_lease.json").read_text(encoding="utf-8"))["submits_finished"] == 1

    # Scoring #2 (--wait-and-score succeeds) -> 2/2
    d_s2, cid_s2 = ask_guard(cmd_ws, sleep_prompt)
    assert d_s2["decision"] == "allow"
    settle_post(cmd_ws, cid_s2, error="")
    assert json.loads((comp_dir / "state" / "submit_lease.json").read_text(encoding="utf-8"))["submits_finished"] == 2

    # Scoring #3 under SAME sleep_prompt -> MUST snap back to force_ask (anti-replay + quota cap)!
    assert ask_guard("kaggle competitions submit -c lease-comp -k u/k -f submission.csv -m run3", sleep_prompt)[0]["decision"] == "force_ask"
    assert ask_guard(f"python3 {SCRIPTS_DIR}/submit_lease.py --comp-dir {comp_dir} --grant --max-submits 5", sleep_prompt)[0]["decision"] == "force_ask"

    # 7. Revoke lease -> immediately snaps BOTH commit & scoring back to force_ask!
    assert run([sys.executable, str(SCRIPTS_DIR / "submit_lease.py"), "--comp-dir", str(comp_dir), "--revoke"]).returncode == 0
    assert ask_guard("kaggle kernels push -p ./submission_kernel", "")[0]["decision"] == "force_ask"
    assert ask_guard("kaggle competitions submit -c lease-comp -k u/k -f submission.csv -m x", "")[0]["decision"] == "force_ask"

    # 8. Verify submit_kaggle.sh --wait-and-score / --commit-only --wait dry-runs
    r_dry_ws = run([
        "bash", str(SCRIPTS_DIR / "submit_kaggle.sh"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp1", "--message", "overnight",
        "--wait-and-score", "--dry-run", "--force-ungraduated",
    ])
    assert r_dry_ws.returncode == 0 and "poll 'user/demo-kernel' until COMPLETE" in r_dry_ws.stdout, r_dry_ws.stdout + r_dry_ws.stderr
    r_dry_cw = run([
        "bash", str(SCRIPTS_DIR / "submit_kaggle.sh"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp1", "--message", "overnight",
        "--commit-only", "--wait", "--dry-run", "--force-ungraduated",
    ])
    assert r_dry_cw.returncode == 0 and "0 quota consumed" in r_dry_cw.stdout, r_dry_cw.stdout + r_dry_cw.stderr
    print("  -> PASS")


def test_full_pipeline_fixed_seed_ab(tmp_root: pathlib.Path) -> None:
    print("[TEST 22] Full-Pipeline Fixed-Seed A/B Verification (Live E2E Run, Parity Drift Block & Honest Skip)...")
    comp_dir = tmp_root / "fixed_ab_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "fixed-ab-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    rng = np.random.default_rng(2026)
    n = 1500
    y_true = rng.normal(10.0, 2.0, size=n)
    folds = np.arange(n) % 5
    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n):
            w.writerow([i, f"{y_true[i]:.6f}", int(folds[i])])
    with (comp_dir / "data" / "sample_submission.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i in range(200):
            w.writerow([i, 0.0])
    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    # Save shared raw inputs so live E2E commands deterministically reproduce from AGY2CDX_FIXED_SEED
    noise = rng.normal(0.0, 1.0, size=n)
    test_base = rng.normal(10.0, 2.0, size=200)
    np.save(comp_dir / "data" / "y_true.npy", y_true)
    np.save(comp_dir / "data" / "noise.npy", noise)
    np.save(comp_dir / "data" / "test_base.npy", test_base)

    # Register anchor + candidate exp_001_good + exp_002_drift via gate_exp
    p_idx = np.arange(50, dtype=np.int64)
    for eid, scale, is_anc in (
        ("exp_000_anchor", 1.000, True),
        ("exp_001_good", 0.988, False),
        ("exp_002_drift", 0.990, False),
    ):
        ed = comp_dir / "experiments" / eid
        ed.mkdir(parents=True, exist_ok=True)
        oof = y_true + scale * noise
        np.save(ed / "oof_pred.npy", oof)
        np.save(ed / "test_pred.npy", test_base)
        np.save(ed / "parity_val_indices.npy", p_idx)
        np.save(ed / "parity_val_pred.npy", oof[p_idx])
        cmd = [
            sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
            "--comp-dir", str(comp_dir), "--exp-id", eid,
            "--oof", str(ed / "oof_pred.npy"), "--test", str(ed / "test_pred.npy"),
            "--action-tag", "postprocess", "--hypothesis", eid,
        ]
        if is_anc:
            cmd.append("--is-anchor")
        else:
            cmd += ["--parity-pred", str(ed / "parity_val_pred.npy"), "--parity-idx", str(ed / "parity_val_indices.npy")]
        assert run(cmd).returncode == 0

    # Write a real E2E runner script that reads AGY2CDX_FIXED_SEED & PYTHONHASHSEED
    e2e_runner = comp_dir / "run_e2e.py"
    e2e_runner.write_text(
        "import os, pathlib, sys, numpy as np\n"
        "scale = float(sys.argv[1]); out_oof = sys.argv[2]; out_test = sys.argv[3]\n"
        "seed = int(os.environ['AGY2CDX_FIXED_SEED'])\n"
        "assert os.environ['PYTHONHASHSEED'] == str(seed)\n"
        "d = pathlib.Path('data')\n"
        "y = np.load(d / 'y_true.npy'); ns = np.load(d / 'noise.npy'); tb = np.load(d / 'test_base.npy')\n"
        "np.save(out_oof, y + scale * ns)\n"
        "np.save(out_test, tb)\n",
        encoding="utf-8",
    )

    ab_dir = comp_dir / "experiments" / "exp_001_good" / "ab"
    ab_dir.mkdir(parents=True, exist_ok=True)
    # 1. Live fixed-seed E2E A/B PASS (matches modular exp_001_good & beats A cleanly across 5/5 folds)
    r_pass = run([
        sys.executable, str(SCRIPTS_DIR / "fixed_seed_ab.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_good", "--seed", "42",
        "--cmd-a", f"{sys.executable} run_e2e.py 1.000 {ab_dir / 'a_oof.npy'} {ab_dir / 'a_test.npy'}",
        "--a-oof", str(ab_dir / "a_oof.npy"), "--a-test", str(ab_dir / "a_test.npy"),
        "--cmd-b", f"{sys.executable} run_e2e.py 0.988 {ab_dir / 'b_oof.npy'} {ab_dir / 'b_test.npy'}",
        "--b-oof", str(ab_dir / "b_oof.npy"), "--b-test", str(ab_dir / "b_test.npy"),
        "--expected-b-oof", str(comp_dir / "experiments" / "exp_001_good" / "oof_pred.npy"),
        "--expected-b-test", str(comp_dir / "experiments" / "exp_001_good" / "test_pred.npy"),
    ])
    assert r_pass.returncode == 0, f"Fixed-seed E2E A/B should pass: {r_pass.stdout}\n{r_pass.stderr}"
    ab_ok = json.loads(r_pass.stdout)
    assert ab_ok["status"] == "PASS" and ab_ok["passed"] is True
    assert ab_ok["parity_vs_modular"]["ok"] is True and ab_ok["metrics"]["fold_wins"] == 5

    # Render plain-Chinese report -> must display fixed-seed A/B result!
    r_rep = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r_rep.returncode == 0 and "本地完整端到端固定种子 A/B" in r_rep.stdout and "种子 `42`" in r_rep.stdout

    # 2. Live E2E parity drift (E2E B outputs scale=0.995 while modular expected scale=0.990) -> MUST FAIL & block graduation!
    ab2_dir = comp_dir / "experiments" / "exp_002_drift" / "ab"
    ab2_dir.mkdir(parents=True, exist_ok=True)
    r_drift = run([
        sys.executable, str(SCRIPTS_DIR / "fixed_seed_ab.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_drift", "--seed", "42",
        "--cmd-a", f"{sys.executable} run_e2e.py 1.000 {ab2_dir / 'a_oof.npy'} {ab2_dir / 'a_test.npy'}",
        "--a-oof", str(ab2_dir / "a_oof.npy"), "--a-test", str(ab2_dir / "a_test.npy"),
        "--cmd-b", f"{sys.executable} run_e2e.py 0.995 {ab2_dir / 'b_oof.npy'} {ab2_dir / 'b_test.npy'}",
        "--b-oof", str(ab2_dir / "b_oof.npy"), "--b-test", str(ab2_dir / "b_test.npy"),
        "--expected-b-oof", str(comp_dir / "experiments" / "exp_002_drift" / "oof_pred.npy"),
    ])
    assert r_drift.returncode != 0
    ab_dr = json.loads(r_drift.stdout)
    assert ab_dr["status"] == "FAIL" and any("E2E_OOF_PARITY_DRIFT" in f for f in ab_dr["failures"])

    # Verify arena_select.py automatically eliminates exp_002_drift due to FIXED_SEED_AB_FAILED!
    r_ar = run([sys.executable, str(SCRIPTS_DIR / "arena_select.py"), "--comp-dir", str(comp_dir), "--target-x", "1", "--min-pool-mult", "2"])
    assert r_ar.returncode == 0, r_ar.stdout
    ar_out = json.loads(r_ar.stdout)
    assert ar_out["selected_exp_ids"] == ["exp_001_good"]
    assert any(e["exp_id"] == "exp_002_drift" and any("FIXED_SEED_AB_FAILED" in r for r in e["elimination_reasons"]) for e in ar_out["eliminated_contenders"])

    # 3. Verify check_graduation.py blocks if best finalist has a FAILED fixed_seed_ab_report.json
    (comp_dir / "experiments" / "exp_001_good" / "final_audit.json").write_text(json.dumps({
        "exp_id": "exp_001_good", "audit_mode": "final_graduation", "verdict": "AUDIT_PASS",
        "high_severity_count": 0, "medium_severity_count": 0, "findings": [],
        "falsification_tests_proposed_or_run": ["ok"], "summary": "ok",
    }), encoding="utf-8")
    # Overwrite with a failed fixed_seed_ab_report (B worse than A: 1.02 vs 1.00)
    r_fail_b = run([
        sys.executable, str(SCRIPTS_DIR / "fixed_seed_ab.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_good", "--seed", "42",
        "--cmd-a", f"{sys.executable} run_e2e.py 1.000 {ab_dir / 'a_oof.npy'} {ab_dir / 'a_test.npy'}",
        "--a-oof", str(ab_dir / "a_oof.npy"),
        "--cmd-b", f"{sys.executable} run_e2e.py 1.020 {ab_dir / 'b_oof.npy'} {ab_dir / 'b_test.npy'}",
        "--b-oof", str(ab_dir / "b_oof.npy"),
    ])
    assert r_fail_b.returncode != 0
    r_grad_blk = run([sys.executable, str(SCRIPTS_DIR / "check_graduation.py"), "--comp-dir", str(comp_dir), "--single-step"])
    assert r_grad_blk.returncode != 0
    assert "fixed_seed_ab_verified" in json.loads(r_grad_blk.stdout)["missing_checks"]

    # 4. Honest --skip-unavailable when compute genuinely cannot rerun full E2E -> passes transparently & renders reason!
    r_skip = run([
        sys.executable, str(SCRIPTS_DIR / "fixed_seed_ab.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_good",
        "--skip-unavailable", "--skip-reason", "AutoDL 当前无 GPU，无法重跑完整大模型训练链路",
    ])
    assert r_skip.returncode == 0
    assert json.loads(r_skip.stdout)["status"] == "SKIPPED_CONDITION_UNAVAILABLE"
    r_grad_ok = run([sys.executable, str(SCRIPTS_DIR / "check_graduation.py"), "--comp-dir", str(comp_dir), "--single-step", "--require-fixed-seed-ab"])
    assert r_grad_ok.returncode == 0, r_grad_ok.stdout
    r_rep_skip = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert "条件受限未运行" in r_rep_skip.stdout and "AutoDL 当前无 GPU" in r_rep_skip.stdout
    print("  -> PASS")


def test_tunnel_protection_and_safe_download(tmp_root: pathlib.Path) -> None:
    print("[TEST 23] AutoDL Shared-Tunnel Anti-TCP-HoL-Blocking Guard & safe_download.sh...")
    guard = [sys.executable, str(HOOKS_DIR / "pre_tool_guard.py")]

    def check_cmd(cmd: str) -> dict:
        payload = {
            "toolCall": {"id": "dl1", "name": "run_command", "args": {"CommandLine": cmd}},
            "cwd": str(tmp_root),
            "workspacePaths": [str(tmp_root)],
        }
        r = run(guard, stdin_text=json.dumps(payload))
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)

    # 1. ONLY extreme shared-tunnel multi-stream storms MUST be DENIED!
    bad_cmds = [
        "HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download meta-llama/Llama-3-8B",
        "aria2c -x 16 -s 16 https://example.com/weights.safetensors",  # >= 12 conns with NO rate limit on shared tunnel!
        "cat kernels.txt | xargs -P 8 -I{} python3 kernel_read.py {}",  # extreme crawler storm
        "curl --limit-rate 40M -o a.bin url1 & curl --limit-rate 40M -o b.bin url2 & wait",  # concurrent bulk downloads
    ]
    for cmd in bad_cmds:
        res = check_cmd(cmd)
        assert res["decision"] == "deny", f"Expected deny for extreme tunnel-choking cmd '{cmd}', got {res}"
        assert "TUNNEL GUARD" in res.get("reason", ""), res

    # 2. KAccelerator, isolated data-plane (full speed!), moderate aria2c, normal single curl/wget, and safe_download.sh MUST ALL BE ALLOWED!
    good_cmds = [
        "bash /root/.gemini/config/skills/kaggle-download-accelerator/scripts/parallel_range_download.sh url out 16",
        "python3 fetch_kernel_output_version.py user/kernel -o out/",
        "env -u http_proxy -u https_proxy -u ALL_PROXY aria2c -x 16 -s 16 https://example.com/weights.safetensors",
        "env -u http_proxy -u https_proxy -u ALL_PROXY HF_HUB_ENABLE_HF_TRANSFER=1 huggingface-cli download meta-llama/Llama-3-8B",
        "aria2c --max-overall-download-limit=40M -x 8 -s 8 -j 2 https://example.com/weights.safetensors",
        "curl -s https://api.github.com/repos/changQiangXia/agy2cdx",
        "wget -c -nv https://example.com/model.safetensors",
        "cat kernels.txt | xargs -P 3 -I{} python3 kernel_read.py {}",
        f"bash {SCRIPTS_DIR}/safe_download.sh --url https://example.com/model.safetensors --out /tmp/m.safetensors --bypass-proxy",
    ]
    for cmd in good_cmds:
        res = check_cmd(cmd)
        assert res["decision"] == "allow", f"Expected allow for balanced/isolated cmd '{cmd}', got {res}"

    # 3. Verify safe_download.sh runs UNTHROTTLED (rate=0, max_conn=16) when --bypass-proxy is set,
    #    and applies gentle headroom (rate=40M, max_conn=8) ONLY when sharing AGY's tunnel!
    r_iso = run([
        "bash", str(SCRIPTS_DIR / "safe_download.sh"),
        "--url", "https://example.com/weights.safetensors",
        "--out", str(tmp_root / "w.safetensors"),
        "--tool", "aria2c", "--bypass-proxy", "--dry-run",
    ])
    assert r_iso.returncode == 0, r_iso.stderr
    iso = json.loads(r_iso.stdout)
    assert iso["isolated_data_plane"] is True and iso["rate_limit"] == "0" and iso["max_conn"] == 16

    r_sh = run([
        "bash", str(SCRIPTS_DIR / "safe_download.sh"),
        "--url", "https://example.com/weights.safetensors",
        "--out", str(tmp_root / "w2.safetensors"),
        "--tool", "aria2c", "--max-conn", "16", "--dry-run",
    ])
    assert r_sh.returncode == 0, r_sh.stderr
    sh = json.loads(r_sh.stdout)
    assert sh["isolated_data_plane"] is False and sh["rate_limit"] == "40M" and sh["max_conn"] == 8 and sh["hf_transfer_disabled"] is True
    print("  -> PASS")


def test_parallel_wait_time_brainstorm_codex(tmp_root: pathlib.Path) -> None:
    print("[TEST 24] Parallel Wait-Time AGY x Codex Brainstorm (brainstorm_codex.sh & extractor)...")
    comp_dir = tmp_root / "brainstorm_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "brainstorm-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    # Populate negative pitfall blacklist + error analysis report
    assert run([
        sys.executable, str(SCRIPTS_DIR / "handoff_snapshot.py"),
        "--comp-dir", str(comp_dir), "--add-negative", "不要对长尾高值样本做硬截断（历史线上掉分）",
    ]).returncode == 0
    ea_path = comp_dir / "analysis" / "error_diag_latest.md"
    ea_path.parent.mkdir(parents=True, exist_ok=True)
    ea_path.write_text("# CPU Error Analysis\nTop 5% residuals cluster in tail bucket Q5.\n", encoding="utf-8")

    out_json = comp_dir / "state" / "brainstorm_latest.json"
    r_bs = run([
        "bash", str(SCRIPTS_DIR / "brainstorm_codex.sh"),
        "--comp-dir", str(comp_dir),
        "--running-job", "Colab Ultra L4 5-fold DeBERTa-v3-large training (ETA 2.5h)",
        "--error-analysis", str(ea_path),
        "--out", str(out_json),
        "--dry-run",
    ])
    assert r_bs.returncode == 0, f"brainstorm_codex.sh dry-run failed: {r_bs.stdout}\n{r_bs.stderr}"
    bs = json.loads(out_json.read_text(encoding="utf-8"))
    assert bs["prompt_has_negative_lessons"] is True and bs["prompt_has_running_job"] is True
    assert len(bs["orthogonal_ideas"]) >= 1
    prompt_txt = (comp_dir / "state" / "brainstorm_prompt_latest.md").read_text(encoding="utf-8")
    assert "不要对长尾高值样本做硬截断" in prompt_txt and "Top 5% residuals cluster in tail bucket Q5" in prompt_txt
    md_summary = comp_dir / "state" / "parallel_ideas_latest.md"
    assert md_summary.exists() and "等待期并行构思备选方案" in md_summary.read_text(encoding="utf-8")

    # Verify extract_codex_json.py --mode brainstorm parses DeepSeek <think> output cleanly
    raw_bs = tmp_root / "raw_brainstorm.txt"
    raw_bs.write_text(
        "<think>Thinking about orthogonal ideas {not json}...</think>\n"
        "```json\n"
        '{"running_job": "DeBERTa 5-fold", "orthogonal_ideas": [{"idea_id": "i1", "action_tag": "calibration", '
        '"parent_exp_id": "exp_001", "hypothesis": "Nested isotonic/logit calibration", '
        '"expected_gain_regime": "micro_safe_gain", "compute_tier": "cpu_minutes", "leakage_risk": "LOW", '
        '"zero_magic_param_space": "temp grid", "why_not_duplicate_of_failed_or_running": "CPU-only orthogonal", '
        '"exact_implementation_outline": "Fit inside K-1 folds"}], '
        '"shelved_reopen_recommendation": "none", "error_analysis_gaps_to_check": ["Q5 tail"], '
        '"summary": "建议并行验证 CPU 校准分支"}\n'
        "```\n",
        encoding="utf-8",
    )
    ext_bs = tmp_root / "ext_brainstorm.json"
    r_ext = run([
        sys.executable, str(SCRIPTS_DIR / "extract_codex_json.py"),
        "--raw", str(raw_bs), "--out", str(ext_bs), "--mode", "brainstorm",
    ])
    assert r_ext.returncode == 0, r_ext.stderr
    ext_obj = json.loads(ext_bs.read_text(encoding="utf-8"))
    assert len(ext_obj["orthogonal_ideas"]) == 1 and "CPU 校准" in ext_obj["summary"]
    print("  -> PASS")


def test_sober_anti_optimism_calibration_and_pre_invocation_hook(tmp_root: pathlib.Path) -> None:
    print("[TEST 25] Sober Anti-Optimism Gain Classifier, LB Volatility Warning & PreInvocation Cold-Water Hook...")
    comp_dir = tmp_root / "sober_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "sober-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    rng = np.random.default_rng(2525)
    n = 1500
    y_true = rng.normal(10.0, 2.0, size=n)
    folds = np.arange(n) % 5
    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n):
            w.writerow([i, f"{y_true[i]:.6f}", int(folds[i])])
    with (comp_dir / "data" / "sample_submission.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i in range(200):
            w.writerow([i, 0.0])
    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    noise = rng.normal(0.0, 1.0, size=n)
    test_arr = rng.normal(10.0, 2.0, size=200)
    p_idx = np.arange(50, dtype=np.int64)

    def eval_run(eid: str, scale: float, is_anc: bool = False):
        ed = comp_dir / "experiments" / eid
        ed.mkdir(parents=True, exist_ok=True)
        oof = y_true + scale * noise
        np.save(ed / "oof_pred.npy", oof)
        np.save(ed / "test_pred.npy", test_arr)
        np.save(ed / "parity_val_indices.npy", p_idx)
        np.save(ed / "parity_val_pred.npy", oof[p_idx])
        cmd = [
            sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
            "--comp-dir", str(comp_dir), "--exp-id", eid,
            "--oof", str(ed / "oof_pred.npy"), "--test", str(ed / "test_pred.npy"),
            "--action-tag", "postprocess", "--hypothesis", eid,
        ]
        if is_anc:
            cmd.append("--is-anchor")
        else:
            cmd += ["--parity-pred", str(ed / "parity_val_pred.npy"), "--parity-idx", str(ed / "parity_val_indices.npy")]
        r = run(cmd)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)["steps"]["evaluate"]["output"]

    eval_run("exp_000_anchor", 1.000, is_anc=True)
    # High-certainty micro-gain (5/5 folds, tight CI): MUST NOT be rigidly belittled by fixed % cutoff,
    # recognized as 高确定性本地有效提优 while still keeping honest LB transfer skepticism (<3 probes)!
    ev1 = eval_run("exp_001_tiny", 0.9994)
    assert ev1["verdict"] == "VERIFIED_BEST"
    sa1 = ev1["sober_assessment"]
    assert "高确定性本地有效提优" in sa1["gain_tier_cn"] and "待锁箱与线上实测确认" in sa1["gain_tier_cn"]
    assert "不足 3 次" in sa1["lb_transfer_reality_check"]

    # Add 1 rejected run + 3 noisy LB probes with gap_std ~0.015 so next tiny gain triggers within_historical_gap_noise!
    eval_run("exp_002_rej", 1.010)
    ev3 = eval_run("exp_003_step2", 0.9960)
    ev4 = eval_run("exp_004_step3", 0.9930)
    anchors_p = comp_dir / "registry" / "lb_anchors.jsonl"
    for eid, ev_o, lb_val in (
        ("exp_001_tiny", ev1, ev1["overall_cv"] + 0.005),
        ("exp_003_step2", ev3, ev3["overall_cv"] + 0.035),
        ("exp_004_step3", ev4, ev4["overall_cv"] - 0.005),
    ):
        with anchors_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "timestamp_utc": "2026-12-25T00:00:00+00:00",
                "exp_id": eid, "local_cv": ev_o["overall_cv"], "public_lb": lb_val, "status": "SCORED",
            }) + "\n")
    r_cal = run([sys.executable, str(SCRIPTS_DIR / "lb_ruler.py"), "--comp-dir", str(comp_dir), "--calibrate"])
    assert r_cal.returncode == 0
    cal = json.loads(r_cal.stdout)
    assert cal["gap_stability"]["gap_std"] > 0.01

    # Next tiny gain (+0.0006 << gap_std ~0.017) -> MUST flag within_historical_gap_noise calmly (still acknowledging cumulative value!)
    ev5 = eval_run("exp_005_tiny_vs_gap", 0.9924)
    assert ev5["verdict"] == "VERIFIED_BEST"
    sa5 = ev5["sober_assessment"]
    assert sa5["within_historical_gap_noise"] is True
    assert "小于历史 CV-LB 分差波动" in sa5["lb_transfer_reality_check"] and "累积价值" in sa5["lb_transfer_reality_check"]

    # Plain-Chinese report MUST show 确定性冷静定级 + 线上复现冷静评估
    r_rep = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r_rep.returncode == 0
    assert "确定性冷静定级" in r_rep.stdout and "线上复现冷静评估" in r_rep.stdout

    # Test PreInvocation sober reality anchor hook
    sober_hook = [sys.executable, str(HOOKS_DIR / "pre_invocation_sober_anchor.py")]
    (comp_dir / "state" / "loop_owner.json").write_text(json.dumps({"owner_conversation_id": "owner-c1"}), encoding="utf-8")

    # 1) invocationNum > 0 -> silent (empty injectSteps)
    r_i1 = run(sober_hook, stdin_text=json.dumps({
        "invocationNum": 1, "conversationId": "owner-c1",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert r_i1.returncode == 0 and json.loads(r_i1.stdout)["injectSteps"] == []

    # 2) /btw branch or non-owner -> silent
    r_btw = run(sober_hook, stdin_text=json.dumps({
        "invocationNum": 0, "conversationId": "owner-c1", "lastUserInput": "/btw 问个问题",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r_btw.stdout)["injectSteps"] == []
    r_non = run(sober_hook, stdin_text=json.dumps({
        "invocationNum": 0, "conversationId": "other-tab",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert json.loads(r_non.stdout)["injectSteps"] == []

    # 3) Owner turn start (invocationNum == 0) -> strict PreInvocationHookResult schema with sober facts!
    r_ok = run(sober_hook, stdin_text=json.dumps({
        "invocationNum": 0, "conversationId": "owner-c1", "lastUserInput": "刚才涨了0.0006能直接交了吗",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert r_ok.returncode == 0, r_ok.stderr
    out_ok = json.loads(r_ok.stdout)
    assert set(out_ok.keys()) == {"injectSteps", "terminationBehavior"} and out_ok["terminationBehavior"] == ""
    msg = out_ok["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "冷静校准" in msg and "真实命中率" in msg and "严禁预测具体线上 LB 分数" in msg

    # Verify install_guards.sh installs all 4 hook events (PreToolUse, PostToolUse, PreInvocation, Stop)
    tmp_hooks = tmp_root / "hooks_4events.json"
    assert run(["bash", str(SCRIPTS_DIR / "install_guards.sh"), "--hooks-file", str(tmp_hooks)]).returncode == 0
    hk = json.loads(tmp_hooks.read_text(encoding="utf-8"))["agy2cdx-kaggle-guard"]
    assert all(k in hk for k in ("PreToolUse", "PostToolUse", "PreInvocation", "Stop"))
    print("  -> PASS")


def test_active_climb_consultation_and_nudges(tmp_root: pathlib.Path) -> None:
    print("[TEST 26] Active kaggle-score-climb Bridge (consult_climb.py, PreInvocation Nudges & Brainstorm Injection)...")
    comp_dir = tmp_root / "climb_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "climb-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    # Create a lightweight mock kaggle-score-climb repo matching real KExperienceSkill CLI flags
    fake_climb = tmp_root / "kaggle-score-climb"
    (fake_climb / "scripts").mkdir(parents=True, exist_ok=True)
    (fake_climb / "SKILL.md").write_text("# mock climb\n", encoding="utf-8")
    (fake_climb / "scripts" / "recommend.py").write_text(
        "import json, sys\nprint(json.dumps({'top_cases': ['demo-case-1'], 'args': sys.argv[1:]}))\n", encoding="utf-8"
    )
    (fake_climb / "scripts" / "case_search.py").write_text(
        "import json, sys\nprint(json.dumps({'cases': [{'slug': 'demo-case-1', 'lesson': 'nested clip'}], 'args': sys.argv[1:]}))\n", encoding="utf-8"
    )
    (fake_climb / "scripts" / "gm_claim_search.py").write_text(
        "import json, sys\nprint(json.dumps({'claims': [{'claim_id': 'GM-042', 'text': 'verify OOF tail'}], 'args': sys.argv[1:]}))\n", encoding="utf-8"
    )
    (fake_climb / "scripts" / "technique_lookup.py").write_text(
        "import sys\nprint('Technique isotonic: works on calibrated prob, counterexample: small fold N')\n", encoding="utf-8"
    )

    sober_hook = [sys.executable, str(HOOKS_DIR / "pre_invocation_sober_anchor.py")]

    # 1. Before consulting climb -> PreInvocation gently suggests consult_climb.py (explicitly warning against blind copying!)
    r_nudge0 = run(sober_hook, stdin_text=json.dumps({
        "invocationNum": 0, "conversationId": "c-climb",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    assert r_nudge0.returncode == 0
    msg0 = json.loads(r_nudge0.stdout)["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "经验库参考提示" in msg0 and "consult_climb.py" in msg0 and "生搬硬套" in msg0

    # 2. Run consult_climb.py --stage phase0 --technique isotonic
    r_cc = run([
        sys.executable, str(SCRIPTS_DIR / "consult_climb.py"),
        "--comp-dir", str(comp_dir), "--climb-dir", str(fake_climb),
        "--stage", "phase0", "--query", "tail", "--technique", "isotonic",
    ])
    assert r_cc.returncode == 0, f"consult_climb.py failed: {r_cc.stdout}\n{r_cc.stderr}"
    brief_json = json.loads((comp_dir / "state" / "climb_brief_latest.json").read_text(encoding="utf-8"))
    assert brief_json["found"] is True and brief_json["recommend"]["ok"] is True
    assert brief_json["case_search"]["ok"] is True and brief_json["gm_claims"]["ok"] is True
    assert brief_json["technique_lookup"]["ok"] is True
    brief_md = (comp_dir / "state" / "climb_brief_latest.md").read_text(encoding="utf-8")
    assert "GM-042" in brief_md and "isotonic" in brief_md

    # PreInvocation should NO LONGER show the Phase-0 un-consulted suggestion
    r_after = run(sober_hook, stdin_text=json.dumps({
        "invocationNum": 0, "conversationId": "c-climb",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    msg_after = json.loads(r_after.stdout)["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "经验库参考提示" not in msg_after

    # brainstorm_codex.sh --dry-run MUST auto-inject climb_brief_latest.md into Codex prompt!
    r_bs = run([
        "bash", str(SCRIPTS_DIR / "brainstorm_codex.sh"),
        "--comp-dir", str(comp_dir), "--running-job", "GPU fold training",
        "--out", str(comp_dir / "state" / "bs_climb.json"), "--dry-run",
    ])
    assert r_bs.returncode == 0, r_bs.stderr
    bs_prompt = (comp_dir / "state" / "brainstorm_prompt_latest.md").read_text(encoding="utf-8")
    assert "KAGGLE-SCORE-CLIMB EXPERIENCE BRIEF" in bs_prompt and "GM-042" in bs_prompt

    # render_report.py MUST show climb consultation status neutrally
    r_rep = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r_rep.returncode == 0 and "已参考 `1` 次（阶段：phase0" in r_rep.stdout

    # 3. When stalled (consecutive_no_gain >= 2 and >= 2 runs since last climb consult) -> gentle pivot inspiration hint!
    st_p = comp_dir / "state" / "loop_state.json"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    st["experiments_run"] = 3
    st["consecutive_no_gain"] = 2
    st_p.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    r_piv = run(sober_hook, stdin_text=json.dumps({
        "invocationNum": 0, "conversationId": "c-climb",
        "cwd": str(comp_dir), "workspacePaths": [str(comp_dir)],
    }))
    msg_piv = json.loads(r_piv.stdout)["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "卡分启发提示" in msg_piv and "--stage pivot" in msg_piv and "果断跳过" in msg_piv
    print("  -> PASS")


def test_simplicity_win_ast_dedup_residual_diag_and_sha_binding(tmp_root: pathlib.Path) -> None:
    print("[TEST 27] Autoresearch Upgrades: Simplicity Win, AST Dedup, Residual Diagnostics & source_sha256 Binding...")
    comp_dir = tmp_root / "autoresearch_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "autoresearch-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    rng = np.random.default_rng(2027)
    n = 6000  # enables 10% Lockbox!
    y_true = rng.normal(10.0, 2.0, size=n)
    folds = np.arange(n) % 5
    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n):
            w.writerow([i, f"{y_true[i]:.6f}", int(folds[i])])
    with (comp_dir / "data" / "sample_submission.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i in range(200):
            w.writerow([i, 0.0])
    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    noise = rng.normal(0.0, 1.0, size=n)
    # Deliberate systematic overprediction (+0.5) on anchor to verify residual_diagnostics!
    anchor_oof = y_true + 0.5 + noise
    anchor_test = rng.normal(10.5, 2.2, size=200)
    p_idx = np.arange(60, dtype=np.int64)

    # 1. Anchor registered with --script-path -> records AST hash, source_sha256 & residual_diagnostics
    e0 = comp_dir / "experiments" / "exp_000_anchor"
    e0.mkdir(parents=True, exist_ok=True)
    s0 = e0 / "run.py"
    s0.write_text('"""Anchor script"""\ndef run(x):\n    # comment 1\n    return x + 0.5\n', encoding="utf-8")
    np.save(e0 / "oof_pred.npy", anchor_oof)
    np.save(e0 / "test_pred.npy", anchor_test)
    r0 = run([
        sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--test", str(e0 / "test_pred.npy"),
        "--script-path", str(s0), "--is-anchor",
    ])
    assert r0.returncode == 0, r0.stdout + r0.stderr
    ev0 = json.loads((e0 / "eval_report.json").read_text(encoding="utf-8"))
    assert ev0["residual_diagnostics"]["bias_direction"] == "系统性高估（预测均值偏高）", ev0["residual_diagnostics"]
    assert ev0["source_sha256"] and ev0["structural_ast_hash"]

    # 2. Verify dispatch_codex.sh --dry-run injects Residual Diagnostics + Rule #12 (> run.log 2>&1)
    spec_p = comp_dir / "tasks" / "spec_diag.md"
    spec_p.write_text("# Debias spec\n", encoding="utf-8")
    r_disp = run([
        "bash", str(SCRIPTS_DIR / "dispatch_codex.sh"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_debias",
        "--task-spec", str(spec_p), "--dry-run",
    ])
    assert r_disp.returncode == 0, r_disp.stderr
    ptxt = pathlib.Path(json.loads(r_disp.stdout)["prompt_file"]).read_text(encoding="utf-8")
    assert "Residual Diagnostics" in ptxt and "系统性高估" in ptxt and "run.log 2>&1" in ptxt

    # 3. AST structural dedup (--check-ast-only): comment/docstring rewrite -> exit 2 (duplicate); new logic -> exit 0!
    dup_script = tmp_root / "dup_anchor_comments.py"
    dup_script.write_text('"""Totally rewritten docstring!"""\n\ndef run(x):\n    # different comment & spacing\n    return x + 0.5\n', encoding="utf-8")
    r_dup = run([
        sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
        "--comp-dir", str(comp_dir), "--check-ast-only", "--script-path", str(dup_script),
    ])
    assert r_dup.returncode == 2, f"Expected AST duplicate exit 2: rc={r_dup.returncode} out={r_dup.stdout}"
    dup_out = json.loads(r_dup.stdout)
    assert dup_out["is_duplicate"] is True and dup_out["duplicate_of_exp_id"] == "exp_000_anchor"

    diff_script = tmp_root / "new_logic.py"
    diff_script.write_text("def run(x):\n    return x * 0.99\n", encoding="utf-8")
    r_new = run([
        sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
        "--comp-dir", str(comp_dir), "--check-ast-only", "--script-path", str(diff_script),
    ])
    assert r_new.returncode == 0 and json.loads(r_new.stdout)["is_duplicate"] is False

    # 4. Real improved step (removes +0.5 bias -> ~1.5% gain? Wait: keep <2% so no suspicious jump!)
    # Anchor RMSE ~ sqrt(1.0 + 0.25) = 1.118; reducing bias from 0.50 -> 0.45 drops RMSE by ~1.9% (<2%!)
    imp_oof = y_true + 0.45 + noise
    imp_test = rng.normal(10.45, 2.2, size=200)
    e1 = comp_dir / "experiments" / "exp_001_imp"
    e1.mkdir(parents=True, exist_ok=True)
    s1 = e1 / "run.py"
    s1.write_text("def run(x):\n    return x + 0.45\n", encoding="utf-8")
    np.save(e1 / "oof_pred.npy", imp_oof)
    np.save(e1 / "test_pred.npy", imp_test)
    np.save(e1 / "parity_val_indices.npy", p_idx)
    np.save(e1 / "parity_val_pred.npy", imp_oof[p_idx])
    r1 = run([
        sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_001_imp",
        "--oof", str(e1 / "oof_pred.npy"), "--test", str(e1 / "test_pred.npy"),
        "--parity-pred", str(e1 / "parity_val_pred.npy"), "--parity-idx", str(e1 / "parity_val_indices.npy"),
        "--script-path", str(s1), "--action-tag", "calibration", "--hypothesis", "Mild nested debias",
    ])
    assert r1.returncode == 0 and json.loads(r1.stdout)["final_verdict"] == "VERIFIED_BEST", r1.stdout

    # 5a. Degraded simplification MUST be rejected (SIMPLIFY_DEGRADED)
    bad_simp_oof = y_true + 0.48 + noise
    e2 = comp_dir / "experiments" / "exp_002_simp_bad"
    e2.mkdir(parents=True, exist_ok=True)
    np.save(e2 / "oof_pred.npy", bad_simp_oof)
    np.save(e2 / "test_pred.npy", imp_test)
    np.save(e2 / "parity_val_indices.npy", p_idx)
    np.save(e2 / "parity_val_pred.npy", bad_simp_oof[p_idx])
    r2 = run([
        sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_002_simp_bad",
        "--oof", str(e2 / "oof_pred.npy"), "--test", str(e2 / "test_pred.npy"),
        "--parity-pred", str(e2 / "parity_val_pred.npy"), "--parity-idx", str(e2 / "parity_val_indices.npy"),
        "--action-tag", "simplify", "--hypothesis", "Over-aggressive deletion", "--simplification-mode",
    ])
    assert r2.returncode == 0
    ev2 = json.loads((e2 / "eval_report.json").read_text(encoding="utf-8"))
    assert ev2["verdict"] == "REJECT" and any("SIMPLIFY_DEGRADED" in x for x in ev2["reject_reasons"]), ev2

    # 5b. Karpathy Simplicity Win: equal/non-inferior score after simplifying code -> VERIFIED_SIMPLIFY & updates best!
    e3 = comp_dir / "experiments" / "exp_003_simp_win"
    e3.mkdir(parents=True, exist_ok=True)
    s3 = e3 / "run.py"
    s3.write_text("def run_simple(x):\n    return x + 0.45\n", encoding="utf-8")
    np.save(e3 / "oof_pred.npy", imp_oof.copy())
    np.save(e3 / "test_pred.npy", imp_test.copy())
    np.save(e3 / "parity_val_indices.npy", p_idx)
    np.save(e3 / "parity_val_pred.npy", imp_oof[p_idx])
    r3 = run([
        sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_simp_win",
        "--oof", str(e3 / "oof_pred.npy"), "--test", str(e3 / "test_pred.npy"),
        "--parity-pred", str(e3 / "parity_val_pred.npy"), "--parity-idx", str(e3 / "parity_val_indices.npy"),
        "--script-path", str(s3), "--action-tag", "simplify",
        "--hypothesis", "Remove redundant step with identical CV", "--simplification-mode",
    ])
    assert r3.returncode == 0, r3.stdout + r3.stderr
    g3 = json.loads(r3.stdout)
    assert g3["final_verdict"] == "VERIFIED_SIMPLIFY", g3
    st = json.loads((comp_dir / "state" / "loop_state.json").read_text(encoding="utf-8"))
    assert st["best_exp_id"] == "exp_003_simp_win"

    # 6. VERIFIED_SIMPLIFY MUST graduate cleanly (checks net significant gain vs anchor + 10% Lockbox!)
    (e3 / "final_audit.json").write_text(json.dumps({
        "exp_id": "exp_003_simp_win", "audit_mode": "final_graduation", "verdict": "AUDIT_PASS",
        "high_severity_count": 0, "medium_severity_count": 0, "findings": [],
        "falsification_tests_proposed_or_run": ["ok"], "summary": "simpler and clean",
    }), encoding="utf-8")
    r_grad = run([
        sys.executable, str(SCRIPTS_DIR / "check_graduation.py"),
        "--comp-dir", str(comp_dir), "--single-step", "--open-lockbox",
    ])
    assert r_grad.returncode == 0, f"VERIFIED_SIMPLIFY should graduate cleanly: {r_grad.stdout}\n{r_grad.stderr}"
    assert json.loads(r_grad.stdout)["graduation_status"] == "GRADUATION_PASS"

    r_rep = run([sys.executable, str(SCRIPTS_DIR / "render_report.py"), "--comp-dir", str(comp_dir)])
    assert r_rep.returncode == 0
    assert "化繁为简胜出" in r_rep.stdout and "残差偏差诊断" in r_rep.stdout

    # 7. source_sha256 binding in fixed_seed_ab.py: unmodified script passes; modified script fails SOURCE_SHA256_MISMATCH!
    r_ab_ok = run([
        sys.executable, str(SCRIPTS_DIR / "fixed_seed_ab.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_simp_win", "--seed", "42",
        "--a-oof", str(e0 / "oof_pred.npy"), "--a-test", str(e0 / "test_pred.npy"),
        "--b-oof", str(e3 / "oof_pred.npy"), "--b-test", str(e3 / "test_pred.npy"),
        "--script-b", str(s3),
    ])
    assert r_ab_ok.returncode == 0 and json.loads(r_ab_ok.stdout)["source_binding"]["ok"] is True

    # Tamper 1 line in s3 after evaluation -> MUST fail with SOURCE_SHA256_MISMATCH!
    s3.write_text("def run_simple(x):\n    return x + 0.44  # sneaky post-eval tweak\n", encoding="utf-8")
    r_ab_bad = run([
        sys.executable, str(SCRIPTS_DIR / "fixed_seed_ab.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_003_simp_win", "--seed", "42",
        "--a-oof", str(e0 / "oof_pred.npy"), "--a-test", str(e0 / "test_pred.npy"),
        "--b-oof", str(e3 / "oof_pred.npy"), "--b-test", str(e3 / "test_pred.npy"),
        "--script-b", str(s3),
    ])
    assert r_ab_bad.returncode != 0
    ab_bad = json.loads(r_ab_bad.stdout)
    assert any("SOURCE_SHA256_MISMATCH" in f for f in ab_bad["failures"]), ab_bad
    print("  -> PASS")


def test_parallel_cpu_arena_incubator(tmp_root: pathlib.Path) -> None:
    print("[TEST 28] Lightweight Async CPU Multi-Worker Incubator (Worker Clamp, Shared Best Wave & Atomic Lock)...")
    comp_dir = tmp_root / "par_cpu_comp"
    assert run([
        "bash", str(SCRIPTS_DIR / "init_competition.sh"),
        "--slug", "par-cpu-comp",
        "--comp-dir", str(comp_dir),
        "--mode", "classic_csv",
        "--metric", "rmse",
        "--higher-is-better", "false",
    ]).returncode == 0

    rng = np.random.default_rng(3028)
    n = 1500
    y_true = rng.normal(10.0, 2.0, size=n)
    folds = np.arange(n) % 5
    with (comp_dir / "locked" / "folds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target", "fold"])
        for i in range(n):
            w.writerow([i, f"{y_true[i]:.6f}", int(folds[i])])
    with (comp_dir / "data" / "sample_submission.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "target"])
        for i in range(200):
            w.writerow([i, 0.0])
    assert run([sys.executable, str(SCRIPTS_DIR / "lockbox_split.py"), "--comp-dir", str(comp_dir)]).returncode == 0
    assert run([sys.executable, str(SCRIPTS_DIR / "seal_locked.py"), "--comp-dir", str(comp_dir), "--seal"]).returncode == 0

    noise = rng.normal(0.0, 1.0, size=n)
    anchor_oof = y_true + noise
    anchor_test = rng.normal(10.0, 2.0, size=200)
    np.save(comp_dir / "backbones" / "y_true.npy", y_true)
    np.save(comp_dir / "backbones" / "noise.npy", noise)
    np.save(comp_dir / "backbones" / "test_base.npy", anchor_test)

    e0 = comp_dir / "experiments" / "exp_000_anchor"
    e0.mkdir(parents=True, exist_ok=True)
    np.save(e0 / "oof_pred.npy", anchor_oof)
    np.save(e0 / "test_pred.npy", anchor_test)
    assert run([
        sys.executable, str(SCRIPTS_DIR / "gate_exp.py"),
        "--comp-dir", str(comp_dir), "--exp-id", "exp_000_anchor",
        "--oof", str(e0 / "oof_pred.npy"), "--test", str(e0 / "test_pred.npy"), "--is-anchor",
    ]).returncode == 0

    spec_dir = comp_dir / "tasks" / "cpu_wave"
    spec_dir.mkdir(parents=True, exist_ok=True)
    s1 = spec_dir / "01_refine.md"
    s2 = spec_dir / "02_reframe.md"
    s3 = spec_dir / "03_simplify.md"
    s1.write_text("0.985|0.02\n", encoding="utf-8")   # fast winner (<2% gain) -> updates best!
    s2.write_text("1.020|0.40\n", encoding="utf-8")   # slower loser -> rejected
    s3.write_text("0.985|0.02\n", encoding="utf-8")   # wave-2 simplification launching AFTER s1 updates best!

    # 1. Dry-run clamps --workers 8 -> 3
    r_dry = run([
        sys.executable, str(SCRIPTS_DIR / "parallel_cpu_arena.py"),
        "--comp-dir", str(comp_dir), "--spec-dir", str(spec_dir),
        "--workers", "8", "--dry-run",
    ])
    assert r_dry.returncode == 0, r_dry.stderr
    dry = json.loads(r_dry.stdout)
    assert dry["clamped"] is True and dry["effective_workers"] == 3 and dry["cpu_only_enforced"] is True

    # 2. Live 2-worker parallel CPU wave with --gate-after and shared-incumbent propagation!
    worker_py = tmp_root / "cpu_worker_sim.py"
    worker_py.write_text(
        "import os, pathlib, sys, time\n"
        "import numpy as np\n"
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == '', f'Expected CPU-only isolation, got {os.environ.get(\"CUDA_VISIBLE_DEVICES\")}'\n"
        "comp_dir = pathlib.Path(sys.argv[1])\n"
        "exp_dir = pathlib.Path(sys.argv[2])\n"
        "spec_p = pathlib.Path(sys.argv[3])\n"
        "exp_id = sys.argv[4]\n"
        "scale_s, delay_s = spec_p.read_text(encoding='utf-8').strip().split('|')\n"
        "time.sleep(float(delay_s))\n"
        "y = np.load(comp_dir / 'backbones' / 'y_true.npy')\n"
        "noise = np.load(comp_dir / 'backbones' / 'noise.npy')\n"
        "test_b = np.load(comp_dir / 'backbones' / 'test_base.npy')\n"
        "oof = y + float(scale_s) * noise\n"
        "p_idx = np.arange(50, dtype=np.int64)\n"
        "np.save(exp_dir / 'oof_pred.npy', oof)\n"
        "np.save(exp_dir / 'test_pred.npy', test_b)\n"
        "np.save(exp_dir / 'parity_val_indices.npy', p_idx)\n"
        "np.save(exp_dir / 'parity_val_pred.npy', oof[p_idx])\n"
        "(exp_dir / 'run.py').write_text(f'EXP_ID = {exp_id!r}\\nSCALE = {float(scale_s)}\\n', encoding='utf-8')\n"
        "print(f'worker done {exp_id}')\n",
        encoding="utf-8",
    )

    tpl = f"{sys.executable} {worker_py} " + '"{comp_dir}" "{exp_dir}" "{spec}" "{exp_id}"'
    r_live = run([
        sys.executable, str(SCRIPTS_DIR / "parallel_cpu_arena.py"),
        "--comp-dir", str(comp_dir),
        "--specs", f"{s1},{s2},{s3}",
        "--exp-ids", "exp_cpu_01,exp_cpu_02,exp_cpu_03",
        "--action-tags", "postprocess,calibration,simplify",
        "--exploration-angles", "refine,reframe,simplify",
        "--workers", "2",
        "--worker-cmd-template", tpl,
        "--gate-after",
        "--simplification-for-simplify-angle",
    ])
    assert r_live.returncode == 0, f"parallel_cpu_arena failed: {r_live.stdout}\n{r_live.stderr}"
    rep = json.loads(r_live.stdout)
    assert rep["n_completed"] == 3 and rep["n_succeeded"] == 3 and rep["effective_workers"] == 2

    by_id = {r["exp_id"]: r for r in rep["results"]}
    assert by_id["exp_cpu_01"]["gate"]["verdict"] == "VERIFIED_BEST", by_id["exp_cpu_01"]
    assert by_id["exp_cpu_02"]["gate"]["verdict"] == "REJECT", by_id["exp_cpu_02"]
    # Wave-2 task exp_cpu_03 launched AFTER fast winner exp_cpu_01 gated -> MUST inherit parent_exp == exp_cpu_01!
    assert by_id["exp_cpu_03"]["parent_exp"] == "exp_cpu_01", f"Expected shared-incumbent propagation: {by_id['exp_cpu_03']}"
    assert by_id["exp_cpu_03"]["gate"]["verdict"] == "VERIFIED_SIMPLIFY", by_id["exp_cpu_03"]
    assert rep["final_best_exp_id"] == "exp_cpu_03"

    # Verify experiments.jsonl has zero corruption and exact 4 records (anchor + 3 workers)
    ledger_lines = [json.loads(ln) for ln in (comp_dir / "registry" / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ledger_lines) == 4
    print("  -> PASS")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="agy2cdx_e2e_") as td:
        tmp_root = pathlib.Path(td)
        comp_dir = tmp_root / "demo_comp"
        (tmp_root / "non_kaggle").mkdir()

        r = run([
            "bash", str(SCRIPTS_DIR / "init_competition.sh"),
            "--slug", "demo-kaggle-comp",
            "--comp-dir", str(comp_dir),
            "--mode", "classic_csv",
            "--metric", "rmse",
            "--higher-is-better", "false",
        ])
        assert r.returncode == 0, r.stderr

        test_full_pipeline_and_gates(comp_dir, tmp_root)
        test_cv_lb_breaker(comp_dir)
        test_trick_promotion(comp_dir, tmp_root)
        test_guards_installer_and_preflight(tmp_root)
        test_lockbox_overfit_and_honest_stop(tmp_root)
        test_minimally_invasive_surgery_gate(tmp_root)
        test_runtime_timeout_gate(tmp_root)
        test_non_degradation_gate(tmp_root)
        test_probe_calibrated_lb_ruler(tmp_root)
        test_kernel_chaos_and_packaging_parity(tmp_root)
        test_deepseek_think_extractor_and_smoke(tmp_root)
        test_artifact_manifest_lock(tmp_root)
        test_high_anchor_delicate_regime(tmp_root)
        test_unified_gate_genealogy_memory_and_handoff(tmp_root)
        test_optional_domain_slices_and_watch_slices(tmp_root)
        test_data_inventory_and_pre_exec_leakage(tmp_root)
        test_3x_to_x_arena_tournament_and_multi_finalist_graduation(tmp_root)
        test_overnight_submission_lease_and_anti_bypass(tmp_root)
        test_full_pipeline_fixed_seed_ab(tmp_root)
        test_tunnel_protection_and_safe_download(tmp_root)
        test_parallel_wait_time_brainstorm_codex(tmp_root)
        test_sober_anti_optimism_calibration_and_pre_invocation_hook(tmp_root)
        test_active_climb_consultation_and_nudges(tmp_root)
        test_simplicity_win_ast_dedup_residual_diag_and_sha_binding(tmp_root)
        test_parallel_cpu_arena_incubator(tmp_root)

    print("\nALL 28 E2E VERIFICATION SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

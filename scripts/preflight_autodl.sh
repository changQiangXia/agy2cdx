#!/usr/bin/env bash
# AutoDL + Colab + 5 External Skills Preflight Probe.
# Usage:
#   bash scripts/preflight_autodl.sh [--comp-dir PATH]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMP_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --comp-dir) COMP_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: bash scripts/preflight_autodl.sh [--comp-dir PATH]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

python3 - "${REPO_ROOT}" "${COMP_DIR}" <<'PY'
import datetime
import json
import os
import pathlib
import shutil
import subprocess
import sys

repo_root = pathlib.Path(sys.argv[1])
comp_dir = pathlib.Path(sys.argv[2]).resolve() if sys.argv[2] else None

ext_cfg = json.loads((repo_root / "config" / "external_skills.json").read_text(encoding="utf-8"))
defaults = json.loads((repo_root / "config" / "defaults.json").read_text(encoding="utf-8"))

def run_cmd(cmd: list[str]) -> tuple[int, str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return out.returncode, (out.stdout or out.stderr).strip()
    except Exception as exc:
        return 1, str(exc)

# 1. GPU probe (distinguish AutoDL GPU mode vs No-GPU mode)
gpu_info = {"mode": "no_gpu", "gpus": []}
if shutil.which("nvidia-smi"):
    rc, out = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    if rc == 0 and out:
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append({
                    "index": parts[0],
                    "name": parts[1],
                    "mem_total_mb": parts[2],
                    "mem_free_mb": parts[3],
                    "util_pct": parts[4],
                })
        if gpus:
            gpu_info = {"mode": "gpu_attached", "gpus": gpus}

# 2. Disk space check (prefer /root/autodl-tmp if it exists)
data_root = pathlib.Path(defaults["compute_routing"]["autodl_data_root"])
check_path = data_root if data_root.exists() else (comp_dir if comp_dir and comp_dir.exists() else pathlib.Path.cwd())
usage = shutil.disk_usage(check_path)
free_gb = round(usage.free / (1024 ** 3), 2)
disk_info = {
    "checked_path": str(check_path),
    "free_gb": free_gb,
    "min_recommended_gb": defaults["compute_routing"]["min_free_disk_gb"],
    "disk_ok": free_gb >= defaults["compute_routing"]["min_free_disk_gb"],
}

# 3. Codex CLI & config check (never prints secret values)
codex_bin = shutil.which("codex")
codex_version = ""
if codex_bin:
    rc, out = run_cmd([codex_bin, "--version"])
    codex_version = out if rc == 0 else "unknown"
codex_config_exists = pathlib.Path("~/.codex/config.toml").expanduser().exists()
codex_info = {
    "installed": bool(codex_bin),
    "bin": codex_bin,
    "version": codex_version,
    "config_toml_present": codex_config_exists,
}

# 4. Colab CLI availability check (colab-mcp is detected by AGY in-session)
colab_bin = shutil.which("colab") or (str(pathlib.Path("~/.local/bin/colab").expanduser()) if pathlib.Path("~/.local/bin/colab").expanduser().exists() else None)
colab_info = {
    "colab_cli_installed": bool(colab_bin),
    "colab_cli_bin": colab_bin,
    "note": "If AutoDL is in no_gpu mode, dispatch single-GPU OOF reconstruction/inference via hybrid-compute-autodl-colab (colab-mcp or colab CLI).",
}

# 5. Discover the 5 installed external skills
search_roots = [pathlib.Path(os.path.expanduser(r)) for r in ext_cfg["search_roots"]]
resolved_skills = {}
for role, spec in ext_cfg["skills"].items():
    found_path = None
    candidates = [spec["canonical_name"]] + spec.get("aliases", [])
    for root in search_roots:
        if not root.exists():
            continue
        for cand in candidates:
            for probe in (root / cand, root / cand / "skills" / spec["canonical_name"]):
                if (probe / "SKILL.md").exists():
                    found_path = str(probe.resolve())
                    break
            if found_path:
                break
        if found_path:
            break
    resolved_skills[role] = {
        "canonical_name": spec["canonical_name"],
        "found": bool(found_path),
        "path": found_path,
        "repo": spec["repo"],
    }

# 6. Kaggle credentials presence (boolean only — NEVER print tokens)
kaggle_creds = {
    "KAGGLE_API_TOKEN_set": bool(os.environ.get("KAGGLE_API_TOKEN")),
    "KAGGLE_KEY_set": bool(os.environ.get("KAGGLE_KEY")),
    "kaggle_json_exists": pathlib.Path("~/.kaggle/kaggle.json").expanduser().exists(),
}

# 7. Tricks vault count
vault_idx = repo_root / "tricks_vault" / "vault_index.jsonl"
vault_count = 0
if vault_idx.exists():
    vault_count = sum(1 for line in vault_idx.read_text(encoding="utf-8").splitlines() if line.strip())

report = {
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "host_cwd": str(pathlib.Path.cwd()),
    "gpu": gpu_info,
    "disk": disk_info,
    "codex": codex_info,
    "colab": colab_info,
    "external_skills": resolved_skills,
    "kaggle_credentials_present": kaggle_creds,
    "tricks_vault_count": vault_count,
}

if comp_dir is not None and (comp_dir / "state").exists():
    (comp_dir / "state" / "preflight_latest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

print(json.dumps(report, indent=2, ensure_ascii=False))
PY

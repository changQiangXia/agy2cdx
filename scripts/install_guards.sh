#!/usr/bin/env bash
# Safely merge (or uninstall) agy2cdx PreToolUse & Stop Hooks into Antigravity hooks.json.
# Usage:
#   bash scripts/install_guards.sh [--scope global|workspace] [--hooks-file PATH] [--uninstall] [--status]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCOPE="global"
HOOKS_FILE=""
ACTION="install"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scope)
      SCOPE="$2"
      shift 2
      ;;
    --hooks-file)
      HOOKS_FILE="$2"
      shift 2
      ;;
    --uninstall)
      ACTION="uninstall"
      shift
      ;;
    --status)
      ACTION="status"
      shift
      ;;
    -h|--help)
      echo "Usage: bash scripts/install_guards.sh [--scope global|workspace] [--hooks-file PATH] [--uninstall|--status]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${HOOKS_FILE}" ]]; then
  if [[ "${SCOPE}" == "workspace" ]]; then
    HOOKS_FILE="${PWD}/.agents/hooks.json"
  else
    HOOKS_FILE="${HOME}/.gemini/config/hooks.json"
  fi
fi

chmod +x "${REPO_ROOT}/hooks/pre_tool_guard.py" "${REPO_ROOT}/hooks/post_tool_lease_settle.py" "${REPO_ROOT}/hooks/pre_invocation_sober_anchor.py" "${REPO_ROOT}/hooks/stop_graduation_gate.py"

python3 - "${ACTION}" "${HOOKS_FILE}" "${REPO_ROOT}" <<'PY'
import json
import pathlib
import sys

action, hooks_file_str, repo_root = sys.argv[1], sys.argv[2], sys.argv[3]
hooks_path = pathlib.Path(hooks_file_str).expanduser()

HOOK_KEY = "agy2cdx-kaggle-guard"

if hooks_path.exists():
    try:
        data = json.loads(hooks_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("hooks.json root must be a JSON object")
    except Exception as exc:
        print(f"ERROR: Failed to parse existing {hooks_path}: {exc}", file=sys.stderr)
        sys.exit(1)
else:
    data = {}

if action == "status":
    installed = HOOK_KEY in data
    print(json.dumps({
        "hooks_file": str(hooks_path),
        "installed": installed,
        "enabled": data.get(HOOK_KEY, {}).get("enabled", True) if installed else False,
    }, indent=2))
    sys.exit(0)

if action == "uninstall":
    if HOOK_KEY in data:
        del data[HOOK_KEY]
        hooks_path.parent.mkdir(parents=True, exist_ok=True)
        hooks_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[agy2cdx] Removed '{HOOK_KEY}' from {hooks_path}")
    else:
        print(f"[agy2cdx] '{HOOK_KEY}' not present in {hooks_path}")
    sys.exit(0)

pre_script = str(pathlib.Path(repo_root) / "hooks" / "pre_tool_guard.py")
post_script = str(pathlib.Path(repo_root) / "hooks" / "post_tool_lease_settle.py")
sober_script = str(pathlib.Path(repo_root) / "hooks" / "pre_invocation_sober_anchor.py")
stop_script = str(pathlib.Path(repo_root) / "hooks" / "stop_graduation_gate.py")

data[HOOK_KEY] = {
    "enabled": True,
    "PreToolUse": [
        {
            "matcher": "run_command|write_file|edit_file",
            "hooks": [
                {
                    "type": "command",
                    "command": f"python3 \"{pre_script}\"",
                    "timeout": 15,
                }
            ],
        }
    ],
    "PostToolUse": [
        {
            "matcher": "run_command",
            "hooks": [
                {
                    "type": "command",
                    "command": f"python3 \"{post_script}\"",
                    "timeout": 15,
                }
            ],
        }
    ],
    "PreInvocation": [
        {
            "type": "command",
            "command": f"python3 \"{sober_script}\"",
            "timeout": 10,
        }
    ],
    "Stop": [
        {
            "type": "command",
            "command": f"python3 \"{stop_script}\"",
            "timeout": 15,
        }
    ],
}

hooks_path.parent.mkdir(parents=True, exist_ok=True)
hooks_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"[agy2cdx] Installed '{HOOK_KEY}' into {hooks_path}")
print(f"  - PreToolUse:    {pre_script}")
print(f"  - PostToolUse:   {post_script}")
print(f"  - PreInvocation: {sober_script}")
print(f"  - Stop:          {stop_script}")
PY

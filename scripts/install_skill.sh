#!/usr/bin/env bash
# Install agy2cdx as an Antigravity Skill (symlink by default, or --copy).
# Usage:
#   bash scripts/install_skill.sh [--target-dir ~/.gemini/config/skills/agy2cdx] [--copy]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${HOME}/.gemini/config/skills/agy2cdx"
COPY_MODE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target-dir)
      TARGET_DIR="$2"
      shift 2
      ;;
    --copy)
      COPY_MODE=1
      shift
      ;;
    -h|--help)
      echo "Usage: bash scripts/install_skill.sh [--target-dir DIR] [--copy]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

chmod +x "${REPO_ROOT}"/scripts/*.sh "${REPO_ROOT}"/scripts/*.py "${REPO_ROOT}"/hooks/*.py 2>/dev/null || true

mkdir -p "$(dirname "${TARGET_DIR}")"

# Guard: if REPO_ROOT is already TARGET_DIR (cloned in-place) or TARGET_DIR already symlinks to REPO_ROOT,
# NEVER run `rm -rf "${TARGET_DIR}"`!
RESOLVED_REPO="$(cd "${REPO_ROOT}" && pwd -P)"
RESOLVED_TARGET=""
if [[ -e "${TARGET_DIR}" ]]; then
  RESOLVED_TARGET="$(cd "${TARGET_DIR}" && pwd -P || true)"
fi

if [[ -n "${RESOLVED_TARGET}" && "${RESOLVED_REPO}" == "${RESOLVED_TARGET}" ]]; then
  echo "[agy2cdx] Already installed at ${TARGET_DIR} (-> ${RESOLVED_REPO}); permissions refreshed safely."
else
  if [[ -L "${TARGET_DIR}" || -e "${TARGET_DIR}" ]]; then
    echo "[agy2cdx] Removing existing target at ${TARGET_DIR}"
    rm -rf "${TARGET_DIR}"
  fi

  if [[ "${COPY_MODE}" -eq 1 ]]; then
    cp -R "${REPO_ROOT}" "${TARGET_DIR}"
    echo "[agy2cdx] Copied skill to ${TARGET_DIR}"
  else
    ln -s "${REPO_ROOT}" "${TARGET_DIR}"
    echo "[agy2cdx] Symlinked skill ${REPO_ROOT} -> ${TARGET_DIR}"
  fi
fi

echo "[agy2cdx] Skill installed! Verify SKILL.md:"
ls -la "${TARGET_DIR}/SKILL.md"
echo ""
echo "Next (recommended): enable PreToolUse (force_ask submit + locked/ protection) & Stop (graduation gate) hooks:"
echo "  bash \"${REPO_ROOT}/scripts/install_guards.sh\""

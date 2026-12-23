#!/usr/bin/env bash
# Tunnel-Safe Rate-Limited Downloader & Crawler Wrapper (safe_download.sh).
#
# Prevents large file downloads and concurrent scrapers from saturating shared
# SSH/proxy tunnel buffers and causing TCP Head-of-Line (HoL) blocking that
# freezes or disconnects remote AGY on AutoDL.
#
# Protections built-in:
#   1. Single-flight lock (only ONE bulk download runs at a time).
#   2. Strict rate limiting (`--rate`, default 15M) and low connection caps (`-x <= 4 -s <= 4 -j <= 2`).
#   3. Disables `HF_HUB_ENABLE_HF_TRANSFER=0` (prevents Rust multi-stream tunnel saturation).
#   4. Optional control/data plane separation (`--bypass-proxy` or `--data-proxy URL`).
#   5. Quiet / low-chatter output (prevents `\r` progress-bar floods from clogging RPC stdout).
#
# Usage:
#   Direct URL download:
#     bash scripts/safe_download.sh --url URL --out PATH [--tool auto|aria2c|curl|wget] \
#         [--rate 15M] [--max-conn 4] [--bypass-proxy | --data-proxy URL] [--dry-run]
#   Wrap any download/crawl CLI (e.g. kaggle / huggingface-cli / KAccelerator):
#     bash scripts/safe_download.sh --cmd "kaggle competitions download -c slug -p data/" \
#         [--rate 15M] [--bypass-proxy | --data-proxy URL] [--log logs/dl.log] [--dry-run]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL=""
OUT_PATH=""
WRAP_CMD=""
TOOL="auto"
RATE="${AGY2CDX_MAX_DL_RATE:-15M}"
MAX_CONN="${AGY2CDX_MAX_DL_CONN:-4}"
DATA_PROXY="${AGY2CDX_DATA_PROXY:-}"
BYPASS_PROXY="${AGY2CDX_BYPASS_PROXY_FOR_DL:-0}"
LOG_FILE=""
DRY_RUN=0

if [[ -f "${REPO_ROOT}/config/codex.env" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/config/codex.env"
  RATE="${AGY2CDX_MAX_DL_RATE:-${RATE}}"
  MAX_CONN="${AGY2CDX_MAX_DL_CONN:-${MAX_CONN}}"
  DATA_PROXY="${AGY2CDX_DATA_PROXY:-${DATA_PROXY}}"
  BYPASS_PROXY="${AGY2CDX_BYPASS_PROXY_FOR_DL:-${BYPASS_PROXY}}"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --out) OUT_PATH="$2"; shift 2 ;;
    --cmd) WRAP_CMD="$2"; shift 2 ;;
    --tool) TOOL="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --max-conn) MAX_CONN="$2"; shift 2 ;;
    --data-proxy) DATA_PROXY="$2"; shift 2 ;;
    --bypass-proxy) BYPASS_PROXY=1; shift ;;
    --log) LOG_FILE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: bash scripts/safe_download.sh (--url URL --out PATH | --cmd CMD) [--tool auto|aria2c|curl|wget] [--rate 15M] [--max-conn 4] [--bypass-proxy|--data-proxy URL] [--log PATH] [--dry-run]"
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${URL}" && -z "${WRAP_CMD}" ]]; then
  echo "ERROR: Either --url (+ --out) or --cmd is required." >&2
  exit 1
fi
if [[ -n "${URL}" && -z "${OUT_PATH}" ]]; then
  echo "ERROR: --url requires --out PATH." >&2
  exit 1
fi

# Clamp MAX_CONN safely to [1, 4] to protect tunnel buffers
if [[ "${MAX_CONN}" -gt 4 ]]; then
  MAX_CONN=4
elif [[ "${MAX_CONN}" -lt 1 ]]; then
  MAX_CONN=1
fi

# Build data-plane proxy env array
ENV_ARGS=(
  "HF_HUB_ENABLE_HF_TRANSFER=0"
  "HF_HUB_DOWNLOAD_TIMEOUT=60"
  "AGY2CDX_MAX_DL_RATE=${RATE}"
  "AGY2CDX_MAX_DL_CONN=${MAX_CONN}"
)
UNSET_ARGS=()
if [[ "${BYPASS_PROXY}" == "1" ]]; then
  UNSET_ARGS+=(-u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY)
elif [[ -n "${DATA_PROXY}" ]]; then
  ENV_ARGS+=(
    "http_proxy=${DATA_PROXY}"
    "https_proxy=${DATA_PROXY}"
    "HTTP_PROXY=${DATA_PROXY}"
    "HTTPS_PROXY=${DATA_PROXY}"
    "ALL_PROXY=${DATA_PROXY}"
  )
fi

# Resolve actual command
RUN_ARR=()
if [[ -n "${URL}" ]]; then
  if [[ "${TOOL}" == "auto" ]]; then
    if command -v aria2c >/dev/null 2>&1; then
      TOOL="aria2c"
    elif command -v curl >/dev/null 2>&1; then
      TOOL="curl"
    elif command -v wget >/dev/null 2>&1; then
      TOOL="wget"
    else
      echo "ERROR: None of aria2c/curl/wget found in PATH." >&2
      exit 127
    fi
  fi
  OUT_DIR="$(dirname "${OUT_PATH}")"
  OUT_NAME="$(basename "${OUT_PATH}")"
  mkdir -p "${OUT_DIR}"
  case "${TOOL}" in
    aria2c)
      RUN_ARR=(
        aria2c -c
        --max-overall-download-limit="${RATE}"
        --max-connection-per-server="${MAX_CONN}"
        --split="${MAX_CONN}"
        --max-concurrent-downloads=2
        --summary-interval=15
        --console-log-level=warn
        -d "${OUT_DIR}" -o "${OUT_NAME}" "${URL}"
      )
      ;;
    curl)
      RUN_ARR=(
        curl -fL -C - -sS --show-error
        --limit-rate "${RATE}"
        --connect-timeout 20 --retry 3 --retry-delay 3
        -o "${OUT_PATH}" "${URL}"
      )
      ;;
    wget)
      WGET_RATE="$(printf "%s" "${RATE}" | tr 'A-Z' 'a-z')"
      RUN_ARR=(
        wget -c -nv
        --limit-rate="${WGET_RATE}"
        --tries=3 --timeout=30
        -O "${OUT_PATH}" "${URL}"
      )
      ;;
    *)
      echo "ERROR: Unsupported --tool '${TOOL}'" >&2
      exit 1
      ;;
  esac
else
  RUN_ARR=(bash -c "${WRAP_CMD}")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  python3 - "${TOOL}" "${RATE}" "${MAX_CONN}" "${BYPASS_PROXY}" "${DATA_PROXY}" "${RUN_ARR[*]}" <<'PY'
import json, sys
print(json.dumps({
    "dry_run": True,
    "tool": sys.argv[1],
    "rate_limit": sys.argv[2],
    "max_conn": int(sys.argv[3]),
    "bypass_proxy": sys.argv[4] == "1",
    "data_proxy": sys.argv[5],
    "hf_transfer_disabled": True,
    "command": sys.argv[6],
}, indent=2, ensure_ascii=False))
PY
  exit 0
fi

# Portable single-flight lock so concurrent bulk downloads never stack up and choke AGY's tunnel
LOCK_DIR="/tmp/agy2cdx_safe_dl.lock.d"
LOCK_ACQUIRED=0
cleanup() {
  if [[ "${LOCK_ACQUIRED}" -eq 1 ]]; then
    rmdir "${LOCK_DIR}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

WAITED=0
while ! mkdir "${LOCK_DIR}" 2>/dev/null; do
  if [[ "${WAITED}" -eq 0 ]]; then
    echo "[agy2cdx] Another bulk download is active; waiting for single-flight lock to protect AGY tunnel..." >&2
  fi
  sleep 2
  WAITED=$((WAITED + 2))
  if [[ "${WAITED}" -ge 600 ]]; then
    echo "ERROR: Timed out waiting for single-flight download lock (${LOCK_DIR})." >&2
    exit 1
  fi
done
LOCK_ACQUIRED=1

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${ENV_ARGS[@]}" "${RUN_ARR[@]}" > "${LOG_FILE}" 2>&1
  echo "[agy2cdx] Tunnel-safe download completed. Log: ${LOG_FILE}"
else
  env ${UNSET_ARGS[@]+"${UNSET_ARGS[@]}"} "${ENV_ARGS[@]}" "${RUN_ARR[@]}"
fi

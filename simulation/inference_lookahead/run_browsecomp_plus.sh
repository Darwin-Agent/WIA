#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Inference lookahead on BrowseComp-Plus (paper setting).
The complete 830-question validation set, at most 30 turns, 3 candidate actions
per step, policy temperature 1.0 and top-p 0.95, world model temperature 0.6 and
top-p 0.95, three-way correctness judge on the policy service.
Configure through environment variables; extra arguments are forwarded to the
runner. Set SCRIPT=baseline to run browsecomp_plus_baseline.py instead.
USAGE
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

# BrowseComp-Plus validation questions.
BROWSE_COMP_PLUS_VAL_FILE="${BROWSE_COMP_PLUS_VAL_FILE:-<PATH_TO_BROWSE_COMP_PLUS_VAL_JSONL>}"

# Policy / selector / judge service (OpenAI-compatible).
POLICY_BASE_URL="${POLICY_BASE_URL:-https://<POLICY_API_HOST>/v1}"
POLICY_MODEL="${POLICY_MODEL:-DeepSeek-V4-Pro}"
POLICY_API_KEY="${POLICY_API_KEY:-}"
POLICY_API_KEY_FILE="${POLICY_API_KEY_FILE:-<PATH_TO_POLICY_API_KEY_FILE>}"
POLICY_API_KEY_INDEX="${POLICY_API_KEY_INDEX:-1}"
POLICY_TEMPERATURE="${POLICY_TEMPERATURE:-1.0}"
POLICY_TOP_P="${POLICY_TOP_P:-0.95}"

# BrowseComp-Plus retrieval services.
BROWSE_COMP_PLUS_SEARCH_URL="${BROWSE_COMP_PLUS_SEARCH_URL:-http://<BROWSE_COMP_PLUS_SEARCH_HOST>:<BROWSE_COMP_PLUS_SEARCH_PORT>}"
BROWSE_COMP_PLUS_CONTENT_URL="${BROWSE_COMP_PLUS_CONTENT_URL:-http://<BROWSE_COMP_PLUS_CONTENT_HOST>:<BROWSE_COMP_PLUS_CONTENT_PORT>}"

# World model service (OpenAI-compatible, comma-separated base URL list).
WORLD_MODEL_BASE_URLS="${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"
WORLD_MODEL_MODEL="${WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"
WORLD_MODEL_API_KEY="${WORLD_MODEL_API_KEY:-EMPTY}"
WORLD_MODEL_TEMPERATURE="${WORLD_MODEL_TEMPERATURE:-0.6}"
WORLD_MODEL_TOP_P="${WORLD_MODEL_TOP_P:-0.95}"
WORLD_MODEL_MAX_TOKENS="${WORLD_MODEL_MAX_TOKENS:-4096}"

SCRIPT="${SCRIPT:-lookahead}"
MAX_TURNS="${MAX_TURNS:-30}"
CONCURRENCY="${CONCURRENCY:-8}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/browsecomp_plus_${SCRIPT}}"

case "${SCRIPT}" in
  lookahead) RUNNER="${SCRIPT_DIR}/browsecomp_plus_lookahead.py" ;;
  baseline) RUNNER="${SCRIPT_DIR}/browsecomp_plus_baseline.py" ;;
  *) echo "SCRIPT must be lookahead or baseline" >&2; exit 1 ;;
esac

export POLICY_BASE_URL POLICY_MODEL POLICY_API_KEY POLICY_API_KEY_FILE POLICY_API_KEY_INDEX
export BROWSE_COMP_PLUS_VAL_FILE BROWSE_COMP_PLUS_SEARCH_URL BROWSE_COMP_PLUS_CONTENT_URL
export WORLD_MODEL_BASE_URLS WORLD_MODEL_MODEL WORLD_MODEL_API_KEY
export AGENTIC_RL_WORLD_MODEL_BASE_URL="${WORLD_MODEL_BASE_URLS}"
export AGENTIC_RL_WORLD_MODEL_MODEL="${WORLD_MODEL_MODEL}"
export AGENTIC_RL_WORLD_MODEL_API_KEY="${WORLD_MODEL_API_KEY}"
export AGENTIC_RL_WORLD_MODEL_TEMPERATURE="${WORLD_MODEL_TEMPERATURE}"
export AGENTIC_RL_WORLD_MODEL_TOP_P="${WORLD_MODEL_TOP_P}"
export AGENTIC_RL_WORLD_MODEL_MAX_TOKENS="${WORLD_MODEL_MAX_TOKENS}"
export NO_PROXY="${NO_PROXY:-*}"
export no_proxy="${NO_PROXY}"

exec python3 -u "${RUNNER}" \
  --data-file "${BROWSE_COMP_PLUS_VAL_FILE}" \
  --key-file "${POLICY_API_KEY_FILE}" \
  --key-index "${POLICY_API_KEY_INDEX}" \
  --model "${POLICY_MODEL}" \
  --api-base-url "${POLICY_BASE_URL}" \
  --search-url "${BROWSE_COMP_PLUS_SEARCH_URL}" \
  --content-url "${BROWSE_COMP_PLUS_CONTENT_URL}" \
  --max-turns "${MAX_TURNS}" \
  --temperature "${POLICY_TEMPERATURE}" \
  --top-p "${POLICY_TOP_P}" \
  --concurrency "${CONCURRENCY}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"

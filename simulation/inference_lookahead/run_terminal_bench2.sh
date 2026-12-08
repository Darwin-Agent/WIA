#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Inference lookahead on TerminalBench-2 (paper setting).
89 tasks, at most 50 turns, 3 candidate actions per step, policy temperature 1.0
and top-p 0.95, world model temperature 0.6 and top-p 0.95, lookahead enabled
from the third shell action, one episode per task.
Configure through environment variables; extra arguments are forwarded to
terminal_bench2_lookahead.py. Set MODE=normal for the baseline policy run.
USAGE
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

# Sandbox runtime endpoints.
SANDBOX_MASTER_URL="${SANDBOX_MASTER_URL:-http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>}"
SANDBOX_WORKER_URL="${SANDBOX_WORKER_URL:-}"

# Policy / selector service (OpenAI-compatible).
POLICY_BASE_URL="${POLICY_BASE_URL:-https://<POLICY_API_HOST>/v1}"
POLICY_MODEL="${POLICY_MODEL:-DeepSeek-V4-Pro}"
POLICY_API_KEY="${POLICY_API_KEY:-}"
POLICY_API_KEY_FILE="${POLICY_API_KEY_FILE:-<PATH_TO_POLICY_API_KEY_FILE>}"
POLICY_API_KEY_INDEX="${POLICY_API_KEY_INDEX:-1}"
POLICY_TEMPERATURE="${POLICY_TEMPERATURE:-1.0}"
POLICY_TOP_P="${POLICY_TOP_P:-0.95}"

# World model service (OpenAI-compatible, comma-separated base URL list).
WORLD_MODEL_BASE_URLS="${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"
WORLD_MODEL_MODEL="${WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"
WORLD_MODEL_API_KEY="${WORLD_MODEL_API_KEY:-EMPTY}"
WORLD_MODEL_TEMPERATURE="${WORLD_MODEL_TEMPERATURE:-0.6}"
WORLD_MODEL_TOP_P="${WORLD_MODEL_TOP_P:-0.95}"
WORLD_MODEL_MAX_TOKENS="${WORLD_MODEL_MAX_TOKENS:-4096}"

MODE="${MODE:-world_model}"
POLICY_SAMPLES="${POLICY_SAMPLES:-3}"
MAX_ACTIONS="${MAX_ACTIONS:-50}"
EPOCHS="${EPOCHS:-1}"
CONCURRENCY="${CONCURRENCY:-16}"
WORLD_MODEL_START_TURN="${WORLD_MODEL_START_TURN:-3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs/terminal_bench2_${MODE}}"
RUN_ID="${RUN_ID:-terminal-bench2-${MODE}}"

export POLICY_BASE_URL POLICY_MODEL POLICY_API_KEY POLICY_API_KEY_FILE POLICY_API_KEY_INDEX
export WORLD_MODEL_BASE_URLS WORLD_MODEL_MODEL WORLD_MODEL_API_KEY
export NO_PROXY="${NO_PROXY:-*}"
export no_proxy="${NO_PROXY}"

EXTRA_WORKER=()
if [[ -n "${SANDBOX_WORKER_URL}" ]]; then
  EXTRA_WORKER=(--worker-base-url "${SANDBOX_WORKER_URL}")
fi

exec python3 -u "${SCRIPT_DIR}/terminal_bench2_lookahead.py" \
  --master-url "${SANDBOX_MASTER_URL}" \
  "${EXTRA_WORKER[@]}" \
  --output-root "${OUTPUT_ROOT}" \
  --mode "${MODE}" \
  --epochs "${EPOCHS}" \
  --concurrency "${CONCURRENCY}" \
  --max-actions "${MAX_ACTIONS}" \
  --policy-tool-calls \
  --temperature "${POLICY_TEMPERATURE}" \
  --top-p "${POLICY_TOP_P}" \
  --policy-samples "${POLICY_SAMPLES}" \
  --world-model-base-urls "${WORLD_MODEL_BASE_URLS}" \
  --world-model-model "${WORLD_MODEL_MODEL}" \
  --world-model-api-key "${WORLD_MODEL_API_KEY}" \
  --world-model-max-tokens "${WORLD_MODEL_MAX_TOKENS}" \
  --world-model-temperature "${WORLD_MODEL_TEMPERATURE}" \
  --world-model-top-p "${WORLD_MODEL_TOP_P}" \
  --world-model-start-turn "${WORLD_MODEL_START_TURN}" \
  --run-id "${RUN_ID}" \
  "$@"

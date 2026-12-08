#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Simulation SFT sampling: a teacher policy proposes actions, the world model
predicts the observations, and the paired trajectories are written to disk.
Paper setting: the 2,310-task AWM subset, 5 attempts per task, teacher
DeepSeek-V4-Pro (fallback Qwen3.8-max), world model WIA-WM-35B-A3B at
temperature 0.6 / top-p 0.95 / 4096 max tokens, policy temperature 1.0 /
top-p 0.95, at most 50 turns per attempt.

Configure through environment variables; extra arguments are forwarded to
sample_trajectories.py. Score the result with score_trajectories.py, convert it
with convert_trajectories_to_sft.py and add token counts with
add_sft_token_counts.py --drop-longest-percent 1.

For the TAU-2 variant, sample the complement task file as well, for example:
  TASK_FILE=outputs/train_complement.jsonl OUTPUT_DIR=outputs/trajectories_complement \
  ROUNDS=3 SAMPLER=complement bash run_sampling.sh

SAMPLER selects the sampler: trajectories (default, sample_trajectories.py)
or complement (sample_complement.py, the compact world-model prompts used for
the complement task file).
USAGE
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
SIM_RL_ROOT="${SIM_RL_ROOT:-${SCRIPT_DIR}/../sim_rl}"

TASK_FILE="${TASK_FILE:-${SIM_RL_ROOT}/prepared_awm/train_tools_lt30.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/trajectories}"
LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
ROUNDS="${ROUNDS:-5}"
MAX_TURNS="${MAX_TURNS:-50}"
CONCURRENCY="${CONCURRENCY:-32}"
SAMPLER="${SAMPLER:-trajectories}"

case "${SAMPLER}" in
  trajectories) SAMPLER_SCRIPT="${SCRIPT_DIR}/sample_trajectories.py" ;;
  complement) SAMPLER_SCRIPT="${SCRIPT_DIR}/sample_complement.py" ;;
  *) echo "SAMPLER must be trajectories or complement" >&2; exit 1 ;;
esac

# Teacher policy service (OpenAI-compatible).
POLICY_BASE_URL="${POLICY_BASE_URL:-https://<POLICY_API_HOST>/v1}"
POLICY_MODEL="${POLICY_MODEL:-DeepSeek-V4-Pro}"
POLICY_FALLBACK_MODEL="${POLICY_FALLBACK_MODEL:-Qwen3.8-max}"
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

export POLICY_BASE_URL POLICY_MODEL POLICY_FALLBACK_MODEL POLICY_API_KEY
export POLICY_API_KEY_FILE POLICY_API_KEY_INDEX
export WORLD_MODEL_BASE_URLS WORLD_MODEL_MODEL WORLD_MODEL_API_KEY
export PYTHONPATH="${SIM_RL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export NO_PROXY="${NO_PROXY:-*}"
export no_proxy="${NO_PROXY}"

if [[ ! -f "${TASK_FILE}" ]]; then
  echo "task file not found: ${TASK_FILE}" >&2
  exit 1
fi
if [[ -z "${POLICY_API_KEY}" && ! -f "${POLICY_API_KEY_FILE}" ]]; then
  echo "set POLICY_API_KEY or point POLICY_API_KEY_FILE at a key file" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"
RUN_LOG="${RUN_LOG:-${LOG_DIR}/sampling.$(date +%Y%m%d-%H%M%S).log}"

COMMAND=(
  python3 -u "${SAMPLER_SCRIPT}"
  --task-file "${TASK_FILE}"
  --output-dir "${OUTPUT_DIR}"
  --rounds "${ROUNDS}"
  --max-turns "${MAX_TURNS}"
  --concurrency "${CONCURRENCY}"
  --api-base-url "${POLICY_BASE_URL}"
  --api-key-file "${POLICY_API_KEY_FILE}"
  --api-key-index "${POLICY_API_KEY_INDEX}"
  --model "${POLICY_MODEL}"
  --fallback-model "${POLICY_FALLBACK_MODEL}"
  --agent-temperature "${POLICY_TEMPERATURE}"
  --agent-top-p "${POLICY_TOP_P}"
  --world-model-urls "${WORLD_MODEL_BASE_URLS}"
  --world-model "${WORLD_MODEL_MODEL}"
  --world-model-api-key "${WORLD_MODEL_API_KEY}"
  --world-temperature "${WORLD_MODEL_TEMPERATURE}"
  --world-top-p "${WORLD_MODEL_TOP_P}"
  --world-max-tokens "${WORLD_MODEL_MAX_TOKENS}"
  --resume
)

echo "log=${RUN_LOG}" >&2
exec "${COMMAND[@]}" "$@" 2>&1 | tee -a "${RUN_LOG}"

#!/usr/bin/env bash
set -euo pipefail
trap 'echo "simulation RL failed at line ${LINENO} with exit code $?" >&2' ERR

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Simulation RL: train Qwen3.5-4B on the AWM 2,310-task subset with Miles/GSPO.
Paper setting: 8 nodes, 32 actor GPUs + 32 rollout GPUs, TP2/PP1/CP4,
64 prompts x 8 samples = global batch 512, 20 turns per episode, lr 1e-6,
rollout temperature 1.0, world model temperature 0.6 / top-p 0.95,
reward = 0.8 * judge + 0.2 * format.

Configure through environment variables; only --help is accepted.
Required: MILES_ROOT (Miles checkout), POLICY_MODEL_PATH (local HF checkpoint),
WORLD_MODEL_BASE_URLS and WM_JUDGE_BASE_URL (OpenAI-compatible services).
Multi-node runs additionally need MASTER_ADDR, or HOSTFILE with one worker IP
per line, or the scheduler-provided WORLD_SIZE/RANK.
SIM_RL_AGENTIC_FLAGS=0 drops the agentic generate/agent/session/router flags,
and SIM_RL_PERF_FLAGS=0 drops the loss-recompute and fusion flags; use them when
the Miles build does not declare those options.
USAGE
  exit 0
fi
if (( $# != 0 )); then
  echo "Configure this launcher through environment variables; only --help is accepted" >&2
  exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"

# --- Frameworks and checkpoints -------------------------------------------
MILES_ROOT="${MILES_ROOT:-${PROJECT_ROOT}/rl_miles}"
if [[ -z "${MILES_ROOT}" || ! -d "${MILES_ROOT}" ]]; then
  echo "MILES_ROOT must point to the Miles environment: ${MILES_ROOT}" >&2
  exit 1
fi
POLICY_MODEL_PATH="${POLICY_MODEL_PATH:-${PROJECT_ROOT}/models/qwen35_4b}"
AWM_DATA_DIR="${AWM_DATA_DIR:-${SCRIPT_DIR}/datasets/awm}"
AWM_PREPARED_ROOT="${AWM_PREPARED_ROOT:-${SCRIPT_DIR}/prepared_awm}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs}"

# --- Topology (paper setting: 8 nodes, 32 actor + 32 rollout GPUs) ---------
ACTOR_NUM_NODES="${ACTOR_NUM_NODES:-4}"
ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE:-8}"
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-32}"
EXPECTED_ACTOR_GPUS=32
EXPECTED_ROLLOUT_GPUS=32
TP_DEFAULT="${TP_DEFAULT:-2}"
PP_DEFAULT="${PP_DEFAULT:-1}"
CP_DEFAULT="${CP_DEFAULT:-4}"
EP_DEFAULT="${EP_DEFAULT:-1}"
ETP_DEFAULT="${ETP_DEFAULT:-1}"

LOG_DIR="${LOG_DIR:-${SCRIPT_DIR}/logs}"
mkdir -p "${LOG_DIR}" "${OUTPUT_ROOT}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/run_sim_rl.$(date +%Y%m%d-%H%M%S).log}"
exec > >(tee -a "${LOG_FILE}") 2>&1

if [[ -f "${MILES_ROOT}/official_env.sh" ]]; then
  # shellcheck disable=SC1091
  source "${MILES_ROOT}/official_env.sh"
fi
export MILES_CODE_ROOT="${MILES_ROOT}"
if [[ -n "${MILES_EXTRA_PYTHONPATH:-}" ]]; then
  export MILES_EXTRA_PYTHONPATH="${MILES_EXTRA_PYTHONPATH}:${SCRIPT_DIR}"
else
  export MILES_EXTRA_PYTHONPATH="${SCRIPT_DIR}"
fi

export MODEL_TAG="${MODEL_TAG:-qwen3.5-4B}"
export MODEL_HF_DEFAULT="${MODEL_HF_DEFAULT:-${POLICY_MODEL_PATH}}"
export SAVE_DEFAULT="${SAVE_DEFAULT:-${OUTPUT_ROOT}}"
export AGENTIC_RL_ROLLOUT_OUTPUT_DIR="${AGENTIC_RL_ROLLOUT_OUTPUT_DIR:-${OUTPUT_ROOT}}"
export ROLLOUT_OUTPUT_DIR="${ROLLOUT_OUTPUT_DIR:-${AGENTIC_RL_ROLLOUT_OUTPUT_DIR}}"

export COLOCATE="0"
export TRAIN_DRIVER="train_async.py"
export ACTOR_NUM_NODES="${ACTOR_NUM_NODES}"
export ACTOR_NUM_GPUS_PER_NODE="${ACTOR_NUM_GPUS_PER_NODE}"
export ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS}"
export RESOURCE_GPU="${RESOURCE_GPU:-8}"
export RAY_NUM_GPUS="${RAY_NUM_GPUS:-8}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export RAY_STOP_BEFORE_START="${RAY_STOP_BEFORE_START:-1}"

export TP_DEFAULT PP_DEFAULT CP_DEFAULT EP_DEFAULT ETP_DEFAULT
export DECODER_LAST_PIPELINE_NUM_LAYERS_DEFAULT=""
export MAX_TOKENS_PER_GPU_DEFAULT="${MAX_TOKENS_PER_GPU_DEFAULT:-12288}"
export LOG_PROBS_MAX_TOKENS_PER_GPU_DEFAULT="${LOG_PROBS_MAX_TOKENS_PER_GPU_DEFAULT:-12288}"
export LOG_PROBS_CHUNK_SIZE="${LOG_PROBS_CHUNK_SIZE:-4096}"
export ROLLOUT_GPUS_PER_ENGINE_DEFAULT="${ROLLOUT_GPUS_PER_ENGINE_DEFAULT:-1}"

# --- Sequence and batch configuration --------------------------------------
export SEQ_LEN="${SEQ_LEN:-40960}"
export MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-16384}"
export MAX_RESPONSE_TOKENS="${MAX_RESPONSE_TOKENS:-8192}"
export EVAL_MAX_PROMPT_TOKENS="${EVAL_MAX_PROMPT_TOKENS:-16384}"
export EVAL_MAX_CONTEXT_LEN="${EVAL_MAX_CONTEXT_LEN:-40960}"
export EVAL_MAX_RESPONSE_LEN="${EVAL_MAX_RESPONSE_LEN:-8192}"

export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-64}"
export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-8}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-512}"
export EVAL_GLOBAL_BATCH_SIZE="${EVAL_GLOBAL_BATCH_SIZE:-256}"
export ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
export ROLLOUT_STOP_TOKEN_IDS="${ROLLOUT_STOP_TOKEN_IDS:-248046}"
export N_SAMPLES_PER_EVAL_PROMPT="${N_SAMPLES_PER_EVAL_PROMPT:-1}"
export NUM_ROLLOUT="${NUM_ROLLOUT:-}"
export NUM_EPOCH="${NUM_EPOCH:-3}"
export LEARNING_RATE="${LEARNING_RATE:-1e-6}"

# --- Agent, rollout and reward components ---------------------------------
export MILES_DATA_SOURCE_PATH="${MILES_DATA_SOURCE_PATH:-awm_rl.data_source.AWMRLJsonlDataSource}"
export CUSTOM_RM_PATH="${CUSTOM_RM_PATH:-awm_rl.reward.custom_rm}"
export ROLLOUT_FUNCTION_PATH="${ROLLOUT_FUNCTION_PATH:-awm_rl.fully_async_rollout.JsonlFullyAsyncRolloutFn}"
export EVAL_FUNCTION_PATH="${EVAL_FUNCTION_PATH:-awm_rl.fully_async_rollout.JsonlFullyAsyncRolloutFn}"
# Optional hooks: only Miles builds that expose custom generate/agent function paths read these.
export CUSTOM_GENERATE_FUNCTION_PATH="${CUSTOM_GENERATE_FUNCTION_PATH:-miles.rollout.generate_hub.agentic_tool_call.generate}"
export CUSTOM_AGENT_FUNCTION_PATH="${CUSTOM_AGENT_FUNCTION_PATH:-awm_rl.agent.run_agent}"
export AGENTIC_RL_MAX_TURNS="${AGENTIC_RL_MAX_TURNS:-20}"
export AGENTIC_RL_MAX_TOOL_CALLS_PER_TURN="${AGENTIC_RL_MAX_TOOL_CALLS_PER_TURN:-1}"

# --- World model service (simulation environment) --------------------------
WORLD_MODEL_BASE_URLS="${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"
export AGENTIC_RL_USE_WORLD_MODEL="${AGENTIC_RL_USE_WORLD_MODEL:-1}"
export AGENTIC_RL_WORLD_MODEL_BASE_URL="${AGENTIC_RL_WORLD_MODEL_BASE_URL:-${WORLD_MODEL_BASE_URLS}}"
export AGENTIC_RL_WORLD_MODEL_MODEL="${AGENTIC_RL_WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"
export AGENTIC_RL_WORLD_MODEL_API_KEY="${AGENTIC_RL_WORLD_MODEL_API_KEY:-EMPTY}"
export AGENTIC_RL_WORLD_MODEL_MAX_TOKENS="${AGENTIC_RL_WORLD_MODEL_MAX_TOKENS:-4096}"
export AGENTIC_RL_WORLD_MODEL_TEMPERATURE="${AGENTIC_RL_WORLD_MODEL_TEMPERATURE:-0.6}"
export AGENTIC_RL_WORLD_MODEL_TOP_P="${AGENTIC_RL_WORLD_MODEL_TOP_P:-0.95}"

# --- Trajectory judge service ---------------------------------------------
export WM_JUDGE_MODEL="${WM_JUDGE_MODEL:-DeepSeek-V4-Flash}"
export WM_JUDGE_BASE_URL="${WM_JUDGE_BASE_URL:-http://<JUDGE_HOST>:<JUDGE_PORT>/v1}"
export WM_JUDGE_API_KEY="${WM_JUDGE_API_KEY:-EMPTY}"
export WM_JUDGE_MAX_TOKENS="${WM_JUDGE_MAX_TOKENS:-64}"
export WM_JUDGE_CONCURRENCY="${WM_JUDGE_CONCURRENCY:-128}"
export JUDGE_MODEL="${WM_JUDGE_MODEL}"
export JUDGE_BASE_URL="${WM_JUDGE_BASE_URL}"
export JUDGE_API_KEY="${WM_JUDGE_API_KEY}"
export JUDGE_MAX_TOKENS="${WM_JUDGE_MAX_TOKENS}"
export JUDGE_CONCURRENCY="${WM_JUDGE_CONCURRENCY}"

# --- Data -----------------------------------------------------------------
export MILES_PROMPT_DATA="${MILES_PROMPT_DATA:-${AWM_PREPARED_ROOT}/train_tools_lt30.jsonl}"
export EVAL_DATA="${EVAL_DATA:-${AWM_PREPARED_ROOT}/val.jsonl}"
export AGENTIC_RL_EVAL_DATA_PATH="${EVAL_DATA}"
export TAU2_ROOT="${TAU2_ROOT:-<PATH_TO_TAU2_BENCH_VERIFIED>}"
export TAU2_SPLIT="${TAU2_SPLIT:-base}"
export TAU2_DOMAINS="${TAU2_DOMAINS:-airline,retail,telecom}"
export EVAL_INPUT_KEY="${EVAL_INPUT_KEY:-prompt}"
export EVAL_LABEL_KEY="${EVAL_LABEL_KEY:-label}"
export MILES_PROMPT_DATA_LIMIT="${MILES_PROMPT_DATA_LIMIT:-}"
export MILES_LOAD="${MILES_LOAD:-${MODEL_HF_DEFAULT}}"
export MILES_HF_CHECKPOINT="${MILES_HF_CHECKPOINT:-${MODEL_HF_DEFAULT}}"

# --- Runtime knobs --------------------------------------------------------
export SGLANG_MEM_FRACTION_STATIC="${SGLANG_MEM_FRACTION_STATIC:-0.8}"
export SGLANG_MAX_RUNNING_REQUESTS="${SGLANG_MAX_RUNNING_REQUESTS:-8}"
export SGLANG_SERVER_CONCURRENCY="${SGLANG_SERVER_CONCURRENCY:-8}"
export SGLANG_QWEN3_5_TEXT_ONLY="1"
# Optional pass-throughs: they only take effect on runtimes that expose these knobs.
export AGENTIC_RL_DISABLE_JUDGE_TOOLCHECK="${AGENTIC_RL_DISABLE_JUDGE_TOOLCHECK:-1}"
export CROSS_ENTROPY_LOSS_FUSION="${CROSS_ENTROPY_LOSS_FUSION:-1}"
export CROSS_ENTROPY_FUSION_IMPL="${CROSS_ENTROPY_FUSION_IMPL:-linear}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-20}"
export LOG_INTERVAL="${LOG_INTERVAL:-1}"

# --- Cluster bootstrap ----------------------------------------------------
HOSTFILE_DEFAULT="${SCRIPT_DIR}/hostfile_8nodes.txt"
if [[ -n "${HOSTFILE:-}" ]]; then
  export HOSTFILE
elif [[ -n "${WORLD_SIZE:-}" && -n "${RANK:-}" ]]; then
  unset HOSTFILE
else
  HOSTFILE="${HOSTFILE_DEFAULT}"
  export HOSTFILE
fi
MASTER_ADDR="${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}"
export MASTER_ADDR
export MASTER_PORT="${MASTER_PORT:-23456}"
export WORLD_SIZE="${WORLD_SIZE:-}"
export RANK="${RANK:-}"

if [[ -n "${HOSTFILE:-}" && ! -f "${HOSTFILE}" ]]; then
  echo "HOSTFILE not found: ${HOSTFILE}" >&2
  echo "Create a file with worker IPs, one per line, excluding the master." >&2
  exit 1
fi
if [[ "${MASTER_ADDR}" == "127.0.0.1" || "${MASTER_ADDR}" == "localhost" || -z "${MASTER_ADDR}" ]]; then
  echo "MASTER_ADDR must be the reachable master node IP, got '${MASTER_ADDR}'" >&2
  exit 1
fi

is_positive_integer() { [[ "${1}" =~ ^[1-9][0-9]*$ ]]; }

validate_config() {
  for pair in \
    "TP:${TP_DEFAULT}" "PP:${PP_DEFAULT}" "CP:${CP_DEFAULT}" \
    "EP:${EP_DEFAULT}" "ETP:${ETP_DEFAULT}" \
    "ACTOR_GPUS:${ACTOR_NUM_GPUS_PER_NODE}" "ROLLOUT_GPUS:${ROLLOUT_NUM_GPUS}" \
    "RESOURCE_GPU:${RESOURCE_GPU}" "GLOBAL_BATCH_SIZE:${GLOBAL_BATCH_SIZE}" \
    "ROLLOUT_BATCH_SIZE:${ROLLOUT_BATCH_SIZE}" "N_SAMPLES_PER_PROMPT:${N_SAMPLES_PER_PROMPT}"; do
    key="${pair%%:*}"; value="${pair#*:}"
    is_positive_integer "${value}" || { echo "${key} must be a positive integer, got: ${value}" >&2; return 1; }
  done
  (( GLOBAL_BATCH_SIZE == ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT )) || {
    echo "GLOBAL_BATCH_SIZE must equal ROLLOUT_BATCH_SIZE * N_SAMPLES_PER_PROMPT" >&2
    return 1
  }
  (( SEQ_LEN % CP_DEFAULT == 0 )) || {
    echo "SEQ_LEN=${SEQ_LEN} must be divisible by CP=${CP_DEFAULT}" >&2
    return 1
  }
  (( ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE == EXPECTED_ACTOR_GPUS )) || {
    echo "Expected ${EXPECTED_ACTOR_GPUS} actor GPUs, got $((ACTOR_NUM_NODES * ACTOR_NUM_GPUS_PER_NODE))" >&2
    return 1
  }
  (( ROLLOUT_NUM_GPUS == EXPECTED_ROLLOUT_GPUS )) || {
    echo "Expected ${EXPECTED_ROLLOUT_GPUS} rollout GPUs, got ${ROLLOUT_NUM_GPUS}" >&2
    return 1
  }
  [[ -f "${MILES_HF_CHECKPOINT}/config.json" ]] || {
    echo "MILES_HF_CHECKPOINT is not a local HF checkpoint: ${MILES_HF_CHECKPOINT}" >&2
    return 1
  }
}

validate_config

# --- Data preparation (only when the prepared files are missing) -----------
if [[ ! -f "${MILES_PROMPT_DATA}" || ! -f "${EVAL_DATA}" || "${REBUILD_AGENTIC_RL_DATA:-0}" == "1" ]]; then
  PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/download_awm_data.py" --data-dir "${AWM_DATA_DIR}"
  PREPARE_ARGS=(--data-dir "${AWM_DATA_DIR}" --output-dir "${AWM_PREPARED_ROOT}")
  if [[ -n "${AWM_PREPARE_LIMIT_ENVS:-}" ]]; then
    PREPARE_ARGS+=(--limit-envs "${AWM_PREPARE_LIMIT_ENVS}")
  fi
  PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" AWM_DATA_DIR="${AWM_DATA_DIR}" python3 "${SCRIPT_DIR}/prepare_awm_data.py" "${PREPARE_ARGS[@]}"
  PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/prepare_train_subset.py" --prepared-root "${AWM_PREPARED_ROOT}"
  PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/prepare_tau2_val.py" \
    --tau2-root "${TAU2_ROOT}" \
    --output "${AWM_PREPARED_ROOT}/val.jsonl" \
    --split "${TAU2_SPLIT}" \
    --domains "${TAU2_DOMAINS}"
fi

if [[ "${PREFLIGHT_ENABLED:-1}" != "0" && "${PREFLIGHT_ENABLED:-1}" != "false" ]]; then
  PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/preflight_experiment.py" \
    --project-root "${SCRIPT_DIR}" \
    --cpt-model "${MILES_HF_CHECKPOINT}" \
    --prepared-dir "${AWM_PREPARED_ROOT}" \
    --train-file "${MILES_PROMPT_DATA}" \
    --judge-url "${WM_JUDGE_BASE_URL}" \
    --require-gpu \
    --skip-services
fi

# --- Miles driver flags ----------------------------------------------------
# The paper configuration needs a Miles build that exposes the agentic
# tool-call generate hub, the session server and the router. Not every
# run_gspo.sh declares those flags, so each group can be switched off.
AGENTIC_ARGS=()
if [[ "${SIM_RL_AGENTIC_FLAGS:-1}" != "0" && "${SIM_RL_AGENTIC_FLAGS:-1}" != "false" ]]; then
  AGENTIC_ARGS+=(
    --custom-generate-function-path "${CUSTOM_GENERATE_FUNCTION_PATH}"
    --custom-agent-function-path "${CUSTOM_AGENT_FUNCTION_PATH}"
    --use-session-server "${SIM_RL_SESSION_SERVER:-v2}"
    --session-message-matcher "${SIM_RL_SESSION_MESSAGE_MATCHER:-loose_tool_call}"
    --tito-model "${SIM_RL_TITO_MODEL:-qwen35}"
    --use-miles-router
  )
  if ! grep -qF -- "--custom-generate-function-path" "${MILES_ROOT}/run_gspo.sh"; then
    echo "note: ${MILES_ROOT}/run_gspo.sh does not declare --custom-generate-function-path." >&2
    echo "      simulation RL needs a Miles build with the agentic tool-call generate hub;" >&2
    echo "      set SIM_RL_AGENTIC_FLAGS=0 to launch without those hooks." >&2
  fi
fi

PERF_ARGS=()
if [[ "${SIM_RL_PERF_FLAGS:-1}" != "0" && "${SIM_RL_PERF_FLAGS:-1}" != "false" ]]; then
  PERF_ARGS+=(--recompute-loss-function)
  if [[ "${CROSS_ENTROPY_LOSS_FUSION}" == "1" || "${CROSS_ENTROPY_LOSS_FUSION}" == "true" ]]; then
    PERF_ARGS+=(--cross-entropy-loss-fusion)
  fi
  PERF_ARGS+=(--cross-entropy-fusion-impl "${CROSS_ENTROPY_FUSION_IMPL}")
fi

# SEQ_LEN is exported above; run_gspo.sh maps it to the sequence-length flags.
exec bash "${MILES_ROOT}/run_gspo.sh" \
  ${AGENTIC_ARGS[@]+"${AGENTIC_ARGS[@]}"} \
  ${PERF_ARGS[@]+"${PERF_ARGS[@]}"}

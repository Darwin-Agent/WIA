#!/usr/bin/env bash
set -u

# Offline evaluation for simulation SFT and simulation RL checkpoints.
#
# One checkpoint is served by a local SGLang server and evaluated with the
# official benchmark evaluators invoked by `awm bench`:
#   * BFCL-v3 (4,441 tasks) with max_turns=20
#   * TAU-2 base split (278 tasks) with max_turns=20
# The TAU-2 user simulator runs on a separately deployed LLM service.

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Simulation SFT / RL evaluation: BFCL-v3 and TAU-2 with the direct 20-turn
protocol. Configure through environment variables; extra arguments are ignored.
Required: MODEL_PATH (local HF checkpoint), AWM_DIR (AWM checkout providing the
`awm` CLI and its vendored BFCL-v3 / TAU-2 data), SGLANG_PYTHON and SGLANG_REPO.
TAU-2 additionally needs TAU2_USER_SIM_LLM_BASE_URL for the user simulator.
USAGE
  exit 0
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy 2>/dev/null || true
export NO_PROXY='*'
export no_proxy='*'

# --- External benchmark harness (AWM) and inference runtime ---------------
AWM_DIR="${AWM_DIR:-${PROJECT_ROOT}/third_party/AWM}"
AWM_BIN="${AWM_BIN:-${AWM_DIR}/.venv/bin/awm}"
VENV_ACTIVATE="${VENV_ACTIVATE:-${AWM_DIR}/.venv/bin/activate}"
SGLANG_PYTHON="${SGLANG_PYTHON:-${PROJECT_ROOT}/rl_miles/.venv-official/bin/python}"
SGLANG_REPO="${SGLANG_REPO:-${PROJECT_ROOT}/rl_miles/sglang-miles}"
VENV_SITE="${VENV_SITE:-${PROJECT_ROOT}/rl_miles/.venv-official/lib/python3.12/site-packages}"

# --- Evaluated checkpoint -------------------------------------------------
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/models/qwen35_4b}"
MODEL_NAME="${MODEL_NAME:-$(basename -- "${MODEL_PATH}")}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/eval_outputs/eval_$(date +%Y%m%d-%H%M%S)}"
LOG_ROOT="${LOG_ROOT:-${SCRIPT_DIR}/logs/eval_$(date +%Y%m%d-%H%M%S)}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-39001}"
TP_SIZE="${TP_SIZE:-8}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-81920}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.80}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

# --- Protocol (paper setting: direct 20-turn evaluation) ------------------
MAX_TURNS="${MAX_TURNS:-20}"
MAX_TOOL_CALLS_PER_TURN="${MAX_TOOL_CALLS_PER_TURN:-1}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-128}"
MAX_RETRIES="${MAX_RETRIES:-3}"
TEMPERATURE="${TEMPERATURE:-1.0}"
BENCHES="${BENCHES:-bfcl,tau2}"
RESUME="${RESUME:-1}"
LIMIT="${LIMIT:-}"

BFCL_DATA_DIR="${BFCL_DATA_DIR:-${AWM_DIR}/mcp-adapted-bench/third_party/bfcl-original/bfcl_eval/data}"
BFCL_TEST_CATEGORIES="${BFCL_TEST_CATEGORIES:-all}"
TAU2_ROOT="${TAU2_ROOT:-${AWM_DIR}/mcp-adapted-bench/third_party/tau2-bench-verified}"
TAU2_DOMAINS="${TAU2_DOMAINS:-all}"
TAU2_TASK_SPLIT="${TAU2_TASK_SPLIT:-base}"

# TAU-2 user simulator service (OpenAI-compatible).
TAU2_USER_SIM_LLM_BASE_URL="${TAU2_USER_SIM_LLM_BASE_URL:-http://<USER_SIM_HOST>:<USER_SIM_PORT>/v1}"
TAU2_USER_SIM_LLM_API_KEY="${TAU2_USER_SIM_LLM_API_KEY:-EMPTY}"
TAU2_USER_SIM_LLM_MODEL="${TAU2_USER_SIM_LLM_MODEL:-DeepSeek-V4-Flash}"
TAU2_USER_SIM_LLM_MAX_TOKENS="${TAU2_USER_SIM_LLM_MAX_TOKENS:-4096}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "MODEL_PATH not found: ${MODEL_PATH}" >&2
  exit 1
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_count="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
  if (( gpu_count < TP_SIZE )); then
    echo "needs at least ${TP_SIZE} GPUs, found ${gpu_count}" >&2
    exit 1
  fi
fi

mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}"
MASTER_LOG="${MASTER_LOG:-${LOG_ROOT}/master.$(date +%Y%m%d-%H%M%S).log}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${MASTER_LOG}"
}

stop_server() {
  local pid="$1"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    log "stopping SGLang pid=${pid} port=${PORT}"
    pkill -TERM -P "${pid}" 2>/dev/null || true
    kill -TERM "${pid}" 2>/dev/null || true
    sleep 5
    pkill -KILL -P "${pid}" 2>/dev/null || true
    kill -KILL "${pid}" 2>/dev/null || true
  fi
  pkill -TERM -f "sglang.launch_server.*--port ${PORT}" 2>/dev/null || true
  sleep 3
  pkill -KILL -f "sglang.launch_server.*--port ${PORT}" 2>/dev/null || true
  for _ in $(seq 1 30); do
    if ! curl --noproxy '*' -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

start_server() {
  local model_path="$1"
  local model_name="$2"
  local sglang_log="$3"

  pkill -TERM -f "sglang.launch_server.*--port ${PORT}" 2>/dev/null || true
  sleep 3
  pkill -KILL -f "sglang.launch_server.*--port ${PORT}" 2>/dev/null || true

  export PYTHONNOUSERSITE=1
  export SGLANG_DISABLE_CUDNN_CHECK=1
  export SGLANG_QWEN3_5_TEXT_ONLY=1
  export NO_PROXY='*'
  export no_proxy='*'
  unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy 2>/dev/null || true
  local saved_py="${PYTHONPATH:-}"
  export PYTHONPATH="${SGLANG_REPO}/python:${VENV_SITE}:${saved_py}"

  : > "${sglang_log}"
  log "starting SGLang model=${model_path} served=${model_name} port=${PORT} tp=${TP_SIZE}"
  "${SGLANG_PYTHON}" -m sglang.launch_server \
    --model-path "${model_path}" \
    --served-model-name "${model_name}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --tp-size "${TP_SIZE}" \
    --context-length "${CONTEXT_LENGTH}" \
    --mem-fraction-static "${MEM_FRACTION_STATIC}" \
    --dtype bfloat16 \
    --kv-cache-dtype bf16 \
    --trust-remote-code \
    --skip-server-warmup \
    >> "${sglang_log}" 2>&1 &
  local pid=$!
  echo "${pid}" > "${LOG_ROOT}/sglang.pid"

  if [[ -z "${saved_py}" ]]; then
    unset PYTHONPATH
  else
    export PYTHONPATH="${saved_py}"
  fi
  log "SGLang pid=${pid} log=${sglang_log}"

  for _ in $(seq 1 400); do
    if curl --noproxy '*' -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
      log "SGLang ready"
      return 0
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      log "SGLang exited before ready; tail follows"
      tail -n 120 "${sglang_log}" >&2 || true
      return 1
    fi
    sleep 2
  done

  log "SGLang startup timed out; tail follows"
  tail -n 120 "${sglang_log}" >&2 || true
  return 1
}

run_bench() {
  local mode="$1"
  local output_dir="$2"
  local bench_log="$3"

  mkdir -p "${output_dir}"
  log "RUN ${mode} max_turns=${MAX_TURNS} -> ${output_dir}"

  if [[ "${RESUME}" == "1" && -f "${output_dir}/summary.json" ]]; then
    log "SKIP ${mode}: summary already exists"
    return 0
  fi

  export OPENAI_BASE_URL="http://${HOST}:${PORT}/v1"
  export OPENAI_API_KEY="EMPTY"
  export AWM_SYN_LLM_PROVIDER="openai"
  export AWM_SYN_OVERRIDE_MODEL="${MODEL_NAME}"
  export TAU2_USER_SIM_LLM_BASE_URL TAU2_USER_SIM_LLM_API_KEY
  export TAU2_USER_SIM_LLM_MODEL TAU2_USER_SIM_LLM_MAX_TOKENS

  : > "${bench_log}"
  cd "${AWM_DIR}"
  local awm_cmd=(env -u PYTHONPATH -u PYTHONHOME "${AWM_BIN}" bench)
  awm_cmd+=(--output_dir "${output_dir}")
  awm_cmd+=(--api_url "http://${HOST}:${PORT}/v1")
  awm_cmd+=(--model "${MODEL_NAME}")
  awm_cmd+=(--max_turns "${MAX_TURNS}")
  awm_cmd+=(--max_tool_calls_per_turn "${MAX_TOOL_CALLS_PER_TURN}")
  awm_cmd+=(--max_concurrency "${MAX_CONCURRENCY}")
  awm_cmd+=(--max_retries "${MAX_RETRIES}")
  awm_cmd+=(--temperature "${TEMPERATURE}")
  awm_cmd+=(--mode "${mode}")
  if [[ "${mode}" == "bfcl" ]]; then
    awm_cmd+=(--bfcl.test_categories "${BFCL_TEST_CATEGORIES}")
    awm_cmd+=(--bfcl.data_dir "${BFCL_DATA_DIR}")
  else
    awm_cmd+=(--tau2.domains "${TAU2_DOMAINS}")
    awm_cmd+=(--tau2.task_split "${TAU2_TASK_SPLIT}")
    awm_cmd+=(--tau2.tau2_root "${TAU2_ROOT}")
  fi
  if [[ -n "${LIMIT}" ]]; then
    awm_cmd+=(--limit "${LIMIT}")
  fi
  awm_cmd+=(--resume "${RESUME}")

  "${awm_cmd[@]}" >> "${bench_log}" 2>&1
}

source "${VENV_ACTIVATE}"
if ! command -v awm >/dev/null 2>&1; then
  echo "awm command not found after activating ${VENV_ACTIVATE}" >&2
  exit 1
fi
if [[ ",${BENCHES}," == *",bfcl,"* && ! -d "${BFCL_DATA_DIR}" ]]; then
  echo "BFCL data dir not found: ${BFCL_DATA_DIR}" >&2
  exit 1
fi
if [[ ",${BENCHES}," == *",tau2,"* && ! -d "${TAU2_ROOT}" ]]; then
  echo "TAU-2 root not found: ${TAU2_ROOT}" >&2
  exit 1
fi

SGLANG_LOG="${LOG_ROOT}/sglang.log"
if ! start_server "${MODEL_PATH}" "${MODEL_NAME}" "${SGLANG_LOG}"; then
  log "FAILED to start SGLang"
  exit 1
fi
SERVER_PID="$(cat "${LOG_ROOT}/sglang.pid" 2>/dev/null || true)"

STATUS=0
for bench in ${BENCHES//,/ }; do
  if run_bench "${bench}" "${OUTPUT_ROOT}/${MODEL_NAME}/${bench}_direct${MAX_TURNS}" \
      "${LOG_ROOT}/${MODEL_NAME}.${bench}_direct${MAX_TURNS}.log"; then
    log "DONE ${bench}"
  else
    log "FAILED ${bench}"
    STATUS=1
  fi
done

stop_server "${SERVER_PID}" || true
log "results under ${OUTPUT_ROOT}/${MODEL_NAME}"
exit "${STATUS}"

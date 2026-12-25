#!/usr/bin/env bash
set -euo pipefail
trap 'echo "simulation SFT failed at line ${LINENO} with exit code $?" >&2' ERR

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  cat <<'USAGE'
Simulation SFT: fine-tune the Qwen3.5-4B student policy on world-model
trajectories with ms-swift (HF backend, DeepSpeed ZeRO-3, sequence parallel 2).
Paper setting: 8 GPUs, sequence length 16384, learning rate 1e-5, cosine decay,
3% warmup, weight decay 0.1, gradient clipping 1.0, micro batch 1, accumulation
32 (effective batch 128). NUM_TRAIN_EPOCHS defaults to 2 for the BFCL-v3
trajectory variant and 1 for the TAU-2 variant.

Configure through environment variables; only --help is accepted.
Required: MODEL_PATH, DATASET_PATH, SWIFT_ROOT, SWIFT_VENV.
DRY_RUN=1 prints the resolved command without launching.
USAGE
  exit 0
fi
if (( $# != 0 )); then
  echo "Configure this launcher through environment variables; only --help is accepted" >&2
  exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"
CODE_ROOT="${CODE_ROOT:-${PROJECT_ROOT}/cpt}"
SWIFT_ROOT="${SWIFT_ROOT:-${CODE_ROOT}/ms-swift}"
SWIFT_VENV="${SWIFT_VENV:-${SCRIPT_DIR}/.venv}"
CACHE_ROOT="${CACHE_ROOT:-${PROJECT_ROOT}/cache/sim_sft}"
PLUGIN_PATH="${PLUGIN_PATH:-${PROJECT_ROOT}/sft_code/register_qwen3_5_text.py}"

MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/models/qwen35_4b}"
MODEL_TYPE="${MODEL_TYPE:-qwen3_5}"
TEMPLATE="${TEMPLATE:-qwen3_5}"
DATASET_PATH="${DATASET_PATH:-${SCRIPT_DIR}/outputs/sim_sft_agent_messages_p99_filtered.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/sft_qwen35_4b_sim_sft}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${SINGLE_NODE_MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${SINGLE_NODE_MASTER_PORT:-29514}"

# The filtered set has a 99th-percentile length of 12811 tokens; 16384 covers it.
MAX_LENGTH="${MAX_LENGTH:-16384}"
TRUNCATION_STRATEGY="${TRUNCATION_STRATEGY:-right}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
SEQUENCE_PARALLEL_SIZE="${SEQUENCE_PARALLEL_SIZE:-2}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-32}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
OPTIM="${OPTIM:-adamw_torch_fused}"
LOSS_SCALE="${LOSS_SCALE:-default}"
ATTN_IMPL="${ATTN_IMPL:-flash_attn}"
PACKING="${PACKING:-false}"
PADDING_FREE="${PADDING_FREE:-false}"
DEEPSPEED="${DEEPSPEED:-zero3}"
DATASET_NUM_PROC="${DATASET_NUM_PROC:-8}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
LOAD_FROM_CACHE_FILE="${LOAD_FROM_CACHE_FILE:-false}"
DATASET_SHUFFLE="${DATASET_SHUFFLE:-true}"
GROUP_BY_LENGTH="${GROUP_BY_LENGTH:-false}"
DDP_TIMEOUT="${DDP_TIMEOUT:-18000000}"
SAVE_STEPS="${SAVE_STEPS:-20}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-200}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
MAX_STEPS="${MAX_STEPS:-}"
TRAIN_USER_LOSS="${TRAIN_USER_LOSS:-true}"
DRY_RUN="${DRY_RUN:-false}"

if [[ ! -d "${SWIFT_ROOT}" ]]; then
  echo "ms-swift repo not found: ${SWIFT_ROOT}" >&2
  exit 1
fi
if [[ ! -f "${SWIFT_VENV}/bin/activate" ]]; then
  echo "ms-swift venv not found: ${SWIFT_VENV}" >&2
  exit 1
fi
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  echo "model config not found: ${MODEL_PATH}/config.json" >&2
  exit 1
fi
if [[ ! -f "${DATASET_PATH}" ]]; then
  echo "dataset not found: ${DATASET_PATH}" >&2
  exit 1
fi
if [[ ! -f "${PLUGIN_PATH}" ]]; then
  echo "external plugin not found: ${PLUGIN_PATH}" >&2
  exit 1
fi

IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#GPU_LIST[@]} != NPROC_PER_NODE )); then
  echo "NPROC_PER_NODE=${NPROC_PER_NODE} does not match CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" >&2
  exit 1
fi
if (( NPROC_PER_NODE % SEQUENCE_PARALLEL_SIZE != 0 )); then
  echo "NPROC_PER_NODE=${NPROC_PER_NODE} must be divisible by SEQUENCE_PARALLEL_SIZE=${SEQUENCE_PARALLEL_SIZE}" >&2
  exit 1
fi
DP_SIZE=$((NPROC_PER_NODE / SEQUENCE_PARALLEL_SIZE))
EFFECTIVE_BATCH_SIZE=$((DP_SIZE * PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))
if (( EFFECTIVE_BATCH_SIZE != 128 )); then
  echo "EFFECTIVE_BATCH_SIZE=${EFFECTIVE_BATCH_SIZE} is not 128" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}" "${CACHE_ROOT}"/{huggingface/datasets,huggingface/transformers,modelscope,xdg,tmp}
source "${SWIFT_VENV}/bin/activate"
cd "${SWIFT_ROOT}"

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy
unset USE_HF HF_ENDPOINT
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MODELSCOPE_OFFLINE=1
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_DATASETS_CACHE="${CACHE_ROOT}/huggingface/datasets"
export TRANSFORMERS_CACHE="${CACHE_ROOT}/huggingface/transformers"
export MODELSCOPE_CACHE="${CACHE_ROOT}/modelscope"
export XDG_CACHE_HOME="${CACHE_ROOT}/xdg"
export TMPDIR="${CACHE_ROOT}/tmp"
export CUDA_VISIBLE_DEVICES
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"
export TORCH_NCCL_ENABLE_MONITORING="${TORCH_NCCL_ENABLE_MONITORING:-0}"
export TORCH_NCCL_BLOCKING_WAIT="${TORCH_NCCL_BLOCKING_WAIT:-1}"
export NCCL_ASYNC_ERROR_HANDLING="${NCCL_ASYNC_ERROR_HANDLING:-1}"
export NCCL_BLOCKING_WAIT="${NCCL_BLOCKING_WAIT:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export SWIFT_SKIP_ZERO3_PARAM_INFO="${SWIFT_SKIP_ZERO3_PARAM_INFO:-1}"
export IMAGE_MAX_TOKEN_NUM="${IMAGE_MAX_TOKEN_NUM:-1024}"
export VIDEO_MAX_TOKEN_NUM="${VIDEO_MAX_TOKEN_NUM:-128}"
export FPS_MAX_FRAMES="${FPS_MAX_FRAMES:-12}"
export PYTHONUNBUFFERED=1

if [[ "${TRAIN_USER_LOSS}" == "true" ]]; then
  export SWIFT_TRAIN_USER_LOSS=1
else
  unset SWIFT_TRAIN_USER_LOSS
fi

ARGS=(
  sft
  --model "${MODEL_PATH}"
  --model_type "${MODEL_TYPE}"
  --template "${TEMPLATE}"
  --tuner_type full
  --torch_dtype bfloat16
  --num_train_epochs "${NUM_TRAIN_EPOCHS}"
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
  --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE}"
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  --learning_rate "${LEARNING_RATE}"
  --optim "${OPTIM}"
  --warmup_ratio "${WARMUP_RATIO}"
  --weight_decay "${WEIGHT_DECAY}"
  --max_grad_norm "${MAX_GRAD_NORM}"
  --lr_scheduler_type cosine
  --check_model false
  --loss_scale "${LOSS_SCALE}"
  --attn_impl "${ATTN_IMPL}"
  --max_length "${MAX_LENGTH}"
  --truncation_strategy "${TRUNCATION_STRATEGY}"
  --packing "${PACKING}"
  --padding_free "${PADDING_FREE}"
  --gradient_checkpointing true
  --load_from_cache_file "${LOAD_FROM_CACHE_FILE}"
  --dataset_shuffle "${DATASET_SHUFFLE}"
  --split_dataset_ratio 0
  --dataset_num_proc "${DATASET_NUM_PROC}"
  --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
  --group_by_length "${GROUP_BY_LENGTH}"
  --ddp_timeout "${DDP_TIMEOUT}"
  --save_steps "${SAVE_STEPS}"
  --logging_steps "${LOGGING_STEPS}"
  --save_total_limit "${SAVE_TOTAL_LIMIT}"
  --save_only_model true
  --load_args false
  --external_plugins "${PLUGIN_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --dataset "${DATASET_PATH}"
  --deepspeed "${DEEPSPEED}"
  --sequence_parallel_size "${SEQUENCE_PARALLEL_SIZE}"
)

if [[ -n "${MAX_STEPS}" ]]; then
  ARGS+=(--max_steps "${MAX_STEPS}")
fi

LAUNCH=(
  "${SWIFT_VENV}/bin/python"
  -m torch.distributed.run
  --nproc_per_node "${NPROC_PER_NODE}"
  --master_port "${MASTER_PORT}"
  --nnodes 1
  --node_rank 0
  --master_addr "${MASTER_ADDR}"
  "${SWIFT_ROOT}/swift/cli/sft.py"
)

cat <<EOF
Running simulation SFT for Qwen3.5-4B
  model: ${MODEL_PATH}
  model_type/template: ${MODEL_TYPE}/${TEMPLATE}
  dataset: ${DATASET_PATH}
  output: ${OUTPUT_DIR}
  cuda: ${CUDA_VISIBLE_DEVICES}
  nproc_per_node: ${NPROC_PER_NODE}
  dp/sp: ${DP_SIZE}/${SEQUENCE_PARALLEL_SIZE}
  effective_batch_size: ${EFFECTIVE_BATCH_SIZE}
  learning_rate: ${LEARNING_RATE}
  max_length: ${MAX_LENGTH}
  epochs: ${NUM_TRAIN_EPOCHS}
  deepspeed: ${DEEPSPEED}
  master: ${MASTER_ADDR}:${MASTER_PORT}
EOF

if [[ "${DRY_RUN}" == "1" || "${DRY_RUN}" == "true" ]]; then
  printf 'Resolved command:'
  printf ' %q' "${LAUNCH[@]}" "${ARGS[@]:1}"
  printf '\n'
  exit 0
fi

exec "${LAUNCH[@]}" "${ARGS[@]:1}"

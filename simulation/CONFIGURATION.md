# Configuration reference

**English** | [简体中文](CONFIGURATION_zh.md) · [Home](../README.md) · [Simulation](README.md)

This index covers the simulation experiments: simulation SFT, simulation RL and inference lookahead. It lists the
source expressions and CLI declarations read by the first-party launchers and runners under `simulation/`, and does
not enumerate every option of the external frameworks. Stage guides: [simulation SFT](sim_sft/README.md),
[simulation RL](sim_rl/README.md) and [inference lookahead](inference_lookahead/README.md).

## Override rules

1. Shell defaults use `${NAME:-default}`: an unset **or empty** variable selects the default.
2. Python module-level globals read the environment at import time, and CLI flags win over them.
   `score_trajectories.py` writes its judge flags back into `WM_JUDGE_*` before importing `awm_rl.reward`, so its CLI wins.
3. API keys come from `POLICY_API_KEY` first, otherwise from line `POLICY_API_KEY_INDEX` of `POLICY_API_KEY_FILE`
   (1-based, one key per line).
4. The launchers pin the paper setting (mode, candidate count, turn limit, epochs). `train_sim_sft.sh` and
   `run_sim_rl.sh` accept only `--help`; the other launchers forward extra arguments to their runner.
5. Keep `EMPTY` as the unauthenticated placeholder for self-hosted OpenAI-compatible services; inject real credentials
   at runtime and keep key files outside the repository.
6. Every service is reached without an HTTP proxy: launchers and runners clear the proxy variables and set `NO_PROXY=*`.
7. The inference-lookahead runners still honour the legacy aliases (`DEEPSEEK_*`, `TESTTIME_*`, `AGENTIC_RL_*`,
   `SWE_MASTER_URL`); prefer `POLICY_*`, `WORLD_MODEL_*` and `SANDBOX_*` for new configuration.
8. Never commit real endpoints, key files, host files or checkpoint paths; the defaults are non-routable placeholders.

## Required resources and URL shapes

| Resource | Configuration | Required format |
| --- | --- | --- |
| Policy / teacher / selector service | `POLICY_BASE_URL`, `POLICY_MODEL`, `POLICY_API_KEY` or `POLICY_API_KEY_FILE` | OpenAI-compatible `/v1` base plus the exact served model name |
| World model service | `WORLD_MODEL_BASE_URLS`, `WORLD_MODEL_MODEL`, `WORLD_MODEL_API_KEY` | comma-separated `/v1` bases; requests are spread across them |
| Judge service | `WM_JUDGE_BASE_URL`, `WM_JUDGE_MODEL`, `WM_JUDGE_API_KEY` | OpenAI-compatible `/v1` base; replies are integers from 0 to 5 |
| Sandbox runtime | `SANDBOX_MASTER_URL`, `SANDBOX_WORKER_URL`, `ANDROID_WORLD_WORKER_BASE_URL` | the master serves the task catalog, the worker serves episode create, act and destroy |
| BrowseComp-Plus data | `BROWSE_COMP_PLUS_VAL_FILE` | JSONL with one question per line |
| BrowseComp-Plus retrieval | `BROWSE_COMP_PLUS_SEARCH_URL`, `BROWSE_COMP_PLUS_CONTENT_URL` | HTTP roots without `/v1` |
| AWM data | `AWM_DATA_DIR`, `AWM_PREPARED_ROOT` | JSONL downloaded by `download_awm_data.py` plus the prepared outputs |
| TAU-2 and BFCL-v3 | `TAU2_ROOT`, `AWM_DIR` | an AWM checkout that exposes the `awm` CLI |
| Student checkpoint | `POLICY_MODEL_PATH`, `MODEL_PATH`, `POLICY_TOKENIZER_PATH` | local HF directory |
| Runtimes | `MILES_ROOT`, `SWIFT_ROOT`, `SWIFT_VENV`, `SGLANG_PYTHON`, `SGLANG_REPO` | local checkouts and virtual environments |

## How to read the index

The tables preserve the source expressions instead of guessing resolved values; an `env(...)`-style default is an
`os.environ.get(...)` call in Python. Location links point at the implementation, and a variable name alone does
not grant a safe topology or batch override. This index lists overridable assignments and exports only, not the
plain reads inside the scripts. Secrets are never populated here.

## Entry-point index

- [sim_rl/run_sim_rl.sh](#entry-1)
- [sim_rl/prepare_train_subset.py](#entry-2)
- [sim_rl/prepare_tau2_val.py](#entry-3)
- [sim_rl/download_awm_data.py](#entry-4)
- [sim_rl/prepare_awm_data.py](#entry-5)
- [sim_rl/preflight_experiment.py](#entry-6)
- [sim_rl/awm_rl/agent.py](#entry-7)
- [sim_rl/awm_rl/data_source.py](#entry-8)
- [sim_rl/awm_rl/fully_async_rollout.py](#entry-9)
- [sim_rl/awm_rl/jsonl_writer.py](#entry-10)
- [sim_rl/awm_rl/tool_catalog.py](#entry-11)
- [sim_rl/awm_rl/reward.py](#entry-12)
- [sim_sft/run_sampling.sh](#entry-13)
- [sim_sft/sample_trajectories.py](#entry-14)
- [sim_sft/sample_complement.py](#entry-15)
- [sim_sft/prepare_train_complement.py](#entry-16)
- [sim_sft/score_trajectories.py](#entry-17)
- [sim_sft/convert_trajectories_to_sft.py](#entry-18)
- [sim_sft/add_sft_token_counts.py](#entry-19)
- [sim_sft/train_sim_sft.sh](#entry-20)
- [sim_sft/run_eval.sh](#entry-21)
- [inference_lookahead/run_terminal_bench2.sh](#entry-22)
- [inference_lookahead/terminal_bench2_lookahead.py](#entry-23)
- [inference_lookahead/run_android_world.sh](#entry-24)
- [inference_lookahead/android_world_lookahead.py](#entry-25)
- [inference_lookahead/run_webarena.sh](#entry-26)
- [inference_lookahead/webarena_lookahead.py](#entry-27)
- [inference_lookahead/run_browsecomp_plus.sh](#entry-28)
- [inference_lookahead/browsecomp_plus_lookahead.py](#entry-29)
- [inference_lookahead/browsecomp_plus_baseline.py](#entry-30)

<a id="entry-1"></a>

## sim_rl/run_sim_rl.sh

[Source](sim_rl/run_sim_rl.sh)

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `SCRIPT_DIR` | `"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"` | [L29](sim_rl/run_sim_rl.sh#L29) |
| `PROJECT_ROOT` | `"${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"` | [L30](sim_rl/run_sim_rl.sh#L30) |
| `MILES_ROOT` | `"${MILES_ROOT:-${PROJECT_ROOT}/rl_miles}"` | [L33](sim_rl/run_sim_rl.sh#L33) |
| `POLICY_MODEL_PATH` | `"${POLICY_MODEL_PATH:-${PROJECT_ROOT}/models/qwen35_4b}"` | [L38](sim_rl/run_sim_rl.sh#L38) |
| `AWM_DATA_DIR` | `"${AWM_DATA_DIR:-${SCRIPT_DIR}/datasets/awm}"` | [L39](sim_rl/run_sim_rl.sh#L39) |
| `AWM_PREPARED_ROOT` | `"${AWM_PREPARED_ROOT:-${SCRIPT_DIR}/prepared_awm}"` | [L40](sim_rl/run_sim_rl.sh#L40) |
| `OUTPUT_ROOT` | `"${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs}"` | [L41](sim_rl/run_sim_rl.sh#L41) |
| `ACTOR_NUM_NODES` | `"${ACTOR_NUM_NODES:-4}"` | [L44](sim_rl/run_sim_rl.sh#L44) |
| `ACTOR_NUM_GPUS_PER_NODE` | `"${ACTOR_NUM_GPUS_PER_NODE:-8}"` | [L45](sim_rl/run_sim_rl.sh#L45) |
| `ROLLOUT_NUM_GPUS` | `"${ROLLOUT_NUM_GPUS:-32}"` | [L46](sim_rl/run_sim_rl.sh#L46) |
| `EXPECTED_ACTOR_GPUS` | `32` | [L47](sim_rl/run_sim_rl.sh#L47) |
| `EXPECTED_ROLLOUT_GPUS` | `32` | [L48](sim_rl/run_sim_rl.sh#L48) |
| `TP_DEFAULT` | `"${TP_DEFAULT:-2}"` | [L49](sim_rl/run_sim_rl.sh#L49) |
| `PP_DEFAULT` | `"${PP_DEFAULT:-1}"` | [L50](sim_rl/run_sim_rl.sh#L50) |
| `CP_DEFAULT` | `"${CP_DEFAULT:-4}"` | [L51](sim_rl/run_sim_rl.sh#L51) |
| `EP_DEFAULT` | `"${EP_DEFAULT:-1}"` | [L52](sim_rl/run_sim_rl.sh#L52) |
| `ETP_DEFAULT` | `"${ETP_DEFAULT:-1}"` | [L53](sim_rl/run_sim_rl.sh#L53) |
| `LOG_DIR` | `"${LOG_DIR:-${SCRIPT_DIR}/logs}"` | [L55](sim_rl/run_sim_rl.sh#L55) |
| `LOG_FILE` | `"${LOG_FILE:-${LOG_DIR}/run_sim_rl.$(date +%Y%m%d-%H%M%S).log}"` | [L57](sim_rl/run_sim_rl.sh#L57) |
| `MILES_CODE_ROOT` | `"${MILES_ROOT}"` | [L64](sim_rl/run_sim_rl.sh#L64) |
| `MILES_EXTRA_PYTHONPATH` | `if [[ -n "${MILES_EXTRA_PYTHONPATH:-}" ]]; then` | [L65](sim_rl/run_sim_rl.sh#L65) |
| `MILES_EXTRA_PYTHONPATH` | `"${MILES_EXTRA_PYTHONPATH}:${SCRIPT_DIR}"` | [L66](sim_rl/run_sim_rl.sh#L66) |
| `MILES_EXTRA_PYTHONPATH` | `"${SCRIPT_DIR}"` | [L68](sim_rl/run_sim_rl.sh#L68) |
| `MODEL_TAG` | `"${MODEL_TAG:-qwen3.5-4B}"` | [L71](sim_rl/run_sim_rl.sh#L71) |
| `MODEL_HF_DEFAULT` | `"${MODEL_HF_DEFAULT:-${POLICY_MODEL_PATH}}"` | [L72](sim_rl/run_sim_rl.sh#L72) |
| `SAVE_DEFAULT` | `"${SAVE_DEFAULT:-${OUTPUT_ROOT}}"` | [L73](sim_rl/run_sim_rl.sh#L73) |
| `AGENTIC_RL_ROLLOUT_OUTPUT_DIR` | `"${AGENTIC_RL_ROLLOUT_OUTPUT_DIR:-${OUTPUT_ROOT}}"` | [L74](sim_rl/run_sim_rl.sh#L74) |
| `ROLLOUT_OUTPUT_DIR` | `"${ROLLOUT_OUTPUT_DIR:-${AGENTIC_RL_ROLLOUT_OUTPUT_DIR}}"` | [L75](sim_rl/run_sim_rl.sh#L75) |
| `COLOCATE` | `"0"` | [L77](sim_rl/run_sim_rl.sh#L77) |
| `TRAIN_DRIVER` | `"train_async.py"` | [L78](sim_rl/run_sim_rl.sh#L78) |
| `ACTOR_NUM_NODES` | `"${ACTOR_NUM_NODES}"` | [L79](sim_rl/run_sim_rl.sh#L79) |
| `ACTOR_NUM_GPUS_PER_NODE` | `"${ACTOR_NUM_GPUS_PER_NODE}"` | [L80](sim_rl/run_sim_rl.sh#L80) |
| `ROLLOUT_NUM_GPUS` | `"${ROLLOUT_NUM_GPUS}"` | [L81](sim_rl/run_sim_rl.sh#L81) |
| `RESOURCE_GPU` | `"${RESOURCE_GPU:-8}"` | [L82](sim_rl/run_sim_rl.sh#L82) |
| `RAY_NUM_GPUS` | `"${RAY_NUM_GPUS:-8}"` | [L83](sim_rl/run_sim_rl.sh#L83) |
| `NPROC_PER_NODE` | `"${NPROC_PER_NODE:-8}"` | [L84](sim_rl/run_sim_rl.sh#L84) |
| `RAY_STOP_BEFORE_START` | `"${RAY_STOP_BEFORE_START:-1}"` | [L85](sim_rl/run_sim_rl.sh#L85) |
| `TP_DEFAULT` | `export TP_DEFAULT` | [L87](sim_rl/run_sim_rl.sh#L87) |
| `PP_DEFAULT` | `export PP_DEFAULT` | [L87](sim_rl/run_sim_rl.sh#L87) |
| `CP_DEFAULT` | `export CP_DEFAULT` | [L87](sim_rl/run_sim_rl.sh#L87) |
| `EP_DEFAULT` | `export EP_DEFAULT` | [L87](sim_rl/run_sim_rl.sh#L87) |
| `ETP_DEFAULT` | `export ETP_DEFAULT` | [L87](sim_rl/run_sim_rl.sh#L87) |
| `DECODER_LAST_PIPELINE_NUM_LAYERS_DEFAULT` | `""` | [L88](sim_rl/run_sim_rl.sh#L88) |
| `MAX_TOKENS_PER_GPU_DEFAULT` | `"${MAX_TOKENS_PER_GPU_DEFAULT:-12288}"` | [L89](sim_rl/run_sim_rl.sh#L89) |
| `LOG_PROBS_MAX_TOKENS_PER_GPU_DEFAULT` | `"${LOG_PROBS_MAX_TOKENS_PER_GPU_DEFAULT:-12288}"` | [L90](sim_rl/run_sim_rl.sh#L90) |
| `LOG_PROBS_CHUNK_SIZE` | `"${LOG_PROBS_CHUNK_SIZE:-4096}"` | [L91](sim_rl/run_sim_rl.sh#L91) |
| `ROLLOUT_GPUS_PER_ENGINE_DEFAULT` | `"${ROLLOUT_GPUS_PER_ENGINE_DEFAULT:-1}"` | [L92](sim_rl/run_sim_rl.sh#L92) |
| `SEQ_LEN` | `"${SEQ_LEN:-40960}"` | [L95](sim_rl/run_sim_rl.sh#L95) |
| `MAX_PROMPT_TOKENS` | `"${MAX_PROMPT_TOKENS:-16384}"` | [L96](sim_rl/run_sim_rl.sh#L96) |
| `MAX_RESPONSE_TOKENS` | `"${MAX_RESPONSE_TOKENS:-8192}"` | [L97](sim_rl/run_sim_rl.sh#L97) |
| `EVAL_MAX_PROMPT_TOKENS` | `"${EVAL_MAX_PROMPT_TOKENS:-16384}"` | [L98](sim_rl/run_sim_rl.sh#L98) |
| `EVAL_MAX_CONTEXT_LEN` | `"${EVAL_MAX_CONTEXT_LEN:-40960}"` | [L99](sim_rl/run_sim_rl.sh#L99) |
| `EVAL_MAX_RESPONSE_LEN` | `"${EVAL_MAX_RESPONSE_LEN:-8192}"` | [L100](sim_rl/run_sim_rl.sh#L100) |
| `ROLLOUT_BATCH_SIZE` | `"${ROLLOUT_BATCH_SIZE:-64}"` | [L102](sim_rl/run_sim_rl.sh#L102) |
| `N_SAMPLES_PER_PROMPT` | `"${N_SAMPLES_PER_PROMPT:-8}"` | [L103](sim_rl/run_sim_rl.sh#L103) |
| `GLOBAL_BATCH_SIZE` | `"${GLOBAL_BATCH_SIZE:-512}"` | [L104](sim_rl/run_sim_rl.sh#L104) |
| `EVAL_GLOBAL_BATCH_SIZE` | `"${EVAL_GLOBAL_BATCH_SIZE:-256}"` | [L105](sim_rl/run_sim_rl.sh#L105) |
| `ROLLOUT_TEMPERATURE` | `"${ROLLOUT_TEMPERATURE:-1.0}"` | [L106](sim_rl/run_sim_rl.sh#L106) |
| `ROLLOUT_STOP_TOKEN_IDS` | `"${ROLLOUT_STOP_TOKEN_IDS:-248046}"` | [L107](sim_rl/run_sim_rl.sh#L107) |
| `N_SAMPLES_PER_EVAL_PROMPT` | `"${N_SAMPLES_PER_EVAL_PROMPT:-1}"` | [L108](sim_rl/run_sim_rl.sh#L108) |
| `NUM_ROLLOUT` | `"${NUM_ROLLOUT:-}"` | [L109](sim_rl/run_sim_rl.sh#L109) |
| `NUM_EPOCH` | `"${NUM_EPOCH:-3}"` | [L110](sim_rl/run_sim_rl.sh#L110) |
| `LEARNING_RATE` | `"${LEARNING_RATE:-1e-6}"` | [L111](sim_rl/run_sim_rl.sh#L111) |
| `MILES_DATA_SOURCE_PATH` | `"${MILES_DATA_SOURCE_PATH:-awm_rl.data_source.AWMRLJsonlDataSource}"` | [L114](sim_rl/run_sim_rl.sh#L114) |
| `CUSTOM_RM_PATH` | `"${CUSTOM_RM_PATH:-awm_rl.reward.custom_rm}"` | [L115](sim_rl/run_sim_rl.sh#L115) |
| `ROLLOUT_FUNCTION_PATH` | `"${ROLLOUT_FUNCTION_PATH:-awm_rl.fully_async_rollout.JsonlFullyAsyncRolloutFn}"` | [L116](sim_rl/run_sim_rl.sh#L116) |
| `EVAL_FUNCTION_PATH` | `"${EVAL_FUNCTION_PATH:-awm_rl.fully_async_rollout.JsonlFullyAsyncRolloutFn}"` | [L117](sim_rl/run_sim_rl.sh#L117) |
| `CUSTOM_GENERATE_FUNCTION_PATH` | `"${CUSTOM_GENERATE_FUNCTION_PATH:-miles.rollout.generate_hub.agentic_tool_call.generate}"` | [L119](sim_rl/run_sim_rl.sh#L119) |
| `CUSTOM_AGENT_FUNCTION_PATH` | `"${CUSTOM_AGENT_FUNCTION_PATH:-awm_rl.agent.run_agent}"` | [L120](sim_rl/run_sim_rl.sh#L120) |
| `AGENTIC_RL_MAX_TURNS` | `"${AGENTIC_RL_MAX_TURNS:-20}"` | [L121](sim_rl/run_sim_rl.sh#L121) |
| `AGENTIC_RL_MAX_TOOL_CALLS_PER_TURN` | `"${AGENTIC_RL_MAX_TOOL_CALLS_PER_TURN:-1}"` | [L122](sim_rl/run_sim_rl.sh#L122) |
| `WORLD_MODEL_BASE_URLS` | `"${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"` | [L125](sim_rl/run_sim_rl.sh#L125) |
| `AGENTIC_RL_USE_WORLD_MODEL` | `"${AGENTIC_RL_USE_WORLD_MODEL:-1}"` | [L126](sim_rl/run_sim_rl.sh#L126) |
| `AGENTIC_RL_WORLD_MODEL_BASE_URL` | `"${AGENTIC_RL_WORLD_MODEL_BASE_URL:-${WORLD_MODEL_BASE_URLS}}"` | [L127](sim_rl/run_sim_rl.sh#L127) |
| `AGENTIC_RL_WORLD_MODEL_MODEL` | `"${AGENTIC_RL_WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"` | [L128](sim_rl/run_sim_rl.sh#L128) |
| `AGENTIC_RL_WORLD_MODEL_API_KEY` | `"${AGENTIC_RL_WORLD_MODEL_API_KEY:-EMPTY}"` | [L129](sim_rl/run_sim_rl.sh#L129) |
| `AGENTIC_RL_WORLD_MODEL_MAX_TOKENS` | `"${AGENTIC_RL_WORLD_MODEL_MAX_TOKENS:-4096}"` | [L130](sim_rl/run_sim_rl.sh#L130) |
| `AGENTIC_RL_WORLD_MODEL_TEMPERATURE` | `"${AGENTIC_RL_WORLD_MODEL_TEMPERATURE:-0.6}"` | [L131](sim_rl/run_sim_rl.sh#L131) |
| `AGENTIC_RL_WORLD_MODEL_TOP_P` | `"${AGENTIC_RL_WORLD_MODEL_TOP_P:-0.95}"` | [L132](sim_rl/run_sim_rl.sh#L132) |
| `WM_JUDGE_MODEL` | `"${WM_JUDGE_MODEL:-DeepSeek-V4-Flash}"` | [L135](sim_rl/run_sim_rl.sh#L135) |
| `WM_JUDGE_BASE_URL` | `"${WM_JUDGE_BASE_URL:-http://<JUDGE_HOST>:<JUDGE_PORT>/v1}"` | [L136](sim_rl/run_sim_rl.sh#L136) |
| `WM_JUDGE_API_KEY` | `"${WM_JUDGE_API_KEY:-EMPTY}"` | [L137](sim_rl/run_sim_rl.sh#L137) |
| `WM_JUDGE_MAX_TOKENS` | `"${WM_JUDGE_MAX_TOKENS:-64}"` | [L138](sim_rl/run_sim_rl.sh#L138) |
| `WM_JUDGE_CONCURRENCY` | `"${WM_JUDGE_CONCURRENCY:-128}"` | [L139](sim_rl/run_sim_rl.sh#L139) |
| `JUDGE_MODEL` | `"${WM_JUDGE_MODEL}"` | [L140](sim_rl/run_sim_rl.sh#L140) |
| `JUDGE_BASE_URL` | `"${WM_JUDGE_BASE_URL}"` | [L141](sim_rl/run_sim_rl.sh#L141) |
| `JUDGE_API_KEY` | `"${WM_JUDGE_API_KEY}"` | [L142](sim_rl/run_sim_rl.sh#L142) |
| `JUDGE_MAX_TOKENS` | `"${WM_JUDGE_MAX_TOKENS}"` | [L143](sim_rl/run_sim_rl.sh#L143) |
| `JUDGE_CONCURRENCY` | `"${WM_JUDGE_CONCURRENCY}"` | [L144](sim_rl/run_sim_rl.sh#L144) |
| `MILES_PROMPT_DATA` | `"${MILES_PROMPT_DATA:-${AWM_PREPARED_ROOT}/train_tools_lt30.jsonl}"` | [L147](sim_rl/run_sim_rl.sh#L147) |
| `EVAL_DATA` | `"${EVAL_DATA:-${AWM_PREPARED_ROOT}/val.jsonl}"` | [L148](sim_rl/run_sim_rl.sh#L148) |
| `AGENTIC_RL_EVAL_DATA_PATH` | `"${EVAL_DATA}"` | [L149](sim_rl/run_sim_rl.sh#L149) |
| `TAU2_ROOT` | `"${TAU2_ROOT:-<PATH_TO_TAU2_BENCH_VERIFIED>}"` | [L150](sim_rl/run_sim_rl.sh#L150) |
| `TAU2_SPLIT` | `"${TAU2_SPLIT:-base}"` | [L151](sim_rl/run_sim_rl.sh#L151) |
| `TAU2_DOMAINS` | `"${TAU2_DOMAINS:-airline,retail,telecom}"` | [L152](sim_rl/run_sim_rl.sh#L152) |
| `EVAL_INPUT_KEY` | `"${EVAL_INPUT_KEY:-prompt}"` | [L153](sim_rl/run_sim_rl.sh#L153) |
| `EVAL_LABEL_KEY` | `"${EVAL_LABEL_KEY:-label}"` | [L154](sim_rl/run_sim_rl.sh#L154) |
| `MILES_PROMPT_DATA_LIMIT` | `"${MILES_PROMPT_DATA_LIMIT:-}"` | [L155](sim_rl/run_sim_rl.sh#L155) |
| `MILES_LOAD` | `"${MILES_LOAD:-${MODEL_HF_DEFAULT}}"` | [L156](sim_rl/run_sim_rl.sh#L156) |
| `MILES_HF_CHECKPOINT` | `"${MILES_HF_CHECKPOINT:-${MODEL_HF_DEFAULT}}"` | [L157](sim_rl/run_sim_rl.sh#L157) |
| `SGLANG_MEM_FRACTION_STATIC` | `"${SGLANG_MEM_FRACTION_STATIC:-0.8}"` | [L160](sim_rl/run_sim_rl.sh#L160) |
| `SGLANG_MAX_RUNNING_REQUESTS` | `"${SGLANG_MAX_RUNNING_REQUESTS:-8}"` | [L161](sim_rl/run_sim_rl.sh#L161) |
| `SGLANG_SERVER_CONCURRENCY` | `"${SGLANG_SERVER_CONCURRENCY:-8}"` | [L162](sim_rl/run_sim_rl.sh#L162) |
| `SGLANG_QWEN3_5_TEXT_ONLY` | `"1"` | [L163](sim_rl/run_sim_rl.sh#L163) |
| `AGENTIC_RL_DISABLE_JUDGE_TOOLCHECK` | `"${AGENTIC_RL_DISABLE_JUDGE_TOOLCHECK:-1}"` | [L165](sim_rl/run_sim_rl.sh#L165) |
| `CROSS_ENTROPY_LOSS_FUSION` | `"${CROSS_ENTROPY_LOSS_FUSION:-1}"` | [L166](sim_rl/run_sim_rl.sh#L166) |
| `CROSS_ENTROPY_FUSION_IMPL` | `"${CROSS_ENTROPY_FUSION_IMPL:-linear}"` | [L167](sim_rl/run_sim_rl.sh#L167) |
| `SAVE_INTERVAL` | `"${SAVE_INTERVAL:-10}"` | [L168](sim_rl/run_sim_rl.sh#L168) |
| `EVAL_INTERVAL` | `"${EVAL_INTERVAL:-20}"` | [L169](sim_rl/run_sim_rl.sh#L169) |
| `LOG_INTERVAL` | `"${LOG_INTERVAL:-1}"` | [L170](sim_rl/run_sim_rl.sh#L170) |
| `HOSTFILE_DEFAULT` | `"${SCRIPT_DIR}/hostfile_8nodes.txt"` | [L173](sim_rl/run_sim_rl.sh#L173) |
| `HOSTFILE` | `if [[ -n "${HOSTFILE:-}" ]]; then` | [L174](sim_rl/run_sim_rl.sh#L174) |
| `HOSTFILE` | `export HOSTFILE` | [L175](sim_rl/run_sim_rl.sh#L175) |
| `WORLD_SIZE` | `elif [[ -n "${WORLD_SIZE:-}" && -n "${RANK:-}" ]]; then` | [L176](sim_rl/run_sim_rl.sh#L176) |
| `RANK` | `elif [[ -n "${WORLD_SIZE:-}" && -n "${RANK:-}" ]]; then` | [L176](sim_rl/run_sim_rl.sh#L176) |
| `HOSTFILE` | `"${HOSTFILE_DEFAULT}"` | [L179](sim_rl/run_sim_rl.sh#L179) |
| `HOSTFILE` | `export HOSTFILE` | [L180](sim_rl/run_sim_rl.sh#L180) |
| `MASTER_ADDR` | `"${MASTER_ADDR:-$(hostname -I \| awk '{print $1}')}"` | [L182](sim_rl/run_sim_rl.sh#L182) |
| `MASTER_ADDR` | `export MASTER_ADDR` | [L183](sim_rl/run_sim_rl.sh#L183) |
| `MASTER_PORT` | `"${MASTER_PORT:-23456}"` | [L184](sim_rl/run_sim_rl.sh#L184) |
| `WORLD_SIZE` | `"${WORLD_SIZE:-}"` | [L185](sim_rl/run_sim_rl.sh#L185) |
| `RANK` | `"${RANK:-}"` | [L186](sim_rl/run_sim_rl.sh#L186) |
| `REBUILD_AGENTIC_RL_DATA` | `if [[ ! -f "${MILES_PROMPT_DATA}" \|\| ! -f "${EVAL_DATA}" \|\| "${REBUILD_AGENTIC_RL_DATA:-0}" == "1" ]]; then` | [L235](sim_rl/run_sim_rl.sh#L235) |
| `PYTHONPATH` | `"${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/download_awm_data.py" --data-dir "${AWM_DATA_DIR}"` | [L236](sim_rl/run_sim_rl.sh#L236) |
| `PREPARE_ARGS` | `(--data-dir "${AWM_DATA_DIR}" --output-dir "${AWM_PREPARED_ROOT}")` | [L237](sim_rl/run_sim_rl.sh#L237) |
| `AWM_PREPARE_LIMIT_ENVS` | `if [[ -n "${AWM_PREPARE_LIMIT_ENVS:-}" ]]; then` | [L238](sim_rl/run_sim_rl.sh#L238) |
| `PYTHONPATH` | `"${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" AWM_DATA_DIR="${AWM_DATA_DIR}" python3 "${SCRIPT_DIR}/prepare_awm_data.py" "${PREPARE_ARGS[@]}"` | [L241](sim_rl/run_sim_rl.sh#L241) |
| `PYTHONPATH` | `"${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/prepare_train_subset.py" --prepared-root "${AWM_PREPARED_ROOT}"` | [L242](sim_rl/run_sim_rl.sh#L242) |
| `PYTHONPATH` | `"${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/prepare_tau2_val.py" ...` | [L243](sim_rl/run_sim_rl.sh#L243) |
| `PREFLIGHT_ENABLED` | `if [[ "${PREFLIGHT_ENABLED:-1}" != "0" && "${PREFLIGHT_ENABLED:-1}" != "false" ]]; then` | [L250](sim_rl/run_sim_rl.sh#L250) |
| `PYTHONPATH` | `"${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" python3 "${SCRIPT_DIR}/preflight_experiment.py" ...` | [L251](sim_rl/run_sim_rl.sh#L251) |
| `AGENTIC_ARGS` | `()` | [L265](sim_rl/run_sim_rl.sh#L265) |
| `SIM_RL_AGENTIC_FLAGS` | `if [[ "${SIM_RL_AGENTIC_FLAGS:-1}" != "0" && "${SIM_RL_AGENTIC_FLAGS:-1}" != "false" ]]; then` | [L266](sim_rl/run_sim_rl.sh#L266) |
| `SIM_RL_SESSION_SERVER` | `--use-session-server "${SIM_RL_SESSION_SERVER:-v2}"` | [L270](sim_rl/run_sim_rl.sh#L270) |
| `SIM_RL_SESSION_MESSAGE_MATCHER` | `--session-message-matcher "${SIM_RL_SESSION_MESSAGE_MATCHER:-loose_tool_call}"` | [L271](sim_rl/run_sim_rl.sh#L271) |
| `SIM_RL_TITO_MODEL` | `--tito-model "${SIM_RL_TITO_MODEL:-qwen35}"` | [L272](sim_rl/run_sim_rl.sh#L272) |
| `PERF_ARGS` | `()` | [L282](sim_rl/run_sim_rl.sh#L282) |
| `SIM_RL_PERF_FLAGS` | `if [[ "${SIM_RL_PERF_FLAGS:-1}" != "0" && "${SIM_RL_PERF_FLAGS:-1}" != "false" ]]; then` | [L283](sim_rl/run_sim_rl.sh#L283) |

<a id="entry-2"></a>

## sim_rl/prepare_train_subset.py

[Source](sim_rl/prepare_train_subset.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `DEFAULT_PREPARED_ROOT` | `Path( os.environ.get("AWM_PREPARED_ROOT", str(SCRIPT_DIR / "prepared_awm")) )` | [L17](sim_rl/prepare_train_subset.py#L17) |
| `DEFAULT_MAX_TOOLS` | `int(os.environ.get("SIM_TRAIN_MAX_TOOLS", "30"))` | [L20](sim_rl/prepare_train_subset.py#L20) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--prepared-root` | `type=Path; default=DEFAULT_PREPARED_ROOT` | [L25](sim_rl/prepare_train_subset.py#L25) |
| `--input` | `type=Path; default=None; help="Defaults to <prepared-root>/train.jsonl"` | [L26](sim_rl/prepare_train_subset.py#L26) |
| `--output` | `type=Path; default=None; help="Defaults to <prepared-root>/train_tools_lt30.jsonl"` | [L27](sim_rl/prepare_train_subset.py#L27) |
| `--max-tools` | `type=int; default=DEFAULT_MAX_TOOLS; help="Keep scenarios whose tool domain has fewer than this many tools."` | [L28](sim_rl/prepare_train_subset.py#L28) |

<a id="entry-3"></a>

## sim_rl/prepare_tau2_val.py

[Source](sim_rl/prepare_tau2_val.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `TAU2_ROOT` | `default=Path(os.environ.get("TAU2_ROOT", "<PATH_TO_TAU2_BENCH_VERIFIED>")),` | [L25](sim_rl/prepare_tau2_val.py#L25) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--tau2-root` | `type=Path; default=Path(os.environ.get("TAU2_ROOT", "<PATH_TO_TAU2_BENCH_VERIFIED>"))` | [L22](sim_rl/prepare_tau2_val.py#L22) |
| `--output` | `type=Path; default=Path(__file__).resolve().parent / "prepared_awm" / "val.jsonl"` | [L27](sim_rl/prepare_tau2_val.py#L27) |
| `--split` | `type=str; default="base"` | [L32](sim_rl/prepare_tau2_val.py#L32) |
| `--domains` | `type=str; default="airline,retail,telecom"` | [L33](sim_rl/prepare_tau2_val.py#L33) |
| `--max-tasks-per-domain` | `type=int; default=None` | [L34](sim_rl/prepare_tau2_val.py#L34) |

<a id="entry-4"></a>

## sim_rl/download_awm_data.py

[Source](sim_rl/download_awm_data.py)

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--data-dir` | `type=Path; default=Path(__file__).resolve().parent / "datasets" / "awm"` | [L25](sim_rl/download_awm_data.py#L25) |
| `--files` | `nargs="+"; default=None; help="Files to download; defaults to essential files"` | [L26](sim_rl/download_awm_data.py#L26) |
| `--include-optional` | `action="store_true"` | [L27](sim_rl/download_awm_data.py#L27) |
| `--force` | `action="store_true"` | [L28](sim_rl/download_awm_data.py#L28) |

<a id="entry-5"></a>

## sim_rl/prepare_awm_data.py

[Source](sim_rl/prepare_awm_data.py)

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--data-dir` | `type=Path; default=Path(__file__).resolve().parent / "datasets" / "awm"` | [L18](sim_rl/prepare_awm_data.py#L18) |
| `--output-dir` | `type=Path; default=Path(__file__).resolve().parent / "prepared_awm"` | [L19](sim_rl/prepare_awm_data.py#L19) |
| `--val-frac` | `type=float; default=0.05` | [L20](sim_rl/prepare_awm_data.py#L20) |
| `--seed` | `type=int; default=42` | [L21](sim_rl/prepare_awm_data.py#L21) |
| `--limit-envs` | `type=int; default=None` | [L22](sim_rl/prepare_awm_data.py#L22) |
| `--include-tool-schemas` | `action="store_true"` | [L23](sim_rl/prepare_awm_data.py#L23) |
| `--include-verifier` | `action="store_true"` | [L24](sim_rl/prepare_awm_data.py#L24) |

<a id="entry-6"></a>

## sim_rl/preflight_experiment.py

[Source](sim_rl/preflight_experiment.py)

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--project-root` | `type=Path; required=True` | [L17](sim_rl/preflight_experiment.py#L17) |
| `--cpt-model` | `type=Path; required=True` | [L18](sim_rl/preflight_experiment.py#L18) |
| `--prepared-dir` | `type=Path; required=True` | [L19](sim_rl/preflight_experiment.py#L19) |
| `--train-file` | `type=Path; default=None` | [L20](sim_rl/preflight_experiment.py#L20) |
| `--judge-url` | `type=str; default=""` | [L21](sim_rl/preflight_experiment.py#L21) |
| `--require-gpu` | `action="store_true"` | [L22](sim_rl/preflight_experiment.py#L22) |
| `--skip-services` | `action="store_true"` | [L23](sim_rl/preflight_experiment.py#L23) |

<a id="entry-7"></a>

## sim_rl/awm_rl/agent.py

[Source](sim_rl/awm_rl/agent.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `DEFAULT_MAX_TURNS` | `int(os.environ.get("AGENTIC_RL_MAX_TURNS", "20"))` | [L26](sim_rl/awm_rl/agent.py#L26) |
| `DEFAULT_MAX_TOOL_CALLS_PER_TURN` | `int(os.environ.get("AGENTIC_RL_MAX_TOOL_CALLS_PER_TURN", "1"))` | [L27](sim_rl/awm_rl/agent.py#L27) |
| `DEFAULT_TIMEOUT` | `float(os.environ.get("AGENTIC_RL_AGENT_TIMEOUT", "180"))` | [L28](sim_rl/awm_rl/agent.py#L28) |
| `AGENTIC_RL_WORLD_MODEL_BASE_URL` | `raw_urls = os.environ.get("AGENTIC_RL_WORLD_MODEL_BASE_URL", "").strip()` | [L144](sim_rl/awm_rl/agent.py#L144) |
| `AGENTIC_RL_WORLD_MODEL_MODEL` | `self.model = os.environ.get("AGENTIC_RL_WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")` | [L148](sim_rl/awm_rl/agent.py#L148) |
| `AGENTIC_RL_WORLD_MODEL_API_KEY` | `self.api_key = os.environ.get("AGENTIC_RL_WORLD_MODEL_API_KEY", "EMPTY")` | [L149](sim_rl/awm_rl/agent.py#L149) |
| `AGENTIC_RL_WORLD_MODEL_TEMPERATURE` | `self.temperature = float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6"))` | [L150](sim_rl/awm_rl/agent.py#L150) |
| `AGENTIC_RL_WORLD_MODEL_TOP_P` | `self.top_p = float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95"))` | [L151](sim_rl/awm_rl/agent.py#L151) |
| `AGENTIC_RL_WORLD_MODEL_MAX_TOKENS` | `self.max_tokens = int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "4096"))` | [L152](sim_rl/awm_rl/agent.py#L152) |
| `AGENTIC_RL_USE_WORLD_MODEL` | `if os.environ.get("AGENTIC_RL_USE_WORLD_MODEL", "0") not in {"0", "false", "no", "off", ""}:` | [L262](sim_rl/awm_rl/agent.py#L262) |
| `AGENTIC_RL_AWM_MCP_URL` | `elif os.environ.get("AGENTIC_RL_AWM_MCP_URL"):` | [L264](sim_rl/awm_rl/agent.py#L264) |
| `AGENTIC_RL_AWM_MCP_URL` | `real_env = AWMRealEnvironmentClient(os.environ["AGENTIC_RL_AWM_MCP_URL"])` | [L265](sim_rl/awm_rl/agent.py#L265) |

<a id="entry-8"></a>

## sim_rl/awm_rl/data_source.py

[Source](sim_rl/awm_rl/data_source.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `MILES_PROMPT_DATA_LIMIT` | `raw_limit = os.environ.get("MILES_PROMPT_DATA_LIMIT", "").strip()` | [L34](sim_rl/awm_rl/data_source.py#L34) |

<a id="entry-9"></a>

## sim_rl/awm_rl/fully_async_rollout.py

[Source](sim_rl/awm_rl/fully_async_rollout.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `AGENTIC_RL_EVAL_DATA_PATH` | `eval_data_path = os.environ.get("AGENTIC_RL_EVAL_DATA_PATH", "").strip()` | [L77](sim_rl/awm_rl/fully_async_rollout.py#L77) |

<a id="entry-10"></a>

## sim_rl/awm_rl/jsonl_writer.py

[Source](sim_rl/awm_rl/jsonl_writer.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `AGENTIC_RL_ROLLOUT_OUTPUT_DIR` | `override = os.environ.get("AGENTIC_RL_ROLLOUT_OUTPUT_DIR", "").strip()` | [L13](sim_rl/awm_rl/jsonl_writer.py#L13) |
| `WM_ROLLOUT_OUTPUT_DIR` | `override = os.environ.get("WM_ROLLOUT_OUTPUT_DIR", "").strip()` | [L15](sim_rl/awm_rl/jsonl_writer.py#L15) |

<a id="entry-11"></a>

## sim_rl/awm_rl/tool_catalog.py

[Source](sim_rl/awm_rl/tool_catalog.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `AWM_DATA_DIR` | `env_path = os.environ.get("AWM_DATA_DIR", "").strip()` | [L138](sim_rl/awm_rl/tool_catalog.py#L138) |

<a id="entry-12"></a>

## sim_rl/awm_rl/reward.py

[Source](sim_rl/awm_rl/reward.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `NO_PROXY` | `os.environ["NO_PROXY"] = "*"` | [L19](sim_rl/awm_rl/reward.py#L19) |
| `DEFAULT_JUDGE_MODEL` | `os.environ.get("WM_JUDGE_MODEL", os.environ.get("JUDGE_MODEL", "DeepSeek-V4-Flash"))` | [L26](sim_rl/awm_rl/reward.py#L26) |
| `DEFAULT_JUDGE_BASE_URL` | `os.environ.get("WM_JUDGE_BASE_URL", os.environ.get("JUDGE_BASE_URL", "http://<JUDGE_HOST>:<JUDGE_PORT>/v1"))` | [L27](sim_rl/awm_rl/reward.py#L27) |
| `DEFAULT_JUDGE_API_KEY` | `os.environ.get("WM_JUDGE_API_KEY", os.environ.get("JUDGE_API_KEY", "EMPTY"))` | [L28](sim_rl/awm_rl/reward.py#L28) |
| `DEFAULT_JUDGE_MAX_TOKENS` | `int(os.environ.get("WM_JUDGE_MAX_TOKENS", "32"))` | [L29](sim_rl/awm_rl/reward.py#L29) |
| `DEFAULT_JUDGE_CONCURRENCY` | `int(os.environ.get("WM_JUDGE_CONCURRENCY", os.environ.get("JUDGE_CONCURRENCY", "128")))` | [L30](sim_rl/awm_rl/reward.py#L30) |
| `DEFAULT_MAX_TOOL_CALLS_PER_TURN` | `int(os.environ.get("AGENTIC_RL_MAX_TOOL_CALLS_PER_TURN", "1"))` | [L31](sim_rl/awm_rl/reward.py#L31) |

<a id="entry-13"></a>

## sim_sft/run_sampling.sh

[Source](sim_sft/run_sampling.sh)

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `SCRIPT_DIR` | `"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"` | [L29](sim_sft/run_sampling.sh#L29) |
| `SIM_RL_ROOT` | `"${SIM_RL_ROOT:-${SCRIPT_DIR}/../sim_rl}"` | [L30](sim_sft/run_sampling.sh#L30) |
| `TASK_FILE` | `"${TASK_FILE:-${SIM_RL_ROOT}/prepared_awm/train_tools_lt30.jsonl}"` | [L32](sim_sft/run_sampling.sh#L32) |
| `OUTPUT_DIR` | `"${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/trajectories}"` | [L33](sim_sft/run_sampling.sh#L33) |
| `LOG_DIR` | `"${LOG_DIR:-${SCRIPT_DIR}/logs}"` | [L34](sim_sft/run_sampling.sh#L34) |
| `ROUNDS` | `"${ROUNDS:-5}"` | [L35](sim_sft/run_sampling.sh#L35) |
| `MAX_TURNS` | `"${MAX_TURNS:-50}"` | [L36](sim_sft/run_sampling.sh#L36) |
| `CONCURRENCY` | `"${CONCURRENCY:-32}"` | [L37](sim_sft/run_sampling.sh#L37) |
| `SAMPLER` | `"${SAMPLER:-trajectories}"` | [L38](sim_sft/run_sampling.sh#L38) |
| `POLICY_BASE_URL` | `"${POLICY_BASE_URL:-https://<POLICY_API_HOST>/v1}"` | [L47](sim_sft/run_sampling.sh#L47) |
| `POLICY_MODEL` | `"${POLICY_MODEL:-DeepSeek-V4-Pro}"` | [L48](sim_sft/run_sampling.sh#L48) |
| `POLICY_FALLBACK_MODEL` | `"${POLICY_FALLBACK_MODEL:-Qwen3.8-max}"` | [L49](sim_sft/run_sampling.sh#L49) |
| `POLICY_API_KEY` | `"${POLICY_API_KEY:-}"` | [L50](sim_sft/run_sampling.sh#L50) |
| `POLICY_API_KEY_FILE` | `"${POLICY_API_KEY_FILE:-<PATH_TO_POLICY_API_KEY_FILE>}"` | [L51](sim_sft/run_sampling.sh#L51) |
| `POLICY_API_KEY_INDEX` | `"${POLICY_API_KEY_INDEX:-1}"` | [L52](sim_sft/run_sampling.sh#L52) |
| `POLICY_TEMPERATURE` | `"${POLICY_TEMPERATURE:-1.0}"` | [L53](sim_sft/run_sampling.sh#L53) |
| `POLICY_TOP_P` | `"${POLICY_TOP_P:-0.95}"` | [L54](sim_sft/run_sampling.sh#L54) |
| `WORLD_MODEL_BASE_URLS` | `"${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"` | [L57](sim_sft/run_sampling.sh#L57) |
| `WORLD_MODEL_MODEL` | `"${WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"` | [L58](sim_sft/run_sampling.sh#L58) |
| `WORLD_MODEL_API_KEY` | `"${WORLD_MODEL_API_KEY:-EMPTY}"` | [L59](sim_sft/run_sampling.sh#L59) |
| `WORLD_MODEL_TEMPERATURE` | `"${WORLD_MODEL_TEMPERATURE:-0.6}"` | [L60](sim_sft/run_sampling.sh#L60) |
| `WORLD_MODEL_TOP_P` | `"${WORLD_MODEL_TOP_P:-0.95}"` | [L61](sim_sft/run_sampling.sh#L61) |
| `WORLD_MODEL_MAX_TOKENS` | `"${WORLD_MODEL_MAX_TOKENS:-4096}"` | [L62](sim_sft/run_sampling.sh#L62) |
| `POLICY_BASE_URL` | `export POLICY_BASE_URL` | [L64](sim_sft/run_sampling.sh#L64) |
| `POLICY_MODEL` | `export POLICY_MODEL` | [L64](sim_sft/run_sampling.sh#L64) |
| `POLICY_FALLBACK_MODEL` | `export POLICY_FALLBACK_MODEL` | [L64](sim_sft/run_sampling.sh#L64) |
| `POLICY_API_KEY` | `export POLICY_API_KEY` | [L64](sim_sft/run_sampling.sh#L64) |
| `POLICY_API_KEY_FILE` | `export POLICY_API_KEY_FILE` | [L65](sim_sft/run_sampling.sh#L65) |
| `POLICY_API_KEY_INDEX` | `export POLICY_API_KEY_INDEX` | [L65](sim_sft/run_sampling.sh#L65) |
| `WORLD_MODEL_BASE_URLS` | `export WORLD_MODEL_BASE_URLS` | [L66](sim_sft/run_sampling.sh#L66) |
| `WORLD_MODEL_MODEL` | `export WORLD_MODEL_MODEL` | [L66](sim_sft/run_sampling.sh#L66) |
| `WORLD_MODEL_API_KEY` | `export WORLD_MODEL_API_KEY` | [L66](sim_sft/run_sampling.sh#L66) |
| `PYTHONPATH` | `"${SIM_RL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"` | [L67](sim_sft/run_sampling.sh#L67) |
| `NO_PROXY` | `"${NO_PROXY:-*}"` | [L68](sim_sft/run_sampling.sh#L68) |
| `RUN_LOG` | `"${RUN_LOG:-${LOG_DIR}/sampling.$(date +%Y%m%d-%H%M%S).log}"` | [L81](sim_sft/run_sampling.sh#L81) |
| `COMMAND` | `(` | [L83](sim_sft/run_sampling.sh#L83) |

<a id="entry-14"></a>

## sim_sft/sample_trajectories.py

[Source](sim_sft/sample_trajectories.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `DEFAULT_TASK_FILE` | `Path( os.environ.get("SIM_SFT_TASK_FILE", str(SIM_RL_ROOT / "prepared_awm" / "train_tools_lt30.jsonl")) )` | [L35](sim_sft/sample_trajectories.py#L35) |
| `DEFAULT_API_BASE_URL` | `os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")` | [L41](sim_sft/sample_trajectories.py#L41) |
| `DEFAULT_API_MODEL` | `os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")` | [L42](sim_sft/sample_trajectories.py#L42) |
| `DEFAULT_FALLBACK_API_MODEL` | `os.environ.get("POLICY_FALLBACK_MODEL", "Qwen3.8-max")` | [L43](sim_sft/sample_trajectories.py#L43) |
| `DEFAULT_API_KEY` | `os.environ.get("POLICY_API_KEY", "")` | [L44](sim_sft/sample_trajectories.py#L44) |
| `DEFAULT_KEY_FILE` | `Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))` | [L45](sim_sft/sample_trajectories.py#L45) |
| `DEFAULT_KEY_INDEX` | `int(os.environ.get("POLICY_API_KEY_INDEX", "1"))` | [L46](sim_sft/sample_trajectories.py#L46) |
| `DEFAULT_WORLD_MODEL_URLS` | `os.environ.get( "WORLD_MODEL_BASE_URLS", "http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1" )` | [L49](sim_sft/sample_trajectories.py#L49) |
| `DEFAULT_WORLD_MODEL` | `os.environ.get("WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")` | [L52](sim_sft/sample_trajectories.py#L52) |
| `DEFAULT_WORLD_MODEL_API_KEY` | `os.environ.get("WORLD_MODEL_API_KEY", "EMPTY")` | [L53](sim_sft/sample_trajectories.py#L53) |
| `AWM_SFT_DEBUG` | `if os.environ.get("AWM_SFT_DEBUG") == "1":` | [L87](sim_sft/sample_trajectories.py#L87) |
| `AGENTIC_RL_USE_WORLD_MODEL` | `os.environ["AGENTIC_RL_USE_WORLD_MODEL"] = "1"` | [L410](sim_sft/sample_trajectories.py#L410) |
| `AGENTIC_RL_WORLD_MODEL_BASE_URL` | `os.environ["AGENTIC_RL_WORLD_MODEL_BASE_URL"] = args.world_model_urls` | [L411](sim_sft/sample_trajectories.py#L411) |
| `AGENTIC_RL_WORLD_MODEL_MODEL` | `os.environ["AGENTIC_RL_WORLD_MODEL_MODEL"] = args.world_model` | [L412](sim_sft/sample_trajectories.py#L412) |
| `AGENTIC_RL_WORLD_MODEL_API_KEY` | `os.environ["AGENTIC_RL_WORLD_MODEL_API_KEY"] = args.world_model_api_key` | [L413](sim_sft/sample_trajectories.py#L413) |
| `AGENTIC_RL_WORLD_MODEL_MAX_TOKENS` | `os.environ["AGENTIC_RL_WORLD_MODEL_MAX_TOKENS"] = str(args.world_max_tokens)` | [L414](sim_sft/sample_trajectories.py#L414) |
| `AGENTIC_RL_WORLD_MODEL_TEMPERATURE` | `os.environ["AGENTIC_RL_WORLD_MODEL_TEMPERATURE"] = str(args.world_temperature)` | [L415](sim_sft/sample_trajectories.py#L415) |
| `AGENTIC_RL_WORLD_MODEL_TOP_P` | `os.environ["AGENTIC_RL_WORLD_MODEL_TOP_P"] = str(args.world_top_p)` | [L416](sim_sft/sample_trajectories.py#L416) |
| `NO_PROXY` | `os.environ["NO_PROXY"] = "*"` | [L823](sim_sft/sample_trajectories.py#L823) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--task-file` | `type=Path; default=DEFAULT_TASK_FILE` | [L746](sim_sft/sample_trajectories.py#L746) |
| `--task-id` | `action="append"; default=[]; help="repeatable task_id filter"` | [L747](sim_sft/sample_trajectories.py#L747) |
| `--limit` | `type=int; default=0; help="max tasks; 0 means all"` | [L748](sim_sft/sample_trajectories.py#L748) |
| `--rounds`, `--attempts` | `dest="rounds"; type=int; default=3; help="trajectory attempts per task"` | [L749](sim_sft/sample_trajectories.py#L749) |
| `--output-dir` | `type=Path; default=DEFAULT_OUTPUT_DIR` | [L757](sim_sft/sample_trajectories.py#L757) |
| `--concurrency` | `type=int; default=32` | [L758](sim_sft/sample_trajectories.py#L758) |
| `--max-turns` | `type=int; default=DEFAULT_MAX_TURNS` | [L759](sim_sft/sample_trajectories.py#L759) |
| `--max-tokens` | `type=int; default=DEFAULT_MAX_TOKENS` | [L760](sim_sft/sample_trajectories.py#L760) |
| `--resume` | `action="store_true"` | [L761](sim_sft/sample_trajectories.py#L761) |
| `--dry-run` | `action="store_true"` | [L762](sim_sft/sample_trajectories.py#L762) |
| `--api-base-url` | `default=DEFAULT_API_BASE_URL` | [L764](sim_sft/sample_trajectories.py#L764) |
| `--api-key-file` | `type=Path; default=DEFAULT_KEY_FILE` | [L765](sim_sft/sample_trajectories.py#L765) |
| `--api-key-index` | `type=int; default=DEFAULT_KEY_INDEX` | [L766](sim_sft/sample_trajectories.py#L766) |
| `--model` | `default=DEFAULT_API_MODEL` | [L767](sim_sft/sample_trajectories.py#L767) |
| `--fallback-model` | `default=DEFAULT_FALLBACK_API_MODEL` | [L768](sim_sft/sample_trajectories.py#L768) |
| `--fallback-base-url` | `default=""` | [L769](sim_sft/sample_trajectories.py#L769) |
| `--force-fallback` | `action="store_true"` | [L770](sim_sft/sample_trajectories.py#L770) |
| `--agent-temperature` | `type=float; default=1.0` | [L771](sim_sft/sample_trajectories.py#L771) |
| `--agent-top-p` | `type=float; default=0.95` | [L772](sim_sft/sample_trajectories.py#L772) |
| `--enable-thinking` | `action="store_true"; default=True` | [L773](sim_sft/sample_trajectories.py#L773) |
| `--no-enable-thinking` | `dest="enable_thinking"; action="store_false"` | [L774](sim_sft/sample_trajectories.py#L774) |
| `--request-timeout` | `type=float; default=600.0` | [L775](sim_sft/sample_trajectories.py#L775) |
| `--agent-retries` | `type=int; default=3` | [L776](sim_sft/sample_trajectories.py#L776) |
| `--world-model-urls` | `default=DEFAULT_WORLD_MODEL_URLS` | [L778](sim_sft/sample_trajectories.py#L778) |
| `--world-model` | `default=DEFAULT_WORLD_MODEL` | [L782](sim_sft/sample_trajectories.py#L782) |
| `--world-model-api-key` | `default=DEFAULT_WORLD_MODEL_API_KEY` | [L783](sim_sft/sample_trajectories.py#L783) |
| `--world-temperature` | `type=float; default=0.6` | [L787](sim_sft/sample_trajectories.py#L787) |
| `--world-top-p` | `type=float; default=0.95` | [L788](sim_sft/sample_trajectories.py#L788) |
| `--world-max-tokens` | `type=int; default=4096` | [L789](sim_sft/sample_trajectories.py#L789) |
| `--max-seq-len` | `type=int; default=DEFAULT_MAX_SEQ_LEN` | [L791](sim_sft/sample_trajectories.py#L791) |
| `--max-prompt-tokens` | `type=int; default=DEFAULT_MAX_PROMPT_TOKENS` | [L792](sim_sft/sample_trajectories.py#L792) |
| `--context-budget-margin` | `type=int; default=DEFAULT_CONTEXT_BUDGET_MARGIN` | [L793](sim_sft/sample_trajectories.py#L793) |
| `--max-tool-result-tokens` | `type=int; default=DEFAULT_MAX_TOOL_RESULT_TOKENS` | [L794](sim_sft/sample_trajectories.py#L794) |

<a id="entry-15"></a>

## sim_sft/sample_complement.py

[Source](sim_sft/sample_complement.py)

No environment variables or CLI arguments of its own: it loads `sample_trajectories.py`, replaces the world-model simulator and calls that module's `main()`.

<a id="entry-16"></a>

## sim_sft/prepare_train_complement.py

[Source](sim_sft/prepare_train_complement.py)

No environment variables or CLI arguments; the input and output paths are fixed relative to `sim_rl/prepared_awm` and `sim_sft/outputs`.

<a id="entry-17"></a>

## sim_sft/score_trajectories.py

[Source](sim_sft/score_trajectories.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `DEFAULT_JUDGE_BASE_URL` | `os.environ.get("WM_JUDGE_BASE_URL", "http://<JUDGE_HOST>:<JUDGE_PORT>/v1")` | [L30](sim_sft/score_trajectories.py#L30) |
| `DEFAULT_JUDGE_MODEL` | `os.environ.get("WM_JUDGE_MODEL", "DeepSeek-V4-Pro")` | [L31](sim_sft/score_trajectories.py#L31) |
| `DEFAULT_JUDGE_API_KEY` | `os.environ.get("WM_JUDGE_API_KEY", "EMPTY")` | [L32](sim_sft/score_trajectories.py#L32) |
| `DEFAULT_JUDGE_MAX_TOKENS` | `int(os.environ.get("WM_JUDGE_MAX_TOKENS", "32"))` | [L33](sim_sft/score_trajectories.py#L33) |
| `DEFAULT_JUDGE_CONCURRENCY` | `int(os.environ.get("WM_JUDGE_CONCURRENCY", "128"))` | [L34](sim_sft/score_trajectories.py#L34) |
| `WM_JUDGE_BASE_URL` | `os.environ["WM_JUDGE_BASE_URL"] = args.judge_base_url` | [L118](sim_sft/score_trajectories.py#L118) |
| `WM_JUDGE_MODEL` | `os.environ["WM_JUDGE_MODEL"] = args.judge_model` | [L119](sim_sft/score_trajectories.py#L119) |
| `WM_JUDGE_API_KEY` | `os.environ["WM_JUDGE_API_KEY"] = args.judge_api_key` | [L120](sim_sft/score_trajectories.py#L120) |
| `WM_JUDGE_MAX_TOKENS` | `os.environ["WM_JUDGE_MAX_TOKENS"] = str(args.judge_max_tokens)` | [L121](sim_sft/score_trajectories.py#L121) |
| `WM_JUDGE_CONCURRENCY` | `os.environ["WM_JUDGE_CONCURRENCY"] = str(args.judge_concurrency)` | [L122](sim_sft/score_trajectories.py#L122) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--input` | `type=Path; default=DEFAULT_INPUT` | [L59](sim_sft/score_trajectories.py#L59) |
| `--output` | `type=Path; default=None; help="Defaults to overwriting --input."` | [L60](sim_sft/score_trajectories.py#L60) |
| `--limit` | `type=int; default=None` | [L61](sim_sft/score_trajectories.py#L61) |
| `--judge-base-url` | `default=DEFAULT_JUDGE_BASE_URL` | [L62](sim_sft/score_trajectories.py#L62) |
| `--judge-model` | `default=DEFAULT_JUDGE_MODEL` | [L63](sim_sft/score_trajectories.py#L63) |
| `--judge-api-key` | `default=DEFAULT_JUDGE_API_KEY` | [L64](sim_sft/score_trajectories.py#L64) |
| `--judge-max-tokens` | `type=int; default=DEFAULT_JUDGE_MAX_TOKENS` | [L65](sim_sft/score_trajectories.py#L65) |
| `--judge-concurrency` | `type=int; default=DEFAULT_JUDGE_CONCURRENCY` | [L66](sim_sft/score_trajectories.py#L66) |
| `--update-attempt-files` | `action="store_true"; help="Also rewrite the per-attempt JSON files under <input dir>/trajectories/."` | [L67](sim_sft/score_trajectories.py#L67) |

<a id="entry-18"></a>

## sim_sft/convert_trajectories_to_sft.py

[Source](sim_sft/convert_trajectories_to_sft.py)

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--input` | `type=Path; default=DEFAULT_INPUT` | [L374](sim_sft/convert_trajectories_to_sft.py#L374) |
| `--output` | `type=Path; default=DEFAULT_OUTPUT` | [L375](sim_sft/convert_trajectories_to_sft.py#L375) |
| `--source-run` | `default="sim_sft_trajectories"` | [L376](sim_sft/convert_trajectories_to_sft.py#L376) |
| `--min-judge-score` | `type=float; default=DEFAULT_MIN_JUDGE_SCORE` | [L377](sim_sft/convert_trajectories_to_sft.py#L377) |
| `--limit` | `type=int; default=None` | [L378](sim_sft/convert_trajectories_to_sft.py#L378) |

<a id="entry-19"></a>

## sim_sft/add_sft_token_counts.py

[Source](sim_sft/add_sft_token_counts.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `DEFAULT_INPUT` | `Path( os.environ.get( "SIM_SFT_MESSAGES_FILE", str(SCRIPT_DIR / "outputs" / "sim_sft_agent_messages.jsonl"), ) )` | [L31](sim_sft/add_sft_token_counts.py#L31) |
| `DEFAULT_MODEL` | `Path( os.environ.get("POLICY_TOKENIZER_PATH", "<PATH_TO_QWEN35_4B_CHECKPOINT>") )` | [L37](sim_sft/add_sft_token_counts.py#L37) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--input` | `type=Path; default=DEFAULT_INPUT` | [L44](sim_sft/add_sft_token_counts.py#L44) |
| `--output` | `type=Path; default=None; help="Enriched JSONL output path. Defaults to overwriting --input atomically."` | [L45](sim_sft/add_sft_token_counts.py#L45) |
| `--summary` | `type=Path; default=None; help="Summary JSON output path. Defaults to '<output>.token_stats_summary.json'."` | [L51](sim_sft/add_sft_token_counts.py#L51) |
| `--model` | `type=Path; default=DEFAULT_MODEL` | [L57](sim_sft/add_sft_token_counts.py#L57) |
| `--limit` | `type=int; default=None` | [L58](sim_sft/add_sft_token_counts.py#L58) |
| `--add-generation-prompt` | `action="store_true"` | [L59](sim_sft/add_sft_token_counts.py#L59) |
| `--drop-longest-percent` | `type=float; default=0.0; help="Write a filtered copy without the longest N percent of records (0 disables)."` | [L60](sim_sft/add_sft_token_counts.py#L60) |
| `--filtered-output` | `type=Path; default=None; help="Filtered JSONL path. Defaults to '<output>_p99_filtered.jsonl'."` | [L66](sim_sft/add_sft_token_counts.py#L66) |

<a id="entry-20"></a>

## sim_sft/train_sim_sft.sh

[Source](sim_sft/train_sim_sft.sh)

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `SCRIPT_DIR` | `"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"` | [L25](sim_sft/train_sim_sft.sh#L25) |
| `PROJECT_ROOT` | `"${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"` | [L26](sim_sft/train_sim_sft.sh#L26) |
| `CODE_ROOT` | `"${CODE_ROOT:-${PROJECT_ROOT}/cpt}"` | [L27](sim_sft/train_sim_sft.sh#L27) |
| `SWIFT_ROOT` | `"${SWIFT_ROOT:-${CODE_ROOT}/ms-swift}"` | [L28](sim_sft/train_sim_sft.sh#L28) |
| `SWIFT_VENV` | `"${SWIFT_VENV:-${SCRIPT_DIR}/.venv}"` | [L29](sim_sft/train_sim_sft.sh#L29) |
| `CACHE_ROOT` | `"${CACHE_ROOT:-${PROJECT_ROOT}/cache/sim_sft}"` | [L30](sim_sft/train_sim_sft.sh#L30) |
| `PLUGIN_PATH` | `"${PLUGIN_PATH:-${PROJECT_ROOT}/sft_code/register_qwen3_5_text.py}"` | [L31](sim_sft/train_sim_sft.sh#L31) |
| `MODEL_PATH` | `"${MODEL_PATH:-${PROJECT_ROOT}/models/qwen35_4b}"` | [L33](sim_sft/train_sim_sft.sh#L33) |
| `MODEL_TYPE` | `"${MODEL_TYPE:-qwen3_5}"` | [L34](sim_sft/train_sim_sft.sh#L34) |
| `TEMPLATE` | `"${TEMPLATE:-qwen3_5}"` | [L35](sim_sft/train_sim_sft.sh#L35) |
| `DATASET_PATH` | `"${DATASET_PATH:-${SCRIPT_DIR}/outputs/sim_sft_agent_messages_p99_filtered.jsonl}"` | [L36](sim_sft/train_sim_sft.sh#L36) |
| `OUTPUT_DIR` | `"${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/sft_qwen35_4b_sim_sft}"` | [L37](sim_sft/train_sim_sft.sh#L37) |
| `CUDA_VISIBLE_DEVICES` | `"${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"` | [L39](sim_sft/train_sim_sft.sh#L39) |
| `NPROC_PER_NODE` | `"${NPROC_PER_NODE:-8}"` | [L40](sim_sft/train_sim_sft.sh#L40) |
| `MASTER_ADDR` | `"${SINGLE_NODE_MASTER_ADDR:-127.0.0.1}"` | [L41](sim_sft/train_sim_sft.sh#L41) |
| `MASTER_PORT` | `"${SINGLE_NODE_MASTER_PORT:-29514}"` | [L42](sim_sft/train_sim_sft.sh#L42) |
| `MAX_LENGTH` | `"${MAX_LENGTH:-16384}"` | [L45](sim_sft/train_sim_sft.sh#L45) |
| `TRUNCATION_STRATEGY` | `"${TRUNCATION_STRATEGY:-right}"` | [L46](sim_sft/train_sim_sft.sh#L46) |
| `NUM_TRAIN_EPOCHS` | `"${NUM_TRAIN_EPOCHS:-2}"` | [L47](sim_sft/train_sim_sft.sh#L47) |
| `PER_DEVICE_TRAIN_BATCH_SIZE` | `"${PER_DEVICE_TRAIN_BATCH_SIZE:-1}"` | [L48](sim_sft/train_sim_sft.sh#L48) |
| `PER_DEVICE_EVAL_BATCH_SIZE` | `"${PER_DEVICE_EVAL_BATCH_SIZE:-1}"` | [L49](sim_sft/train_sim_sft.sh#L49) |
| `SEQUENCE_PARALLEL_SIZE` | `"${SEQUENCE_PARALLEL_SIZE:-2}"` | [L50](sim_sft/train_sim_sft.sh#L50) |
| `GRADIENT_ACCUMULATION_STEPS` | `"${GRADIENT_ACCUMULATION_STEPS:-32}"` | [L51](sim_sft/train_sim_sft.sh#L51) |
| `LEARNING_RATE` | `"${LEARNING_RATE:-1e-5}"` | [L52](sim_sft/train_sim_sft.sh#L52) |
| `OPTIM` | `"${OPTIM:-adamw_torch_fused}"` | [L53](sim_sft/train_sim_sft.sh#L53) |
| `LOSS_SCALE` | `"${LOSS_SCALE:-default}"` | [L54](sim_sft/train_sim_sft.sh#L54) |
| `ATTN_IMPL` | `"${ATTN_IMPL:-flash_attn}"` | [L55](sim_sft/train_sim_sft.sh#L55) |
| `PACKING` | `"${PACKING:-false}"` | [L56](sim_sft/train_sim_sft.sh#L56) |
| `PADDING_FREE` | `"${PADDING_FREE:-false}"` | [L57](sim_sft/train_sim_sft.sh#L57) |
| `DEEPSPEED` | `"${DEEPSPEED:-zero3}"` | [L58](sim_sft/train_sim_sft.sh#L58) |
| `DATASET_NUM_PROC` | `"${DATASET_NUM_PROC:-8}"` | [L59](sim_sft/train_sim_sft.sh#L59) |
| `DATALOADER_NUM_WORKERS` | `"${DATALOADER_NUM_WORKERS:-4}"` | [L60](sim_sft/train_sim_sft.sh#L60) |
| `LOAD_FROM_CACHE_FILE` | `"${LOAD_FROM_CACHE_FILE:-false}"` | [L61](sim_sft/train_sim_sft.sh#L61) |
| `DATASET_SHUFFLE` | `"${DATASET_SHUFFLE:-true}"` | [L62](sim_sft/train_sim_sft.sh#L62) |
| `GROUP_BY_LENGTH` | `"${GROUP_BY_LENGTH:-false}"` | [L63](sim_sft/train_sim_sft.sh#L63) |
| `DDP_TIMEOUT` | `"${DDP_TIMEOUT:-18000000}"` | [L64](sim_sft/train_sim_sft.sh#L64) |
| `SAVE_STEPS` | `"${SAVE_STEPS:-20}"` | [L65](sim_sft/train_sim_sft.sh#L65) |
| `LOGGING_STEPS` | `"${LOGGING_STEPS:-1}"` | [L66](sim_sft/train_sim_sft.sh#L66) |
| `SAVE_TOTAL_LIMIT` | `"${SAVE_TOTAL_LIMIT:-200}"` | [L67](sim_sft/train_sim_sft.sh#L67) |
| `WARMUP_RATIO` | `"${WARMUP_RATIO:-0.03}"` | [L68](sim_sft/train_sim_sft.sh#L68) |
| `WEIGHT_DECAY` | `"${WEIGHT_DECAY:-0.1}"` | [L69](sim_sft/train_sim_sft.sh#L69) |
| `MAX_GRAD_NORM` | `"${MAX_GRAD_NORM:-1.0}"` | [L70](sim_sft/train_sim_sft.sh#L70) |
| `MAX_STEPS` | `"${MAX_STEPS:-}"` | [L71](sim_sft/train_sim_sft.sh#L71) |
| `TRAIN_USER_LOSS` | `"${TRAIN_USER_LOSS:-true}"` | [L72](sim_sft/train_sim_sft.sh#L72) |
| `DRY_RUN` | `"${DRY_RUN:-false}"` | [L73](sim_sft/train_sim_sft.sh#L73) |
| `IFS` | `',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"` | [L96](sim_sft/train_sim_sft.sh#L96) |
| `DP_SIZE` | `$((NPROC_PER_NODE / SEQUENCE_PARALLEL_SIZE))` | [L105](sim_sft/train_sim_sft.sh#L105) |
| `EFFECTIVE_BATCH_SIZE` | `$((DP_SIZE * PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))` | [L106](sim_sft/train_sim_sft.sh#L106) |
| `HF_HUB_OFFLINE` | `1` | [L118](sim_sft/train_sim_sft.sh#L118) |
| `TRANSFORMERS_OFFLINE` | `1` | [L119](sim_sft/train_sim_sft.sh#L119) |
| `HF_DATASETS_OFFLINE` | `1` | [L120](sim_sft/train_sim_sft.sh#L120) |
| `MODELSCOPE_OFFLINE` | `1` | [L121](sim_sft/train_sim_sft.sh#L121) |
| `HF_HOME` | `"${CACHE_ROOT}/huggingface"` | [L122](sim_sft/train_sim_sft.sh#L122) |
| `HF_DATASETS_CACHE` | `"${CACHE_ROOT}/huggingface/datasets"` | [L123](sim_sft/train_sim_sft.sh#L123) |
| `TRANSFORMERS_CACHE` | `"${CACHE_ROOT}/huggingface/transformers"` | [L124](sim_sft/train_sim_sft.sh#L124) |
| `MODELSCOPE_CACHE` | `"${CACHE_ROOT}/modelscope"` | [L125](sim_sft/train_sim_sft.sh#L125) |
| `XDG_CACHE_HOME` | `"${CACHE_ROOT}/xdg"` | [L126](sim_sft/train_sim_sft.sh#L126) |
| `TMPDIR` | `"${CACHE_ROOT}/tmp"` | [L127](sim_sft/train_sim_sft.sh#L127) |
| `CUDA_VISIBLE_DEVICES` | `export CUDA_VISIBLE_DEVICES` | [L128](sim_sft/train_sim_sft.sh#L128) |
| `TOKENIZERS_PARALLELISM` | `"${TOKENIZERS_PARALLELISM:-false}"` | [L129](sim_sft/train_sim_sft.sh#L129) |
| `PYTORCH_ALLOC_CONF` | `"${PYTORCH_ALLOC_CONF:-expandable_segments:True}"` | [L130](sim_sft/train_sim_sft.sh#L130) |
| `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` | `"${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-1800}"` | [L131](sim_sft/train_sim_sft.sh#L131) |
| `TORCH_NCCL_ENABLE_MONITORING` | `"${TORCH_NCCL_ENABLE_MONITORING:-0}"` | [L132](sim_sft/train_sim_sft.sh#L132) |
| `TORCH_NCCL_BLOCKING_WAIT` | `"${TORCH_NCCL_BLOCKING_WAIT:-1}"` | [L133](sim_sft/train_sim_sft.sh#L133) |
| `NCCL_ASYNC_ERROR_HANDLING` | `"${NCCL_ASYNC_ERROR_HANDLING:-1}"` | [L134](sim_sft/train_sim_sft.sh#L134) |
| `NCCL_BLOCKING_WAIT` | `"${NCCL_BLOCKING_WAIT:-1}"` | [L135](sim_sft/train_sim_sft.sh#L135) |
| `NCCL_DEBUG` | `"${NCCL_DEBUG:-WARN}"` | [L136](sim_sft/train_sim_sft.sh#L136) |
| `SWIFT_SKIP_ZERO3_PARAM_INFO` | `"${SWIFT_SKIP_ZERO3_PARAM_INFO:-1}"` | [L137](sim_sft/train_sim_sft.sh#L137) |
| `IMAGE_MAX_TOKEN_NUM` | `"${IMAGE_MAX_TOKEN_NUM:-1024}"` | [L138](sim_sft/train_sim_sft.sh#L138) |
| `VIDEO_MAX_TOKEN_NUM` | `"${VIDEO_MAX_TOKEN_NUM:-128}"` | [L139](sim_sft/train_sim_sft.sh#L139) |
| `FPS_MAX_FRAMES` | `"${FPS_MAX_FRAMES:-12}"` | [L140](sim_sft/train_sim_sft.sh#L140) |
| `PYTHONUNBUFFERED` | `1` | [L141](sim_sft/train_sim_sft.sh#L141) |
| `SWIFT_TRAIN_USER_LOSS` | `1` | [L144](sim_sft/train_sim_sft.sh#L144) |
| `ARGS` | `(` | [L149](sim_sft/train_sim_sft.sh#L149) |
| `LAUNCH` | `(` | [L197](sim_sft/train_sim_sft.sh#L197) |

<a id="entry-21"></a>

## sim_sft/run_eval.sh

[Source](sim_sft/run_eval.sh)

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `SCRIPT_DIR` | `"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"` | [L23](sim_sft/run_eval.sh#L23) |
| `PROJECT_ROOT` | `"${PROJECT_ROOT:-$(cd -- "${SCRIPT_DIR}/../.." && pwd)}"` | [L24](sim_sft/run_eval.sh#L24) |
| `NO_PROXY` | `'*'` | [L27](sim_sft/run_eval.sh#L27) |
| `AWM_DIR` | `"${AWM_DIR:-${PROJECT_ROOT}/third_party/AWM}"` | [L31](sim_sft/run_eval.sh#L31) |
| `AWM_BIN` | `"${AWM_BIN:-${AWM_DIR}/.venv/bin/awm}"` | [L32](sim_sft/run_eval.sh#L32) |
| `VENV_ACTIVATE` | `"${VENV_ACTIVATE:-${AWM_DIR}/.venv/bin/activate}"` | [L33](sim_sft/run_eval.sh#L33) |
| `SGLANG_PYTHON` | `"${SGLANG_PYTHON:-${PROJECT_ROOT}/rl_miles/.venv-official/bin/python}"` | [L34](sim_sft/run_eval.sh#L34) |
| `SGLANG_REPO` | `"${SGLANG_REPO:-${PROJECT_ROOT}/rl_miles/sglang-miles}"` | [L35](sim_sft/run_eval.sh#L35) |
| `VENV_SITE` | `"${VENV_SITE:-${PROJECT_ROOT}/rl_miles/.venv-official/lib/python3.12/site-packages}"` | [L36](sim_sft/run_eval.sh#L36) |
| `MODEL_PATH` | `"${MODEL_PATH:-${PROJECT_ROOT}/models/qwen35_4b}"` | [L39](sim_sft/run_eval.sh#L39) |
| `MODEL_NAME` | `"${MODEL_NAME:-$(basename -- "${MODEL_PATH}")}"` | [L40](sim_sft/run_eval.sh#L40) |
| `OUTPUT_ROOT` | `"${OUTPUT_ROOT:-${SCRIPT_DIR}/eval_outputs/eval_$(date +%Y%m%d-%H%M%S)}"` | [L41](sim_sft/run_eval.sh#L41) |
| `LOG_ROOT` | `"${LOG_ROOT:-${SCRIPT_DIR}/logs/eval_$(date +%Y%m%d-%H%M%S)}"` | [L42](sim_sft/run_eval.sh#L42) |
| `HOST` | `"${HOST:-127.0.0.1}"` | [L44](sim_sft/run_eval.sh#L44) |
| `PORT` | `"${PORT:-39001}"` | [L45](sim_sft/run_eval.sh#L45) |
| `TP_SIZE` | `"${TP_SIZE:-8}"` | [L46](sim_sft/run_eval.sh#L46) |
| `CONTEXT_LENGTH` | `"${CONTEXT_LENGTH:-81920}"` | [L47](sim_sft/run_eval.sh#L47) |
| `MEM_FRACTION_STATIC` | `"${MEM_FRACTION_STATIC:-0.80}"` | [L48](sim_sft/run_eval.sh#L48) |
| `CUDA_VISIBLE_DEVICES` | `"${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"` | [L49](sim_sft/run_eval.sh#L49) |
| `MAX_TURNS` | `"${MAX_TURNS:-20}"` | [L52](sim_sft/run_eval.sh#L52) |
| `MAX_TOOL_CALLS_PER_TURN` | `"${MAX_TOOL_CALLS_PER_TURN:-1}"` | [L53](sim_sft/run_eval.sh#L53) |
| `MAX_CONCURRENCY` | `"${MAX_CONCURRENCY:-128}"` | [L54](sim_sft/run_eval.sh#L54) |
| `MAX_RETRIES` | `"${MAX_RETRIES:-3}"` | [L55](sim_sft/run_eval.sh#L55) |
| `TEMPERATURE` | `"${TEMPERATURE:-1.0}"` | [L56](sim_sft/run_eval.sh#L56) |
| `BENCHES` | `"${BENCHES:-bfcl,tau2}"` | [L57](sim_sft/run_eval.sh#L57) |
| `RESUME` | `"${RESUME:-1}"` | [L58](sim_sft/run_eval.sh#L58) |
| `LIMIT` | `"${LIMIT:-}"` | [L59](sim_sft/run_eval.sh#L59) |
| `BFCL_DATA_DIR` | `"${BFCL_DATA_DIR:-${AWM_DIR}/mcp-adapted-bench/third_party/bfcl-original/bfcl_eval/data}"` | [L61](sim_sft/run_eval.sh#L61) |
| `BFCL_TEST_CATEGORIES` | `"${BFCL_TEST_CATEGORIES:-all}"` | [L62](sim_sft/run_eval.sh#L62) |
| `TAU2_ROOT` | `"${TAU2_ROOT:-${AWM_DIR}/mcp-adapted-bench/third_party/tau2-bench-verified}"` | [L63](sim_sft/run_eval.sh#L63) |
| `TAU2_DOMAINS` | `"${TAU2_DOMAINS:-all}"` | [L64](sim_sft/run_eval.sh#L64) |
| `TAU2_TASK_SPLIT` | `"${TAU2_TASK_SPLIT:-base}"` | [L65](sim_sft/run_eval.sh#L65) |
| `TAU2_USER_SIM_LLM_BASE_URL` | `"${TAU2_USER_SIM_LLM_BASE_URL:-http://<USER_SIM_HOST>:<USER_SIM_PORT>/v1}"` | [L68](sim_sft/run_eval.sh#L68) |
| `TAU2_USER_SIM_LLM_API_KEY` | `"${TAU2_USER_SIM_LLM_API_KEY:-EMPTY}"` | [L69](sim_sft/run_eval.sh#L69) |
| `TAU2_USER_SIM_LLM_MODEL` | `"${TAU2_USER_SIM_LLM_MODEL:-DeepSeek-V4-Flash}"` | [L70](sim_sft/run_eval.sh#L70) |
| `TAU2_USER_SIM_LLM_MAX_TOKENS` | `"${TAU2_USER_SIM_LLM_MAX_TOKENS:-4096}"` | [L71](sim_sft/run_eval.sh#L71) |
| `MASTER_LOG` | `"${MASTER_LOG:-${LOG_ROOT}/master.$(date +%Y%m%d-%H%M%S).log}"` | [L86](sim_sft/run_eval.sh#L86) |
| `PYTHONNOUSERSITE` | `1` | [L123](sim_sft/run_eval.sh#L123) |
| `SGLANG_DISABLE_CUDNN_CHECK` | `1` | [L124](sim_sft/run_eval.sh#L124) |
| `SGLANG_QWEN3_5_TEXT_ONLY` | `1` | [L125](sim_sft/run_eval.sh#L125) |
| `NO_PROXY` | `'*'` | [L126](sim_sft/run_eval.sh#L126) |
| `PYTHONPATH` | `local saved_py="${PYTHONPATH:-}"` | [L129](sim_sft/run_eval.sh#L129) |
| `PYTHONPATH` | `"${SGLANG_REPO}/python:${VENV_SITE}:${saved_py}"` | [L130](sim_sft/run_eval.sh#L130) |
| `PYTHONPATH` | `"${saved_py}"` | [L153](sim_sft/run_eval.sh#L153) |
| `OPENAI_BASE_URL` | `"http://${HOST}:${PORT}/v1"` | [L188](sim_sft/run_eval.sh#L188) |
| `OPENAI_API_KEY` | `"EMPTY"` | [L189](sim_sft/run_eval.sh#L189) |
| `AWM_SYN_LLM_PROVIDER` | `"openai"` | [L190](sim_sft/run_eval.sh#L190) |
| `AWM_SYN_OVERRIDE_MODEL` | `"${MODEL_NAME}"` | [L191](sim_sft/run_eval.sh#L191) |
| `TAU2_USER_SIM_LLM_BASE_URL` | `export TAU2_USER_SIM_LLM_BASE_URL` | [L192](sim_sft/run_eval.sh#L192) |
| `TAU2_USER_SIM_LLM_API_KEY` | `export TAU2_USER_SIM_LLM_API_KEY` | [L192](sim_sft/run_eval.sh#L192) |
| `TAU2_USER_SIM_LLM_MODEL` | `export TAU2_USER_SIM_LLM_MODEL` | [L193](sim_sft/run_eval.sh#L193) |
| `TAU2_USER_SIM_LLM_MAX_TOKENS` | `export TAU2_USER_SIM_LLM_MAX_TOKENS` | [L193](sim_sft/run_eval.sh#L193) |
| `SGLANG_LOG` | `"${LOG_ROOT}/sglang.log"` | [L237](sim_sft/run_eval.sh#L237) |
| `SERVER_PID` | `"$(cat "${LOG_ROOT}/sglang.pid" 2>/dev/null \|\| true)"` | [L242](sim_sft/run_eval.sh#L242) |
| `STATUS` | `0` | [L244](sim_sft/run_eval.sh#L244) |
| `STATUS` | `1` | [L251](sim_sft/run_eval.sh#L251) |

<a id="entry-22"></a>

## inference_lookahead/run_terminal_bench2.sh

[Source](inference_lookahead/run_terminal_bench2.sh)

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `SCRIPT_DIR` | `"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"` | [L16](inference_lookahead/run_terminal_bench2.sh#L16) |
| `SANDBOX_MASTER_URL` | `"${SANDBOX_MASTER_URL:-http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>}"` | [L19](inference_lookahead/run_terminal_bench2.sh#L19) |
| `SANDBOX_WORKER_URL` | `"${SANDBOX_WORKER_URL:-}"` | [L20](inference_lookahead/run_terminal_bench2.sh#L20) |
| `POLICY_BASE_URL` | `"${POLICY_BASE_URL:-https://<POLICY_API_HOST>/v1}"` | [L23](inference_lookahead/run_terminal_bench2.sh#L23) |
| `POLICY_MODEL` | `"${POLICY_MODEL:-DeepSeek-V4-Pro}"` | [L24](inference_lookahead/run_terminal_bench2.sh#L24) |
| `POLICY_API_KEY` | `"${POLICY_API_KEY:-}"` | [L25](inference_lookahead/run_terminal_bench2.sh#L25) |
| `POLICY_API_KEY_FILE` | `"${POLICY_API_KEY_FILE:-<PATH_TO_POLICY_API_KEY_FILE>}"` | [L26](inference_lookahead/run_terminal_bench2.sh#L26) |
| `POLICY_API_KEY_INDEX` | `"${POLICY_API_KEY_INDEX:-1}"` | [L27](inference_lookahead/run_terminal_bench2.sh#L27) |
| `POLICY_TEMPERATURE` | `"${POLICY_TEMPERATURE:-1.0}"` | [L28](inference_lookahead/run_terminal_bench2.sh#L28) |
| `POLICY_TOP_P` | `"${POLICY_TOP_P:-0.95}"` | [L29](inference_lookahead/run_terminal_bench2.sh#L29) |
| `WORLD_MODEL_BASE_URLS` | `"${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"` | [L32](inference_lookahead/run_terminal_bench2.sh#L32) |
| `WORLD_MODEL_MODEL` | `"${WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"` | [L33](inference_lookahead/run_terminal_bench2.sh#L33) |
| `WORLD_MODEL_API_KEY` | `"${WORLD_MODEL_API_KEY:-EMPTY}"` | [L34](inference_lookahead/run_terminal_bench2.sh#L34) |
| `WORLD_MODEL_TEMPERATURE` | `"${WORLD_MODEL_TEMPERATURE:-0.6}"` | [L35](inference_lookahead/run_terminal_bench2.sh#L35) |
| `WORLD_MODEL_TOP_P` | `"${WORLD_MODEL_TOP_P:-0.95}"` | [L36](inference_lookahead/run_terminal_bench2.sh#L36) |
| `WORLD_MODEL_MAX_TOKENS` | `"${WORLD_MODEL_MAX_TOKENS:-4096}"` | [L37](inference_lookahead/run_terminal_bench2.sh#L37) |
| `MODE` | `"${MODE:-world_model}"` | [L39](inference_lookahead/run_terminal_bench2.sh#L39) |
| `POLICY_SAMPLES` | `"${POLICY_SAMPLES:-3}"` | [L40](inference_lookahead/run_terminal_bench2.sh#L40) |
| `MAX_ACTIONS` | `"${MAX_ACTIONS:-50}"` | [L41](inference_lookahead/run_terminal_bench2.sh#L41) |
| `EPOCHS` | `"${EPOCHS:-1}"` | [L42](inference_lookahead/run_terminal_bench2.sh#L42) |
| `CONCURRENCY` | `"${CONCURRENCY:-16}"` | [L43](inference_lookahead/run_terminal_bench2.sh#L43) |
| `WORLD_MODEL_START_TURN` | `"${WORLD_MODEL_START_TURN:-3}"` | [L44](inference_lookahead/run_terminal_bench2.sh#L44) |
| `OUTPUT_ROOT` | `"${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs/terminal_bench2_${MODE}}"` | [L45](inference_lookahead/run_terminal_bench2.sh#L45) |
| `RUN_ID` | `"${RUN_ID:-terminal-bench2-${MODE}}"` | [L46](inference_lookahead/run_terminal_bench2.sh#L46) |
| `POLICY_BASE_URL` | `export POLICY_BASE_URL` | [L48](inference_lookahead/run_terminal_bench2.sh#L48) |
| `POLICY_MODEL` | `export POLICY_MODEL` | [L48](inference_lookahead/run_terminal_bench2.sh#L48) |
| `POLICY_API_KEY` | `export POLICY_API_KEY` | [L48](inference_lookahead/run_terminal_bench2.sh#L48) |
| `POLICY_API_KEY_FILE` | `export POLICY_API_KEY_FILE` | [L48](inference_lookahead/run_terminal_bench2.sh#L48) |
| `POLICY_API_KEY_INDEX` | `export POLICY_API_KEY_INDEX` | [L48](inference_lookahead/run_terminal_bench2.sh#L48) |
| `WORLD_MODEL_BASE_URLS` | `export WORLD_MODEL_BASE_URLS` | [L49](inference_lookahead/run_terminal_bench2.sh#L49) |
| `WORLD_MODEL_MODEL` | `export WORLD_MODEL_MODEL` | [L49](inference_lookahead/run_terminal_bench2.sh#L49) |
| `WORLD_MODEL_API_KEY` | `export WORLD_MODEL_API_KEY` | [L49](inference_lookahead/run_terminal_bench2.sh#L49) |
| `NO_PROXY` | `"${NO_PROXY:-*}"` | [L50](inference_lookahead/run_terminal_bench2.sh#L50) |
| `EXTRA_WORKER` | `()` | [L53](inference_lookahead/run_terminal_bench2.sh#L53) |
| `EXTRA_WORKER` | `(--worker-base-url "${SANDBOX_WORKER_URL}")` | [L55](inference_lookahead/run_terminal_bench2.sh#L55) |

<a id="entry-23"></a>

## inference_lookahead/terminal_bench2_lookahead.py

[Source](inference_lookahead/terminal_bench2_lookahead.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `DEFAULT_MASTER_URL` | `os.environ.get( "SANDBOX_MASTER_URL", "http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>" )` | [L39](inference_lookahead/terminal_bench2_lookahead.py#L39) |
| `DEFAULT_WORKER_BASE_URL` | `os.environ.get("SANDBOX_WORKER_URL", "")` | [L42](inference_lookahead/terminal_bench2_lookahead.py#L42) |
| `DEFAULT_API_BASE_URL` | `os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")` | [L45](inference_lookahead/terminal_bench2_lookahead.py#L45) |
| `DEFAULT_MODEL` | `os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")` | [L46](inference_lookahead/terminal_bench2_lookahead.py#L46) |
| `DEFAULT_API_KEY` | `os.environ.get("POLICY_API_KEY", "")` | [L47](inference_lookahead/terminal_bench2_lookahead.py#L47) |
| `DEFAULT_KEY_FILE` | `Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))` | [L48](inference_lookahead/terminal_bench2_lookahead.py#L48) |
| `DEFAULT_KEY_INDEX` | `int(os.environ.get("POLICY_API_KEY_INDEX", "1"))` | [L49](inference_lookahead/terminal_bench2_lookahead.py#L49) |
| `DEFAULT_WORLD_MODEL_BASE_URLS` | `os.environ.get( "WORLD_MODEL_BASE_URLS", "http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1" )` | [L52](inference_lookahead/terminal_bench2_lookahead.py#L52) |
| `DEFAULT_WORLD_MODEL_MODEL` | `os.environ.get("WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")` | [L55](inference_lookahead/terminal_bench2_lookahead.py#L55) |
| `DEFAULT_WORLD_MODEL_API_KEY` | `os.environ.get("WORLD_MODEL_API_KEY", "EMPTY")` | [L56](inference_lookahead/terminal_bench2_lookahead.py#L56) |
| `DEEPSEEK_API_KEY` | `or os.environ.get("DEEPSEEK_API_KEY")` | [L515](inference_lookahead/terminal_bench2_lookahead.py#L515) |
| `TESTTIME_API_KEY` | `or os.environ.get("TESTTIME_API_KEY")` | [L516](inference_lookahead/terminal_bench2_lookahead.py#L516) |
| `WORLD_MODEL_TIMING` | `debug_timing = bool(os.environ.get("WORLD_MODEL_TIMING"))` | [L801](inference_lookahead/terminal_bench2_lookahead.py#L801) |
| `WORLD_MODEL_TIMING` | `debug_timing = bool(os.environ.get("WORLD_MODEL_TIMING"))` | [L1483](inference_lookahead/terminal_bench2_lookahead.py#L1483) |
| `SWE_MASTER_URL` | `default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL),` | [L2066](inference_lookahead/terminal_bench2_lookahead.py#L2066) |
| `DEEPSEEK_API_BASE_URL` | `default=os.environ.get( "DEEPSEEK_API_BASE_URL", os.environ.get("TESTTIME_API_BASE_URL", DEFAULT_API_BASE_URL), ),` | [L2079](inference_lookahead/terminal_bench2_lookahead.py#L2079) |
| `DEEPSEEK_MODEL` | `default=os.environ.get( "DEEPSEEK_MODEL", os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL) ),` | [L2086](inference_lookahead/terminal_bench2_lookahead.py#L2086) |
| `DEEPSEEK_KEY_FILE` | `default=os.environ.get("DEEPSEEK_KEY_FILE", str(DEFAULT_KEY_FILE)),` | [L2092](inference_lookahead/terminal_bench2_lookahead.py#L2092) |
| `DEEPSEEK_KEY_INDEX` | `default=int(os.environ.get("DEEPSEEK_KEY_INDEX", str(DEFAULT_KEY_INDEX))),` | [L2099](inference_lookahead/terminal_bench2_lookahead.py#L2099) |
| `TERMINAL_CONCURRENCY` | `default=int(os.environ.get("TERMINAL_CONCURRENCY", "16")),` | [L2114](inference_lookahead/terminal_bench2_lookahead.py#L2114) |
| `DEEPSEEK_MAX_RESPONSE_TOKENS` | `default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "8192")),` | [L2122](inference_lookahead/terminal_bench2_lookahead.py#L2122) |
| `DEEPSEEK_TEMPERATURE` | `default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0")),` | [L2127](inference_lookahead/terminal_bench2_lookahead.py#L2127) |
| `DEEPSEEK_TOP_P` | `default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95")),` | [L2132](inference_lookahead/terminal_bench2_lookahead.py#L2132) |
| `AGENTIC_RL_WORLD_MODEL_BASE_URL` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS ),` | [L2152](inference_lookahead/terminal_bench2_lookahead.py#L2152) |
| `AGENTIC_RL_WORLD_MODEL_MODEL` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL ),` | [L2158](inference_lookahead/terminal_bench2_lookahead.py#L2158) |
| `AGENTIC_RL_WORLD_MODEL_API_KEY` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_API_KEY", DEFAULT_WORLD_MODEL_API_KEY ),` | [L2164](inference_lookahead/terminal_bench2_lookahead.py#L2164) |
| `AGENTIC_RL_WORLD_MODEL_MAX_TOKENS` | `default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "2048")),` | [L2171](inference_lookahead/terminal_bench2_lookahead.py#L2171) |
| `AGENTIC_RL_WORLD_MODEL_TEMPERATURE` | `default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6")),` | [L2176](inference_lookahead/terminal_bench2_lookahead.py#L2176) |
| `AGENTIC_RL_WORLD_MODEL_TOP_P` | `default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95")),` | [L2181](inference_lookahead/terminal_bench2_lookahead.py#L2181) |
| `DEEPSEEK_TIMEOUT` | `default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")),` | [L2186](inference_lookahead/terminal_bench2_lookahead.py#L2186) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--master-url` | `default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL)` | [L2064](inference_lookahead/terminal_bench2_lookahead.py#L2064) |
| `--worker-base-url` | `default=DEFAULT_WORKER_BASE_URL or None; help=( "Optional direct worker URL for episode create/act/destroy; task " "catalog is still pulled from --master-url." )` | [L2068](inference_lookahead/terminal_bench2_lookahead.py#L2068) |
| `--output-root` | `default=str(DEFAULT_OUTPUT_ROOT)` | [L2076](inference_lookahead/terminal_bench2_lookahead.py#L2076) |
| `--api-base-url` | `default=os.environ.get( "DEEPSEEK_API_BASE_URL", os.environ.get("TESTTIME_API_BASE_URL", DEFAULT_API_BASE_URL), )` | [L2077](inference_lookahead/terminal_bench2_lookahead.py#L2077) |
| `--model` | `default=os.environ.get( "DEEPSEEK_MODEL", os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL) )` | [L2084](inference_lookahead/terminal_bench2_lookahead.py#L2084) |
| `--key-file` | `default=os.environ.get("DEEPSEEK_KEY_FILE", str(DEFAULT_KEY_FILE))` | [L2090](inference_lookahead/terminal_bench2_lookahead.py#L2090) |
| `--key-index`, `--key-line` | `dest="key_index"; type=int; default=int(os.environ.get("DEEPSEEK_KEY_INDEX", str(DEFAULT_KEY_INDEX)))` | [L2094](inference_lookahead/terminal_bench2_lookahead.py#L2094) |
| `--task-id` | `action="append"; default=[]` | [L2101](inference_lookahead/terminal_bench2_lookahead.py#L2101) |
| `--limit` | `type=int; default=0` | [L2102](inference_lookahead/terminal_bench2_lookahead.py#L2102) |
| `--epochs`, `--rounds` | `dest="epochs"; type=int; default=1; help="Run the selected task set this many epochs, each in epoch_NNNN/."` | [L2103](inference_lookahead/terminal_bench2_lookahead.py#L2103) |
| `--concurrency` | `type=int; default=int(os.environ.get("TERMINAL_CONCURRENCY", "16"))` | [L2111](inference_lookahead/terminal_bench2_lookahead.py#L2111) |
| `--max-actions` | `type=int; default=50` | [L2116](inference_lookahead/terminal_bench2_lookahead.py#L2116) |
| `--max-obs-chars` | `type=int; default=24000` | [L2117](inference_lookahead/terminal_bench2_lookahead.py#L2117) |
| `--context-turns` | `type=int; default=10` | [L2118](inference_lookahead/terminal_bench2_lookahead.py#L2118) |
| `--max-response-tokens` | `type=int; default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "8192"))` | [L2119](inference_lookahead/terminal_bench2_lookahead.py#L2119) |
| `--temperature` | `type=float; default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0"))` | [L2124](inference_lookahead/terminal_bench2_lookahead.py#L2124) |
| `--top-p` | `type=float; default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95"))` | [L2129](inference_lookahead/terminal_bench2_lookahead.py#L2129) |
| `--mode` | `choices=["normal", "world_model"]; default="normal"` | [L2134](inference_lookahead/terminal_bench2_lookahead.py#L2134) |
| `--policy-tool-calls` | `action=argparse.BooleanOptionalAction; default=True; help="Use OpenAI function/tool schema for policy action sampling."` | [L2137](inference_lookahead/terminal_bench2_lookahead.py#L2137) |
| `--policy-samples` | `type=int; default=3` | [L2143](inference_lookahead/terminal_bench2_lookahead.py#L2143) |
| `--world-model-start-turn` | `type=int; default=WORLD_MODEL_START_TURN; help="First action number from which world-model enhancement is enabled."` | [L2144](inference_lookahead/terminal_bench2_lookahead.py#L2144) |
| `--world-model-base-urls` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS )` | [L2150](inference_lookahead/terminal_bench2_lookahead.py#L2150) |
| `--world-model-model` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL )` | [L2156](inference_lookahead/terminal_bench2_lookahead.py#L2156) |
| `--world-model-api-key` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_API_KEY", DEFAULT_WORLD_MODEL_API_KEY )` | [L2162](inference_lookahead/terminal_bench2_lookahead.py#L2162) |
| `--world-model-max-tokens` | `type=int; default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "2048"))` | [L2168](inference_lookahead/terminal_bench2_lookahead.py#L2168) |
| `--world-model-temperature` | `type=float; default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6"))` | [L2173](inference_lookahead/terminal_bench2_lookahead.py#L2173) |
| `--world-model-top-p` | `type=float; default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95"))` | [L2178](inference_lookahead/terminal_bench2_lookahead.py#L2178) |
| `--llm-timeout` | `type=float; default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300"))` | [L2183](inference_lookahead/terminal_bench2_lookahead.py#L2183) |
| `--episode-ready-timeout` | `type=int; default=1200` | [L2188](inference_lookahead/terminal_bench2_lookahead.py#L2188) |
| `--run-id` | `default=None` | [L2189](inference_lookahead/terminal_bench2_lookahead.py#L2189) |
| `--probe` | `action="store_true"` | [L2190](inference_lookahead/terminal_bench2_lookahead.py#L2190) |
| `--pull-only` | `action="store_true"; help="Only fetch/save task catalog."` | [L2191](inference_lookahead/terminal_bench2_lookahead.py#L2191) |
| `--force` | `action="store_true"; help="remove existing output files before running"` | [L2196](inference_lookahead/terminal_bench2_lookahead.py#L2196) |
| `--resume` | `action="store_true"; help="skip samples already present in trajectories/*.json"` | [L2201](inference_lookahead/terminal_bench2_lookahead.py#L2201) |

<a id="entry-24"></a>

## inference_lookahead/run_android_world.sh

[Source](inference_lookahead/run_android_world.sh)

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `SCRIPT_DIR` | `"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"` | [L16](inference_lookahead/run_android_world.sh#L16) |
| `SANDBOX_MASTER_URL` | `"${SANDBOX_MASTER_URL:-http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>}"` | [L19](inference_lookahead/run_android_world.sh#L19) |
| `ANDROID_WORLD_WORKER_BASE_URL` | `"${ANDROID_WORLD_WORKER_BASE_URL:-http://<SANDBOX_WORKER_HOST>:<SANDBOX_WORKER_PORT>}"` | [L20](inference_lookahead/run_android_world.sh#L20) |
| `POLICY_BASE_URL` | `"${POLICY_BASE_URL:-https://<POLICY_API_HOST>/v1}"` | [L23](inference_lookahead/run_android_world.sh#L23) |
| `POLICY_MODEL` | `"${POLICY_MODEL:-DeepSeek-V4-Pro}"` | [L24](inference_lookahead/run_android_world.sh#L24) |
| `POLICY_API_KEY` | `"${POLICY_API_KEY:-}"` | [L25](inference_lookahead/run_android_world.sh#L25) |
| `POLICY_API_KEY_FILE` | `"${POLICY_API_KEY_FILE:-<PATH_TO_POLICY_API_KEY_FILE>}"` | [L26](inference_lookahead/run_android_world.sh#L26) |
| `POLICY_API_KEY_INDEX` | `"${POLICY_API_KEY_INDEX:-1}"` | [L27](inference_lookahead/run_android_world.sh#L27) |
| `POLICY_TEMPERATURE` | `"${POLICY_TEMPERATURE:-1.0}"` | [L28](inference_lookahead/run_android_world.sh#L28) |
| `POLICY_TOP_P` | `"${POLICY_TOP_P:-0.95}"` | [L29](inference_lookahead/run_android_world.sh#L29) |
| `WORLD_MODEL_BASE_URLS` | `"${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"` | [L32](inference_lookahead/run_android_world.sh#L32) |
| `WORLD_MODEL_MODEL` | `"${WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"` | [L33](inference_lookahead/run_android_world.sh#L33) |
| `WORLD_MODEL_API_KEY` | `"${WORLD_MODEL_API_KEY:-EMPTY}"` | [L34](inference_lookahead/run_android_world.sh#L34) |
| `WORLD_MODEL_TEMPERATURE` | `"${WORLD_MODEL_TEMPERATURE:-0.6}"` | [L35](inference_lookahead/run_android_world.sh#L35) |
| `WORLD_MODEL_TOP_P` | `"${WORLD_MODEL_TOP_P:-0.95}"` | [L36](inference_lookahead/run_android_world.sh#L36) |
| `WORLD_MODEL_MAX_TOKENS` | `"${WORLD_MODEL_MAX_TOKENS:-4096}"` | [L37](inference_lookahead/run_android_world.sh#L37) |
| `MODE` | `"${MODE:-world_model}"` | [L39](inference_lookahead/run_android_world.sh#L39) |
| `POLICY_SAMPLES` | `"${POLICY_SAMPLES:-3}"` | [L40](inference_lookahead/run_android_world.sh#L40) |
| `MAX_ACTIONS` | `"${MAX_ACTIONS:-20}"` | [L41](inference_lookahead/run_android_world.sh#L41) |
| `EPOCHS` | `"${EPOCHS:-1}"` | [L42](inference_lookahead/run_android_world.sh#L42) |
| `CONCURRENCY` | `"${CONCURRENCY:-4}"` | [L43](inference_lookahead/run_android_world.sh#L43) |
| `OUTPUT_ROOT` | `"${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs/android_world_${MODE}}"` | [L44](inference_lookahead/run_android_world.sh#L44) |
| `RUN_ID` | `"${RUN_ID:-android-world-${MODE}}"` | [L45](inference_lookahead/run_android_world.sh#L45) |
| `POLICY_BASE_URL` | `export POLICY_BASE_URL` | [L47](inference_lookahead/run_android_world.sh#L47) |
| `POLICY_MODEL` | `export POLICY_MODEL` | [L47](inference_lookahead/run_android_world.sh#L47) |
| `POLICY_API_KEY` | `export POLICY_API_KEY` | [L47](inference_lookahead/run_android_world.sh#L47) |
| `POLICY_API_KEY_FILE` | `export POLICY_API_KEY_FILE` | [L47](inference_lookahead/run_android_world.sh#L47) |
| `POLICY_API_KEY_INDEX` | `export POLICY_API_KEY_INDEX` | [L47](inference_lookahead/run_android_world.sh#L47) |
| `WORLD_MODEL_BASE_URLS` | `export WORLD_MODEL_BASE_URLS` | [L48](inference_lookahead/run_android_world.sh#L48) |
| `WORLD_MODEL_MODEL` | `export WORLD_MODEL_MODEL` | [L48](inference_lookahead/run_android_world.sh#L48) |
| `WORLD_MODEL_API_KEY` | `export WORLD_MODEL_API_KEY` | [L48](inference_lookahead/run_android_world.sh#L48) |
| `ANDROID_WORLD_WORKER_BASE_URL` | `export ANDROID_WORLD_WORKER_BASE_URL` | [L49](inference_lookahead/run_android_world.sh#L49) |
| `NO_PROXY` | `"${NO_PROXY:-*}"` | [L50](inference_lookahead/run_android_world.sh#L50) |

<a id="entry-25"></a>

## inference_lookahead/android_world_lookahead.py

[Source](inference_lookahead/android_world_lookahead.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `DEFAULT_MASTER_URL` | `os.environ.get( "SANDBOX_MASTER_URL", "http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>" )` | [L45](inference_lookahead/android_world_lookahead.py#L45) |
| `DEFAULT_WORKER_BASE_URL` | `os.environ.get( "ANDROID_WORLD_WORKER_BASE_URL", "http://<SANDBOX_WORKER_HOST>:<SANDBOX_WORKER_PORT>" )` | [L48](inference_lookahead/android_world_lookahead.py#L48) |
| `DEFAULT_API_BASE_URL` | `os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")` | [L53](inference_lookahead/android_world_lookahead.py#L53) |
| `DEFAULT_MODEL` | `os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")` | [L54](inference_lookahead/android_world_lookahead.py#L54) |
| `DEFAULT_API_KEY` | `os.environ.get("POLICY_API_KEY", "")` | [L55](inference_lookahead/android_world_lookahead.py#L55) |
| `DEFAULT_KEY_FILE` | `Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))` | [L56](inference_lookahead/android_world_lookahead.py#L56) |
| `DEFAULT_KEY_INDEX` | `int(os.environ.get("POLICY_API_KEY_INDEX", "1"))` | [L57](inference_lookahead/android_world_lookahead.py#L57) |
| `DEFAULT_WORLD_MODEL_BASE_URLS` | `os.environ.get( "WORLD_MODEL_BASE_URLS", "http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1" )` | [L60](inference_lookahead/android_world_lookahead.py#L60) |
| `DEFAULT_WORLD_MODEL_MODEL` | `os.environ.get("WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")` | [L63](inference_lookahead/android_world_lookahead.py#L63) |
| `DEFAULT_WORLD_MODEL_API_KEY` | `os.environ.get("WORLD_MODEL_API_KEY", "EMPTY")` | [L64](inference_lookahead/android_world_lookahead.py#L64) |
| `WORLD_MODEL_TIMING` | `if os.environ.get("WORLD_MODEL_TIMING"):` | [L864](inference_lookahead/android_world_lookahead.py#L864) |
| `WORLD_MODEL_TIMING` | `if os.environ.get("WORLD_MODEL_TIMING"):` | [L877](inference_lookahead/android_world_lookahead.py#L877) |
| `DEEPSEEK_API_KEY` | `or os.environ.get("DEEPSEEK_API_KEY")` | [L893](inference_lookahead/android_world_lookahead.py#L893) |
| `TESTTIME_API_KEY` | `or os.environ.get("TESTTIME_API_KEY")` | [L894](inference_lookahead/android_world_lookahead.py#L894) |
| `SWE_MASTER_URL` | `default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL),` | [L2017](inference_lookahead/android_world_lookahead.py#L2017) |
| `ANDROID_WORLD_WORKER_BASE_URL` | `default=os.environ.get( "ANDROID_WORLD_WORKER_BASE_URL", DEFAULT_WORKER_BASE_URL ),` | [L2021](inference_lookahead/android_world_lookahead.py#L2021) |
| `DEEPSEEK_API_BASE_URL` | `default=os.environ.get( "DEEPSEEK_API_BASE_URL", os.environ.get("TESTTIME_API_BASE_URL", DEFAULT_API_BASE_URL), ),` | [L2029](inference_lookahead/android_world_lookahead.py#L2029) |
| `DEEPSEEK_MODEL` | `default=os.environ.get( "DEEPSEEK_MODEL", os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL), ),` | [L2036](inference_lookahead/android_world_lookahead.py#L2036) |
| `DEEPSEEK_KEY_FILE` | `default=os.environ.get("DEEPSEEK_KEY_FILE", str(DEFAULT_KEY_FILE)),` | [L2043](inference_lookahead/android_world_lookahead.py#L2043) |
| `DEEPSEEK_KEY_INDEX` | `default=int(os.environ.get("DEEPSEEK_KEY_INDEX", str(DEFAULT_KEY_INDEX))),` | [L2050](inference_lookahead/android_world_lookahead.py#L2050) |
| `ANDROID_WORLD_CONCURRENCY` | `default=int(os.environ.get("ANDROID_WORLD_CONCURRENCY", "4")),` | [L2065](inference_lookahead/android_world_lookahead.py#L2065) |
| `DEEPSEEK_MAX_RESPONSE_TOKENS` | `default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "1024")),` | [L2077](inference_lookahead/android_world_lookahead.py#L2077) |
| `DEEPSEEK_TEMPERATURE` | `os.environ.get("DEEPSEEK_TEMPERATURE", POLICY_DEFAULT_TEMPERATURE)` | [L2083](inference_lookahead/android_world_lookahead.py#L2083) |
| `DEEPSEEK_TOP_P` | `default=float(os.environ.get("DEEPSEEK_TOP_P", POLICY_DEFAULT_TOP_P)),` | [L2089](inference_lookahead/android_world_lookahead.py#L2089) |
| `AGENTIC_RL_WORLD_MODEL_BASE_URL` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS ),` | [L2100](inference_lookahead/android_world_lookahead.py#L2100) |
| `AGENTIC_RL_WORLD_MODEL_MODEL` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL ),` | [L2106](inference_lookahead/android_world_lookahead.py#L2106) |
| `AGENTIC_RL_WORLD_MODEL_API_KEY` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_API_KEY", DEFAULT_WORLD_MODEL_API_KEY ),` | [L2112](inference_lookahead/android_world_lookahead.py#L2112) |
| `AGENTIC_RL_WORLD_MODEL_MAX_TOKENS` | `os.environ.get( "AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", WORLD_MODEL_DEFAULT_MAX_TOKENS, )` | [L2120](inference_lookahead/android_world_lookahead.py#L2120) |
| `AGENTIC_RL_WORLD_MODEL_TEMPERATURE` | `os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6")` | [L2130](inference_lookahead/android_world_lookahead.py#L2130) |
| `AGENTIC_RL_WORLD_MODEL_TOP_P` | `default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95")),` | [L2136](inference_lookahead/android_world_lookahead.py#L2136) |
| `DEEPSEEK_TIMEOUT` | `default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")),` | [L2141](inference_lookahead/android_world_lookahead.py#L2141) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--master-url` | `default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL)` | [L2015](inference_lookahead/android_world_lookahead.py#L2015) |
| `--worker-base-url` | `default=os.environ.get( "ANDROID_WORLD_WORKER_BASE_URL", DEFAULT_WORKER_BASE_URL ); help="Direct Worker URL for episode create/act/destroy. Defaults to the pinned worker."` | [L2019](inference_lookahead/android_world_lookahead.py#L2019) |
| `--output-root` | `default=str(DEFAULT_OUTPUT_ROOT)` | [L2026](inference_lookahead/android_world_lookahead.py#L2026) |
| `--api-base-url` | `default=os.environ.get( "DEEPSEEK_API_BASE_URL", os.environ.get("TESTTIME_API_BASE_URL", DEFAULT_API_BASE_URL), )` | [L2027](inference_lookahead/android_world_lookahead.py#L2027) |
| `--model` | `default=os.environ.get( "DEEPSEEK_MODEL", os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL), )` | [L2034](inference_lookahead/android_world_lookahead.py#L2034) |
| `--key-file` | `default=os.environ.get("DEEPSEEK_KEY_FILE", str(DEFAULT_KEY_FILE))` | [L2041](inference_lookahead/android_world_lookahead.py#L2041) |
| `--key-index`, `--key-line` | `dest="key_index"; type=int; default=int(os.environ.get("DEEPSEEK_KEY_INDEX", str(DEFAULT_KEY_INDEX)))` | [L2045](inference_lookahead/android_world_lookahead.py#L2045) |
| `--task-id` | `action="append"; default=[]` | [L2052](inference_lookahead/android_world_lookahead.py#L2052) |
| `--limit` | `type=int; default=0` | [L2053](inference_lookahead/android_world_lookahead.py#L2053) |
| `--epochs`, `--rounds` | `dest="epochs"; type=int; default=1; help="Run the selected task set this many epochs, each in epoch_NNNN/."` | [L2054](inference_lookahead/android_world_lookahead.py#L2054) |
| `--concurrency` | `type=int; default=int(os.environ.get("ANDROID_WORLD_CONCURRENCY", "4"))` | [L2062](inference_lookahead/android_world_lookahead.py#L2062) |
| `--max-actions` | `type=int; default=20` | [L2067](inference_lookahead/android_world_lookahead.py#L2067) |
| `--max-obs-chars` | `type=int; default=24000` | [L2068](inference_lookahead/android_world_lookahead.py#L2068) |
| `--context-turns` | `type=int; default=POLICY_HISTORY_NUM_OBSERVATIONS` | [L2069](inference_lookahead/android_world_lookahead.py#L2069) |
| `--max-response-tokens` | `type=int; default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "1024"))` | [L2074](inference_lookahead/android_world_lookahead.py#L2074) |
| `--temperature` | `type=float; default=float( os.environ.get("DEEPSEEK_TEMPERATURE", POLICY_DEFAULT_TEMPERATURE) )` | [L2079](inference_lookahead/android_world_lookahead.py#L2079) |
| `--top-p` | `type=float; default=float(os.environ.get("DEEPSEEK_TOP_P", POLICY_DEFAULT_TOP_P))` | [L2086](inference_lookahead/android_world_lookahead.py#L2086) |
| `--mode` | `choices=["normal", "world_model"]; default="normal"` | [L2091](inference_lookahead/android_world_lookahead.py#L2091) |
| `--policy-tool-calls` | `action="store_true"; help="Use OpenAI function/tool schema for policy action sampling."` | [L2092](inference_lookahead/android_world_lookahead.py#L2092) |
| `--policy-samples` | `type=int; default=3` | [L2097](inference_lookahead/android_world_lookahead.py#L2097) |
| `--world-model-base-urls` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS )` | [L2098](inference_lookahead/android_world_lookahead.py#L2098) |
| `--world-model-model` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL )` | [L2104](inference_lookahead/android_world_lookahead.py#L2104) |
| `--world-model-api-key` | `default=os.environ.get( "AGENTIC_RL_WORLD_MODEL_API_KEY", DEFAULT_WORLD_MODEL_API_KEY )` | [L2110](inference_lookahead/android_world_lookahead.py#L2110) |
| `--world-model-max-tokens` | `type=int; default=int( os.environ.get( "AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", WORLD_MODEL_DEFAULT_MAX_TOKENS, ) )` | [L2116](inference_lookahead/android_world_lookahead.py#L2116) |
| `--world-model-temperature` | `type=float; default=float( os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6") )` | [L2126](inference_lookahead/android_world_lookahead.py#L2126) |
| `--world-model-top-p` | `type=float; default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95"))` | [L2133](inference_lookahead/android_world_lookahead.py#L2133) |
| `--llm-timeout` | `type=float; default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300"))` | [L2138](inference_lookahead/android_world_lookahead.py#L2138) |
| `--episode-ready-timeout` | `type=int; default=1200` | [L2143](inference_lookahead/android_world_lookahead.py#L2143) |
| `--warm-pool-wait-timeout` | `type=int; default=1800; help=( "Seconds to wait for the pinned worker android_world idle warm runtimes before " "creating episodes. Use 0 to disable." )` | [L2144](inference_lookahead/android_world_lookahead.py#L2144) |
| `--run-id` | `default=None` | [L2153](inference_lookahead/android_world_lookahead.py#L2153) |
| `--probe` | `action="store_true"` | [L2154](inference_lookahead/android_world_lookahead.py#L2154) |
| `--pull-only` | `action="store_true"; help="Only fetch/save task catalog."` | [L2155](inference_lookahead/android_world_lookahead.py#L2155) |
| `--force` | `action="store_true"; help="remove existing output files before running"` | [L2160](inference_lookahead/android_world_lookahead.py#L2160) |
| `--resume` | `action="store_true"; help="skip samples already present in trajectories/*.json"` | [L2165](inference_lookahead/android_world_lookahead.py#L2165) |

<a id="entry-26"></a>

## inference_lookahead/run_webarena.sh

[Source](inference_lookahead/run_webarena.sh)

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `SCRIPT_DIR` | `"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"` | [L16](inference_lookahead/run_webarena.sh#L16) |
| `SANDBOX_MASTER_URL` | `"${SANDBOX_MASTER_URL:-http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>}"` | [L19](inference_lookahead/run_webarena.sh#L19) |
| `SANDBOX_WORKER_URL` | `"${SANDBOX_WORKER_URL:-}"` | [L20](inference_lookahead/run_webarena.sh#L20) |
| `POLICY_BASE_URL` | `"${POLICY_BASE_URL:-https://<POLICY_API_HOST>/v1}"` | [L23](inference_lookahead/run_webarena.sh#L23) |
| `POLICY_MODEL` | `"${POLICY_MODEL:-DeepSeek-V4-Pro}"` | [L24](inference_lookahead/run_webarena.sh#L24) |
| `POLICY_API_KEY` | `"${POLICY_API_KEY:-}"` | [L25](inference_lookahead/run_webarena.sh#L25) |
| `POLICY_API_KEY_FILE` | `"${POLICY_API_KEY_FILE:-<PATH_TO_POLICY_API_KEY_FILE>}"` | [L26](inference_lookahead/run_webarena.sh#L26) |
| `POLICY_API_KEY_INDEX` | `"${POLICY_API_KEY_INDEX:-1}"` | [L27](inference_lookahead/run_webarena.sh#L27) |
| `POLICY_TEMPERATURE` | `"${POLICY_TEMPERATURE:-1.0}"` | [L28](inference_lookahead/run_webarena.sh#L28) |
| `POLICY_TOP_P` | `"${POLICY_TOP_P:-0.95}"` | [L29](inference_lookahead/run_webarena.sh#L29) |
| `WORLD_MODEL_BASE_URLS` | `"${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"` | [L32](inference_lookahead/run_webarena.sh#L32) |
| `WORLD_MODEL_MODEL` | `"${WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"` | [L33](inference_lookahead/run_webarena.sh#L33) |
| `WORLD_MODEL_API_KEY` | `"${WORLD_MODEL_API_KEY:-EMPTY}"` | [L34](inference_lookahead/run_webarena.sh#L34) |
| `WORLD_MODEL_TEMPERATURE` | `"${WORLD_MODEL_TEMPERATURE:-0.6}"` | [L35](inference_lookahead/run_webarena.sh#L35) |
| `WORLD_MODEL_TOP_P` | `"${WORLD_MODEL_TOP_P:-0.95}"` | [L36](inference_lookahead/run_webarena.sh#L36) |
| `WORLD_MODEL_MAX_TOKENS` | `"${WORLD_MODEL_MAX_TOKENS:-4096}"` | [L37](inference_lookahead/run_webarena.sh#L37) |
| `MODE` | `"${MODE:-world_model}"` | [L39](inference_lookahead/run_webarena.sh#L39) |
| `POLICY_SAMPLES` | `"${POLICY_SAMPLES:-3}"` | [L40](inference_lookahead/run_webarena.sh#L40) |
| `MAX_ACTIONS` | `"${MAX_ACTIONS:-30}"` | [L41](inference_lookahead/run_webarena.sh#L41) |
| `EPOCHS` | `"${EPOCHS:-1}"` | [L42](inference_lookahead/run_webarena.sh#L42) |
| `CONCURRENCY` | `"${CONCURRENCY:-4}"` | [L43](inference_lookahead/run_webarena.sh#L43) |
| `OUTPUT_ROOT` | `"${OUTPUT_ROOT:-${SCRIPT_DIR}/outputs/webarena_${MODE}}"` | [L44](inference_lookahead/run_webarena.sh#L44) |
| `RUN_ID` | `"${RUN_ID:-webarena-${MODE}}"` | [L45](inference_lookahead/run_webarena.sh#L45) |
| `POLICY_BASE_URL` | `export POLICY_BASE_URL` | [L47](inference_lookahead/run_webarena.sh#L47) |
| `POLICY_MODEL` | `export POLICY_MODEL` | [L47](inference_lookahead/run_webarena.sh#L47) |
| `POLICY_API_KEY` | `export POLICY_API_KEY` | [L47](inference_lookahead/run_webarena.sh#L47) |
| `POLICY_API_KEY_FILE` | `export POLICY_API_KEY_FILE` | [L47](inference_lookahead/run_webarena.sh#L47) |
| `POLICY_API_KEY_INDEX` | `export POLICY_API_KEY_INDEX` | [L47](inference_lookahead/run_webarena.sh#L47) |
| `WORLD_MODEL_BASE_URLS` | `export WORLD_MODEL_BASE_URLS` | [L48](inference_lookahead/run_webarena.sh#L48) |
| `WORLD_MODEL_MODEL` | `export WORLD_MODEL_MODEL` | [L48](inference_lookahead/run_webarena.sh#L48) |
| `WORLD_MODEL_API_KEY` | `export WORLD_MODEL_API_KEY` | [L48](inference_lookahead/run_webarena.sh#L48) |
| `NO_PROXY` | `"${NO_PROXY:-*}"` | [L49](inference_lookahead/run_webarena.sh#L49) |
| `EXTRA_WORKER` | `()` | [L52](inference_lookahead/run_webarena.sh#L52) |
| `EXTRA_WORKER` | `(--worker-base-url "${SANDBOX_WORKER_URL}")` | [L54](inference_lookahead/run_webarena.sh#L54) |

<a id="entry-27"></a>

## inference_lookahead/webarena_lookahead.py

[Source](inference_lookahead/webarena_lookahead.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `DEFAULT_MASTER_URL` | `os.environ.get( "SANDBOX_MASTER_URL", "http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT>" )` | [L34](inference_lookahead/webarena_lookahead.py#L34) |
| `DEFAULT_WORKER_BASE_URL` | `os.environ.get("SANDBOX_WORKER_URL", "")` | [L37](inference_lookahead/webarena_lookahead.py#L37) |
| `DEFAULT_API_BASE_URL` | `os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")` | [L40](inference_lookahead/webarena_lookahead.py#L40) |
| `DEFAULT_MODEL` | `os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")` | [L41](inference_lookahead/webarena_lookahead.py#L41) |
| `DEFAULT_API_KEY` | `os.environ.get("POLICY_API_KEY", "")` | [L42](inference_lookahead/webarena_lookahead.py#L42) |
| `DEFAULT_KEY_FILE` | `Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))` | [L43](inference_lookahead/webarena_lookahead.py#L43) |
| `DEFAULT_KEY_INDEX` | `int(os.environ.get("POLICY_API_KEY_INDEX", "1"))` | [L44](inference_lookahead/webarena_lookahead.py#L44) |
| `DEFAULT_WORLD_MODEL_BASE_URLS` | `os.environ.get( "WORLD_MODEL_BASE_URLS", "http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1" )` | [L47](inference_lookahead/webarena_lookahead.py#L47) |
| `DEFAULT_WORLD_MODEL_MODEL` | `os.environ.get("WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")` | [L50](inference_lookahead/webarena_lookahead.py#L50) |
| `DEFAULT_WORLD_MODEL_API_KEY` | `os.environ.get("WORLD_MODEL_API_KEY", "EMPTY")` | [L51](inference_lookahead/webarena_lookahead.py#L51) |
| `DEEPSEEK_API_KEY` | `or os.environ.get("DEEPSEEK_API_KEY")` | [L452](inference_lookahead/webarena_lookahead.py#L452) |
| `TESTTIME_API_KEY` | `or os.environ.get("TESTTIME_API_KEY")` | [L453](inference_lookahead/webarena_lookahead.py#L453) |
| `WORLD_MODEL_TIMING` | `debug_timing = bool(os.environ.get("WORLD_MODEL_TIMING"))` | [L625](inference_lookahead/webarena_lookahead.py#L625) |
| `WORLD_MODEL_TIMING` | `debug_timing = bool(os.environ.get("WORLD_MODEL_TIMING"))` | [L1053](inference_lookahead/webarena_lookahead.py#L1053) |
| `SWE_MASTER_URL` | `parser.add_argument("--master-url", default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL))` | [L1451](inference_lookahead/webarena_lookahead.py#L1451) |
| `DEEPSEEK_API_BASE_URL` | `parser.add_argument("--api-base-url", default=os.environ.get("DEEPSEEK_API_BASE_URL", os.environ.get("TESTTIME_API_BASE_URL", DEFAULT_API_BASE_URL)))` | [L1454](inference_lookahead/webarena_lookahead.py#L1454) |
| `DEEPSEEK_MODEL` | `parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL)))` | [L1455](inference_lookahead/webarena_lookahead.py#L1455) |
| `DEEPSEEK_KEY_FILE` | `parser.add_argument("--key-file", default=os.environ.get("DEEPSEEK_KEY_FILE", str(DEFAULT_KEY_FILE)))` | [L1456](inference_lookahead/webarena_lookahead.py#L1456) |
| `DEEPSEEK_KEY_INDEX` | `parser.add_argument("--key-index", "--key-line", dest="key_index", type=int, default=int(os.environ.get("DEEPSEEK_KEY_INDEX", str(DEFAULT_KEY_INDEX))))` | [L1457](inference_lookahead/webarena_lookahead.py#L1457) |
| `WEBARENA_CONCURRENCY` | `parser.add_argument("--concurrency", type=int, default=int(os.environ.get("WEBARENA_CONCURRENCY", "4")))` | [L1468](inference_lookahead/webarena_lookahead.py#L1468) |
| `DEEPSEEK_MAX_RESPONSE_TOKENS` | `parser.add_argument("--max-response-tokens", type=int, default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "1024")))` | [L1472](inference_lookahead/webarena_lookahead.py#L1472) |
| `DEEPSEEK_TEMPERATURE` | `parser.add_argument("--temperature", type=float, default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0")))` | [L1473](inference_lookahead/webarena_lookahead.py#L1473) |
| `DEEPSEEK_TOP_P` | `parser.add_argument("--top-p", type=float, default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95")))` | [L1474](inference_lookahead/webarena_lookahead.py#L1474) |
| `AGENTIC_RL_WORLD_MODEL_BASE_URL` | `parser.add_argument("--world-model-base-urls", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS))` | [L1482](inference_lookahead/webarena_lookahead.py#L1482) |
| `AGENTIC_RL_WORLD_MODEL_MODEL` | `parser.add_argument("--world-model-model", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL))` | [L1483](inference_lookahead/webarena_lookahead.py#L1483) |
| `AGENTIC_RL_WORLD_MODEL_API_KEY` | `parser.add_argument("--world-model-api-key", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_API_KEY", DEFAULT_WORLD_MODEL_API_KEY))` | [L1484](inference_lookahead/webarena_lookahead.py#L1484) |
| `AGENTIC_RL_WORLD_MODEL_MAX_TOKENS` | `parser.add_argument("--world-model-max-tokens", type=int, default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "2048")))` | [L1485](inference_lookahead/webarena_lookahead.py#L1485) |
| `AGENTIC_RL_WORLD_MODEL_TEMPERATURE` | `parser.add_argument("--world-model-temperature", type=float, default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6")))` | [L1486](inference_lookahead/webarena_lookahead.py#L1486) |
| `AGENTIC_RL_WORLD_MODEL_TOP_P` | `parser.add_argument("--world-model-top-p", type=float, default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95")))` | [L1487](inference_lookahead/webarena_lookahead.py#L1487) |
| `DEEPSEEK_TIMEOUT` | `parser.add_argument("--llm-timeout", type=float, default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")))` | [L1488](inference_lookahead/webarena_lookahead.py#L1488) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--master-url` | `default=os.environ.get("SWE_MASTER_URL", DEFAULT_MASTER_URL)` | [L1451](inference_lookahead/webarena_lookahead.py#L1451) |
| `--worker-base-url` | `default=DEFAULT_WORKER_BASE_URL or None; help="Optional direct worker URL for episode create/act/destroy; task catalog is still pulled from --master-url."` | [L1452](inference_lookahead/webarena_lookahead.py#L1452) |
| `--output-root` | `default=str(DEFAULT_OUTPUT_ROOT)` | [L1453](inference_lookahead/webarena_lookahead.py#L1453) |
| `--api-base-url` | `default=os.environ.get("DEEPSEEK_API_BASE_URL", os.environ.get("TESTTIME_API_BASE_URL", DEFAULT_API_BASE_URL))` | [L1454](inference_lookahead/webarena_lookahead.py#L1454) |
| `--model` | `default=os.environ.get("DEEPSEEK_MODEL", os.environ.get("TESTTIME_MODEL", DEFAULT_MODEL))` | [L1455](inference_lookahead/webarena_lookahead.py#L1455) |
| `--key-file` | `default=os.environ.get("DEEPSEEK_KEY_FILE", str(DEFAULT_KEY_FILE))` | [L1456](inference_lookahead/webarena_lookahead.py#L1456) |
| `--key-index`, `--key-line` | `dest="key_index"; type=int; default=int(os.environ.get("DEEPSEEK_KEY_INDEX", str(DEFAULT_KEY_INDEX)))` | [L1457](inference_lookahead/webarena_lookahead.py#L1457) |
| `--task-id` | `action="append"; default=[]` | [L1458](inference_lookahead/webarena_lookahead.py#L1458) |
| `--limit` | `type=int; default=0` | [L1459](inference_lookahead/webarena_lookahead.py#L1459) |
| `--epochs`, `--rounds` | `dest="epochs"; type=int; default=1; help="Run the selected task set this many epochs, each in epoch_NNNN/."` | [L1460](inference_lookahead/webarena_lookahead.py#L1460) |
| `--concurrency` | `type=int; default=int(os.environ.get("WEBARENA_CONCURRENCY", "4"))` | [L1468](inference_lookahead/webarena_lookahead.py#L1468) |
| `--max-actions` | `type=int; default=30` | [L1469](inference_lookahead/webarena_lookahead.py#L1469) |
| `--max-obs-chars` | `type=int; default=24000` | [L1470](inference_lookahead/webarena_lookahead.py#L1470) |
| `--context-turns` | `type=int; default=5` | [L1471](inference_lookahead/webarena_lookahead.py#L1471) |
| `--max-response-tokens` | `type=int; default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "1024"))` | [L1472](inference_lookahead/webarena_lookahead.py#L1472) |
| `--temperature` | `type=float; default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0"))` | [L1473](inference_lookahead/webarena_lookahead.py#L1473) |
| `--top-p` | `type=float; default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95"))` | [L1474](inference_lookahead/webarena_lookahead.py#L1474) |
| `--mode` | `choices=["normal", "world_model"]; default="normal"` | [L1475](inference_lookahead/webarena_lookahead.py#L1475) |
| `--policy-tool-calls` | `action="store_true"; help="Use OpenAI function/tool schema for normal-mode policy action sampling."` | [L1476](inference_lookahead/webarena_lookahead.py#L1476) |
| `--policy-samples` | `type=int; default=3` | [L1481](inference_lookahead/webarena_lookahead.py#L1481) |
| `--world-model-base-urls` | `default=os.environ.get("AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS)` | [L1482](inference_lookahead/webarena_lookahead.py#L1482) |
| `--world-model-model` | `default=os.environ.get("AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL)` | [L1483](inference_lookahead/webarena_lookahead.py#L1483) |
| `--world-model-api-key` | `default=os.environ.get("AGENTIC_RL_WORLD_MODEL_API_KEY", DEFAULT_WORLD_MODEL_API_KEY)` | [L1484](inference_lookahead/webarena_lookahead.py#L1484) |
| `--world-model-max-tokens` | `type=int; default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "2048"))` | [L1485](inference_lookahead/webarena_lookahead.py#L1485) |
| `--world-model-temperature` | `type=float; default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6"))` | [L1486](inference_lookahead/webarena_lookahead.py#L1486) |
| `--world-model-top-p` | `type=float; default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95"))` | [L1487](inference_lookahead/webarena_lookahead.py#L1487) |
| `--llm-timeout` | `type=float; default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300"))` | [L1488](inference_lookahead/webarena_lookahead.py#L1488) |
| `--episode-ready-timeout` | `type=int; default=1200` | [L1489](inference_lookahead/webarena_lookahead.py#L1489) |
| `--run-id` | `default=None` | [L1490](inference_lookahead/webarena_lookahead.py#L1490) |
| `--probe` | `action="store_true"` | [L1491](inference_lookahead/webarena_lookahead.py#L1491) |
| `--pull-only` | `action="store_true"; help="Only fetch/save task catalog."` | [L1492](inference_lookahead/webarena_lookahead.py#L1492) |
| `--force` | `action="store_true"; help="remove existing Search-style output files before running"` | [L1493](inference_lookahead/webarena_lookahead.py#L1493) |
| `--resume` | `action="store_true"; help="skip samples already present in trajectories/*.json"` | [L1494](inference_lookahead/webarena_lookahead.py#L1494) |

<a id="entry-28"></a>

## inference_lookahead/run_browsecomp_plus.sh

[Source](inference_lookahead/run_browsecomp_plus.sh)

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `SCRIPT_DIR` | `"$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"` | [L16](inference_lookahead/run_browsecomp_plus.sh#L16) |
| `BROWSE_COMP_PLUS_VAL_FILE` | `"${BROWSE_COMP_PLUS_VAL_FILE:-<PATH_TO_BROWSE_COMP_PLUS_VAL_JSONL>}"` | [L19](inference_lookahead/run_browsecomp_plus.sh#L19) |
| `POLICY_BASE_URL` | `"${POLICY_BASE_URL:-https://<POLICY_API_HOST>/v1}"` | [L22](inference_lookahead/run_browsecomp_plus.sh#L22) |
| `POLICY_MODEL` | `"${POLICY_MODEL:-DeepSeek-V4-Pro}"` | [L23](inference_lookahead/run_browsecomp_plus.sh#L23) |
| `POLICY_API_KEY` | `"${POLICY_API_KEY:-}"` | [L24](inference_lookahead/run_browsecomp_plus.sh#L24) |
| `POLICY_API_KEY_FILE` | `"${POLICY_API_KEY_FILE:-<PATH_TO_POLICY_API_KEY_FILE>}"` | [L25](inference_lookahead/run_browsecomp_plus.sh#L25) |
| `POLICY_API_KEY_INDEX` | `"${POLICY_API_KEY_INDEX:-1}"` | [L26](inference_lookahead/run_browsecomp_plus.sh#L26) |
| `POLICY_TEMPERATURE` | `"${POLICY_TEMPERATURE:-1.0}"` | [L27](inference_lookahead/run_browsecomp_plus.sh#L27) |
| `POLICY_TOP_P` | `"${POLICY_TOP_P:-0.95}"` | [L28](inference_lookahead/run_browsecomp_plus.sh#L28) |
| `BROWSE_COMP_PLUS_SEARCH_URL` | `"${BROWSE_COMP_PLUS_SEARCH_URL:-http://<BROWSE_COMP_PLUS_SEARCH_HOST>:<BROWSE_COMP_PLUS_SEARCH_PORT>}"` | [L31](inference_lookahead/run_browsecomp_plus.sh#L31) |
| `BROWSE_COMP_PLUS_CONTENT_URL` | `"${BROWSE_COMP_PLUS_CONTENT_URL:-http://<BROWSE_COMP_PLUS_CONTENT_HOST>:<BROWSE_COMP_PLUS_CONTENT_PORT>}"` | [L32](inference_lookahead/run_browsecomp_plus.sh#L32) |
| `WORLD_MODEL_BASE_URLS` | `"${WORLD_MODEL_BASE_URLS:-http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1}"` | [L35](inference_lookahead/run_browsecomp_plus.sh#L35) |
| `WORLD_MODEL_MODEL` | `"${WORLD_MODEL_MODEL:-WIA-WM-35B-A3B}"` | [L36](inference_lookahead/run_browsecomp_plus.sh#L36) |
| `WORLD_MODEL_API_KEY` | `"${WORLD_MODEL_API_KEY:-EMPTY}"` | [L37](inference_lookahead/run_browsecomp_plus.sh#L37) |
| `WORLD_MODEL_TEMPERATURE` | `"${WORLD_MODEL_TEMPERATURE:-0.6}"` | [L38](inference_lookahead/run_browsecomp_plus.sh#L38) |
| `WORLD_MODEL_TOP_P` | `"${WORLD_MODEL_TOP_P:-0.95}"` | [L39](inference_lookahead/run_browsecomp_plus.sh#L39) |
| `WORLD_MODEL_MAX_TOKENS` | `"${WORLD_MODEL_MAX_TOKENS:-4096}"` | [L40](inference_lookahead/run_browsecomp_plus.sh#L40) |
| `SCRIPT` | `"${SCRIPT:-lookahead}"` | [L42](inference_lookahead/run_browsecomp_plus.sh#L42) |
| `MAX_TURNS` | `"${MAX_TURNS:-30}"` | [L43](inference_lookahead/run_browsecomp_plus.sh#L43) |
| `CONCURRENCY` | `"${CONCURRENCY:-8}"` | [L44](inference_lookahead/run_browsecomp_plus.sh#L44) |
| `OUTPUT_DIR` | `"${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/browsecomp_plus_${SCRIPT}}"` | [L45](inference_lookahead/run_browsecomp_plus.sh#L45) |
| `POLICY_BASE_URL` | `export POLICY_BASE_URL` | [L53](inference_lookahead/run_browsecomp_plus.sh#L53) |
| `POLICY_MODEL` | `export POLICY_MODEL` | [L53](inference_lookahead/run_browsecomp_plus.sh#L53) |
| `POLICY_API_KEY` | `export POLICY_API_KEY` | [L53](inference_lookahead/run_browsecomp_plus.sh#L53) |
| `POLICY_API_KEY_FILE` | `export POLICY_API_KEY_FILE` | [L53](inference_lookahead/run_browsecomp_plus.sh#L53) |
| `POLICY_API_KEY_INDEX` | `export POLICY_API_KEY_INDEX` | [L53](inference_lookahead/run_browsecomp_plus.sh#L53) |
| `BROWSE_COMP_PLUS_VAL_FILE` | `export BROWSE_COMP_PLUS_VAL_FILE` | [L54](inference_lookahead/run_browsecomp_plus.sh#L54) |
| `BROWSE_COMP_PLUS_SEARCH_URL` | `export BROWSE_COMP_PLUS_SEARCH_URL` | [L54](inference_lookahead/run_browsecomp_plus.sh#L54) |
| `BROWSE_COMP_PLUS_CONTENT_URL` | `export BROWSE_COMP_PLUS_CONTENT_URL` | [L54](inference_lookahead/run_browsecomp_plus.sh#L54) |
| `WORLD_MODEL_BASE_URLS` | `export WORLD_MODEL_BASE_URLS` | [L55](inference_lookahead/run_browsecomp_plus.sh#L55) |
| `WORLD_MODEL_MODEL` | `export WORLD_MODEL_MODEL` | [L55](inference_lookahead/run_browsecomp_plus.sh#L55) |
| `WORLD_MODEL_API_KEY` | `export WORLD_MODEL_API_KEY` | [L55](inference_lookahead/run_browsecomp_plus.sh#L55) |
| `AGENTIC_RL_WORLD_MODEL_BASE_URL` | `"${WORLD_MODEL_BASE_URLS}"` | [L56](inference_lookahead/run_browsecomp_plus.sh#L56) |
| `AGENTIC_RL_WORLD_MODEL_MODEL` | `"${WORLD_MODEL_MODEL}"` | [L57](inference_lookahead/run_browsecomp_plus.sh#L57) |
| `AGENTIC_RL_WORLD_MODEL_API_KEY` | `"${WORLD_MODEL_API_KEY}"` | [L58](inference_lookahead/run_browsecomp_plus.sh#L58) |
| `AGENTIC_RL_WORLD_MODEL_TEMPERATURE` | `"${WORLD_MODEL_TEMPERATURE}"` | [L59](inference_lookahead/run_browsecomp_plus.sh#L59) |
| `AGENTIC_RL_WORLD_MODEL_TOP_P` | `"${WORLD_MODEL_TOP_P}"` | [L60](inference_lookahead/run_browsecomp_plus.sh#L60) |
| `AGENTIC_RL_WORLD_MODEL_MAX_TOKENS` | `"${WORLD_MODEL_MAX_TOKENS}"` | [L61](inference_lookahead/run_browsecomp_plus.sh#L61) |
| `NO_PROXY` | `"${NO_PROXY:-*}"` | [L62](inference_lookahead/run_browsecomp_plus.sh#L62) |

<a id="entry-29"></a>

## inference_lookahead/browsecomp_plus_lookahead.py

[Source](inference_lookahead/browsecomp_plus_lookahead.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `NO_PROXY` | `os.environ["NO_PROXY"] = "*"` | [L37](inference_lookahead/browsecomp_plus_lookahead.py#L37) |
| `DEFAULT_DATA_FILE` | `Path( os.environ.get("BROWSE_COMP_PLUS_VAL_FILE", "<PATH_TO_BROWSE_COMP_PLUS_VAL_JSONL>") )` | [L49](inference_lookahead/browsecomp_plus_lookahead.py#L49) |
| `DEFAULT_MODEL` | `os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")` | [L55](inference_lookahead/browsecomp_plus_lookahead.py#L55) |
| `DEFAULT_API_BASE_URL` | `os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")` | [L56](inference_lookahead/browsecomp_plus_lookahead.py#L56) |
| `DEFAULT_API_KEY` | `os.environ.get("POLICY_API_KEY", "")` | [L57](inference_lookahead/browsecomp_plus_lookahead.py#L57) |
| `DEFAULT_KEY_FILE` | `Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))` | [L58](inference_lookahead/browsecomp_plus_lookahead.py#L58) |
| `DEFAULT_KEY_INDEX` | `int(os.environ.get("POLICY_API_KEY_INDEX", "1"))` | [L59](inference_lookahead/browsecomp_plus_lookahead.py#L59) |
| `DEFAULT_SEARCH_URL` | `os.environ.get( "BROWSE_COMP_PLUS_SEARCH_URL", "http://<BROWSE_COMP_PLUS_SEARCH_HOST>:<BROWSE_COMP_PLUS_SEARCH_PORT>", )` | [L64](inference_lookahead/browsecomp_plus_lookahead.py#L64) |
| `DEFAULT_CONTENT_URL` | `os.environ.get( "BROWSE_COMP_PLUS_CONTENT_URL", "http://<BROWSE_COMP_PLUS_CONTENT_HOST>:<BROWSE_COMP_PLUS_CONTENT_PORT>", )` | [L68](inference_lookahead/browsecomp_plus_lookahead.py#L68) |
| `DEFAULT_WORLD_MODEL_BASE_URLS` | `os.environ.get( "WORLD_MODEL_BASE_URLS", "http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1" )` | [L82](inference_lookahead/browsecomp_plus_lookahead.py#L82) |
| `DEFAULT_WORLD_MODEL_MODEL` | `os.environ.get("WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")` | [L85](inference_lookahead/browsecomp_plus_lookahead.py#L85) |
| `AGENTIC_RL_EVAL_DATA_PATH` | `parser.add_argument("--data-file", type=Path, default=Path(os.environ.get("AGENTIC_RL_EVAL_DATA_PATH", DEFAULT_DATA_FILE)))` | [L1865](inference_lookahead/browsecomp_plus_lookahead.py#L1865) |
| `DEEPSEEK_KEY_FILE` | `parser.add_argument("--key-file", type=Path, default=Path(os.environ.get("DEEPSEEK_KEY_FILE", DEFAULT_KEY_FILE)))` | [L1866](inference_lookahead/browsecomp_plus_lookahead.py#L1866) |
| `DEEPSEEK_MODEL` | `parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))` | [L1868](inference_lookahead/browsecomp_plus_lookahead.py#L1868) |
| `DEEPSEEK_API_BASE_URL` | `parser.add_argument("--api-base-url", default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL))` | [L1869](inference_lookahead/browsecomp_plus_lookahead.py#L1869) |
| `AGENTIC_RL_EVAL_SEARCH_URL` | `parser.add_argument("--search-url", default=os.environ.get("AGENTIC_RL_EVAL_SEARCH_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_SEARCH_URL", DEFAULT_SEARCH_URL)))` | [L1870](inference_lookahead/browsecomp_plus_lookahead.py#L1870) |
| `AGENTIC_RL_EVAL_CONTENT_URL` | `parser.add_argument("--content-url", default=os.environ.get("AGENTIC_RL_EVAL_CONTENT_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_CONTENT_URL", DEFAULT_CONTENT_URL)))` | [L1871](inference_lookahead/browsecomp_plus_lookahead.py#L1871) |
| `DEEPSEEK_API_BASE_URL` | `parser.add_argument("--judge-base-url", default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL))` | [L1872](inference_lookahead/browsecomp_plus_lookahead.py#L1872) |
| `DEEPSEEK_MODEL` | `parser.add_argument("--judge-model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))` | [L1873](inference_lookahead/browsecomp_plus_lookahead.py#L1873) |
| `JUDGE_API_KEY` | `parser.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", os.environ.get("WM_JUDGE_API_KEY", "EMPTY")))` | [L1874](inference_lookahead/browsecomp_plus_lookahead.py#L1874) |
| `JUDGE_MAX_TOKENS` | `parser.add_argument("--judge-max-tokens", type=int, default=int(os.environ.get("JUDGE_MAX_TOKENS", os.environ.get("WM_JUDGE_MAX_TOKENS", "4096"))))` | [L1875](inference_lookahead/browsecomp_plus_lookahead.py#L1875) |
| `DEEPSEEK_MAX_TURNS` | `parser.add_argument("--max-turns", type=int, default=int(os.environ.get("DEEPSEEK_MAX_TURNS", "30")))` | [L1876](inference_lookahead/browsecomp_plus_lookahead.py#L1876) |
| `DEEPSEEK_MAX_RESPONSE_TOKENS` | `parser.add_argument("--max-response-tokens", type=int, default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "8192")))` | [L1877](inference_lookahead/browsecomp_plus_lookahead.py#L1877) |
| `DEEPSEEK_TEMPERATURE` | `parser.add_argument("--temperature", type=float, default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0")))` | [L1878](inference_lookahead/browsecomp_plus_lookahead.py#L1878) |
| `DEEPSEEK_TOP_P` | `parser.add_argument("--top-p", type=float, default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95")))` | [L1879](inference_lookahead/browsecomp_plus_lookahead.py#L1879) |
| `DEEPSEEK_CONCURRENCY` | `parser.add_argument("--concurrency", type=int, default=int(os.environ.get("DEEPSEEK_CONCURRENCY", "8")))` | [L1881](inference_lookahead/browsecomp_plus_lookahead.py#L1881) |
| `DEEPSEEK_TIMEOUT` | `parser.add_argument("--timeout", type=float, default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")))` | [L1882](inference_lookahead/browsecomp_plus_lookahead.py#L1882) |
| `DEEPSEEK_TOOL_TIMEOUT` | `parser.add_argument("--tool-timeout", type=float, default=float(os.environ.get("DEEPSEEK_TOOL_TIMEOUT", "120")))` | [L1883](inference_lookahead/browsecomp_plus_lookahead.py#L1883) |
| `AGENTIC_RL_WORLD_MODEL_BASE_URL` | `parser.add_argument("--world-model-base-urls", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS))` | [L1884](inference_lookahead/browsecomp_plus_lookahead.py#L1884) |
| `AGENTIC_RL_WORLD_MODEL_MODEL` | `parser.add_argument("--world-model-model", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL))` | [L1885](inference_lookahead/browsecomp_plus_lookahead.py#L1885) |
| `AGENTIC_RL_WORLD_MODEL_API_KEY` | `parser.add_argument("--world-model-api-key", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_API_KEY", "EMPTY"))` | [L1886](inference_lookahead/browsecomp_plus_lookahead.py#L1886) |
| `AGENTIC_RL_WORLD_MODEL_MAX_TOKENS` | `parser.add_argument("--world-model-max-tokens", type=int, default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "4096")))` | [L1887](inference_lookahead/browsecomp_plus_lookahead.py#L1887) |
| `AGENTIC_RL_WORLD_MODEL_TEMPERATURE` | `parser.add_argument("--world-model-temperature", type=float, default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6")))` | [L1888](inference_lookahead/browsecomp_plus_lookahead.py#L1888) |
| `AGENTIC_RL_WORLD_MODEL_TOP_P` | `parser.add_argument("--world-model-top-p", type=float, default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95")))` | [L1889](inference_lookahead/browsecomp_plus_lookahead.py#L1889) |
| `DEEPSEEK_OUTPUT_DIR` | `parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("DEEPSEEK_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)))` | [L1891](inference_lookahead/browsecomp_plus_lookahead.py#L1891) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--data-file` | `type=Path; default=Path(os.environ.get("AGENTIC_RL_EVAL_DATA_PATH", DEFAULT_DATA_FILE))` | [L1865](inference_lookahead/browsecomp_plus_lookahead.py#L1865) |
| `--key-file` | `type=Path; default=Path(os.environ.get("DEEPSEEK_KEY_FILE", DEFAULT_KEY_FILE))` | [L1866](inference_lookahead/browsecomp_plus_lookahead.py#L1866) |
| `--key-index` | `type=int; default=DEFAULT_KEY_INDEX; help="1-based key index in the key file"` | [L1867](inference_lookahead/browsecomp_plus_lookahead.py#L1867) |
| `--model` | `default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)` | [L1868](inference_lookahead/browsecomp_plus_lookahead.py#L1868) |
| `--api-base-url` | `default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL)` | [L1869](inference_lookahead/browsecomp_plus_lookahead.py#L1869) |
| `--search-url` | `default=os.environ.get("AGENTIC_RL_EVAL_SEARCH_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_SEARCH_URL", DEFAULT_SEARCH_URL))` | [L1870](inference_lookahead/browsecomp_plus_lookahead.py#L1870) |
| `--content-url` | `default=os.environ.get("AGENTIC_RL_EVAL_CONTENT_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_CONTENT_URL", DEFAULT_CONTENT_URL))` | [L1871](inference_lookahead/browsecomp_plus_lookahead.py#L1871) |
| `--judge-base-url` | `default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL)` | [L1872](inference_lookahead/browsecomp_plus_lookahead.py#L1872) |
| `--judge-model` | `default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)` | [L1873](inference_lookahead/browsecomp_plus_lookahead.py#L1873) |
| `--judge-api-key` | `default=os.environ.get("JUDGE_API_KEY", os.environ.get("WM_JUDGE_API_KEY", "EMPTY"))` | [L1874](inference_lookahead/browsecomp_plus_lookahead.py#L1874) |
| `--judge-max-tokens` | `type=int; default=int(os.environ.get("JUDGE_MAX_TOKENS", os.environ.get("WM_JUDGE_MAX_TOKENS", "4096")))` | [L1875](inference_lookahead/browsecomp_plus_lookahead.py#L1875) |
| `--max-turns` | `type=int; default=int(os.environ.get("DEEPSEEK_MAX_TURNS", "30"))` | [L1876](inference_lookahead/browsecomp_plus_lookahead.py#L1876) |
| `--max-response-tokens` | `type=int; default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "8192"))` | [L1877](inference_lookahead/browsecomp_plus_lookahead.py#L1877) |
| `--temperature` | `type=float; default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0"))` | [L1878](inference_lookahead/browsecomp_plus_lookahead.py#L1878) |
| `--top-p` | `type=float; default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95"))` | [L1879](inference_lookahead/browsecomp_plus_lookahead.py#L1879) |
| `--enable-thinking` | `action="store_true"; help="send enable_thinking=true (default is disabled)"` | [L1880](inference_lookahead/browsecomp_plus_lookahead.py#L1880) |
| `--concurrency` | `type=int; default=int(os.environ.get("DEEPSEEK_CONCURRENCY", "8"))` | [L1881](inference_lookahead/browsecomp_plus_lookahead.py#L1881) |
| `--timeout` | `type=float; default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300"))` | [L1882](inference_lookahead/browsecomp_plus_lookahead.py#L1882) |
| `--tool-timeout` | `type=float; default=float(os.environ.get("DEEPSEEK_TOOL_TIMEOUT", "120"))` | [L1883](inference_lookahead/browsecomp_plus_lookahead.py#L1883) |
| `--world-model-base-urls` | `default=os.environ.get("AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS)` | [L1884](inference_lookahead/browsecomp_plus_lookahead.py#L1884) |
| `--world-model-model` | `default=os.environ.get("AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL)` | [L1885](inference_lookahead/browsecomp_plus_lookahead.py#L1885) |
| `--world-model-api-key` | `default=os.environ.get("AGENTIC_RL_WORLD_MODEL_API_KEY", "EMPTY")` | [L1886](inference_lookahead/browsecomp_plus_lookahead.py#L1886) |
| `--world-model-max-tokens` | `type=int; default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "4096"))` | [L1887](inference_lookahead/browsecomp_plus_lookahead.py#L1887) |
| `--world-model-temperature` | `type=float; default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6"))` | [L1888](inference_lookahead/browsecomp_plus_lookahead.py#L1888) |
| `--world-model-top-p` | `type=float; default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95"))` | [L1889](inference_lookahead/browsecomp_plus_lookahead.py#L1889) |
| `--limit` | `type=int; default=None; help="only run the first N samples"` | [L1890](inference_lookahead/browsecomp_plus_lookahead.py#L1890) |
| `--output-dir` | `type=Path; default=Path(os.environ.get("DEEPSEEK_OUTPUT_DIR", DEFAULT_OUTPUT_DIR))` | [L1891](inference_lookahead/browsecomp_plus_lookahead.py#L1891) |
| `--resume` | `action="store_true"; help="skip samples already present in judged.jsonl"` | [L1892](inference_lookahead/browsecomp_plus_lookahead.py#L1892) |
| `--force` | `action="store_true"; help="remove existing output files before running"` | [L1893](inference_lookahead/browsecomp_plus_lookahead.py#L1893) |
| `--skip-judge` | `action="store_true"; help="generate predictions without calling the judge"` | [L1894](inference_lookahead/browsecomp_plus_lookahead.py#L1894) |
| `--probe` | `action="store_true"; help="probe model/retrieval services and exit"` | [L1895](inference_lookahead/browsecomp_plus_lookahead.py#L1895) |

<a id="entry-30"></a>

## inference_lookahead/browsecomp_plus_baseline.py

[Source](inference_lookahead/browsecomp_plus_baseline.py)

### Environment

| Variable / read | Source expression | Location |
| --- | --- | --- |
| `NO_PROXY` | `os.environ["NO_PROXY"] = "*"` | [L33](inference_lookahead/browsecomp_plus_baseline.py#L33) |
| `DEFAULT_DATA_FILE` | `Path( os.environ.get("BROWSE_COMP_PLUS_VAL_FILE", "<PATH_TO_BROWSE_COMP_PLUS_VAL_JSONL>") )` | [L42](inference_lookahead/browsecomp_plus_baseline.py#L42) |
| `DEFAULT_MODEL` | `os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")` | [L48](inference_lookahead/browsecomp_plus_baseline.py#L48) |
| `DEFAULT_API_BASE_URL` | `os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")` | [L49](inference_lookahead/browsecomp_plus_baseline.py#L49) |
| `DEFAULT_API_KEY` | `os.environ.get("POLICY_API_KEY", "")` | [L50](inference_lookahead/browsecomp_plus_baseline.py#L50) |
| `DEFAULT_KEY_FILE` | `Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))` | [L51](inference_lookahead/browsecomp_plus_baseline.py#L51) |
| `DEFAULT_KEY_INDEX` | `int(os.environ.get("POLICY_API_KEY_INDEX", "1"))` | [L52](inference_lookahead/browsecomp_plus_baseline.py#L52) |
| `DEFAULT_SEARCH_URL` | `os.environ.get( "BROWSE_COMP_PLUS_SEARCH_URL", "http://<BROWSE_COMP_PLUS_SEARCH_HOST>:<BROWSE_COMP_PLUS_SEARCH_PORT>", )` | [L57](inference_lookahead/browsecomp_plus_baseline.py#L57) |
| `DEFAULT_CONTENT_URL` | `os.environ.get( "BROWSE_COMP_PLUS_CONTENT_URL", "http://<BROWSE_COMP_PLUS_CONTENT_HOST>:<BROWSE_COMP_PLUS_CONTENT_PORT>", )` | [L61](inference_lookahead/browsecomp_plus_baseline.py#L61) |
| `AGENTIC_RL_EVAL_DATA_PATH` | `parser.add_argument("--data-file", type=Path, default=Path(os.environ.get("AGENTIC_RL_EVAL_DATA_PATH", DEFAULT_DATA_FILE)))` | [L930](inference_lookahead/browsecomp_plus_baseline.py#L930) |
| `DEEPSEEK_KEY_FILE` | `parser.add_argument("--key-file", type=Path, default=Path(os.environ.get("DEEPSEEK_KEY_FILE", DEFAULT_KEY_FILE)))` | [L931](inference_lookahead/browsecomp_plus_baseline.py#L931) |
| `DEEPSEEK_MODEL` | `parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))` | [L933](inference_lookahead/browsecomp_plus_baseline.py#L933) |
| `DEEPSEEK_API_BASE_URL` | `parser.add_argument("--api-base-url", default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL))` | [L934](inference_lookahead/browsecomp_plus_baseline.py#L934) |
| `AGENTIC_RL_EVAL_SEARCH_URL` | `parser.add_argument("--search-url", default=os.environ.get("AGENTIC_RL_EVAL_SEARCH_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_SEARCH_URL", DEFAULT_SEARCH_URL)))` | [L935](inference_lookahead/browsecomp_plus_baseline.py#L935) |
| `AGENTIC_RL_EVAL_CONTENT_URL` | `parser.add_argument("--content-url", default=os.environ.get("AGENTIC_RL_EVAL_CONTENT_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_CONTENT_URL", DEFAULT_CONTENT_URL)))` | [L936](inference_lookahead/browsecomp_plus_baseline.py#L936) |
| `DEEPSEEK_API_BASE_URL` | `parser.add_argument("--judge-base-url", default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL))` | [L937](inference_lookahead/browsecomp_plus_baseline.py#L937) |
| `DEEPSEEK_MODEL` | `parser.add_argument("--judge-model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))` | [L938](inference_lookahead/browsecomp_plus_baseline.py#L938) |
| `JUDGE_API_KEY` | `parser.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", os.environ.get("WM_JUDGE_API_KEY", "EMPTY")))` | [L939](inference_lookahead/browsecomp_plus_baseline.py#L939) |
| `JUDGE_MAX_TOKENS` | `parser.add_argument("--judge-max-tokens", type=int, default=int(os.environ.get("JUDGE_MAX_TOKENS", os.environ.get("WM_JUDGE_MAX_TOKENS", "4096"))))` | [L940](inference_lookahead/browsecomp_plus_baseline.py#L940) |
| `DEEPSEEK_MAX_TURNS` | `parser.add_argument("--max-turns", type=int, default=int(os.environ.get("DEEPSEEK_MAX_TURNS", "30")))` | [L941](inference_lookahead/browsecomp_plus_baseline.py#L941) |
| `DEEPSEEK_MAX_RESPONSE_TOKENS` | `parser.add_argument("--max-response-tokens", type=int, default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "8192")))` | [L942](inference_lookahead/browsecomp_plus_baseline.py#L942) |
| `DEEPSEEK_TEMPERATURE` | `parser.add_argument("--temperature", type=float, default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0")))` | [L943](inference_lookahead/browsecomp_plus_baseline.py#L943) |
| `DEEPSEEK_TOP_P` | `parser.add_argument("--top-p", type=float, default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95")))` | [L944](inference_lookahead/browsecomp_plus_baseline.py#L944) |
| `DEEPSEEK_CONCURRENCY` | `parser.add_argument("--concurrency", type=int, default=int(os.environ.get("DEEPSEEK_CONCURRENCY", "8")))` | [L946](inference_lookahead/browsecomp_plus_baseline.py#L946) |
| `DEEPSEEK_TIMEOUT` | `parser.add_argument("--timeout", type=float, default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")))` | [L947](inference_lookahead/browsecomp_plus_baseline.py#L947) |
| `DEEPSEEK_TOOL_TIMEOUT` | `parser.add_argument("--tool-timeout", type=float, default=float(os.environ.get("DEEPSEEK_TOOL_TIMEOUT", "120")))` | [L948](inference_lookahead/browsecomp_plus_baseline.py#L948) |
| `DEEPSEEK_OUTPUT_DIR` | `parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("DEEPSEEK_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)))` | [L950](inference_lookahead/browsecomp_plus_baseline.py#L950) |

### CLI

| Argument | Declaration | Location |
| --- | --- | --- |
| `--data-file` | `type=Path; default=Path(os.environ.get("AGENTIC_RL_EVAL_DATA_PATH", DEFAULT_DATA_FILE))` | [L930](inference_lookahead/browsecomp_plus_baseline.py#L930) |
| `--key-file` | `type=Path; default=Path(os.environ.get("DEEPSEEK_KEY_FILE", DEFAULT_KEY_FILE))` | [L931](inference_lookahead/browsecomp_plus_baseline.py#L931) |
| `--key-index` | `type=int; default=DEFAULT_KEY_INDEX; help="1-based key index in the key file"` | [L932](inference_lookahead/browsecomp_plus_baseline.py#L932) |
| `--model` | `default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)` | [L933](inference_lookahead/browsecomp_plus_baseline.py#L933) |
| `--api-base-url` | `default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL)` | [L934](inference_lookahead/browsecomp_plus_baseline.py#L934) |
| `--search-url` | `default=os.environ.get("AGENTIC_RL_EVAL_SEARCH_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_SEARCH_URL", DEFAULT_SEARCH_URL))` | [L935](inference_lookahead/browsecomp_plus_baseline.py#L935) |
| `--content-url` | `default=os.environ.get("AGENTIC_RL_EVAL_CONTENT_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_CONTENT_URL", DEFAULT_CONTENT_URL))` | [L936](inference_lookahead/browsecomp_plus_baseline.py#L936) |
| `--judge-base-url` | `default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL)` | [L937](inference_lookahead/browsecomp_plus_baseline.py#L937) |
| `--judge-model` | `default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL)` | [L938](inference_lookahead/browsecomp_plus_baseline.py#L938) |
| `--judge-api-key` | `default=os.environ.get("JUDGE_API_KEY", os.environ.get("WM_JUDGE_API_KEY", "EMPTY"))` | [L939](inference_lookahead/browsecomp_plus_baseline.py#L939) |
| `--judge-max-tokens` | `type=int; default=int(os.environ.get("JUDGE_MAX_TOKENS", os.environ.get("WM_JUDGE_MAX_TOKENS", "4096")))` | [L940](inference_lookahead/browsecomp_plus_baseline.py#L940) |
| `--max-turns` | `type=int; default=int(os.environ.get("DEEPSEEK_MAX_TURNS", "30"))` | [L941](inference_lookahead/browsecomp_plus_baseline.py#L941) |
| `--max-response-tokens` | `type=int; default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "8192"))` | [L942](inference_lookahead/browsecomp_plus_baseline.py#L942) |
| `--temperature` | `type=float; default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0"))` | [L943](inference_lookahead/browsecomp_plus_baseline.py#L943) |
| `--top-p` | `type=float; default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95"))` | [L944](inference_lookahead/browsecomp_plus_baseline.py#L944) |
| `--enable-thinking` | `action="store_true"; help="send enable_thinking=true (default is disabled)"` | [L945](inference_lookahead/browsecomp_plus_baseline.py#L945) |
| `--concurrency` | `type=int; default=int(os.environ.get("DEEPSEEK_CONCURRENCY", "8"))` | [L946](inference_lookahead/browsecomp_plus_baseline.py#L946) |
| `--timeout` | `type=float; default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300"))` | [L947](inference_lookahead/browsecomp_plus_baseline.py#L947) |
| `--tool-timeout` | `type=float; default=float(os.environ.get("DEEPSEEK_TOOL_TIMEOUT", "120"))` | [L948](inference_lookahead/browsecomp_plus_baseline.py#L948) |
| `--limit` | `type=int; default=None; help="only run the first N samples"` | [L949](inference_lookahead/browsecomp_plus_baseline.py#L949) |
| `--output-dir` | `type=Path; default=Path(os.environ.get("DEEPSEEK_OUTPUT_DIR", DEFAULT_OUTPUT_DIR))` | [L950](inference_lookahead/browsecomp_plus_baseline.py#L950) |
| `--resume` | `action="store_true"; help="skip samples already present in judged.jsonl"` | [L951](inference_lookahead/browsecomp_plus_baseline.py#L951) |
| `--force` | `action="store_true"; help="remove existing output files before running"` | [L952](inference_lookahead/browsecomp_plus_baseline.py#L952) |
| `--skip-judge` | `action="store_true"; help="generate predictions without calling the judge"` | [L953](inference_lookahead/browsecomp_plus_baseline.py#L953) |
| `--probe` | `action="store_true"; help="probe model/retrieval services and exit"` | [L954](inference_lookahead/browsecomp_plus_baseline.py#L954) |

## Modules without a configuration surface

`sim_rl/awm_rl/{__init__,data,dataloader,domain_config,prompts,real_environment,registry}.py`,
`sim_sft/world_model_complement_prompt.py` and `inference_lookahead/trans/{android,terminal,web}/world_model_prompt.py`
read no environment variables and declare no CLI arguments.

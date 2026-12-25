# Simulation RL

**English** | [简体中文](README_zh.md) · [Home](../README.md) · [Configuration](../CONFIGURATION.md)

Train `Qwen3.5-4B` on the 2,310-task AWM subset with Miles/GSPO, using the world model as the environment and an
LLM judge as the task reward.

## Pipeline

```bash
cd simulation/sim_rl

python3 download_awm_data.py --data-dir datasets/awm          # AgentWorldModel-1K JSONL
python3 prepare_awm_data.py  --data-dir datasets/awm --output-dir prepared_awm
python3 prepare_train_subset.py --prepared-root prepared_awm  # 2,310-task subset (< 30 tools)
python3 prepare_tau2_val.py --tau2-root "$TAU2_ROOT" --output prepared_awm/val.jsonl \
    --split base --domains airline,retail,telecom

MILES_ROOT=/path/to/rl_miles \
POLICY_MODEL_PATH=/path/to/qwen35_4b \
WORLD_MODEL_BASE_URLS=http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1 \
WM_JUDGE_BASE_URL=http://<JUDGE_HOST>:<JUDGE_PORT>/v1 \
bash run_sim_rl.sh
```

`run_sim_rl.sh` prepares the data itself when `prepared_awm/train_tools_lt30.jsonl` or `prepared_awm/val.jsonl` is
missing, runs `preflight_experiment.py`, and then delegates to `run_gspo.sh` in the Miles checkout.
`bash run_sim_rl.sh --help` is read-only.

## Paper configuration

| Item | Value |
| --- | --- |
| Nodes / GPUs | 8 nodes: 4 actor nodes × 8 GPUs (32 actor GPUs) + 32 rollout GPUs |
| Parallelism | TP 2, PP 1, CP 4, EP 1, ETP 1 |
| Batch | 64 prompts per rollout batch × 8 samples = global batch 512 |
| Sequence limits | sequence 40,960, prompt 16,384, response 8,192 |
| Rollout | temperature 1.0, 20 turns per episode, at most 1 tool call per turn |
| Optimization | Adam (β 0.9 / 0.98, weight decay 0.1), constant lr 1e-6, GSPO clip 3.5e-4, zero KL and entropy coefficients |
| World model | `WIA-WM-35B-A3B`, temperature 0.6, top-p 0.95, 4,096 response tokens |
| Reward | `0.8 × judge + 0.2 × format`; judge is a 0–5 trajectory score divided by 5 |

## Package layout

| File | Role |
| --- | --- |
| `awm_rl/agent.py` | Multi-turn agent loop, tool-call parsing, world-model simulation, optional real MCP fallback |
| `awm_rl/prompts.py` | Agent system prompt and world-model prompt built from the task's dynamic tool domain |
| `awm_rl/tool_catalog.py` | Per-scenario OpenAI tool schemas resolved from `gen_spec.jsonl` |
| `awm_rl/reward.py` | LLM judge (0–5) plus format reward; `custom_rm` is the Miles reward entry point |
| `awm_rl/fully_async_rollout.py`, `jsonl_writer.py` | Miles fully-async rollout wrapper and JSONL writers |
| `awm_rl/data.py`, `data_source.py`, `dataloader.py` | AWM indexing, prepared-record loading and the Miles data source |
| `awm_rl/domain_config.json` | Domain description and world-model system prompt variants |
| `awm_rl/real_environment.py` | Minimal MCP JSON-RPC client used only when `AGENTIC_RL_USE_WORLD_MODEL=0` |
| `download_awm_data.py` | Downloads the required AWM JSONL files |
| `prepare_awm_data.py` | Builds `train.jsonl` / `val.jsonl` with scenario metadata |
| `prepare_train_subset.py` | Keeps scenarios whose tool domain has fewer than `--max-tools` tools |
| `prepare_tau2_val.py` | Converts the TAU-2 `base` split into the validation JSONL |
| `preflight_experiment.py` | Offline data, tool-domain, import and optional GPU checks |
| `run_sim_rl.sh` | Single launcher for the paper configuration |

## Multi-node bootstrap

`run_sim_rl.sh` accepts either a scheduler-provided `WORLD_SIZE`/`RANK` pair, an explicit `HOSTFILE` with one worker
IP per line (excluding the master), or `MASTER_ADDR` for the head node. `MASTER_ADDR` must be reachable from the
other nodes; `127.0.0.1` is rejected.

## Miles hooks and optional flags

The launcher wires the package into Miles through `MILES_DATA_SOURCE_PATH`, `CUSTOM_RM_PATH`,
`ROLLOUT_FUNCTION_PATH` and `EVAL_FUNCTION_PATH`, which the released `rl_miles/run_gspo.sh` consumes. The multi-turn
agent loop additionally needs a Miles build that exposes the agentic tool-call generate hub and the custom
generate/agent function paths (`CUSTOM_GENERATE_FUNCTION_PATH`, `CUSTOM_AGENT_FUNCTION_PATH`), plus the session
server and router flags. The launcher prints a note when the target `run_gspo.sh` does not declare those options;
`SIM_RL_AGENTIC_FLAGS=0` launches without them and `SIM_RL_PERF_FLAGS=0` drops the loss-recompute and fusion flags.
Sequence length is passed through the exported `SEQ_LEN`, which `run_gspo.sh` maps to its own sequence-length flags.

## Outputs

Rollout, evaluation and world-model intermediate records are written under `OUTPUT_ROOT` (default
`sim_rl/outputs`). Training checkpoints and logs follow the Miles defaults.

## Notes

* The reward is a pure LLM judge; it does not execute AWM SQL or code verifiers.
* The world model simulates one tool call at a time and does not maintain a persistent SQLite state.
* TAU-2 validation records with an empty tool domain take the direct-answer path; they are not equivalent to real
  TAU-2 tool execution.

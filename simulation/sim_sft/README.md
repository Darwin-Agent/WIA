# Simulation SFT

**English** | [简体中文](README_zh.md) · [Home](../README.md) · [Configuration](../CONFIGURATION.md)

Distill world-model trajectories into the `Qwen3.5-4B` student: a teacher policy proposes actions, the world model
predicts the observations, an LLM judge filters the trajectories, and ms-swift trains the student on the converted
messages.

## Pipeline

```bash
cd simulation/sim_sft

# 1. Task files (shared with simulation RL)
python3 ../sim_rl/download_awm_data.py --data-dir ../sim_rl/datasets/awm
python3 ../sim_rl/prepare_awm_data.py --data-dir ../sim_rl/datasets/awm \
    --output-dir ../sim_rl/prepared_awm
python3 ../sim_rl/prepare_train_subset.py --prepared-root ../sim_rl/prepared_awm

# 2. Teacher + world-model sampling (5 attempts per task)
POLICY_BASE_URL=https://<POLICY_API_HOST>/v1 \
POLICY_API_KEY_FILE=<PATH_TO_POLICY_API_KEY_FILE> \
WORLD_MODEL_BASE_URLS=http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1 \
bash run_sampling.sh

# 3. Judge scoring, SFT conversion and length filtering
python3 score_trajectories.py --judge-base-url https://<POLICY_API_HOST>/v1 \
    --judge-model DeepSeek-V4-Pro
python3 convert_trajectories_to_sft.py --min-judge-score 3
python3 add_sft_token_counts.py --model <PATH_TO_QWEN35_4B_CHECKPOINT> \
    --drop-longest-percent 1

# 4. Student training, then offline evaluation
MODEL_PATH=<PATH_TO_QWEN35_4B_CHECKPOINT> \
DATASET_PATH=outputs/sim_sft_agent_messages_p99_filtered.jsonl \
SWIFT_ROOT=<PATH_TO_MS_SWIFT> SWIFT_VENV=<PATH_TO_MS_SWIFT_VENV> \
bash train_sim_sft.sh

MODEL_PATH=<PATH_TO_SFT_CHECKPOINT> AWM_DIR=<PATH_TO_AWM_CHECKOUT> \
TAU2_USER_SIM_LLM_BASE_URL=http://<USER_SIM_HOST>:<USER_SIM_PORT>/v1 \
bash run_eval.sh
```

The three launchers are configured through environment variables and accept `--help`; `train_sim_sft.sh` also
supports `DRY_RUN=1`, which prints the resolved command instead of launching it.

## Paper variants

| Variant | Trajectories | Epochs | How to run |
| --- | --- | --- | --- |
| BFCL-v3 | 9,922 trajectories: judge score ≥ 3 and the longest 1% dropped (the 99th percentile is 12,811 tokens) | 2 | the commands above |
| TAU-2 | 32,633 trajectories: 11,288 initial plus 21,345 sampled on the complement task file | 1 | add complement sampling below, then `NUM_TRAIN_EPOCHS=1 bash train_sim_sft.sh` |

Complement sampling covers the tasks whose tool domain has 30 or more tools:

```bash
python3 prepare_train_complement.py        # outputs/train_complement.jsonl
TASK_FILE=outputs/train_complement.jsonl OUTPUT_DIR=outputs/trajectories_complement \
ROUNDS=3 SAMPLER=complement bash run_sampling.sh
python3 score_trajectories.py --input outputs/trajectories_complement/trajectories.jsonl
```

Convert and filter each trajectory file separately, concatenate the two message JSONL files, and point
`DATASET_PATH` at the result.

## Files

| File | Role |
| --- | --- |
| `sample_trajectories.py` | Teacher sampling loop: policy actions, world-model observations, per-attempt JSON plus `trajectories.jsonl` |
| `sample_complement.py` | The same loop with the complement world-model prompts; wraps `sample_trajectories.py` |
| `world_model_complement_prompt.py` | Compact natural-language and tool-reference world-model prompts for complement tasks |
| `prepare_train_complement.py` | Complement of `train_tools_lt30.jsonl` inside `train.jsonl` |
| `score_trajectories.py` | Attaches `judge_score` (0–5) with the judge shared with simulation RL |
| `convert_trajectories_to_sft.py` | Trajectories to agentic SFT messages in the Qwen3-Coder inline XML tool format, with the judge filter |
| `add_sft_token_counts.py` | Token counts with the student tokenizer, length summary and optional longest-N% filter |
| `run_sampling.sh` | Single sampling launcher; `SAMPLER=trajectories` (default) or `SAMPLER=complement` |
| `train_sim_sft.sh` | Single ms-swift launcher: 8 GPUs, ZeRO-3, sequence parallel 2, effective batch 128 |
| `run_eval.sh` | Single evaluation launcher: local SGLang server plus `awm bench` on BFCL-v3 and TAU-2, 20 turns |

## Sampling configuration

| Item | Value |
| --- | --- |
| Tasks | 2,310-task AWM subset (`train_tools_lt30.jsonl`), 5 attempts per task |
| Teacher | `DeepSeek-V4-Pro` with fallback `Qwen3.8-max`, temperature 1.0, top-p 0.95 |
| World model | `WIA-WM-35B-A3B`, temperature 0.6, top-p 0.95, 4,096 response tokens |
| Episode | at most 50 turns, at most 1 tool call per turn, 16,384-token prompt budget |
| Judge filter | score ≥ 3 on the 0–5 rubric; the rubric and prompt are shared with simulation RL |

## Training configuration

| Item | Value |
| --- | --- |
| Student | `Qwen3.5-4B`, full-parameter tuning, bfloat16 |
| Hardware | 8 GPUs, sequence parallel 2 (4 data-parallel ranks) |
| Batch | micro batch 1 × accumulation 32 × 4 data-parallel ranks = effective batch 128 |
| Sequence | max length 16,384, right truncation, no packing |
| Optimization | lr 1e-5, cosine schedule, 3% warmup, weight decay 0.1, gradient clipping 1.0, fused AdamW |
| Epochs | 2 for the BFCL-v3 variant, 1 for the TAU-2 variant |
| Runtime | ms-swift HF backend, DeepSpeed ZeRO-3, flash-attention, gradient checkpointing |

`train_sim_sft.sh` refuses to start unless the effective batch size is exactly 128, `CUDA_VISIBLE_DEVICES` matches
`NPROC_PER_NODE`, and `NPROC_PER_NODE` is divisible by the sequence-parallel size. Training runs fully offline: the
launcher clears proxy variables and pins every cache directory under `CACHE_ROOT`.

## Evaluation

`run_eval.sh` serves one checkpoint with a local SGLang server (tensor parallel 8) and calls the official evaluators
through `awm bench`:

* BFCL-v3, all test categories, 4,441 tasks, `--max_turns 20`
* TAU-2 `base` split, 278 tasks, `--max_turns 20`, with the user simulator on a separate LLM service

Results are written to `eval_outputs/eval_<timestamp>/<model name>/<bench>_direct20/`. With `RESUME=1` a benchmark
whose `summary.json` already exists is skipped.

## Notes

* `score_trajectories.py` records the judge endpoint and model in every trajectory record; strip those fields before
  publishing sampled trajectories.
* Token counting needs the student tokenizer, so point `--model` (or `POLICY_TOKENIZER_PATH`) at the local
  `Qwen3.5-4B` checkpoint.
* The world model simulates one tool call at a time and does not keep persistent environment state.

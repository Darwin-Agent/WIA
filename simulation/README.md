# Simulation experiments: simulation SFT, simulation RL and inference lookahead

**English** | [简体中文](README_zh.md) · [Home](../README.md) · [Configuration](CONFIGURATION.md)

This directory contains the code for the simulation experiments of the technical report: **simulation SFT**,
**simulation RL** and **inference lookahead**. A trained world model (`WIA-WM-35B-A3B`) is used as a synthetic
environment, and the resulting trajectories either fine-tune a student policy, provide rollout rewards, or guide
action selection at inference time.

The release is source only. **Weights, datasets, benchmark harnesses, running services and credentials are not
included.** Every private endpoint, credential location, checkpoint path and dataset path is a global variable whose
default is a non-routable placeholder; set the matching environment variable (or CLI flag) before running. See
[Configuration](CONFIGURATION.md) for the complete list.

## Contents

| Directory | Experiment | Entry point |
| --- | --- | --- |
| [`sim_sft/`](sim_sft/README.md) | Simulation SFT: teacher sampling, judge filtering, conversion, student training, offline evaluation | `sim_sft/run_sampling.sh`, `sim_sft/train_sim_sft.sh`, `sim_sft/run_eval.sh` |
| [`sim_rl/`](sim_rl/README.md) | Simulation RL: AWM agent loop, world-model simulator, judge reward, Miles/GSPO launcher | `sim_rl/run_sim_rl.sh` |
| [`inference_lookahead/`](inference_lookahead/README.md) | Inference lookahead on TerminalBench-2, AndroidWorld, BrowseComp-Plus and WebArena | `inference_lookahead/run_*.sh` |

## Paper settings

| Experiment | Policy | World model | Data | Key configuration |
| --- | --- | --- | --- | --- |
| Simulation SFT | Teacher `DeepSeek-V4-Pro` (fallback `Qwen3.8-max`); student `Qwen3.5-4B` | `WIA-WM-35B-A3B`, temperature 0.6, top-p 0.95, 4,096 response tokens | 2,310-task AWM subset (fewer than 30 tools per task) | BFCL-v3 variant: judge score ≥ 3, longest 1% dropped, 9,922 trajectories, 2 epochs. TAU-2 variant: 11,288 initial + 21,345 complement trajectories, 1 epoch. 8 GPUs, length 16,384, lr 1e-5, cosine, 3% warmup, weight decay 0.1, grad clip 1.0 |
| Simulation RL | `Qwen3.5-4B` | `WIA-WM-35B-A3B`, temperature 0.6, top-p 0.95 | Same 2,310-task AWM subset | 8 nodes, 32 actor + 32 rollout GPUs, TP2/PP1/CP4, 64 prompts × 8 samples = batch 512, 20 turns, lr 1e-6, GSPO clip 3.5e-4, reward 0.8 judge + 0.2 format |
| Inference lookahead | Frozen `DeepSeek-V4-Pro`, 3 candidate actions per step, temperature 1.0, top-p 0.95 | `WIA-WM-35B-A3B`, temperature 0.6, top-p 0.95 | TerminalBench-2 (89 tasks, 50 turns), AndroidWorld (116, 20), BrowseComp-Plus (830, 30), WebArena (409, 30) | The selector picks one candidate per step; only the selected action is executed in the real environment |

Offline evaluation of simulation SFT and simulation RL uses the direct 20-turn protocol on the 4,441-task BFCL-v3
suite and the 278-task TAU-2 base split, scored by the official benchmark verifiers.

## Required external resources

| Resource | Used by | Notes |
| --- | --- | --- |
| World model service | all three experiments | OpenAI-compatible endpoint(s) serving `WIA-WM-35B-A3B`; comma-separated base URL list |
| Policy / teacher / selector service | all three experiments | OpenAI-compatible endpoint serving `DeepSeek-V4-Pro` |
| Judge service | simulation SFT filtering, simulation RL reward, TAU-2 user simulator | OpenAI-compatible endpoint serving `DeepSeek-V4-Flash` |
| AWM benchmark data | simulation SFT and RL | `AgentWorldModel-1K` JSONL files, downloaded by `sim_rl/download_awm_data.py` |
| TAU-2 and BFCL-v3 data | data preparation and offline evaluation | Provided by an AWM checkout that exposes the `awm` CLI |
| ms-swift runtime | simulation SFT training | `cpt/ms-swift` sources plus a compatible virtual environment |
| Miles runtime | simulation RL | `rl_miles` checkout providing `run_gspo.sh` |
| Sandbox runtime | inference lookahead | Master/Worker HTTP API that serves TerminalBench-2, AndroidWorld and WebArena episodes |
| BrowseComp-Plus corpus and retrieval services | inference lookahead | Search and content services over the official document corpus |

## Workflow

```text
AWM tasks ──► sim_rl/prepare_*  ──► 2,310-task subset + TAU-2 validation set
                                        │
                    ┌───────────────────┴────────────────────┐
                    ▼                                        ▼
      sim_sft/run_sampling.sh                     sim_rl/run_sim_rl.sh
      teacher + world model trajectories           Miles/GSPO with world-model rollouts
                    │                                        │
      score_trajectories.py (judge ≥ 3)                       │
      convert_trajectories_to_sft.py                          │
      add_sft_token_counts.py --drop-longest-percent 1         │
                    │                                        │
      sim_sft/train_sim_sft.sh ──► sim_sft/run_eval.sh ◄──────┘
                                        │
                         BFCL-v3 + TAU-2 (20 turns)

inference_lookahead/run_*.sh ──► candidate actions ──► world model ──► selector ──► real environment
```

## Privacy

* No host names, IP addresses, internal service URLs, API keys, key files, cluster node names or absolute private
  paths are committed. Placeholders such as `http://<JUDGE_HOST>:<JUDGE_PORT>/v1` and
  `<PATH_TO_POLICY_API_KEY_FILE>` must be replaced by the operator.
* Credentials are read from environment variables first (`POLICY_API_KEY`, `WM_JUDGE_API_KEY`, …); the optional key
  file mechanism expects one key per line and selects a 1-based index.
* Comments and docstrings were rewritten to describe the released layout instead of the original project tree.

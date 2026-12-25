# Inference lookahead

**English** | [简体中文](README_zh.md) · [Home](../README.md) · [Configuration](../CONFIGURATION.md)

At every step the frozen policy proposes three candidate actions, the world model predicts the observation of each
candidate, a selector picks one candidate, and only the selected action is executed in the real environment. The
policy transcript contains only the real observation of the selected action; candidate predictions are recorded
separately.

## Benchmarks

| Benchmark | Tasks | Turn limit | Launcher | Runner | Real environment |
| --- | --- | --- | --- | --- | --- |
| TerminalBench-2 | 89 | 50 | `run_terminal_bench2.sh` | `terminal_bench2_lookahead.py` | sandbox master and worker API |
| AndroidWorld | 116 | 20 | `run_android_world.sh` | `android_world_lookahead.py` | sandbox master plus AndroidWorld worker |
| WebArena | 409 | 30 | `run_webarena.sh` | `webarena_lookahead.py` | sandbox master and worker API |
| BrowseComp-Plus | 830 | 30 | `run_browsecomp_plus.sh` | `browsecomp_plus_lookahead.py`, `browsecomp_plus_baseline.py` | BrowseComp-Plus search and content services |

## Running

```bash
cd simulation/inference_lookahead

export POLICY_BASE_URL=https://<POLICY_API_HOST>/v1
export POLICY_API_KEY_FILE=<PATH_TO_POLICY_API_KEY_FILE>
export WORLD_MODEL_BASE_URLS=http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1

SANDBOX_MASTER_URL=http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT> \
bash run_terminal_bench2.sh

SANDBOX_MASTER_URL=http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT> \
ANDROID_WORLD_WORKER_BASE_URL=http://<SANDBOX_WORKER_HOST>:<SANDBOX_WORKER_PORT> \
bash run_android_world.sh

SANDBOX_MASTER_URL=http://<SANDBOX_MASTER_HOST>:<SANDBOX_MASTER_PORT> \
bash run_webarena.sh

BROWSE_COMP_PLUS_VAL_FILE=<PATH_TO_BROWSE_COMP_PLUS_VAL_JSONL> \
BROWSE_COMP_PLUS_SEARCH_URL=http://<BROWSE_COMP_PLUS_SEARCH_HOST>:<BROWSE_COMP_PLUS_SEARCH_PORT> \
BROWSE_COMP_PLUS_CONTENT_URL=http://<BROWSE_COMP_PLUS_CONTENT_HOST>:<BROWSE_COMP_PLUS_CONTENT_PORT> \
bash run_browsecomp_plus.sh
```

Each launcher pins the paper setting — `MODE=world_model`, `POLICY_SAMPLES=3`, `EPOCHS=1` and the benchmark turn
limit — forwards extra arguments to its runner and accepts `--help`. The baseline policy runs reuse the same
launchers:

```bash
MODE=normal bash run_terminal_bench2.sh
MODE=normal bash run_android_world.sh
MODE=normal bash run_webarena.sh
SCRIPT=baseline bash run_browsecomp_plus.sh
```

The sandbox runners also accept `--probe` (service smoke test without episodes), `--limit`, `--task-id` (repeatable)
and `--resume`; the BrowseComp-Plus runners accept `--probe`, `--limit`, `--resume`, `--force` and `--skip-judge`.
The launchers forward these flags unchanged.

## Configuration

| Item | Value |
| --- | --- |
| Policy and selector | `DeepSeek-V4-Pro`, temperature 1.0, top-p 0.95, 3 candidates per step |
| World model | `WIA-WM-35B-A3B`, temperature 0.6, top-p 0.95, 4,096 response tokens |
| Selection | the selector answers with a zero-based candidate index; only that candidate is executed |
| TerminalBench-2 | lookahead starts at the third shell action (`WORLD_MODEL_START_TURN=3`) |
| Episodes | one episode per task (`EPOCHS=1`) |
| Concurrency | 16 (TerminalBench-2), 4 (AndroidWorld), 4 (WebArena), 8 (BrowseComp-Plus) |
| History window | 10 turns (TerminalBench-2), 5 observations (AndroidWorld, WebArena), 5 rounds (BrowseComp-Plus) |
| BrowseComp-Plus judge | three-way label on the policy service unless `JUDGE_BASE_URL` / `JUDGE_MODEL` are overridden |

## Outputs

Written under `OUTPUT_ROOT` (`OUTPUT_DIR` for BrowseComp-Plus):

| Artifact | Content |
| --- | --- |
| `task_catalog.json` | task list pulled from the sandbox master (sandbox benchmarks only) |
| `trajectories/` | one JSON per task: messages, world-model turns with candidates and predicted observations, reward or judge label |
| `predictions.json`, `predictions.jsonl` | trajectories without the reward field |
| `judged.json`, `judged.jsonl` | trajectories with the reward or judge fields |
| `metrics.json` | totals, accuracy and turn statistics |
| `epochs_summary.json` | per-epoch summary when `EPOCHS` is greater than 1 |

Reported accuracy is the number of tasks with a positive reward divided by the full task count. In `metrics.json`
that is `positive / total` for the sandbox benchmarks — `positive_rate` is computed over completed tasks only — and
the `accuracy` field for BrowseComp-Plus, where the three-way judge labels a task `correct`.

Single-pass reference numbers from the report: 22/89 (24.72%) on TerminalBench-2, 40/116 (34.48%) on AndroidWorld,
545/830 (65.66%) on BrowseComp-Plus and 123/409 (30.07%) on WebArena.

## Prompt assets

| Path | Role |
| --- | --- |
| `trans/terminal/world_model_prompt.py`, `trans/terminal/domain_config.json` | terminal action vocabulary, natural-language action blocks, world-model system prompt and turn markers |
| `trans/android/world_model_prompt.py`, `trans/android/domain_config.json` | AndroidWorld action vocabulary and world-model prompts |
| `trans/web/world_model_prompt.py`, `trans/web/domain_config.json` | WebArena action vocabulary and world-model prompts |
| `search/world_model_domain_config.json`, `search/world_model_tool_designs.json` | BrowseComp-Plus world-model domain description and tool designs |

The runners call `load_json`, `format_call`, `action_to_natural_language`, `build_system_prompt` and, for
TerminalBench-2, `format_prompt_with_turn_markers`; the remaining helpers in each module support those entry points.

## Notes

* Every service is contacted without an HTTP proxy: the runners clear the proxy variables and set `NO_PROXY=*`.
* API keys are taken from `POLICY_API_KEY` first, then from line `POLICY_API_KEY_INDEX` of `POLICY_API_KEY_FILE`.
* The world model only predicts observations. Rewards always come from the real environment or the benchmark judge.
* Sandbox benchmarks pull their task catalog from the master URL; `SANDBOX_WORKER_URL` (or
  `ANDROID_WORLD_WORKER_BASE_URL`) only redirects episode create, act and destroy calls.

# 推理前瞻

[English](README.md) | **简体中文** · [首页](../README_zh.md) · [配置参考](../CONFIGURATION_zh.md)

每一步由冻结的策略给出 3 个候选动作，世界模型分别预测每个候选的观测，selector 选出其中一个候选，
只有被选中的动作会在真实环境中执行。策略对话中只保留被选中动作的真实观测，候选预测单独记录。

## 基准

| 基准 | 任务数 | 轮数上限 | 启动脚本 | 运行器 | 真实环境 |
| --- | --- | --- | --- | --- | --- |
| TerminalBench-2 | 89 | 50 | `run_terminal_bench2.sh` | `terminal_bench2_lookahead.py` | 沙箱 master / worker API |
| AndroidWorld | 116 | 20 | `run_android_world.sh` | `android_world_lookahead.py` | 沙箱 master + AndroidWorld worker |
| WebArena | 409 | 30 | `run_webarena.sh` | `webarena_lookahead.py` | 沙箱 master / worker API |
| BrowseComp-Plus | 830 | 30 | `run_browsecomp_plus.sh` | `browsecomp_plus_lookahead.py`、`browsecomp_plus_baseline.py` | BrowseComp-Plus search 与 content 服务 |

## 运行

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

每个启动脚本都固定了报告设置：`MODE=world_model`、`POLICY_SAMPLES=3`、`EPOCHS=1` 以及对应基准的轮数上限，
并把额外参数原样转发给运行器，同时支持 `--help`。基线策略运行复用同一批启动脚本：

```bash
MODE=normal bash run_terminal_bench2.sh
MODE=normal bash run_android_world.sh
MODE=normal bash run_webarena.sh
SCRIPT=baseline bash run_browsecomp_plus.sh
```

沙箱类运行器还支持 `--probe`（只探测服务、不跑 episode）、`--limit`、`--task-id`（可重复）与 `--resume`；
BrowseComp-Plus 运行器支持 `--probe`、`--limit`、`--resume`、`--force` 与 `--skip-judge`。启动脚本会原样转发这些参数。

## 配置

| 项 | 取值 |
| --- | --- |
| 策略与 selector | `DeepSeek-V4-Pro`，温度 1.0，top-p 0.95，每步 3 个候选 |
| 世界模型 | `WIA-WM-35B-A3B`，温度 0.6，top-p 0.95，响应上限 4,096 |
| 选择 | selector 返回从 0 开始的候选下标，只有该候选会被执行 |
| TerminalBench-2 | 从第 3 个 shell 动作开始前瞻（`WORLD_MODEL_START_TURN=3`） |
| Episode | 每任务 1 个 episode（`EPOCHS=1`） |
| 并发 | TerminalBench-2 为 16，AndroidWorld 为 4，WebArena 为 4，BrowseComp-Plus 为 8 |
| 历史窗口 | TerminalBench-2 为 10 轮，AndroidWorld 与 WebArena 为 5 条观测，BrowseComp-Plus 为 5 轮 |
| BrowseComp-Plus judge | 默认在策略服务上做三分类判定，可用 `JUDGE_BASE_URL` / `JUDGE_MODEL` 覆盖 |

## 输出

输出位于 `OUTPUT_ROOT`（BrowseComp-Plus 为 `OUTPUT_DIR`）：

| 文件 | 内容 |
| --- | --- |
| `task_catalog.json` | 从沙箱 master 拉取的任务列表（仅沙箱类基准） |
| `trajectories/` | 每任务一个 JSON：对话、世界模型各轮候选与预测观测、reward 或 judge 标签 |
| `predictions.json`、`predictions.jsonl` | 去掉 reward 字段的轨迹 |
| `judged.json`、`judged.jsonl` | 带 reward 或 judge 字段的轨迹 |
| `metrics.json` | 总数、准确率与轮数统计 |
| `epochs_summary.json` | `EPOCHS` 大于 1 时的分 epoch 汇总 |

报告中的准确率是「reward 为正的任务数 ÷ 任务总数」。在 `metrics.json` 中，沙箱类基准对应 `positive / total`
（`positive_rate` 只在已完成任务上计算），BrowseComp-Plus 对应 `accuracy` 字段，其三分类 judge 会把任务标为 `correct`。

报告中的单次运行参考值：TerminalBench-2 为 22/89（24.72%），AndroidWorld 为 40/116（34.48%），
BrowseComp-Plus 为 545/830（65.66%），WebArena 为 123/409（30.07%）。

## 提示资源

| 路径 | 作用 |
| --- | --- |
| `trans/terminal/world_model_prompt.py`、`trans/terminal/domain_config.json` | 终端动作词表、自然语言动作块、世界模型 system prompt 与轮次标记 |
| `trans/android/world_model_prompt.py`、`trans/android/domain_config.json` | AndroidWorld 动作词表与世界模型提示 |
| `trans/web/world_model_prompt.py`、`trans/web/domain_config.json` | WebArena 动作词表与世界模型提示 |
| `search/world_model_domain_config.json`、`search/world_model_tool_designs.json` | BrowseComp-Plus 世界模型领域描述与工具设计 |

运行器会调用 `load_json`、`format_call`、`action_to_natural_language`、`build_system_prompt`，
TerminalBench-2 还会调用 `format_prompt_with_turn_markers`；各模块中的其余函数为这些入口的内部辅助。

## 说明

* 所有服务都不走 HTTP 代理：运行器会清除代理变量并设置 `NO_PROXY=*`。
* API key 优先取 `POLICY_API_KEY`，其次取 `POLICY_API_KEY_FILE` 的第 `POLICY_API_KEY_INDEX` 行。
* 世界模型只负责预测观测；reward 始终来自真实环境或基准 judge。
* 沙箱类基准的任务列表从 master 地址拉取；`SANDBOX_WORKER_URL`（或 `ANDROID_WORLD_WORKER_BASE_URL`）
  只用于重定向 episode 的创建、执行与销毁。

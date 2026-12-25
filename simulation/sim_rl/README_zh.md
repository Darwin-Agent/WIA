# 仿真 RL

[English](README.md) | **简体中文** · [首页](../README_zh.md) · [配置参考](../CONFIGURATION_zh.md)

在 AWM 2,310 任务子集上用 Miles/GSPO 训练 `Qwen3.5-4B`：世界模型充当环境，LLM judge 提供任务奖励。

## 流程

```bash
cd simulation/sim_rl

python3 download_awm_data.py --data-dir datasets/awm          # AgentWorldModel-1K JSONL
python3 prepare_awm_data.py  --data-dir datasets/awm --output-dir prepared_awm
python3 prepare_train_subset.py --prepared-root prepared_awm  # 2,310 任务子集（工具数 < 30）
python3 prepare_tau2_val.py --tau2-root "$TAU2_ROOT" --output prepared_awm/val.jsonl \
    --split base --domains airline,retail,telecom

MILES_ROOT=/path/to/rl_miles \
POLICY_MODEL_PATH=/path/to/qwen35_4b \
WORLD_MODEL_BASE_URLS=http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1 \
WM_JUDGE_BASE_URL=http://<JUDGE_HOST>:<JUDGE_PORT>/v1 \
bash run_sim_rl.sh
```

当 `prepared_awm/train_tools_lt30.jsonl` 或 `prepared_awm/val.jsonl` 缺失时，`run_sim_rl.sh` 会自动准备数据、
运行 `preflight_experiment.py`，随后调用 Miles 代码库中的 `run_gspo.sh`。`bash run_sim_rl.sh --help` 只读。

## 报告配置

| 项 | 取值 |
| --- | --- |
| 节点 / GPU | 8 节点：4 个 actor 节点 × 8 GPU（32 actor GPU）+ 32 rollout GPU |
| 并行 | TP 2、PP 1、CP 4、EP 1、ETP 1 |
| Batch | 每个 rollout batch 64 prompt × 8 采样 = 全局 batch 512 |
| 序列限制 | 序列 40,960、prompt 16,384、response 8,192 |
| Rollout | 温度 1.0、每 episode 20 轮、每轮最多 1 个 tool call |
| 优化 | Adam（β 0.9 / 0.98、weight decay 0.1）、常数 lr 1e-6、GSPO clip 3.5e-4、KL 与熵系数为 0 |
| 世界模型 | `WIA-WM-35B-A3B`，温度 0.6、top-p 0.95、响应上限 4,096 |
| 奖励 | `0.8 × judge + 0.2 × format`；judge 为 0–5 的轨迹评分除以 5 |

## 目录结构

| 文件 | 作用 |
| --- | --- |
| `awm_rl/agent.py` | 多轮 agent 循环、tool call 解析、世界模型仿真、可选真实 MCP 回退 |
| `awm_rl/prompts.py` | 基于任务动态工具域生成 agent system prompt 与世界模型 prompt |
| `awm_rl/tool_catalog.py` | 从 `gen_spec.jsonl` 解析每个 scenario 的工具 schema |
| `awm_rl/reward.py` | LLM judge（0–5）与 format 奖励；`custom_rm` 为 Miles 奖励入口 |
| `awm_rl/fully_async_rollout.py`、`jsonl_writer.py` | Miles fully-async rollout 封装与 JSONL 写出 |
| `awm_rl/data.py`、`data_source.py`、`dataloader.py` | AWM 索引、prepared 记录加载与 Miles data source |
| `awm_rl/domain_config.json` | 域描述与世界模型 system prompt 变体 |
| `awm_rl/real_environment.py` | 仅在 `AGENTIC_RL_USE_WORLD_MODEL=0` 时使用的最小 MCP JSON-RPC 客户端 |
| `download_awm_data.py` | 下载所需 AWM JSONL |
| `prepare_awm_data.py` | 生成带 scenario 元数据的 `train.jsonl` / `val.jsonl` |
| `prepare_train_subset.py` | 保留工具域少于 `--max-tools` 个工具的 scenario |
| `prepare_tau2_val.py` | 将 TAU-2 `base` split 转换为验证 JSONL |
| `preflight_experiment.py` | 离线数据、工具域、import 与可选 GPU 检查 |
| `run_sim_rl.sh` | 报告配置的唯一启动脚本 |

## 多节点启动

`run_sim_rl.sh` 支持三种方式：调度器注入的 `WORLD_SIZE`/`RANK`、显式 `HOSTFILE`（每行一个 worker IP，不含 master）、
或为 head 节点设置 `MASTER_ADDR`。`MASTER_ADDR` 必须可被其他节点访问，`127.0.0.1` 会被拒绝。

## Miles 钩子与可选参数

启动器通过 `MILES_DATA_SOURCE_PATH`、`CUSTOM_RM_PATH`、`ROLLOUT_FUNCTION_PATH` 与 `EVAL_FUNCTION_PATH` 把本包接入
Miles，这四个变量由发布版 `rl_miles/run_gspo.sh` 消费。多轮 agent 循环还需要 Miles 构建暴露 agentic tool-call
生成 hub 以及自定义 generate/agent 函数路径（`CUSTOM_GENERATE_FUNCTION_PATH`、`CUSTOM_AGENT_FUNCTION_PATH`），
并支持 session server 与 router 参数。当目标 `run_gspo.sh` 未声明这些选项时，启动器会打印提示；
`SIM_RL_AGENTIC_FLAGS=0` 可在不传这些钩子的情况下启动，`SIM_RL_PERF_FLAGS=0` 可去掉 loss 重算与融合相关参数。
序列长度通过已导出的 `SEQ_LEN` 传递，由 `run_gspo.sh` 映射到它自己的序列长度参数。

## 输出

rollout、评测与世界模型中间记录写入 `OUTPUT_ROOT`（默认 `sim_rl/outputs`）；训练 checkpoint 与日志遵循 Miles 默认设置。

## 说明

* 奖励为纯 LLM judge，不执行 AWM 的 SQL 或代码 verifier。
* 世界模型按单个 tool call 仿真，不维护持久 SQLite 状态。
* 工具域为空的 TAU-2 验证记录会走直接回答路径，不等价于真实 TAU-2 工具执行。

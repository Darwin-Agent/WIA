# 仿真 SFT

[English](README.md) | **简体中文** · [首页](../README_zh.md) · [配置参考](../CONFIGURATION_zh.md)

把世界模型轨迹蒸馏到 `Qwen3.5-4B` 学生策略：教师策略给出动作，世界模型预测观测，LLM judge 过滤轨迹，
最后用 ms-swift 在转换后的消息上训练学生。

## 流程

```bash
cd simulation/sim_sft

# 1. 任务文件（与仿真 RL 共用）
python3 ../sim_rl/download_awm_data.py --data-dir ../sim_rl/datasets/awm
python3 ../sim_rl/prepare_awm_data.py --data-dir ../sim_rl/datasets/awm \
    --output-dir ../sim_rl/prepared_awm
python3 ../sim_rl/prepare_train_subset.py --prepared-root ../sim_rl/prepared_awm

# 2. 教师 + 世界模型采样（每任务 5 次尝试）
POLICY_BASE_URL=https://<POLICY_API_HOST>/v1 \
POLICY_API_KEY_FILE=<PATH_TO_POLICY_API_KEY_FILE> \
WORLD_MODEL_BASE_URLS=http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1 \
bash run_sampling.sh

# 3. judge 打分、SFT 转换与长度过滤
python3 score_trajectories.py --judge-base-url https://<POLICY_API_HOST>/v1 \
    --judge-model DeepSeek-V4-Pro
python3 convert_trajectories_to_sft.py --min-judge-score 3
python3 add_sft_token_counts.py --model <PATH_TO_QWEN35_4B_CHECKPOINT> \
    --drop-longest-percent 1

# 4. 学生训练，然后离线评测
MODEL_PATH=<PATH_TO_QWEN35_4B_CHECKPOINT> \
DATASET_PATH=outputs/sim_sft_agent_messages_p99_filtered.jsonl \
SWIFT_ROOT=<PATH_TO_MS_SWIFT> SWIFT_VENV=<PATH_TO_MS_SWIFT_VENV> \
bash train_sim_sft.sh

MODEL_PATH=<PATH_TO_SFT_CHECKPOINT> AWM_DIR=<PATH_TO_AWM_CHECKOUT> \
TAU2_USER_SIM_LLM_BASE_URL=http://<USER_SIM_HOST>:<USER_SIM_PORT>/v1 \
bash run_eval.sh
```

三个启动脚本都通过环境变量配置并支持 `--help`；`train_sim_sft.sh` 还支持 `DRY_RUN=1`，只打印最终命令而不启动训练。

## 报告中的两个变体

| 变体 | 轨迹 | Epoch | 运行方式 |
| --- | --- | --- | --- |
| BFCL-v3 | 9,922 条：judge ≥ 3，并丢弃最长 1%（p99 为 12,811 token） | 2 | 上面的命令 |
| TAU-2 | 32,633 条：初始 11,288 条 + 补充任务文件上采样的 21,345 条 | 1 | 先做下面的补充采样，再 `NUM_TRAIN_EPOCHS=1 bash train_sim_sft.sh` |

补充采样覆盖工具数不少于 30 的任务：

```bash
python3 prepare_train_complement.py        # outputs/train_complement.jsonl
TASK_FILE=outputs/train_complement.jsonl OUTPUT_DIR=outputs/trajectories_complement \
ROUNDS=3 SAMPLER=complement bash run_sampling.sh
python3 score_trajectories.py --input outputs/trajectories_complement/trajectories.jsonl
```

两份轨迹分别转换、过滤，再把两个消息 JSONL 拼接后交给 `DATASET_PATH` 训练一次。

## 文件

| 文件 | 作用 |
| --- | --- |
| `sample_trajectories.py` | 教师采样循环：策略动作、世界模型观测、每次尝试的 JSON 与 `trajectories.jsonl` |
| `sample_complement.py` | 同一循环，但使用补充任务的世界模型提示；包装 `sample_trajectories.py` |
| `world_model_complement_prompt.py` | 补充任务使用的紧凑自然语言 / 工具引用世界模型提示 |
| `prepare_train_complement.py` | `train.jsonl` 中不在 `train_tools_lt30.jsonl` 里的补集 |
| `score_trajectories.py` | 用与仿真 RL 共用的 judge 写入 `judge_score`（0–5） |
| `convert_trajectories_to_sft.py` | 轨迹转换为 Qwen3-Coder 内联 XML 工具格式的 agentic SFT 消息，并做 judge 过滤 |
| `add_sft_token_counts.py` | 用学生 tokenizer 统计 token、输出长度摘要，并可丢弃最长的 N% |
| `run_sampling.sh` | 唯一的采样启动脚本；`SAMPLER=trajectories`（默认）或 `SAMPLER=complement` |
| `train_sim_sft.sh` | 唯一的 ms-swift 启动脚本：8 GPU、ZeRO-3、序列并行 2、有效 batch 128 |
| `run_eval.sh` | 唯一的评测启动脚本：本地 SGLang 服务 + `awm bench` 跑 BFCL-v3 与 TAU-2，20 轮 |

## 采样配置

| 项 | 取值 |
| --- | --- |
| 任务 | AWM 2,310 任务子集（`train_tools_lt30.jsonl`），每任务 5 次尝试 |
| 教师 | `DeepSeek-V4-Pro`，回退 `Qwen3.8-max`，温度 1.0，top-p 0.95 |
| 世界模型 | `WIA-WM-35B-A3B`，温度 0.6，top-p 0.95，响应上限 4,096 |
| Episode | 最多 50 轮，每轮最多 1 个 tool call，prompt 预算 16,384 token |
| Judge 过滤 | 0–5 分制中得分 ≥ 3；评分提示与仿真 RL 共用 |

## 训练配置

| 项 | 取值 |
| --- | --- |
| 学生 | `Qwen3.5-4B`，全参数微调，bfloat16 |
| 硬件 | 8 GPU，序列并行 2（4 个数据并行 rank） |
| Batch | micro batch 1 × 梯度累积 32 × 4 个数据并行 rank = 有效 batch 128 |
| 序列 | 最大长度 16,384，右侧截断，不做 packing |
| 优化 | lr 1e-5、cosine、3% warmup、weight decay 0.1、梯度裁剪 1.0、fused AdamW |
| Epoch | BFCL-v3 变体 2，TAU-2 变体 1 |
| 运行时 | ms-swift HF 后端、DeepSpeed ZeRO-3、flash-attention、梯度检查点 |

除非有效 batch 恰好为 128、`CUDA_VISIBLE_DEVICES` 与 `NPROC_PER_NODE` 一致、且 `NPROC_PER_NODE` 能被序列并行度整除，
否则 `train_sim_sft.sh` 不会启动。训练全程离线：脚本会清除代理变量，并把所有缓存目录固定在 `CACHE_ROOT` 下。

## 评测

`run_eval.sh` 用本地 SGLang 服务（张量并行 8）挂载一个 checkpoint，并通过 `awm bench` 调用官方评测器：

* BFCL-v3，全部测试类别，4,441 个任务，`--max_turns 20`
* TAU-2 `base` split，278 个任务，`--max_turns 20`，user simulator 使用独立部署的 LLM 服务

结果写入 `eval_outputs/eval_<时间戳>/<模型名>/<bench>_direct20/`。`RESUME=1` 时，已存在 `summary.json` 的评测会被跳过。

## 说明

* `score_trajectories.py` 会把 judge 服务地址与模型名写进每条轨迹记录；对外发布采样轨迹前请先删除这些字段。
* token 统计需要学生 tokenizer，请把 `--model`（或 `POLICY_TOKENIZER_PATH`）指向本地 `Qwen3.5-4B` checkpoint。
* 世界模型一次只仿真一个 tool call，不维护持久的环境状态。

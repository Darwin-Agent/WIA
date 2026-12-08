# 仿真实验：仿真 SFT、仿真 RL 与推理前瞻

[English](README.md) | **简体中文** · [首页](../README_zh.md) · [配置参考](CONFIGURATION_zh.md)

本目录是技术报告中仿真实验章节的代码：**仿真 SFT**、**仿真 RL** 与**推理前瞻**。训练好的世界模型
（`WIA-WM-35B-A3B`）被当作合成环境使用，产生的轨迹分别用于微调学生策略、提供 rollout 奖励，或在推理时指导动作选择。

本目录只发布源码，**不包含权重、数据集、评测框架、运行中的服务与凭据**。所有私有服务地址、凭据位置、
checkpoint 路径与数据路径都是全局变量，默认值为不可路由的占位符，运行前必须通过同名环境变量（或命令行参数）覆盖。
完整变量列表见[配置参考](CONFIGURATION_zh.md)。

## 目录

| 目录 | 实验 | 入口 |
| --- | --- | --- |
| [`sim_sft/`](sim_sft/README_zh.md) | 仿真 SFT：教师采样、judge 过滤、格式转换、学生训练、离线评测 | `sim_sft/run_sampling.sh`、`sim_sft/train_sim_sft.sh`、`sim_sft/run_eval.sh` |
| [`sim_rl/`](sim_rl/README_zh.md) | 仿真 RL：AWM agent 循环、世界模型仿真、judge 奖励、Miles/GSPO 启动器 | `sim_rl/run_sim_rl.sh` |
| [`inference_lookahead/`](inference_lookahead/README_zh.md) | TerminalBench-2、AndroidWorld、BrowseComp-Plus、WebArena 上的推理前瞻 | `inference_lookahead/run_*.sh` |

## 报告中的设置

| 实验 | 策略 | 世界模型 | 数据 | 关键配置 |
| --- | --- | --- | --- | --- |
| 仿真 SFT | 教师 `DeepSeek-V4-Pro`（回退 `Qwen3.8-max`）；学生 `Qwen3.5-4B` | `WIA-WM-35B-A3B`，温度 0.6，top-p 0.95，响应上限 4,096 | AWM 2,310 任务子集（每任务工具数少于 30） | BFCL-v3 变体：judge ≥ 3、丢弃最长 1%、9,922 条轨迹、2 epoch；TAU-2 变体：11,288 条初始轨迹 + 21,345 条补充轨迹、1 epoch；8 GPU、长度 16,384、lr 1e-5、cosine、3% warmup、weight decay 0.1、grad clip 1.0 |
| 仿真 RL | `Qwen3.5-4B` | `WIA-WM-35B-A3B`，温度 0.6，top-p 0.95 | 同一 2,310 任务 AWM 子集 | 8 节点、32 actor + 32 rollout GPU、TP2/PP1/CP4、64 prompt × 8 采样 = batch 512、20 轮、lr 1e-6、GSPO clip 3.5e-4、奖励 0.8 judge + 0.2 format |
| 推理前瞻 | 冻结的 `DeepSeek-V4-Pro`，每步 3 个候选动作，温度 1.0，top-p 0.95 | `WIA-WM-35B-A3B`，温度 0.6，top-p 0.95 | TerminalBench-2（89 任务、50 轮）、AndroidWorld（116、20）、BrowseComp-Plus（830、30）、WebArena（409、30） | selector 每步选择一个候选，只有被选中的动作会在真实环境中执行 |

仿真 SFT 与仿真 RL 的离线评测使用 direct 20 轮协议：BFCL-v3 共 4,441 个任务，TAU-2 base split 共 278 个任务，
由官方评测器打分。

## 需要的外部资源

| 资源 | 使用方 | 说明 |
| --- | --- | --- |
| 世界模型服务 | 三个实验 | 提供 `WIA-WM-35B-A3B` 的 OpenAI 兼容接口，可配置多个 base URL |
| 策略 / 教师 / selector 服务 | 三个实验 | 提供 `DeepSeek-V4-Pro` 的 OpenAI 兼容接口 |
| Judge 服务 | 仿真 SFT 过滤、仿真 RL 奖励、TAU-2 user simulator | 提供 `DeepSeek-V4-Flash` 的 OpenAI 兼容接口 |
| AWM 基准数据 | 仿真 SFT 与仿真 RL | `AgentWorldModel-1K` JSONL，由 `sim_rl/download_awm_data.py` 下载 |
| TAU-2 与 BFCL-v3 数据 | 数据准备与离线评测 | 由提供 `awm` CLI 的 AWM 代码库给出 |
| ms-swift 运行时 | 仿真 SFT 训练 | `cpt/ms-swift` 源码与兼容虚拟环境 |
| Miles 运行时 | 仿真 RL | 提供 `run_gspo.sh` 的 `rl_miles` 代码库 |
| 沙箱运行时 | 推理前瞻 | 提供 TerminalBench-2、AndroidWorld、WebArena episode 的 Master/Worker HTTP API |
| BrowseComp-Plus 语料与检索服务 | 推理前瞻 | 官方文档语料上的 search 与 content 服务 |

## 流程

```text
AWM 任务 ──► sim_rl/prepare_*  ──► 2,310 任务子集 + TAU-2 验证集
                                        │
                    ┌───────────────────┴────────────────────┐
                    ▼                                        ▼
      sim_sft/run_sampling.sh                     sim_rl/run_sim_rl.sh
      教师 + 世界模型轨迹                          Miles/GSPO + 世界模型 rollout
                    │                                        │
      score_trajectories.py（judge ≥ 3）                     │
      convert_trajectories_to_sft.py                         │
      add_sft_token_counts.py --drop-longest-percent 1       │
                    │                                        │
      sim_sft/train_sim_sft.sh ──► sim_sft/run_eval.sh ◄──────┘
                                        │
                         BFCL-v3 + TAU-2（20 轮）

inference_lookahead/run_*.sh ──► 候选动作 ──► 世界模型 ──► selector ──► 真实环境
```

## 隐私说明

* 不包含任何主机名、IP、内网服务地址、API key、key 文件、集群节点名或私有绝对路径。诸如
  `http://<JUDGE_HOST>:<JUDGE_PORT>/v1`、`<PATH_TO_POLICY_API_KEY_FILE>` 的占位符必须由使用者替换。
* 凭据优先从环境变量读取（`POLICY_API_KEY`、`WM_JUDGE_API_KEY` 等）；可选的 key 文件机制为每行一个 key，
  按 1 起始的下标选择。
* 注释与文档字符串已改写为描述本发布目录的结构，不再引用原始项目树。

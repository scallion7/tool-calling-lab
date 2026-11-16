# 小模型工具调用训练与评测

面向大模型、NLP 和 Agent 算法工程师岗位的项目规划草案。通过可执行工具环境、训练数据选择、参数高效微调和受控评测，展示从问题分析到模型改进的完整过程。

核心问题：**在相同训练 token 预算下，根据开发集错误分布选择训练样本，能否比随机选择提高工具调用任务成功率，并保持未见工具上的表现？**

例如，用户要求查询物流，模型需要识别缺失的订单号、选择正确工具、生成参数，并根据工具返回决定下一步。评测同时检查调用和最终任务状态。

## 当前状态

- 阶段：已实现确定性沙箱、按组划分的数据、轨迹评测、静态选样和单卡 LoRA 运行入口；模型结果以实验记录为准。
- 服务器：3 × RTX 3090 24GB；首版只用空闲 GPU 0，启动前检查占用。总额度 12 GPU 小时，单次最多 2 小时，外部费用 0。
- 首个候选为 Qwen2.5-1.5B-Instruct，固定 revision；BF16 LoRA 配置须经小批次试跑验证。来源与限制见下文。
- GitHub 私有仓库：[scallion7/tool-calling-lab](https://github.com/scallion7/tool-calling-lab)。规划文档纳入 Git 版本管理，服务器接续按下方说明进行。

## 阅读顺序

1. [项目方案](docs/PROJECT_PLAN.md)：任务范围、个人贡献、对照实验与阶段验收。
2. [服务器接续与 GitHub 同步](docs/SERVER_HANDOFF.md)：接续步骤、资源探测、双端工作方式。
3. [实验记录模板](docs/EXPERIMENT_LOG.md)：每次运行需要保留的版本、配置、资源和结论。

## 最终展示内容

| 能力 | 对应证据 |
|---|---|
| 问题建模 | 工具 schema、任务定义、确定性的成功判定 |
| 数据工程 | 候选训练池、审核记录、去重与分组划分清单 |
| 模型训练 | 可复现的微调配置、训练记录、模型版本 |
| 算法分析 | 等预算基线、选样策略消融、失败类型和泛化结果 |
| 工程交付 | 可重置沙箱、一条命令运行的小规模评测、简短演示 |

基础模型和训练框架的能力须注明来源。项目贡献以实际完成的代码、实验和分析为准；训练后的提升幅度由实测填写。

## 快速运行

使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 建立独立环境：

```bash
uv sync --locked
uv run --locked pytest
uv run --locked tool-lab inspect
uv run --locked tool-lab build-data
```

完整数据只生成在 `~/artifacts/tool-calling-lab/data/synthetic-v1`；仓库的 [数据清单](data/manifests/synthetic.json) 记录版本、划分和校验值。默认生成 432 train / 72 dev / 72 test / 96 unseen_test。自动验证不代替人工审核；已知工具测试隔离请求字段组合，未见工具还隔离工具 schema 与实现数据。数据生成不会覆盖不同内容的已冻结文件。

训练环境和真实运行命令见 [服务器接续](docs/SERVER_HANDOFF.md#当前服务器运行入口)。原始轨迹、训练日志和适配器不进入 Git；小型结果见 [实验记录](docs/EXPERIMENT_LOG.md)。

## 输出协议与限制

每次输出一个 JSON 动作：`call`、`clarify` 或 `answer`，最多 4 步。工具返回真实执行结果；终止答案按请求字段检查，要求成功调用证据。缺参和无需工具任务不允许多余调用。工具目前只读，任务时钟固定，尚无写操作状态变更评测。推理使用原始 chat template、贪心解码且无 JSON 约束，所有方法一致。

样本以完整参考轨迹选取；所有 teacher prefix 都计入非 padding 输入 token，只有 assistant completion 参与 loss，分别记录两种 token 数。不 packing、不截断，1% 预算容差不足即拒绝运行。E2 使用固定 E0 开发集错误类型权重和同一 E0 对候选池的错误分层，E3 额外鼓励模板簇多样性。数据生成和池诊断成本另计。

模型来自 [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)（Apache-2.0）；训练依赖 PyTorch、Transformers 和 PEFT，上游能力不作为本项目原创贡献。当前自动合成数据、单种子开发集实验只用于探索，正式结论需人工核验、预定测试和多种子比较。首版适配器可保存并重新加载，但不支持中途恢复训练。

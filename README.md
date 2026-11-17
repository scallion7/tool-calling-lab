# 小模型工具调用训练与评测

面向大模型、NLP 和 Agent 算法工程师岗位的项目规划草案。通过可执行工具环境、训练数据选择、参数高效微调和受控评测，展示从问题分析到模型改进的完整过程。

核心问题：**在相同训练 token 预算下，根据开发集错误分布选择训练样本，能否比随机选择提高工具调用任务成功率，并保持未见工具上的表现？**

例如，用户要求查询物流，模型需要识别缺失的订单号、选择正确工具、生成参数，并根据工具返回决定下一步。评测同时检查调用和最终任务状态。

## 当前状态

- 阶段：单卡原型、三种子 E0/E1/E2/E3 探索及新任务协议活动均已完成；157 项测试通过，全部 9 组历史训练保存重载成功。数据人工审核尚未完成。
- 实验时核验 3 × RTX 3090 24GB，本轮绑定一张空闲卡的 UUID。2026-11-17 收尾时仅两卡可见、原训练卡不可见，当前状态见环境记录与服务器接续。总额度 12 GPU 小时，单次最多 2 小时，外部费用 0。
- 使用固定 revision 的 Qwen2.5-1.5B-Instruct；BF16 LoRA 已经前反向、保存重载试跑及本轮训练验证，最长实测 teacher prefix 为 598 token。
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

历史 E0/E1/E2/E3 活动统一采用 legacy 协议，每次输出一个 JSON 动作：`call`、`clarify` 或 `answer`，最多 4 步。工具返回真实执行结果；终止答案按请求字段检查，要求成功调用证据。缺参和无需工具任务不允许多余调用。工具目前只读，任务时钟固定，尚无写操作状态变更评测。历史活动的 chat template 与无约束贪心解码一致；新增 P1 活动比较三种提示词/工具协议，均使用相同动作数、上下文及生成长度上限，具体差异见下文。

样本以完整参考轨迹选取；所有 teacher prefix 都计入非 padding 输入 token，只有 assistant completion 参与 loss，分别记录两种 token 数。不 packing、不截断，1% 预算容差不足即拒绝运行。E2 使用固定 E0 开发集错误类型权重和同一 E0 对候选池的错误分层，E3 额外鼓励模板簇多样性。数据生成和池诊断成本另计。

模型来自 [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)（Apache-2.0）；训练依赖 PyTorch、Transformers 和 PEFT，上游能力不作为本项目原创贡献。当前使用自动合成数据、三个训练种子和预定冻结测试，仍只用于模拟环境探索。每方法只固定一次选样；正式结论仍需人工核验及更丰富任务。首版适配器可保存并重新加载，但不支持中途恢复训练。

## 本轮结果与下一步

唯一数值报告为 [reports/experiments.json](reports/experiments.json)，含逐种子结果、输入/loss token、资源用量、训练种子标准差和配对模板簇 bootstrap 区间。原始产物通过 [runs.json](artifacts/manifests/runs.json) 索引，过程说明见 [实验记录](docs/EXPERIMENT_LOG.md)。

本轮未支持“错误分层优于随机”：随机与错误分层加多样性在已知工具测试上相同，单纯错误分层较低。此结论仅描述当前固定选样、模型和合成任务；未见工具只有两个同类查表 schema，不代表复杂真实工具泛化。E0 与 SFT 的大幅差异也包含本项目 JSON 协议适配，不能写成基础模型通用工具能力提升。

后续优先人工审核任务和业务状态、补充更强提示词/原生工具协议基线、扩大未见工具类型，并测试不同选样种子。当前测试已参与本轮报告，后续若据此改进，需要新的独立测试任务。中途训练恢复、独立工具选择/参数/错误恢复指标和 BFCL 尚未完成。

接续开发已完成新的独立任务组（24 dev／72 test）、有序调用约束、失败细分和三种原始模型协议的 15 次预定评测。活动规格见 [protocol_campaign.json](configs/protocol_campaign.json)，运行入口见 [服务器接续](docs/SERVER_HANDOFF.md#新任务上的协议基线)。`native` 按 [Qwen2.5 官方工具协议](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html) 使用原生工具模板，终止答案仍为项目 JSON；不将它称为无约束原生端到端能力。GPU 1 按 UUID 绑定，沿用累计账本。唯一数值报告的 protocol_comparison、runs 和 failure_analysis 分别记录比较、用量与失败案例引用。

新测试上 legacy／explicit_json／native 原始模型成功数为 10／10／26（各 72 题）；native 相对明确 JSON 的差值区间较宽并覆盖零，不能声称稳定优势。提示词、模板和调用表示共同变化，不能把差异归因于单一语法。已有 E1/E2/E3 三种子平均成功率均为 75.46%，仍不支持选样策略优于随机。新集合仍是同域自动任务；其中六道偶数计数题答案恒为 3，不支持一般计数能力结论。人工审核、不同工具类型和额外选样种子仍待完成；本轮新测试也已进入结果分析，未来据此优化需另建独立测试。

P1 是“每轮单调用＋JSON 终止”的受限原生基线：native 的 35 次 test 格式失败中，22 次是同轮生成多个工具调用，违反本轮合同，但不等于违反 Qwen 一般原生工具语法。此处格式失败率不能直接解释为模型原生工具语法错误率。

后续R2实现与预定计划已加入：第三代24 dev／48 test／24 unseen_test、新增三类未见工具、native_multi同轮多调用、独立选样种子及40条待人工审核引用。执行与复用入口见[服务器接续](docs/SERVER_HANDOFF.md#r2-当前入口)，研究问题和45项预定比较见[项目计划](docs/PROJECT_PLAN.md#r2协议放宽与选样随机性)。实际完成数以reports/experiments.json的research_comparison为准；当前代码与数据准备不等同于GPU实验完成。

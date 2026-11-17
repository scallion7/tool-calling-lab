# 小模型工具调用训练与评测

在可执行工具沙箱中研究：**相同训练输入 token 预算下，按开发集错误分层选样，能否比随机选样提高任务执行成功率？**

项目实现了数据划分、严格输出协议、工具执行评测、LoRA 训练、累计资源账本及可追溯的结果分析。模型来自 [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)（Apache-2.0），固定 revision 见 [model.json](configs/model.json)；上游模型和框架能力不作为项目原创贡献。

## 当前状态

- 已完成首轮、P1 协议比较、R2 多种子任务扩展及 R3 新数据选样对照与受控恢复评测。累计 153 次运行均完成；R3 为 6 次新训练、44 次评测，复用 3 个历史适配器。
- 324 项 CPU 测试通过；21 个正式训练适配器均在训练时通过保存重载校验。R3 的 1,320 条评测轨迹及 62,443 个生成 token IDs 已核验，与原记录一致。
- R3 使用 GPU 1，现已结束。累计 2.96143 / 12 GPU 小时，余 9.03857 小时；本轮新增 0.78642 小时，外部费用 0。
- R3 完成后的独立审计为 `WARN`，未发现未解决的完整性缺陷；审核队列追加 R4 引用后共170条待人工审核。当前结论与证据只维护在 [EXPERIMENT_AUDIT.json](EXPERIMENT_AUDIT.json)；同模型家族审查为 provisional，机器核验不代替人审。
- R4 正在验证随机正常轨迹与随机重试轨迹的训练对照；新数据496题，预定6次训练、33次评测。当前完成数以规范报告的 `retry_comparison` 为准。
- 私有仓库 [scallion7/tool-calling-lab](https://github.com/scallion7/tool-calling-lab)，按用户要求直接更新 `main`。

## 研究结果

完整数值仅维护在 [reports/experiments.json](reports/experiments.json)，包括逐种子成绩、配对任务簇区间、训练预算、恢复分母及失败案例引用。原始产物由 [runs.json](artifacts/manifests/runs.json) 索引，过程与限制见 [实验记录](docs/EXPERIMENT_LOG.md)。

R3 使用另行冻结的 24 dev／48 test／24 unseen_test 及 12 对 clean/fault 恢复任务。三组固定选样种子42、训练种子42/43/44，均约20万训练输入 token；两新增组用新池样本替换一半输入预算。

| R3 方法 | test 平均成功率 | unseen_test 平均成功率 |
|---|---:|---:|
| 原始数据随机选样 original | 15.97% | 48.61% |
| 新池随机选样 random_added | 31.94% | 54.17% |
| 新池定向选样 targeted_added | 31.94% | 52.78% |

预定主比较 targeted−random 为 **0 个百分点，条件任务簇区间 [−8.33,+8.33]**，三个训练种子差值均为零，未达到收益判据。同分并非逐任务相同：定向组的算术与依赖收益被字段输出失分抵消。辅助比较 random−original 为 **+15.97 个百分点，[+4.17,+30.56]**，支持这些固定模型、选样和合成任务上的新数据内容改善；不能据此归因于定向选样。

九个适配器的 **108 个故障任务全部实际注入，观察到重试 0/108，成功恢复 0/108**；收到明确可重试错误后均直接结束。恢复集合整体成功率来自 clean 题，不代表故障恢复。原始 legacy 模型未触发注入，暴露条件恢复率为不可估计；native 为0/4。R3训练池没有恢复轨迹，不能据此声称已验证恢复训练方法。

R2 在另行冻结的 24 dev／48 test／24 unseen_test 上完成预定比较。固定训练种子42，改变选样种子42/73/101，随机（E1）、错误分层（E2）、分层加多样性（E3）的已知任务平均成功率分别为 **29.17%、25.69%、30.56%**；未见工具分别为 **80.56%、83.33%、76.39%**。结果不支持错误分层具有整体优势；多样性相对 E2 改善已知任务，但在未见工具上较低。三个选样种子仍不足以说明普遍稳健性。

原始模型在 R2 test 上 legacy／native／native_multi 成功数为 **2／10／9（各48题）**，unseen_test 为 **0／15／16（各24题）**。native_multi 相对 native 的 test 差值区间覆盖零，未见工具仅多成功一题，且该集合没有实际多调用；不能宣称放宽协议带来稳定的多工具能力提升。已知任务包含计算、决策和依赖查询，未见工具任务均只需一次调用，两类分数不能直接比较难度。

首轮与 P1 同样未支持错误分层优于随机；P1 三方法平均成绩相同不代表逐任务/种子等价。包括 R3 在内的现有测试均已用于结果分析，后续据此改进必须另冻独立测试。

## 设计与解释边界

训练匹配约20万非 padding 输入 token、容差1%；assistant completion 的 loss token、优化步数和耗时另记，不能称为完全等计算量。R3 original/random/targeted 的 loss token 为7859/8411/8536，优化步为107/102/100；只固定一次选样。E2 使用原始模型开发集错误权重与候选池错误分层，E3 额外鼓励任务组多样性。R2 分别改变选样种子和训练种子，共用一个交点，是两个单因素比较，不是完整交叉设计。任务簇 bootstrap 条件于已有模型与子集，不涵盖全部随机性，也不作多重显著性宣称。

历史训练统一使用 legacy JSON 动作；native 使用固定 [Qwen 工具模板](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html)，native_multi 接纳同轮多个调用。所有协议最多4个动作（含最终回答）、每轮最多160个生成 token；终止仍用项目 JSON。同轮工具在沙箱内按确定性顺序执行，依赖任务要求跨生成轮观察返回，不代表实际并行性能。提示词、模板与调用表示共同变化，不将跨协议差异解释为纯训练收益或单一语法作用。

评测仅为自动合成、只读工具的模拟探索。R2 新增筛选、聚合、单位换算三类工具，每类仅两组；“未见”只针对本项目训练和开发数据。结果分析发现 inventory_count 题要求只输出 count，却同时给出 product_ids 排序提示，存在输出合同干扰；已列入人工审核事项，保留冻结数据和原分母。P1 的 count_even 组答案恒定问题也保留在记录中。没有真实业务效果、官方 BFCL 分数或广泛泛化结论。

R3 的未见工具 schema 曾在 R2 测试中曝光，只是未进入当前训练与开发数据。受控恢复只有3组、12对、一次明确提示的只读错误。工具名召回、参数匹配、恢复率和额外调用均记录分母；零分母不能当作0%，必要重试不能按历史额外调用计数解释成浪费。训练中途恢复和业务写操作评测仍未实现。

## 复现与查看

```bash
uv sync --locked --extra train
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_retry.py --dry-run
```

当前入口执行预定R4活动，已完成项必须通过输入、源码、依赖锁、预算配置、权重及输出校验才会复用。首次执行前按[服务器接续](docs/SERVER_HANDOFF.md#r4-当前入口)检查环境、数据、GPU UUID、预算和干净Git状态。历史R2/R3复用验证发生于各自冻结提交；当前执行源码已变化，不能直接用旧入口复用。查看历史结果可用`tool-lab report`，不要修改旧运行记录绕过检查。

```bash
uv run --locked --extra train python scripts/run_retry.py
uv run --locked --extra train tool-lab review-queue
uv run --locked --extra train tool-lab show-case --run-id R3-targeted_added-train42-test --task-id remediation-test-crossnight_net_minutes-000
```

完整数据、模型缓存、权重和原始日志仅在 `~/artifacts/tool-calling-lab`，不提交 Git；[R3 数据清单](data/manifests/remediation.json)与[人工审核队列](data/review_queue.json)保存版本、校验值和任务引用，不复制完整数据。资源始终沿用同一累计账本，每次启动重新检查 UUID 和占用，不操作其他项目进程。

接续工作优先由真实审核人员处理待审引用，围绕跨轮重试、取得正确工具值后的运算、严格输出合同设计改进，并保留同预算随机选样对照。下一阶段另冻独立测试，具体顺序见[项目方案](docs/PROJECT_PLAN.md)。

## R3 数据与审核工具

新候选训练384题，连同开发、测试和恢复集合共504题，全部参考轨迹通过。规范配置为[remediation_campaign.json](configs/remediation_campaign.json)，50项预定运行全部完成，没有结果驱动的重跑。

新增[数据质量报告](reports/data_quality.json)只记录机器发现；人工队列保持待审。可用`tool-lab audit-data`重建报告、`tool-lab review-queue`核验引用，人工审核人员使用`record-review`具名记录实际结论。旧R2数据和成绩保留，本轮数据修正只发生在任何R3推理之前。受控恢复同时报告故障分配、实际暴露及成对成功差，不能用只统计成功重试的分母掩盖未调用工具的失败。

实际完成数与指标由 reports/experiments.json 的 remediation_comparison 记录。历史入口及预算见[服务器接续](docs/SERVER_HANDOFF.md#r3-历史入口)，实验前冻结的判断条件见[项目计划](docs/PROJECT_PLAN.md#r3新数据内容对照与受控恢复)。

## R4 开发与验证

新实现配对的正常/故障训练数据、同输入预算随机对照、39项冻结运行入口，以及工具返回后的输出错误诊断。两组共用一半R3训练输入；另一半分别取正常轨迹或包含实际错误与跨轮重试的轨迹。整任务随机选样若欠预算超1%，采用统一的token长度单任务补齐，仍保持原±1%容差；最终子集不是纯均匀随机。错误轨迹较长，因此单列独立pair覆盖、loss token和优化步差异，不能称为完全配对的因果对照。

正常测试和恢复测试均另行构造；恢复测试在训练未注入故障的物流/政策工具上检查迁移，仍使用已知工具及一次显式可重试错误。唯一主比较是全部fault分配任务上的retry_random−clean_random；恢复混合分数不代替它。计划与判据见[项目方案](docs/PROJECT_PLAN.md#r4随机正常轨迹与随机重试轨迹对照)，数据版本见[清单](data/manifests/retry.json)。

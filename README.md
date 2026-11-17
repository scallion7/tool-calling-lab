# 小模型工具调用训练与评测

在可执行工具沙箱中研究：**相同训练输入 token 预算下，按开发集错误分层选样，能否比随机选样提高任务执行成功率？**

项目实现了数据划分、严格输出协议、工具执行评测、LoRA 训练、累计资源账本及可追溯的结果分析。模型来自 [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)（Apache-2.0），固定 revision 见 [model.json](configs/model.json)；上游模型和框架能力不作为项目原创贡献。

## 当前状态

- 已完成首轮三训练种子对照、P1 提示词/原生协议比较和 R2 新任务、额外选样种子及同轮多调用实验。累计 103 次运行均完成；R2 为 6 次新训练、39 次评测，复用 9 个历史适配器。
- 228 项 CPU 测试通过；15 个训练适配器均在训练时通过保存重载校验。R2 的 1,368 条评测轨迹已在 CPU 重算，与原记录一致。
- R2 使用 GPU 1，现已结束。累计 2.17501 / 12 GPU 小时，余 9.82499 小时；本轮新增 0.75429 小时，外部费用 0。
- 数据人工审核未完成，118 条审核引用仍为 pending（保留R2的40条，新增R3的78条）。现已补齐R2证据及R3预运行独立审计，结论为 `WARN`（同模型家族、provisional）；警告涉及模拟范围、历史数据问题和待人工审核。R3模型结果需完成后另核验。
- 私有仓库 [scallion7/tool-calling-lab](https://github.com/scallion7/tool-calling-lab)，按用户要求直接更新 `main`。

## 研究结果

完整数值仅维护在 [reports/experiments.json](reports/experiments.json)，包括逐种子成绩、两个随机轴、配对任务簇区间、训练预算、协议 token/延迟及失败案例引用。原始产物由 [runs.json](artifacts/manifests/runs.json) 索引，过程与限制见 [实验记录](docs/EXPERIMENT_LOG.md)。

R2 在另行冻结的 24 dev／48 test／24 unseen_test 上完成预定比较。固定训练种子42，改变选样种子42/73/101，随机（E1）、错误分层（E2）、分层加多样性（E3）的已知任务平均成功率分别为 **29.17%、25.69%、30.56%**；未见工具分别为 **80.56%、83.33%、76.39%**。结果不支持错误分层具有整体优势；多样性相对 E2 改善已知任务，但在未见工具上较低。三个选样种子仍不足以说明普遍稳健性。

原始模型在 R2 test 上 legacy／native／native_multi 成功数为 **2／10／9（各48题）**，unseen_test 为 **0／15／16（各24题）**。native_multi 相对 native 的 test 差值区间覆盖零，未见工具仅多成功一题，且该集合没有实际多调用；不能宣称放宽协议带来稳定的多工具能力提升。已知任务包含计算、决策和依赖查询，未见工具任务均只需一次调用，两类分数不能直接比较难度。

首轮与 P1 同样未支持错误分层优于随机；P1 三方法平均成绩相同不代表逐任务/种子等价。旧测试及 R2 测试均已用于结果分析，后续据此改进必须另冻独立测试，不能把本轮测试重新用作未见验证。

## 设计与解释边界

训练匹配约20万非 padding 输入 token、容差1%；assistant completion 的 loss token、优化步数和耗时另记。E2 使用原始模型开发集错误权重与候选池错误分层，E3 额外鼓励任务组多样性。R2 分别改变选样种子和训练种子，共用一个交点，是两个单因素比较，不是完整交叉设计。任务簇 bootstrap 条件于已有模型与子集，不涵盖全部随机性，也不作多重显著性宣称。

历史训练统一使用 legacy JSON 动作；native 使用固定 [Qwen 工具模板](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html)，native_multi 接纳同轮多个调用。所有协议最多4个动作（含最终回答）、每轮最多160个生成 token；终止仍用项目 JSON。同轮工具在沙箱内按确定性顺序执行，依赖任务要求跨生成轮观察返回，不代表实际并行性能。提示词、模板与调用表示共同变化，不将跨协议差异解释为纯训练收益或单一语法作用。

评测仅为自动合成、只读工具的模拟探索。R2 新增筛选、聚合、单位换算三类工具，每类仅两组；“未见”只针对本项目训练和开发数据。结果分析发现 inventory_count 题要求只输出 count，却同时给出 product_ids 排序提示，存在输出合同干扰；已列入人工审核事项，保留冻结数据和原分母。P1 的 count_even 组答案恒定问题也保留在记录中。没有真实业务效果、官方 BFCL 分数或广泛泛化结论。

工具名召回、正确工具条件下参数匹配、错误后的观察性恢复率和不必要调用率均记录明确分母；零分母不能当作0%。R3已实现一次有提示的受控重试基准；训练中途恢复和业务写操作评测仍未实现。

## 复现与查看

```bash
uv sync --locked --extra train
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_remediation.py --dry-run
```

当前入口执行预定R3活动，已完成项必须通过输入、源码、权重及输出校验才会复用。首次执行前按[服务器接续](docs/SERVER_HANDOFF.md#r3-当前入口)检查环境、数据、GPU UUID、预算和干净Git状态。历史R2的45项复用验证发生于其原冻结提交；当前执行源码已变化，不能直接用旧R2脚本复用。查看历史结果可用`tool-lab report`，不要修改旧运行记录绕过检查。

```bash
uv run --locked --extra train python scripts/run_remediation.py
uv run --locked --extra train tool-lab review-task --task-id research-dev-compose:order_product_price_difference-000
uv run --locked --extra train tool-lab show-case --run-id R2-E2-select73-train42-unseen_test --task-id research-unseen_test-filter:inventory_count-002
```

完整数据、模型缓存、权重和原始日志仅在 `~/artifacts/tool-calling-lab`，不提交 Git；[数据清单](data/manifests/research.json)与[人工审核队列](data/review_queue.json)保存版本、校验值和任务引用，不复制完整数据。资源始终沿用同一累计账本，每次启动重新检查 UUID 和占用，不操作其他项目进程。

接续工作优先完成人工审核与独立审计，再针对算术/决策、输出字段和跨工具依赖瓶颈设计训练数据，并设置同预算随机新增数据对照；具体计划见[项目方案](docs/PROJECT_PLAN.md)。

## R3 开发进度

R3代码与数据已准备：新候选训练384题、dev24/test48/unseen24、恢复12对共24题，504条参考轨迹通过。规范配置为[remediation_campaign.json](configs/remediation_campaign.json)，预定6次新训练、44次评测，共50项。原数据控制组复用三个E1适配器，两新增组分别随机或按已知瓶颈加权选取同一新池；总训练输入预算相同，其中一半来自旧池。

新增[数据质量报告](reports/data_quality.json)只记录机器发现；人工队列保持待审。可用`tool-lab audit-data`重建报告、`tool-lab review-queue`核验引用，人工审核人员使用`record-review`具名记录实际结论。旧R2数据和成绩保留，本轮数据修正只发生在任何R3推理之前。受控恢复同时报告故障分配、实际暴露及成对成功差，不能用只统计成功重试的分母掩盖未调用工具的失败。

当前GPU运行尚未开始；实际完成数由reports/experiments.json的remediation_comparison记录。运行入口及预算见[服务器接续](docs/SERVER_HANDOFF.md#r3-当前入口)，研究判断条件见[项目计划](docs/PROJECT_PLAN.md#r3新数据内容对照与受控恢复)。

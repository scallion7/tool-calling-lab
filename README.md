# 小模型工具调用训练与可靠性评测平台

围绕小模型工具调用的协议适配、错误恢复和能力退化，建立**可执行评测 → 受控训练/提示词对照 → 原始轨迹追溯 → 交互演示**的完整流程。数据选样是其中一条已验证的研究问题：现有结果尚未支持错误分层优于随机。

项目实现了数据划分、严格输出协议、工具执行评测、LoRA训练、累计资源账本及可追溯结果分析。模型来自[Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)（Apache-2.0），固定revision见[model.json](configs/model.json)；上游模型和框架能力不作为项目原创贡献。

## 先运行一个演示

新机器可创建单独的CPU环境，无需GPU、权重或原服务器数据；不会替换已有训练环境：

```bash
UV_PROJECT_ENVIRONMENT=.venv-cpu uv sync --locked --no-default-groups --group dev
UV_PROJECT_ENVIRONMENT=.venv-cpu uv run --no-sync tool-lab smoke
UV_PROJECT_ENVIRONMENT=.venv-cpu uv run --no-sync tool-lab serve-demo
```

打开本机`http://127.0.0.1:8765`。CPU模式展示预设参考动作与失败反例，不代表模型成绩。有历史artifact时，可切换“历史真实模型”对比同一道任务的基线和重试模型，查看真实错误、工具返回、token、耗时与原始输出。网页只读，不会启动模型或改写实验。

现有服务器环境直接使用`uv run --frozen --offline tool-lab serve-demo`。远程访问可通过SSH本地端口转发，不开放公网服务；命令与现场GPU入口见[服务器交接](docs/SERVER_HANDOFF.md#演示与外部评测交付入口)。

## 技术贡献与展示顺序

| 模块 | 实现的工程问题 | 入口 |
|---|---|---|
| 工具执行与严格评分 | 隔离任务状态、限制动作预算、区分真实执行与猜中答案、注入一次临时故障 | [sandbox.py](src/tool_calling_lab/sandbox.py)、[evaluation.py](src/tool_calling_lab/evaluation.py) |
| 协议与训练 | 原生调用协议适配、跨轮观察、LoRA completion loss mask、输入token预算与多种子对照 | [protocol.py](src/tool_calling_lab/protocol.py)、[worker.py](src/tool_calling_lab/worker.py) |
| 可追溯运行 | 单GPU互斥、累计费用/时长上限、冻结输入与输出校验、失败中止及严格复用 | [runtime.py](src/tool_calling_lab/runtime.py)、[campaign_runner.py](src/tool_calling_lab/campaign_runner.py) |
| 结果解释 | 保留全部故障分配、区分实际暴露、按任务组估计区间、观察工具返回后的失败 | [retry_analysis.py](src/tool_calling_lab/retry_analysis.py)、[post_tool_diagnostics.py](src/tool_calling_lab/post_tool_diagnostics.py) |
| 可交付验证 | 交互轨迹、离线CPU检查、独立wheel安装、公开外部数据静态评分 | [demo.py](src/tool_calling_lab/demo.py)、[external.py](src/tool_calling_lab/external.py) |

五分钟展示顺序：先演示“省略必要重试”的参考反例，再查看历史同题恢复对照；随后展示“重试后仍算错”案例和正常任务退化，最后沿运行ID追溯配置与原始证据。案例按展示目的选择，完整结论以下方全量对照为准。简历可描述为“实现小模型工具调用训练与可靠性评测平台，覆盖协议适配、受控故障、LoRA对照、轨迹重放和资源审计”；不将上游模型、自动参考轨迹通过或尚未运行的比较包装为模型提升。

## 当前状态

- 首轮至R5、外部静态调用及现场入口验证均已完成，累计250次运行均正常结束。本轮新增48项R5、8项外部评测、2项现场验证，0次训练；运行完成不等于任务全部答对。
- 27个正式训练适配器均在训练时通过保存重载校验。本轮原始输出、token、工具轨迹和评分已逐项核对，1,081个索引文件校验通过，原849个历史产物不变。
- 本轮在空闲后的GPU 1完成，现已结束。新增 **0.92542 GPU小时**，累计 **4.52383 / 12小时**，余 **7.47617小时**；外部费用0。
- 最新审查维护在唯一[EXPERIMENT_AUDIT.json](EXPERIMENT_AUDIT.json)；R4完成审计及本轮推理前审查分别保留于Git提交`7dd2ca1`和`48f4623`。该审查为 same-family/provisional，反映模型验证完成时的证据。当前项目采用自动数据校验，无人工审核环节。审计引用的旧队列可通过 `git show a0ae862:data/review_queue.json` 追溯。
- R5实际运行 **48/48**：显式重试提示未满足预定收益判据。原始模型native两提示词的故障成功均0/24，正常成功从8/48降至5/48；完整结果与限制见下文。
- 交互演示、独立安装、40题外部评分和现场模型入口均已验证。8项外部静态匹配为32–34/40；两个现场夹具分别展示真实失败与成功，不作为新的独立测试。
- 私有仓库 [scallion7/tool-calling-lab](https://github.com/scallion7/tool-calling-lab)，开发位于 `main`。用户随后要求使用服务器GPU和本地模型验证；为满足运行来源校验，验证阶段建立本地Git提交，继续不推送GitHub。执行安排见[服务器交接](docs/SERVER_HANDOFF.md#模型验证完成交接)。

## 研究结果

完整数值仅维护在 [reports/experiments.json](reports/experiments.json)，包括逐种子成绩、配对任务簇区间、训练预算、恢复分母及失败案例引用。原始产物由 [runs.json](artifacts/manifests/runs.json) 索引，过程与限制见 [实验记录](docs/EXPERIMENT_LOG.md)。

R4在新冻结的正常测试32题、恢复测试24对任务上完成三种子比较。训练时，两个新组共用一半R3训练输入，另一半分别学习配对业务内容的正常轨迹或故障重试轨迹；总输入预算约20万token。

| R4比较方法 | 正常测试平均成功率 | 全部故障分配任务成功率 |
|---|---:|---:|
| R3历史参照 r3_random | 29.17% | 0/72（0%） |
| 正常轨迹 clean_random | 14.58% | 0/72（0%） |
| 重试轨迹 retry_random | 17.71% | 34/72（47.22%） |

预定主比较retry−clean为 **+47.22个百分点，条件任务组区间[+15.28,+79.17]**；三种子故障成功数为10/24、12/24、12/24，均优于对照。正常测试相对clean组平均高3.125个百分点，满足预定退化上限，本轮判据成立。恢复测试在训练未注入故障的物流/政策工具上进行，但工具schema及错误提示格式均已知。

重试组72个故障分配中实际暴露60次，60次均观察到跨轮重试，最终成功34次；**34/60是暴露条件恢复率，主结果仍是34/72**。正常对照与历史参照同样各暴露60次，均未重试。零暴露的原始legacy模型仍标为不可估计。

正常任务仍明显退化：重试组17.71%低于历史参照29.17%，不能宣称整体能力提高。正常测试取得全部所需工具信息后仍有大量计算、字段和格式错误。R4只支持本次训练配置改善有明确提示的一次错误恢复；固定选样、不同内容覆盖与监督步数、模拟任务数量限制了结论。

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

首轮与P1同样未支持错误分层优于随机；P1三方法平均成绩相同不代表逐任务/种子等价。包括R5与本轮外部子集在内的现有测试均已用于结果分析，后续据此改进必须另冻独立测试。

## 设计与解释边界

训练匹配约20万非 padding 输入 token、容差1%；assistant completion 的 loss token、优化步数和耗时另记，不能称为完全等计算量。R3 original/random/targeted 的 loss token 为7859/8411/8536，优化步为107/102/100；只固定一次选样。E2 使用原始模型开发集错误权重与候选池错误分层，E3 额外鼓励任务组多样性。R2 分别改变选样种子和训练种子，共用一个交点，是两个单因素比较，不是完整交叉设计。任务簇 bootstrap 条件于已有模型与子集，不涵盖全部随机性，也不作多重显著性宣称。

历史训练统一使用 legacy JSON 动作；native 使用固定 [Qwen 工具模板](https://qwen.readthedocs.io/en/v2.5/framework/function_call.html)，native_multi 接纳同轮多个调用。所有协议最多4个动作（含最终回答）、每轮最多160个生成 token；终止仍用项目 JSON。同轮工具在沙箱内按确定性顺序执行，依赖任务要求跨生成轮观察返回，不代表实际并行性能。提示词、模板与调用表示共同变化，不将跨协议差异解释为纯训练收益或单一语法作用。

评测仅为自动合成、只读工具的模拟探索。R2 新增筛选、聚合、单位换算三类工具，每类仅两组；“未见”只针对本项目训练和开发数据。结果分析发现 inventory_count 题要求只输出 count，却同时给出 product_ids 排序提示，存在输出合同干扰；自动质量报告标记了这四道题，保留冻结数据和原分母。P1 的 count_even 组答案恒定问题也保留在记录中。没有真实业务效果、官方 BFCL 分数或广泛泛化结论。

R3 的未见工具 schema 曾在 R2 测试中曝光，只是未进入当前训练与开发数据。受控恢复只有3组、12对、一次明确提示的只读错误。工具名召回、参数匹配、恢复率和额外调用均记录分母；零分母不能当作0%，必要重试不能按历史额外调用计数解释成浪费。训练现支持在优化步边界恢复，业务写操作尚未纳入评测。

## 复现与查看

```bash
uv sync --locked --extra train
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_prompt.py --dry-run
```

R5的48次评测已完成，在执行提交 `48f4623` 可核验来源后复用原记录；准备与完成状态见[服务器接续](docs/SERVER_HANDOFF.md#模型验证完成交接)。新运行仍要求输入冻结、空闲GPU的UUID与预算核对、干净Git工作区；完成项须通过来源和输出校验才可复用。历史R2至R5复用验证发生于各自冻结提交；当前执行源码已变化，不能直接用旧入口复用。查看历史结果可用`tool-lab report`，不要修改旧运行记录绕过检查。

```bash
uv run --locked --extra train tool-lab check-prompt-inputs
uv run --locked --extra train tool-lab audit-data
uv run --locked --extra train tool-lab show-case --run-id R3-targeted_added-train42-test --task-id remediation-test-crossnight_net_minutes-000
```

完整数据、模型缓存、权重和原始日志仅在 `~/artifacts/tool-calling-lab`，不提交 Git；[R3 数据清单](data/manifests/remediation.json)记录数据版本与校验值，不复制完整数据。资源始终沿用同一累计账本，每次启动重新检查 UUID 和占用，不操作其他项目进程。

## R6 运算与严格输出

新的独立测试集包含48道正常任务和32对正常/故障任务。两个约20万输入token的训练组分别追加随机内容或算术与字段内容，并与R3、R4已有适配器在同题上比较。查看 `reports/experiments.json` 的 `reliability_comparison` 可区分已完成运行和预定矩阵。训练断点及活动命令见[服务器接续](docs/SERVER_HANDOFF.md#r6-本地复现与接续)，预定判据见[项目方案](docs/PROJECT_PLAN.md#r6-运算字段与故障恢复的训练对照)。

## R3 数据与自动校验

新候选训练384题，连同开发、测试和恢复集合共504题，全部参考轨迹通过。规范配置为[remediation_campaign.json](configs/remediation_campaign.json)，50项预定运行全部完成，没有结果驱动的重跑。

运行 `tool-lab audit-data` 可更新[数据质量报告](reports/data_quality.json)，按任务查看输出字段冲突、状态不一致、重复请求和答案恒定等自动检查结果。旧R2数据和成绩保留，本轮数据修正只发生在任何R3推理之前。受控恢复同时报告故障分配、实际暴露及成对成功差，不能用只统计成功重试的分母掩盖未调用工具的失败。

实际完成数与指标由 reports/experiments.json 的 remediation_comparison 记录。历史入口及预算见[服务器接续](docs/SERVER_HANDOFF.md#r3-历史入口)，实验前冻结的判断条件见[项目计划](docs/PROJECT_PLAN.md#r3新数据内容对照与受控恢复)。

## R4 实现与复现

已实现配对的正常/故障训练数据、同输入预算随机对照、39项冻结运行入口，以及工具返回后的输出错误诊断，全部预定运行完成。整任务随机选样若欠预算超1%，采用统一的token长度单任务补齐，仍保持原±1%容差；最终子集不是纯均匀随机。clean/retry分别使用89/59个新增pair，输入199552/200319、loss token9170/9058、优化步96/95；不同内容覆盖不能称为完全配对的因果对照。

正常测试和恢复测试均另行构造；恢复测试在训练未注入故障的物流/政策工具上检查迁移，仍使用已知工具及一次显式可重试错误。唯一主比较是全部fault分配任务上的retry_random−clean_random；恢复混合分数不代替它。计划与判据见[项目方案](docs/PROJECT_PLAN.md#r4随机正常轨迹与随机重试轨迹对照)，数据版本见[清单](data/manifests/retry.json)。

## R5 本地提示词基线

同一模型、同一工具协议分别使用standard与retry_explicit：前者保持历史提示词字节不变，后者只追加观察到可重试错误后的明确处理规则。比较原始模型legacy/native及六个历史适配器，沿用4动作、160生成token和2048上下文，不自动补重试、修复输出或新增训练。

[评测清单](data/manifests/prompt.json)包含32道dev、48道正常test、48道恢复test。128条参考轨迹全部通过；四种协议/提示词组合各检查322个参考前缀，最长1140 token，保留完整160-token生成余量。参考前缀通过不保证模型实际生成历史不会超长，运行时仍逐轮检查。dev有一组复用历史剩余期限公式，不能把有限请求/骨架筛查称为全面语义独立。

[活动配置](configs/prompt_campaign.json)的48次评测全部完成，0次训练，执行提交`48f4623`。唯一主比较是原始模型native在全部24个故障分配上的retry_explicit−standard：两组均0/24，差0、条件任务组区间[0,0]；正常任务从8/48降至5/48，差−6.25个百分点，低于预定−5个百分点限制。因此两个条件均未通过，结果为not_supported。零差区间描述这批固定模型/任务，不能证明所有重试提示都无效。

| R5系统 | 正常任务：standard → explicit | 全部故障分配：standard → explicit |
|---|---:|---:|
| 原始模型legacy | 0/48 → 0/48 | 0/24 → 0/24 |
| 原始模型native | 8/48 → 5/48 | 0/24 → 0/24 |
| R3 random，三训练种子合计 | 30/144 → 20/144 | 0/72 → 0/72 |
| R4 retry，三训练种子合计 | 43/144 → 37/144 | 15/72 → 14/72 |

三种子合计用于展示分母，区间仍按配对任务组、条件于这三个模型计算。native实际故障暴露16→11次，均未观察到重试；R3暴露70→71次，也无重试。R4两个profile各72次暴露、72次跨轮同参重试，但最终只成功15/14次，说明观察重试与任务完成须分开。不能把本轮R4的15/72直接与旧R4测试的34/72比较：任务集合不同。

2,048条轨迹、4,294生成轮次全部核验；保存的94,901个生成token IDs逐项解码一致，输入前缀重建长度合计2,544,655 token。3次160-token触顶均保留格式失败，0次上下文失败；输入核验是长度重建，不是实际输入IDs逐项比对。执行前判据及限制见[项目方案](docs/PROJECT_PLAN.md#r5本地开发显式重试提示词基线)。

## 外部静态调用评测

接入[BFCL官方simple_python数据](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json)，固定提交与Apache-2.0许可见[配置](configs/external.json)。400道源题中326道满足单轮、单函数和平面标量参数限制；按数字ID选前40道，74道排除原因及286道合格未选数量见[规范清单](data/manifests/external.json)。选择不读取模型输出，公开数据可能进入基础模型预训练。

指标为`strict_static_call_match`：严格比较工具名、参数和大小写，布尔与数值分开；整数schema允许10与10.0等值表示。可选参数仅在参考含空串省略标记时允许省略，该标记不当作传入值。该口径不执行外部函数，也不等同官方BFCL评分；与项目沙箱任务成功率分开记录。

```bash
uv run --frozen --offline tool-lab external-fetch
```

服务器已有原始文件，该命令仅离线核验。新机器按交接文档显式下载到自己的artifact根目录并建立本机清单；不会自动覆盖服务器冻结路径。预测JSONL每行需`task_id`与`raw_output`，全部40题恰好一条，遗漏/重复拒绝，非法输出计失败。

```bash
uv run --frozen --offline tool-lab external-score --manifest data/manifests/external.json --predictions /path/to/predictions.jsonl --protocol native
```

8项真实模型评测已完成，执行提交`6c34764`，全部40题保留分母：

| 模型/协议 | 匹配数 |
|---|---:|
| 原始模型legacy | 34/40 |
| 原始模型native | 33/40 |
| R3 random / legacy，训练种子42/43/44 | 34/40、34/40、34/40 |
| R4 retry / legacy，训练种子42/43/44 | 34/40、32/40、34/40 |

320条原始预测全部重算一致，8,902个生成token IDs及60,495输入token长度核验通过，无触顶或上下文失败。R4种子43的一条格式失败保留计分。小型公开子集与不同协议输入不支持广泛泛化或微调优越性结论；完整分数维护在规范报告external_comparison。

两次真实现场入口验证也已完成：原始native模型即使收到显式重试提示仍未重试而失败；R4种子42的legacy模型观察错误后重试成功。固定公开场景、协议与profile不同，不能据此作纯训练因果比较。可不占GPU地查看原始证据：

```bash
uv run --frozen --offline tool-lab demo --mode saved --run-id DEMO-base-native-retry --task-id demo-retry
uv run --frozen --offline tool-lab demo --mode saved --run-id DEMO-r4-retry42-legacy --task-id demo-retry
```

## 安装与自动检查

```bash
uv run --frozen --offline pytest -q
uv run --frozen --offline python scripts/check_install.py --offline
```

安装检查构建wheel，进入仓库之外的临时CPU环境安装，在无torch/transformers时执行27项语义检查并验证页面资源，退出后删除临时构建物，不创建永久副本。空缓存机器去掉`--offline`。历史完整模型复现仍需获取原始artifact或按冻结提交重跑，最小CPU验证不冒充模型复现。

[CI配置](.github/workflows/ci.yml)执行同类CPU检查，仅手动触发自托管runner以保持外部费用为0。本轮未注册runner、未运行GitHub工作流；本地检查结果不能写成远端CI已通过。动作配置依据[setup-uv官方文档](https://github.com/astral-sh/setup-uv)及[checkout官方文档](https://github.com/actions/checkout)。

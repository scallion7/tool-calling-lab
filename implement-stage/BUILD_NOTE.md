# 分阶段实现记录

## 当前模型验证完成状态

用户要求使用服务器GPU和本地模型后，按原来源门禁建立本地提交，不推送GitHub。先检查两张GPU，GPU0持续被其他项目占用；等待GPU1空闲后执行。预定58项全部completed：48项R5、8项外部静态评测、2项现场生成，0次训练，无执行失败或选择性重跑。R5执行提交48f4623，随后仅本地提交结果与索引为6c34764，再运行外部和demo；两阶段执行代码、配置及冻结数据不变。

R5未达到预定收益判据；外部及现场结果、预算、原始证据核验见README、docs/EXPERIMENT_LOG.md及唯一reports/experiments.json，不在此复制完整结果。此前D1/D2的GPU现场验证现已补齐，demo包含真实失败与成功。452项CPU测试结果仍适用，本阶段未改运行代码。累计250项、4.5238348725107GPU小时；58项新增0.9254150997930104小时，低于阶段2小时上限。完整索引1,081个文件，原849个历史文件不变。

现有模型验证无未执行项。当前工程限制包括 GitHub 自托管 CI 尚未执行；生产业务写操作、训练中途恢复和广泛泛化验证不在本次交付范围。当前测试均已用于分析，后续模型改进需新独立测试。当前审查唯一文件为EXPERIMENT_AUDIT.json，历史R4及本轮预运行审查在既有Git历史，不创建副本。

收尾验证：独立完成审计为WARN、无未解决完整性阻断项，same-family/provisional；非作者文档命令见证确认48项严格reuse与两条saved-DEMO命令均退出0，1,151个文件字节未变。浏览器读取最终报告显示250项、R5 48/48 not_supported，两条新保存模型轨迹的只读API通过，未再调用GPU。README标题引用修正后，本地文件链接与锚点检查通过。

## 简历展示开发阶段（模型验证前）

effort: balanced；assurance: draft；ASK: never。基准与范围见SPEC.md；用户不提交GitHub的要求优先于技能逐阶段提交惯例，本阶段不创建提交或推送。复用原规范文件，以下D阶段与下方历史F阶段分别记录。

| Rung | 交付 | 验证命令 | Tier | 状态 |
|---|---|---|---|---|
| D0 | 原CLI至真实轨迹证据贯通 | `uv run --frozen --offline tool-lab show-case --run-id R4-retry_random-train42-recovery_test --task-id retry-recovery_test-shipping_eta_buffer-000-fault` | MUST | passed |
| D1 | 参考/历史/现场入口及本机只读交互演示 | `uv run --frozen --offline pytest -q tests/test_demo.py` | MUST | passed（GPU现场待验证） |
| D2 | 外部单轮调用数据、严格评分和受监督模型入口 | `uv run --frozen --offline pytest -q tests/test_external.py` | MUST | passed（GPU现场待验证） |
| D3 | CPU冒烟、安装构建、CI、公共活动执行及文档 | `uv run --frozen --offline pytest -q` | MUST | passed（远端CI未执行） |

### 开发阶段记录

D0原样命令退出0，读取既有run.json/metrics/清单/轨迹校验后显示真实错误、同参重试及最终答案；artifact文件已存在，无新模型运行或复制。开始开发独立模块，合并时逐项检查并回归此前检查。完整模型比较仍以真实GPU账本为准，未执行不得写成完成。

D1实现三种固定场景、三种参考策略、历史同题双栏对照及现场CLI。25项测试覆盖真实HTTP端点、来源/哈希校验、只读边界和来源门禁；另读取六条真实R4评测轨迹验证恢复成功、算术失败和格式失败。现场生成走原监督器和账本，本阶段未加载模型。浏览器检查采用独立临时工具环境中的Playwright 1.48.0 / Chromium 130，访问本机HTTP，保留页面CSP；查看桌面及390px移动布局。视觉检查发现历史模式的参考策略控件被CSS覆盖hidden属性，已修复并复测；该纯展示修正由执行者验证，未声称第三轮独立评审。

D2固定官方BFCL提交、许可和原始文件SHA；400道源题中326道支持、40道入选、74道排除、286道合格未选。19项测试覆盖冻结来源、选择、参数类型/省略、完整分母、原始预测核对及worker模拟接口。真实缓存tokenizer离线预检40题，legacy/native最长输入251/356 token，均保留160生成余量；参考构造的40条匹配只证明检查器路径，不是模型成绩。下载后的离线external-fetch退出0、七个相关规范/原始文件字节不变。规范报告仅追加external_comparison（0个完成项），其余13个顶层内容逐项不变。

D3提取R4/R5共用活动循环，保持既有来源与复用检查；完整452项CPU回归通过。smoke在仓库外独立执行27项参考语义检查；check_install构建wheel并在临时无torch/transformers环境安装，CLI和打包HTML可用、没有回读源码目录，临时目录自动移除。CI仅提供手动自托管CPU配置，未注册runner或执行远端工作流；不将其写成已通过的GitHub CI。

最终交付复测：临时UV_PROJECT_ENVIRONMENT按README的locked/no-default-groups/dev参数创建，只安装6个CPU包，确认无torch/transformers后452项全通过（25.60秒），27项smoke通过；随后删除临时环境，未替换原训练环境。页面最终版本的3个参考场景与3组历史对照均可加载，历史模式正确隐藏参考策略控件，390px下无横向溢出、无页面JavaScript错误。桌面/移动截图检查后删除，不保留图表副本。最后一次wheel安装验证退出0。

本阶段第1轮假设审查发现外部整数schema将10.0与10区别评分，偏离既有A-019；在任何模型评测前修正并记录D-012。第2轮（最后一轮）验证10/10.0在两协议均匹配、10.5/true/字符串仍拒绝，结果no_findings；唯一审查正文更新在SILENT_ASSUMPTION_SWEEP.json。评审为GPT-6-Astra xhigh、fresh context、same-family/provisional工程审查，不覆盖未运行的GPU效果，也不替代R4正式EXPERIMENT_AUDIT.json。

最终证据核验：累计账本192项completed、3.59841977271769 GPU小时未变，849个历史产物大小/SHA全部一致，18个历史原始数据文件校验通过，R4正式审计字节未改。历史kernel-witness保存的synthetic清单哈希与现清单不同，该非数据评测记录本身未变，不能宣称全部192项清单绑定一致；其余191项绑定一致。206条人审引用继续pending。未创建Git提交或推送。

收尾查询GPU1 UUID仍为预算指定值，但已被其他项目python进程占用（约929MiB、24%，仅当次采样）；没有启动本项目GPU任务或操作外部进程。下次模型运行必须重新查询，不沿用此时占用作为实时状态。

### 开发结束时的Deferred

项目采用自动数据校验。生产业务写操作和部署不属于本次简历研究项目交付。正式R5/外部GPU成绩及现场模型冒烟在代码来源冻结前不运行，保留已有监督器约束。

### 开发结束时的Blockers

当前无阻断CPU工程开发的外部条件。

## 首轮实现历史

effort: balanced；最多 5 级、每级最多 5 次修复；假设审查最多 2 轮，same-family / provisional。

| Rung | 交付 | 验证命令 | Tier | 状态 |
|---|---|---|---|---|
| F0 | 隔离环境、CLI 到环境报告 | `uv run tool-lab inspect --output reports/environment.json` | MUST | passed |
| F1 | 确定性沙箱与评测器 | `uv run pytest tests/test_sandbox.py` | MUST | passed |
| F2 | 按组划分的数据及完整参考轨迹 | `uv run pytest tests/test_data.py` | MUST | passed |
| F3 | token 选样、资源门禁与模型运行入口 | `uv run --extra train pytest` | MUST | passed |
| F4 | 真实模型冒烟、基线和对照 | `uv run --locked --extra train python scripts/run_baselines.py` | MUST | passed |

## Run record

- F0：`uv run tool-lab inspect --output reports/environment.json` 退出 0。独立 Python 3.11.18 已建立；当时 GPU 0 基本空闲。用户确认 12 GPU 小时、单次 2 小时、外部费用 0。

- F1：12 项沙箱与评测测试通过，包括状态隔离、错工具/错参数、缺参、非法 JSON、越界调用、错误后恢复和禁止跳过执行直接猜答案；F0 复检退出 0。

- F2：15 项累计测试通过；432 train、72 dev、72 test、96 unseen_test，共 672 条参考轨迹通过执行验证。此成功率仅属于参考轨迹，非模型成绩。完整数据留服务器，版本及 SHA-256 见 data/manifests/synthetic.json。人工审核未完成。

- F3：19 项累计测试通过，依赖 import 成功。增加总预算/单次上限/失败计费/显存检查/源码版本门禁；token 预算完整轨迹、1% 容差。模型 kernel 和 LoRA 前反向尚待 F4 验证，不能仅凭 import 宣称训练环境可用。

- 首轮假设审查发现 5 个语义遗漏及 2 个不一致，记录见 SILENT_ASSUMPTION_SWEEP.json。已修正无工具骨架隔离、层内抽样归一化、completion token 目标归一化、禁止工具和重复调用统计；错误归因与恢复语义补入账本。资源账本改为紧凑引用，不复制 run.json。
- 独立文档执行验证：环境同步、19 项测试及 seeded CUDA witness 均退出 0；首次模型运行前待复审。

- F4 探测与 E0-dev：均退出 0；保存重载一致。E0-dev 8/72，尚未使用冻结测试；下一步候选池诊断及等 token 训练。规范小报告 reports/experiments.json，原始索引 artifacts/manifests/runs.json。

- 第二轮（最后一轮）审查提出 JSON 数值表示及 E0 诊断重复行/现有校验未使用两项。已增加数值语义、固定诊断校验和唯一性验证，并提供 CPU 原动作重放；修复后仅执行者验证，不能宣称经过第三轮复审。审查始终 same-family / provisional。

- F4 完成：42 个运行均 completed，9 组训练及 27 组训练后评测完成；26 项累计测试通过。正式结果只引用 reports/experiments.json 和 artifacts/manifests/runs.json；完整 CLI 入口退出 0。无遗留 stub。
- 本轮停止于预定实验完成，不以正向收益为通过条件。当时计划增加选样种子/工具类型、恢复训练和辅助指标；当前未执行 BFCL。

## Deferred

- 更多选样种子和工具类型、中途训练恢复、独立辅助指标。
- BFCL 外部评测、动态生成和强化学习不在本轮实现范围。

## Blockers

- 本轮预定实验无剩余执行阻塞。下一轮 GPU 运行前需重新核查原训练 UUID 当前不可见的问题；见 SERVER_HANDOFF。

## 最终复现检查

独立检查者按 SERVER_HANDOFF 执行 `uv sync --locked --extra train`、`uv run --locked --extra train pytest`、`uv run --locked --extra train python scripts/run_baselines.py`，全部退出 0，26 passed，40 个活动记录全部复用。资源账本前后仍为 42 个 completed、1.0784513140387006 GPU 小时，账本及三份规范报告字节不变，没有新增 GPU 任务。

## 最终实验完整性审查

GPT-6-Astra ultra 新鲜只读审查者完成全部证据复核，结论 WARN（范围限制），same-family / provisional。唯一审查正文见项目根目录 EXPERIMENT_AUDIT.json，不复制报告。覆盖 42 个运行、196 个索引文件、2832 条评测结果、9 组训练 token 账本和 6 项配对比较，未发现数字或文件校验不一致。当时的审计同时记录了数据来源、选样种子和工具类型的范围限制。

## R6 开发验证

| 项目 | 验证入口 |
|---|---|
| F0 既有执行与打包入口 | `tool-lab smoke` |
| F1 独立评测数据 | `tool-lab build-reliability-data` |
| F2 训练与对照 | `python scripts/run_reliability.py --dry-run` 和冻结矩阵 |
| F3 自托管 CI | GitHub CPU validation 工作流及运行提交 |
| F4 断点续训 | 本地 CPU 小模型连续与中断训练对照 |

R6离线参考检查覆盖112条成功轨迹与592个应失败变体。正式协议的264个参考前缀均容纳160个生成token，最大输入615。训练环境的真实CPU小模型在第2步暂停，续至第4步；逐样本损失、累计token、优化步和所有LoRA张量与连续训练一致。随机/专项组实际选样和正式执行状态分别见实验记录及规范报告。GitHub已发布版本的手动触发返回HTTP 422，本地工作流已经通过actionlint。

补充接续集成测试验证了同一训练槽位的父子尝试、两个评测划分的适配器绑定和分支冲突处理。最终训练依赖环境461项通过，纯CPU环境460项通过、1项因缺少可选训练依赖跳过。纯CPU冒烟与临时wheel安装各通过27项参考检查。独立操作者也按交接文档运行了离线活动预检和真实CPU断点对照，两条命令退出码均为0。R6比较、保守计费记录和额度见[实验记录](../docs/EXPERIMENT_LOG.md#r6-执行与结算)。

## 便携演示与版本回归比较

在空产物目录用 Firefox 打开演示首页，首屏显示真实模型在同一题上的失败与成功，可切换到参考策略。三组对照的六条轨迹与原始归档逐条核对了时间线和成本。独立 CPU wheel 安装在仓库外验证了这六条回放、R6 规范报告哈希和遗漏重试的自动反例。精选轨迹可从原始索引按相同字节重新生成。

比较器在内置三题中定位到唯一退化 `demo-retry`。本机 HTTP 测试服务验证了两侧分别接收提示词、跨轮工具返回和离线重放。另在既有真实模型输出上执行了两种对照。R4 种子 42 的恢复任务有 14 道新增成功、0 道退化，其中全部故障分配题从 0/24 到 10/24。R5 原始 native 模型正常测试更换提示词后从 8/48 到 5/48，3 道退化、0 道新增成功；第一题 `prompt-test-hours_last_entry-000` 可离线重放。真实模型验证使用已保存输出，本次未追加模型推理或训练。[运行方式](../README.md#比较自己的模型或提示词)

## 测试失败诊断与逐题浏览

使用真实历史 pytest 报告验证了任务导入、只读工具、原生消息、跨轮返回和完整离线回放。验收覆盖重复调用 ID、同轮调用的动作上限、请求摘要重建、零暴露、遗漏重试自动反例和旧版报告兼容。Firefox 中打开 R5 同一模型两版提示词的历史比较，三个退化 ID 均能逐一查看基线成功与候选失败、首个分歧动作及后续时间线。启动参数加载与浏览器本地文件选择均已验证。模型观察结果见[实验记录](../docs/EXPERIMENT_LOG.md#真实-pytest-日志与在线工具调用验证)。

完整训练依赖环境 483 项测试通过。干净 CPU 环境 482 项通过、1 项可选训练测试跳过；仓库外独立 wheel 安装及其中 27 项参考检查通过。既有 GPU 账本与历史审计输入的 SHA-256 逐一核对一致。

## CPU 调用时序、答案约束与远端验收

| 阶段 | 验收入口 |
|---|---|
| F0 现有比较入口 | `tool-lab compare --baseline reference --candidate reference --junit examples/test_diagnosis/pytest.xml`，两侧均 4/4 |
| F1 调用时序 | `python -m pytest -q tests/test_test_diagnosis.py` |
| F2 运算和输出 | `python -m pytest -q tests/test_comparison.py tests/test_sandbox.py` |
| F3 数据与实测 | CPU 对照脚本、参考执行、全量离线重放 |
| F4 CI | 私有仓库手动 `CPU validation` |

F0 两侧参考执行各通过 4/4。F1 和 F2 的累计定向检查通过 38 项，训练依赖环境全量通过 487 项。独立 wheel 安装通过 27 项参考检查。F3 冻结的两套输入各有六题，全部通过参考执行。两份规范报告的 18 个双侧对照可重放，重放入口同时核对汇总。 [实验记录](../docs/EXPERIMENT_LOG.md#cpu-依赖工具与答案约束)

F4 使用仓库级临时 runner 手动运行 `CPU validation`。远端作业可在私有主分支的 [Actions 记录](https://github.com/scallion7/tool-calling-lab/actions/workflows/ci.yml) 核对运行提交。独立假设审查记录于 [SILENT_ASSUMPTION_SWEEP.json](SILENT_ASSUMPTION_SWEEP.json)，同模型家族审查为 provisional。

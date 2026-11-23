# 服务器接续与 GitHub 同步

R6已在本地完成30项，累计280项，按账本计入5.51641/12 GPU小时，剩余6.48359小时。R6使用GPU 0；既有250项运行原始文件均经校验。当前入口及断点续训命令见[R6接续](#r6-本地复现与接续)。项目采用自动数据校验。

R5执行来源为`48f4623`，外部和现场演示为`6c34764`。R5的历史运行与严格复用约束见[模型验证完成交接](#模型验证完成交接)。下文早期阶段的预算、设备和发布状态是当时记录。当前的 CPU 验证见[验收入口](#cpu-对照与-github-验收)。

本项目采用本地与服务器各持有一份 Git 克隆、通过 GitHub 交换提交的方式。Git 同步已提交的文件；运行中的训练进程、环境和服务器硬件状态需要另外记录。

私有仓库为 `scallion7/tool-calling-lab`。当前开发和远端 CPU 验收都使用 `main`。历史实验分支 `codex/baseline` 保留为既有记录。[GitHub 仓库](https://github.com/scallion7/tool-calling-lab)

## 文件如何存放

| 内容 | 位置和同步方式 |
|---|---|
| 规划、代码、环境锁定文件、配置 | GitHub 仓库 |
| 小型结果表、图表、代表性轨迹、实验结论 | 随项目配置和文档纳入 Git 版本管理 |
| 模型权重、checkpoint、完整数据和原始日志 | 服务器存储；仓库记录来源、版本与 SHA-256 |
| 需要公开的权重或大文件 | 后续选择模型托管或对象存储，并在仓库提供链接 |
| 凭据、个人环境文件和机器私有配置 | 服务器本地或环境变量 |

GitHub 普通 Git 存储会阻止大于 100 MiB 的单文件；大产物适合另行托管。[GitHub 大文件说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

`.gitignore` 已包含常见缓存、权重和私有配置模式，但不会移除已经跟踪的文件。发布时仍应检查具体暂存内容和产物的可公开范围。

## 仓库与分支

仓库所有者为 `scallion7`，可见性为私有。首轮开发和实验使用 `codex/baseline`，后续使用 `main`。新克隆可用 `git log -1` 和 `git ls-remote origin refs/heads/main` 确认实际版本。

本地 Mac 项目目录为 `/Users/mxc/Documents/实习，简历，项目/tool-calling-lab`。它是独立仓库，其他项目不属于本次同步范围。服务器直接克隆远端，无需重新初始化仓库。

## 服务器首次接续

私有仓库需要服务器自身具备 GitHub 访问权限。已配置 GitHub SSH 认证时，在服务器执行下列命令；目标目录若已存在，先检查其中内容和 Git remote，再决定复用或选择其他位置。

```bash
mkdir -p ~/projects
cd ~/projects
git clone git@github.com:scallion7/tool-calling-lab.git
cd tool-calling-lab
git switch main
```

如果服务器尚未配置 SSH，但已安装 GitHub CLI，可以通过 HTTPS 登录和克隆。两种克隆方式选择一种即可；登录时使用有仓库访问权限的账号，通过交互式浏览器认证，不把令牌写入 URL：

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git --hostname github.com
mkdir -p ~/projects
cd ~/projects
gh repo clone scallion7/tool-calling-lab
cd tool-calling-lab
git switch main
```

GitHub CLI 的浏览器认证流程见[官方登录说明](https://cli.github.com/manual/gh_auth_login)。服务器上没有 GitHub CLI 且没有 SSH 认证时，先依据实际系统配置其中一种方式，无需复制本机私钥。

克隆完成后，在服务器项目目录检查状态和资源：

```bash
git status -sb
git rev-parse HEAD
nvidia-smi
python3 --version
df -h .
```

记录 GPU 型号、数量、总显存与空闲显存、驱动、操作系统、Python、磁盘空间和可用时段。`nvidia-smi` 中显示的 CUDA 版本不等同于已经安装相应 CUDA Toolkit；具体训练环境按实际框架验证。

先阅读项目方案并填写资源上限，再实现环境检查、任务 schema、沙箱与评测器。首次训练前完成小批次测量，确定模型 revision、依赖锁定和上下文长度。

## 日常同步

每次开始工作时，在要使用的那台机器上检查当前分支和未提交修改。工作区干净且分支已关联上游时，可运行 `git pull --ff-only` 获取更新。出现分歧时先检查双方提交并处理冲突。

推送经授权的开发改动时，使用明确的文件列表暂存，检查差异后更新主分支。

```bash
git push origin main
```

另一台机器首次查看更新时，在工作区干净的情况下执行：

```bash
git fetch origin
git switch main
git pull --ff-only
```

双端以 `main` 为默认工作分支；恢复GitHub同步时先保留各自未提交修改，出现分歧时检查双方提交，不强制覆盖远端。当前本地验证提交不会自动出现在GitHub或另一台机器。

启动长训练前固定代码提交、配置和数据版本，运行过程中使用独立 checkout（不自动创建重复源码快照）。每个结果记录启动时的代码版本；避免运行中拉取更新导致版本记录与实际执行不一致。

模型文件和未纳入 Git 的运行目录不会随这些命令同步，也不会被这些命令主动删除。大产物的备份与跨机复制另行安排。

## 交给服务器端助手的接续文本

> 这是一个面向大模型和 Agent 算法岗位的工具调用训练项目，私有远端为 scallion7/tool-calling-lab。先阅读 README.md、docs/PROJECT_PLAN.md 和 docs/EXPERIMENT_LOG.md，并核对当前文件与分支状态。服务器 GPU 用户报告为 3090，现场核验数量、显存、驱动和可用资源。初始交付只有规划文档，后续接续以仓库实际内容为准。先明确全项目 GPU 小时或费用上限，完成任务 schema、确定性沙箱、数据划分和评测器，再运行原始模型及随机选样 SFT 基线。首轮选样实验从同一个固定候选池取样，控制训练 token 预算，开发集用于改进，冻结测试集用于比较。所有实测结果记录版本、配置、随机种子、资源和原始产物索引。后续按用户在服务器会话中的授权提交代码、配置、规划更新和小型结果，保持仓库私有；权重、原始数据和运行日志保留在服务器并记录产物清单。

## 当前服务器运行入口

规范项目目录：`/home/mxc/projects/tool-calling-lab`；训练环境为`.venv`，Python 3.11。声明式依赖规范为`pyproject.toml` + `uv.lock`，不再导出重复requirements。环境实测及版本见[environment.json](../reports/environment.json)，其中GPU占用属于记录当时的采样。以下首轮命令保留用于理解历史执行来源，已有run-id不得重跑或覆盖；当前已保存结果的查看与复用入口在文末。

```bash
cd /home/mxc/projects/tool-calling-lab
uv sync --locked --extra train
uv run --locked --extra train pytest
uv run --locked --extra train tool-lab run --run-id kernel-witness --kind witness --hours 0.05
```

最后一条是历史 seeded CUDA kernel witness，stdout 日志应包含 `WITNESS torch.Size([8, 8]) NVIDIA GeForce RTX 3090`。已有同名运行应检查结果，不能覆盖。模型运行前 Git 工作区必须干净。GPU 由 [budget.json](../configs/budget.json) 的 UUID 绑定，显存占用低于 500MiB 且空闲显存至少 18000MiB 才启动；不操作其他用户的进程。运行环境限定 4 个 CPU 线程。CUDA wheel 为 cu126，不代表系统安装 CUDA Toolkit。

```bash
uv run --locked --extra train tool-lab run --run-id model-probe --kind probe --hours 0.25
uv run --locked --extra train tool-lab run --run-id E0-dev --kind eval --split dev
uv run --locked --extra train tool-lab run --run-id E0-pool --kind eval --split train
uv run --locked --extra train tool-lab run --run-id E1-seed42 --kind train --strategy random
uv run --locked --extra train tool-lab run --run-id E1-dev --kind eval --split dev --adapter /home/mxc/artifacts/tool-calling-lab/runs/E1-seed42/adapter
uv run --locked --extra train tool-lab run --run-id E2-seed42 --kind train --strategy error --dev-errors /home/mxc/artifacts/tool-calling-lab/runs/E0-dev/trajectories.jsonl --pool-errors /home/mxc/artifacts/tool-calling-lab/runs/E0-pool/trajectories.jsonl
uv run --locked --extra train tool-lab run --run-id E3-seed42 --kind train --strategy diverse --dev-errors /home/mxc/artifacts/tool-calling-lab/runs/E0-dev/trajectories.jsonl --pool-errors /home/mxc/artifacts/tool-calling-lab/runs/E0-pool/trajectories.jsonl
```

先看 probe 的显存峰值、吞吐、长度和保存重载结果再训练。默认配置见 [model.json](../configs/model.json)，修改配置后必须重新固定 E0 诊断，不能复用不同配置的权重。训练只用 train，权重只用 dev；不提前用冻结测试结果调参。E2、E3 的 dev 评测只需替换相应 adapter 与独立 run-id。

服务器唯一资源账本为 `~/artifacts/tool-calling-lab/resource_usage.json`，每次消耗按进程全部墙钟时长保守计入 GPU 小时，包含加载、失败和重跑；单次最多 2 小时，全项目 12 小时。互斥锁阻止本项目并发抢同一 GPU；超时会终止子进程组。若 supervisor 被 SIGKILL，running 项按完整预留额度扣减，核对真实进程后人工结算，不能直接删除记录恢复额度。

原始数据、HF 缓存、每次运行的 `run.json`、`stdout.log`、轨迹、选样清单及 adapter 均在 `~/artifacts/tool-calling-lab`。每个 run-id 代表不同配置/种子或一次失败后重跑；禁止覆盖已有运行。首版无中途训练恢复，失败后保留原记录并重新启动不同 run-id。Git 提交、依赖锁定及输入清单校验值记录在 run.json。

### 预定三种子探索

本轮冻结配置后预定种子 42/43/44，E1/E2/E3 全部在同一 dev、已知 test 和 unseen_test 上评测。`config.seed=42` 固定各策略的选样子集；运行 seed 只改变训练初始化和动作样本顺序。已知测试和未见工具结果不用于追加调参。自动审核数据仍不构成正式验证。

```bash
uv run --locked --extra train python scripts/run_baselines.py
```

此入口复用已完成且输入一致的运行，拒绝覆盖失败或不同配置的记录。E0 在数值比较规则修正前生成的动作需先由 `tool-lab replay-eval --run-dir <existing-run-dir>` 在 CPU 重放；动作内容和 GPU 用量保持原记录，更新同一规范评测文件并注明重放提交。候选诊断消费前检查已有校验值和每任务唯一性。

### 已完成活动与口径

三种子活动已完成，运行同一 `scripts/run_baselines.py` 入口会复用已完成且输入相符的记录并重建规范报告，不重复训练。结果和剩余额度见 `reports/experiments.json`；全部原始运行见服务器资源账本和 `artifacts/manifests/runs.json`。

为保留已运行配置的原始校验值，`configs/model.json` 中最初的 `evaluation_scope` 描述保留不动，但该字段已弃用、不控制评测；实际范围始终由 `run.json.split` 和预定脚本显式决定。它不能作为“仅评测 dev”的证据。

评测区间为固定三个训练模型下的模板簇抽样区间，训练种子波动单列；原始 `mean_loss` 是动作样本均值。历史源码和原始动作审查保留在 `a4bb447:EXPERIMENT_AUDIT.json`（同模型家族审查，provisional，不是正确性担保）；项目根目录唯一 `EXPERIMENT_AUDIT.json` 记录当前阶段审查状态，R2当时未完成审计的记录保留在Git历史。不导出重复 Markdown/PDF 审计副本。

### 收尾时的 GPU 可见性变化

2026-11-17 收尾复查时，`nvidia-smi` 仅列出两张 3090：UUID `GPU-55e0bb86-64ec-f95a-1f74-0353410eb826` 与 `GPU-3e47ca47-4da9-3c19-9459-f699b6f9fa7e`。原训练 UUID `GPU-1d485f43-8e29-a240-21e7-535eabbe7d3e` 当前不可见；原因尚未诊断。42 个历史 run.json 保留实际运行时记录。接续时用户指定 GPU 1，重新核验该卡仅占用 15MiB 后，将预算配置显式绑定其 UUID `GPU-3e47ca47-4da9-3c19-9459-f699b6f9fa7e`；GPU 0 已有其他进程占用。这记录了当时从原不可见训练卡切换到GPU1的过程。当前用户偏好是先查看所有卡并优先使用空闲卡；每次新运行仍检查UUID与占用，不依赖索引稳定性，换卡的配置冻结要求见文末。

### 新任务上的协议基线

复用现有 `.venv` 与模型缓存，依赖未改。环境规范仍为 `pyproject.toml` + `uv.lock`；其 SHA-256 记录于 environment.json，当前分别为 `ec509f8bba10b59a6cd496c5a2d42102a11be4788299cff1c79f712e6d0bc516` 和 `819d3258baa5fbc686c0239f89f4bd0a783008298dcbfb68b1be737a87815913`。新 GPU 的 witness 使用独立运行 ID，沿用同一资源账本：

```bash
uv run --locked --extra train tool-lab run --run-id kernel-witness-gpu1 --kind witness --hours 0.05
```

此命令只执行一次；如果记录已存在，核对其 completed 状态、UUID 和 stdout 中的 WITNESS。完成 CPU 验证并提交后运行冻结活动：

```bash
uv run --locked --extra train tool-lab build-holdout
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_protocol_baselines.py
```

新数据规范清单为 `data/manifests/holdout.json`；新数据拒绝覆盖变化的已冻结文件。活动规格 `configs/protocol_campaign.json` 预定 3 种原始模型协议 × dev/test，以及已有 E1/E2/E3 三训练种子在新 test 上的 legacy 评测，共 15 次推理，不重新训练。单次上限 0.25 小时，计入既有 12 小时累计额度。脚本严格复用完成且模型、数据、协议源码、评测源码、适配器哈希一致的运行；不能通过覆盖失败运行来隐藏消耗。

`native` 使用固定 Qwen chat template 的工具协议，终止 answer/clarify 仍为本项目 JSON，并非完全自由语言原生评测。各协议解码上限相同，输入/生成 token 另计。旧测试已用于开发，新集合仍是同域自动模拟，不代表新工具泛化。不要在活动期间修改源码或生成报告；脚本完成后统一更新唯一 reports/experiments.json。

该P1活动完成当时，复用入口验证未新增运行或消耗；当时累计账本为58次completed、约1.42072 GPU小时，剩余约10.57928小时。这是历史资源状态，当前余额见文首。两代测试均已进入结果分析；接续改进须另冻独立测试。原生工具协议仍采用每轮单调用合同，原生并行调用被该合同拒绝，不应解读为一般原生语法不合法。完整真实记录与下一步限制见 EXPERIMENT_LOG 和 EXPERIMENT_AUDIT.json。

### R2 历史入口

按用户要求在 `main` 开发并推送。环境及固定模型缓存继续复用，依赖规范未变。先做CPU验证并提交全部实现，再运行GPU活动；运行中保持源码和配置冻结。

```bash
uv run --locked --extra train tool-lab build-research-data
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_research.py --dry-run
```

dry-run应列出45项计划：6次新训练、39次评测、15个不同适配器，并显示本轮剩余额度；该命令不启动GPU。确认UUID仍空闲且工作区干净后执行：

```bash
uv run --locked --extra train python scripts/run_research.py
```

监督器读取 `configs/research_campaign.json`，以固定58项账本前缀为起点限制新增2 GPU小时，单次0.25小时，继续受全项目12小时限制。只有已完成且输入、执行源码、权重及输出哈希相符的运行才复用；失败不自动覆盖或重试。历史P1脚本在执行源码变化后会拒绝复用，不要为绕过检查修改旧run记录；查看历史报告直接使用 `tool-lab report`，或按其原冻结提交复现。

可以按任务 ID 只读查看冻结样本或历史运行轨迹。

```bash
uv run --locked --extra train tool-lab inspect-task --task-id research-dev-compose:order_product_price_difference-000
uv run --locked --extra train tool-lab show-case --run-id P1-E1-seed42-test --task-id holdout-test-get_stock:warehouse,reserved-000
```

`native_multi`接纳同轮多个工具调用，但每个调用及终止均计入同一4动作上限；依赖前一步返回的任务必须有不同生成轮的观测证据。工具批次按确定性顺序执行，原始输出、token和action_turns均保存，可完整重放。

R2完成时为45/45项：6次新训练、39次评测。运行源码固定提交为 `93259befa3d4be821f3990b7a326b31c35fe29cf`；当时累计103次completed，无失败/超时。R2新增0.7542880568239427 GPU小时，当时累计2.1750077509880077、剩余9.824992249011991；收尾时GPU1空闲。原样重跑R2入口45项全复用，账本与两个规范报告字节不变，零额外GPU。后续源码变化仍需遵守复用哈希检查，不能改旧运行记录绕过。

R2测试当时已进入分析，不再用于后续改进的独立验证。R2完整独立审计当时因服务usage limit未完成，历史状态为REVIEW_UNAVAILABLE；确定性工程校验不作为替代。自动质量报告记录了 inventory_count 的冗余 product_ids 排序提示。冻结数据和评分未改，详细案例引用见EXPERIMENT_LOG。审计状态按根目录规范审计文件的明确范围读取。

### R3 历史入口

R3沿用同一Python环境、模型缓存、GPU1 UUID和累计账本；总预算起点103项/2.1750077509880077小时。每次启动重新检查占用，本轮准备期间曾有外部进程占用GPU1，进程自行退出后恢复空闲，没有操作其他项目进程。

```bash
uv run --locked --extra train tool-lab build-remediation-data
uv run --locked --extra train tool-lab audit-data
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_remediation.py --dry-run
```

dry-run应显示50项计划、6次新训练、44次评测、9个适配器和本轮剩余额度。数据质量报告唯一保存在`reports/data_quality.json`，机器警告引用原任务而不复制完整数据；历史问题不因此被静默修正。

确认工作区已提交且GPU1空闲后执行：

```bash
uv run --locked --extra train python scripts/run_remediation.py
```

失败记录不覆盖；只复用完成且输入、源码、适配器、输出哈希一致的结果。旧P1/R2运行的执行源码哈希与当前R3不同，原入口会拒绝复用；历史结果读取用`tool-lab report`，需要其原运行入口时使用原冻结提交，不修改旧记录绕过检查。新轨迹额外保留生成token IDs，支持对原文和生成计数的核验。

### R3完成交接

R3预定50项已全部completed：6次新训练、44次评测，原始模型两个协议与九个适配器均完成预定划分。R3结束当时累计账本为153项completed，R3新增0.7864200174808507 GPU小时，总用量2.9614277684688584 / 12小时，剩余9.038572231531141小时，外部费用0。后续继续使用唯一resource_usage.json，不重置活动或全项目额度。

以上R3运行入口、dry-run和自动数据校验命令继续保留。复用只读取完成且输入、源码、适配器和输出哈希相符的记录；不得通过改写原始记录绕过校验。逐运行、token、失败案例与比较结果分别见规范reports/experiments.json、artifacts/manifests/runs.json和docs/EXPERIMENT_LOG.md。R3完成审计见 `da17124:EXPERIMENT_AUDIT.json`。

R3执行提交为`efef2d5c0cb26f647c338e11dcee719afc46c67c`。当时完成后原样运行R3命令，经独立文档见证50项全部复用、0新运行，账本及两个规范结果文件字节不变。项目没有仍运行的实验；收尾GPU1已有其他用户的VLLM进程，占用约23295MiB、100%，未操作该进程。再次启动前必须重新检查共享资源，不能依据此前空闲状态判断。

当前主比较targeted_added−random_added在test上均值差为0，未满足预定收益判据。随机新增相对original是辅助比较，不能据其改善宣称定向选样有效。新增六次训练只匹配输入token，loss token和优化步不同，不能称为完全等计算量。九个适配器的108个fault任务均触发错误，但没有观察到重试或成功恢复；clean/fault混合成功率不能用作恢复率。

R3新测试已用于结果分析，后续开发先补受控跨轮重试、正确工具值后的运算及严格输出能力，并保留同输入预算随机对照；所有后续改进均需新的独立冻结测试，不修改本轮数据或评分。新运行前仍检查GPU1 UUID、占用与干净Git状态，验证后直接提交并推送main。

### R4 当前入口

本节保留R4当时的入口与额度；当前已结束的全部活动状态见文末。R4沿用原Python环境、缓存和GPU1 UUID；`pyproject.toml`及`uv.lock`哈希与前述环境记录一致，直接复用，不新建环境。累计账本起点153项、2.9614277684688584 GPU小时；本轮新增最多2小时、每项最多0.25小时，总预算仍为12小时，外部费用0。GPU占用随共享任务变化，每次新运行重新核验。

```bash
uv run --locked --extra train tool-lab build-retry-data
uv run --locked --extra train tool-lab audit-data
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_retry.py --dry-run
```

数据应为384训练、32开发、32正常测试、48恢复测试，共496题；dry-run为39项、6训练、33评测、9适配器。完整数据仍在既有artifact根目录的`data/retry-suite-v1`，唯一清单为`data/manifests/retry.json`。脚本拒绝覆盖已有的不同数据。

工作区已提交、输入冻结且GPU1空闲后执行：

```bash
uv run --locked --extra train python scripts/run_retry.py
```

当前源码变化后，旧R3入口也会拒绝复用；历史查看使用`tool-lab report`，要复现原运行命令须使用各自冻结提交。R4已完成项复用时检查执行源码、依赖锁、预算配置、模型/数据、适配器及输出哈希，失败不自动重试。结果写入唯一`reports/experiments.json`的`retry_comparison`，未完成项保持明确的缺失状态；正式主比较是fault分配成功率，不能改用clean/fault混合成功率。新诊断只解释保存的输出，不修改评分。

当前完成状态与结果审计见README、EXPERIMENT_LOG和根目录规范审计文件；历史结论在Git中保留，不创建副本。

### R4完成交接

本轮39项预定运行全部completed：6次新训练、33次评测；执行提交固定为`74f835546d072682e2fc80941afb160d1e5616aa`。R4结束当时累计账本为192项completed，R4新增条目合计0.636992004248831 GPU小时，总用量3.59841977271769 / 12小时，剩余8.40158022728231小时，外部费用0。继续使用唯一resource_usage.json和原总额；R3节的153项及余额是该阶段结束时的历史状态。

唯一主比较已达到冻结判据：retry_random−clean_random在全部fault分配任务上为+47.22个百分点，条件任务组区间[15.28,79.17]，三种子差值均正。retry三种子故障成功为10/24、12/24、12/24；每种子实际注入20次、观察重试20次，最终恢复分别10/20、12/20、12/20。clean与历史R3参照均为0/24故障成功。不得将34/60暴露条件恢复率替代34/72分配成功率，也不得把clean/fault混合成功率写成恢复率。

正常test均值retry17.71%、clean14.58%，按均值计算的5个百分点guardrail通过；seed43仍有下降，且两组均低于历史R3参照29.17%。正常test的算术与严格输出仍未解决，不能把局部恢复收益扩大成全面能力提高。输入预算匹配不等于监督token、优化步或选中pair完全相同；详细控制差异和案例引用见规范报告及EXPERIMENT_LOG。

R4测试已经进入结果分析，后续研究必须新增独立冻结测试，并继续保留随机数据控制和对既有正常能力的保持检查。R4完成审计见 `7dd2ca1:EXPERIMENT_AUDIT.json`，复用命令见证见实验日志。该阶段核对GPU1 UUID后执行，当前分支发布范围和设备安排见文首。

完成后的独立文档见证已原样执行R4入口：39项全部reuse、0新运行，账本与两个规范结果文件字节不变。项目没有仍运行的实验；收尾GPU1为15MiB、0%、无计算进程。共享资源状态仍需下次启动时重新检查。

### R5本地开发入口

本节记录R5正式推理前的历史开发阶段。该阶段以`7dd2ca100f4816565c42af3c67a5fcb8e055dbb4`为起点，按当时要求将改动保留在main工作区，没有创建提交或推送；随后用户要求真实模型验证，已建立本地冻结提交并完成R5，见文末。下列命令只生成或校验本地数据及执行CPU预检，不启动模型；完整数据位于既有artifact根目录的`data/prompt-suite-v1`，唯一清单为`data/manifests/prompt.json`。

```bash
uv run --locked --extra train tool-lab build-prompt-data
uv run --locked --extra train tool-lab audit-data
uv run --locked --extra train tool-lab check-prompt-inputs
uv run --locked --extra train python scripts/run_prompt.py --dry-run
```

应见128道任务（32dev、48正常test、48恢复test）；矩阵48eval、0train、6个历史适配器。check-prompt-inputs仅从原缓存离线加载固定revision的tokenizer，不加载模型或使用GPU。该准备阶段400项CPU测试通过；全部参考轨迹成功，legacy/native各两个profile的322个参考前缀均保留160-token生成余量。

正式入口为`scripts/run_prompt.py`，在该历史准备阶段尚未执行。新模型运行继续要求干净且已提交的代码来源；未提交工作区会在GPU查询、创建运行目录和账本预留之前被拒绝。后续实际运行已遵守来源与GPU门禁，没有将当时工程交叉复核冒充正式实验审计。

该准备阶段账本为192项completed、3.59841977271769 / 12 GPU小时，剩余8.40158022728231小时。R5当时只预设增量上限1.5小时、每项0.25小时，尚无实际预留或消耗，外部费用0。源码变化后，R4旧入口在当前工作区会拒绝历史复用；使用冻结提交查看其原运行条件，或用report命令查看已保存结果，不能改旧记录使其通过。

该准备阶段曾向唯一reports/experiments.json追加prompt_comparison，状态为0/48、incomplete；当时EXPERIMENT_AUDIT.json仅覆盖R4完成状态。这些是推理前的历史状态，当前规范报告已经更新为R5 48/48完成，审计以规范文件当前范围为准。数据清单和工程检查过程见EXPERIMENT_LOG，不另建报告副本。

### 演示与外部评测交付入口

演示默认回放真实模型轨迹。无服务器产物时，页面读取随包分发的六条轨迹，用冻结的执行输入和原始行哈希校验并重放。服务器存在对应运行时，优先核验完整运行文件。R6结果取自规范实验报告，构建 wheel 时直接纳入同一文件。两版模型或提示词的多轮比较、故意漏重试的验证和离线重放命令见[使用说明](../README.md#比较自己的模型或提示词)。

维护者在原始归档可用时执行 `.venv/bin/python scripts/package_demo_cases.py` 可从既有运行索引核对来源、更新唯一的精选轨迹文件。该文件只包含展示用的六行原始输出及溯源信息。

现有训练环境无需安装新依赖即可运行：

```bash
uv run --frozen --offline tool-lab smoke
uv run --frozen --offline tool-lab demo --mode reference --scenario retry
uv run --frozen --offline tool-lab demo --mode reference --scenario retry --variant omit_retry
uv run --frozen --offline tool-lab demo --mode saved --run-id R4-retry_random-train42-recovery_test --task-id retry-recovery_test-shipping_eta_buffer-000-fault
uv run --frozen --offline tool-lab serve-demo
```

页面默认仅监听127.0.0.1:8765，只提供GET读取/参考执行；没有通过网页启动GPU的接口。服务器上启动后，可在个人电脑执行`ssh -N -L 8765:127.0.0.1:8765 用户@服务器`，再访问个人电脑的127.0.0.1:8765。将用户/服务器替换为已有SSH连接信息，不把凭据写入仓库。界面含参考反例、历史同题对照、原始模型输出、工具返回及规范报告摘要；所有历史成绩保持原分母。

现场模型入口已通过两次真实生成验证；已保存结果的查看命令见文末。已有DEMO run-id不再用于启动，新的现场运行必须另用唯一run-id并重新核验空闲GPU、累计预算和冻结来源。

现场请求固定为内置场景，避免自由输入沿用错误参考答案。每次run-id必须唯一且以DEMO-开头，可用`--adapter`选择已有适配器。输入位于artifact根目录demo_inputs，输出位于runs，同一累计账本计费；来源检查在准备输入前执行，任何未提交工作区均不能启动新的模型运行。历史模式`--root`控制产物目录；现场模式目录由`--budget`配置控制。

外部数据已固定官方来源与许可，当前服务器可离线复核：

```bash
uv run --frozen --offline tool-lab external-fetch
```

下载不是默认行为。新机器需显式`--download`并指定本机的唯一数据清单，例如`tool-lab external-fetch --download --root ~/artifacts/tool-calling-lab --manifest ~/artifacts/tool-calling-lab/data/external/manifest.json --config configs/external.json`；仓库内服务器清单保留历史来源，本机运行只引用新机器清单。禁止覆盖不同的已有冻结清单，不自动创建备份或时间戳版本。原始questions/answers/LICENSE只在artifact目录保留一份。

外部完整40题模型入口已完成8项预定评测。已有EXT run-id及其记录不得覆盖；后续新任务仍受空闲GPU、全项目12小时及干净Git来源检查约束。

external_eval要求test完整子集，不允许limit-tasks或多调用协议。输出predictions.jsonl保存原始文本、生成IDs、逐题token/耗时及生成上限情况；metrics.json只保存静态匹配分数，不冒充业务执行成功。`tool-lab report`将实际external_eval条目写入唯一报告external_comparison；当前完成数为8。CLI的external-score可单独核验自备JSONL预测，但该输出标为provided_predictions，不能未经来源核验称为模型成绩。

完整回归与安装验证：

```bash
uv run --frozen --offline pytest -q
uv run --frozen --offline python scripts/check_install.py --offline
```

新机器空缓存时去掉offline，按README建立独立CPU环境。check_install使用临时目录构建wheel与全新环境，在仓库外验证CLI、27项参考检查及静态页面资源，结束即删除临时产物。GitHub workflow仅配置手动自托管CPU运行，本轮未配置runner或执行远端任务；不将本地测试结果冒充CI运行记录。工程阶段证据维护在implement-stage/BUILD_NOTE.md，研究实验审计只维护根目录EXPERIMENT_AUDIT.json，读取时同时检查其覆盖范围和状态。

此前工程交付时，纯CPU新环境452项测试、27项smoke及独立安装通过；浏览器验证三个参考场景与三组历史对照，桌面/移动布局可用。当时GPU1曾有其他项目进程，账本仍为192项；这段历史采样不代表本轮验证结束后的资源状态。

### 模型验证完成交接

用户要求利用现有GPU与本地模型后，已按[validation_campaign.json](../configs/validation_campaign.json)依次完成R5 48项、外部8项和现场演示2项，共58项、0次新训练，全部运行状态completed。复用原.venv、固定Qwen revision及六个历史adapter，没有重新下载模型或重建训练环境。所有模型输出和失败均保留，没有根据业务失败追加重跑。

R5实际执行提交为`48f46232f45858ea1d1813a9110330e313d47542`；外部与现场演示为`6c34764c3233eaad994ebc03af3369a2eb048df3`。两提交间仅更新R5结果及索引，执行源码和冻结输入相同。提交只在服务器本地，未推送GitHub。完整逐项来源见[运行索引](../artifacts/manifests/runs.json)及其引用的run.json；规范汇总见[experiments.json](../reports/experiments.json)，不另建报告副本。

R5的48项按dev→test→recovery_test顺序完成，主比较判断为not_supported，不能把流程完成写成提示词改善成立。外部8项各保留全部40题，指标仍为strict_static_call_match：固定官方BFCL标量子集上的严格工具名/参数匹配，不执行外部函数、不等同官方BFCL成绩。原始模型legacy/native分别34/40、33/40；R3三个训练种子均34/40，R4三个种子为34/40、32/40、34/40。完整失败和成本以规范报告为准，不合并为沙箱业务成功率。

两次现场demo都完成真实推理。base/native/retry_explicit收到临时错误后未观察到重试，最终失败；R4 retry42/legacy/standard跨轮同参重试后成功。它们使用公开固定夹具，而且模型、协议及profile不同，只验证入口与展示行为，不是独立研究测试或纯训练收益比较。只读查看保存结果：

```bash
cd /home/mxc/projects/tool-calling-lab
uv run --frozen --offline tool-lab demo --mode saved --run-id DEMO-base-native-retry --task-id demo-retry
uv run --frozen --offline tool-lab demo --mode saved --run-id DEMO-r4-retry42-legacy --task-id demo-retry
```

下列R5入口须在原执行提交 `48f4623` 使用。在完整48项产物及相同冻结来源下，严格核验并逐项reuse，末尾重建规范报告，不新增GPU运行。复用核对配置、清单、执行源码、依赖锁、预算、适配器、输出哈希及任务覆盖；任何已存在但失败或不一致的记录都会拒绝。该入口同时具有启动缺失计划项的能力，因此若原始目录缺失，先核查产物，不把它当作任意环境下保证只读的命令。

```bash
uv run --frozen --offline python scripts/run_prompt.py
```

新增58项实际消耗0.9254150997930104 GPU小时，其中R5为0.8386891233258778，外部和演示合计0.08672597646713255。沿用原192项账本前缀，R5及外部验证结束时resource_usage.json为250项completed，累计4.5238348725107 / 12小时，剩余7.4761651274893小时，外部费用0。阶段上限2小时、R5上限1.5小时、外部单项0.25小时及demo单项0.1小时均保留。运行时采用HF_HUB_OFFLINE=1、TRANSFORMERS_OFFLINE=1；加载和全部执行时长均已计费。

本轮先查看了所有GPU。准备时两张卡均被其他项目占用；等待后GPU1恢复空闲，才在UUID `GPU-3e47ca47-4da9-3c19-9459-f699b6f9fa7e`上运行，未停止或更改其他项目进程。用户最新偏好是**先查看全部卡、优先使用空闲卡**，并非今后只能使用GPU1。下次启动前先查询全部UUID、显存和进程占用；当前监督器要求选中卡占用低于500MiB、空闲至少18000MiB。若改用另一张空闲卡，应先更新预算中的UUID并冻结新来源/配置，不仅靠设备索引或CUDA_VISIBLE_DEVICES绕过绑定；已有运行及其UUID、预算哈希保持不动。换卡后的新来源不能拿来强行复用要求旧配置哈希的历史活动。

R5收尾时本项目的GPU任务已结束，共享卡状态须在下一次执行前重新查询。新模型运行要求唯一run-id、干净且已提交的来源、有效输入校验与剩余预算；不得覆盖已有EXT、DEMO或R5记录。R5及本次外部子集现已用于结果分析，后续据此改提示词、选样或训练时，需要另冻独立测试，不能继续把它们当作未见验证集。实验审计结论以唯一EXPERIMENT_AUDIT.json的实际范围为准。

## R6 本地复现与接续

在仓库根目录执行以下只读检查。前一条核对训练数据、测试集、历史适配器及累计额度。后一条在 CPU 上实际中断并恢复一个带 dropout 的小型 LoRA 模型，对比连续训练的参数与逐步训练记录。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/run_reliability.py --dry-run
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q tests/test_training_checkpoint.py
```

原始R6活动执行来源为本地提交 `1ce5781`，严格复用这批既有运行时使用该提交和原数据、设备配置。查看归档结果可在当前版本运行 `.venv/bin/tool-lab report`。正式运行使用同一条活动命令去掉 `--dry-run`。该命令先训练6个模型，再评测全部正常与恢复任务；每个作业启动前重新检查空闲GPU、来源、预算和运行ID。R6绑定采样时空闲的GPU 0，旧运行记录保留各自的GPU UUID。汇总命令为 `.venv/bin/tool-lab report`，逐项输出在运行索引指定的位置。

单次 `tool-lab run --kind train` 可附加 `--checkpoint-every 10` 在优化步边界保存断点，也可用 `--stop-after-steps 20` 主动暂停并返回75。续训沿用相同的配置、数据、选样、训练种子、设备及活动，指定新的 `--run-id` 和 `--resume-from 原运行ID`。新尝试验证父断点哈希与打乱后的样本顺序，恢复优化器、适配器和随机状态。训练计数跨两次累计，每次尝试各自结算。重新执行R6活动时，已完成的续训适配器会接回原方法、种子及两个评测划分。每个父尝试只允许一个后继，所有尝试留在账本中。

R6 阶段，提交 `a0ae862` 的手动触发因作业环境无法解析 `runner.temp` 返回 HTTP 422。当时仓库尚未注册 runner，后来工作流改为在步骤中读取 `RUNNER_TEMP`。[历史运行](https://github.com/scallion7/tool-calling-lab/actions/runs/44121240805)

## 测试日志诊断与在线原生工具调用

本机验证服务绑定回环接口，默认端口 18765，使用本项目模型配置固定的 revision、离线权重和 CPU。对比的两个配置仅在提示后缀上不同。JSON 报告保存每轮实际模型消息、原生调用 ID、执行结果，以及初始提示、模型标识和各轮请求的 SHA-256。可用报告内冻结的任务、模型配置字段和历史轨迹重建并校验请求摘要，不需要重新推理。网页文件选择仅在浏览器预览；启动时传入 `--comparison` 会先用 Python 评分器重放所有已保存案例。具体命令见[使用说明](../README.md#用真实测试日志比较两个版本)。

## CPU 对照与 GitHub 验收

在仓库根目录执行以下命令，检查冻结任务并重放两份最新 CPU 对照。用 `tool-lab serve-demo --comparison reports/test_diagnosis_sequence.json` 可浏览诊断逐题轨迹。

```bash
.venv/bin/python scripts/run_cpu_interventions.py --check-inputs
.venv/bin/python scripts/run_cpu_interventions.py --verify
```

需要重新生成模型轨迹时，先以 `CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/serve_cpu_model.py --precision float32` 启动本机模型服务，再运行 `.venv/bin/python scripts/run_cpu_interventions.py`。两份规范报告内含各侧的请求摘要和实际轨迹。用 `.venv/bin/python scripts/capture_diagnosis_holdout.py` 可以在历史提交的临时检出上重现 JUnit，生成的失败体与冻结输入对应。

远端工作流使用私有仓库级 Linux x64 CPU runner。注册时使用 `--ephemeral`，启动后执行 `gh workflow run ci.yml --ref main`。一个作业完成后，GitHub 自动注销 runner。工作流步骤在独立环境中运行，并回放已提交的 CPU 证据。[工作流配置](../.github/workflows/ci.yml) · [临时 runner 文档](https://docs.github.com/en/actions/reference/runners/self-hosted-runners#ephemeral-runners-for-autoscaling)

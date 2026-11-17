# 服务器接续与 GitHub 同步

本项目采用本地与服务器各持有一份 Git 克隆、通过 GitHub 交换提交的方式。Git 同步已提交的文件；运行中的训练进程、环境和服务器硬件状态需要另外记录。

私有仓库地址为 [scallion7/tool-calling-lab](https://github.com/scallion7/tool-calling-lab)，创建日期为 2026-11-16。服务器已接续，开发位于主分支 `main`；历史实验分支 `codex/baseline` 的已验证内容已同步到 `main`。用户要求先不提交GitHub，随后要求利用服务器GPU和本地模型验证；当前为满足代码来源门槛仅建立本地提交，不推送。下文历史阶段的自动推送约定继续暂停。实际阶段以实验记录和下方运行入口为准。首次克隆命令仅供新机器使用。

## 文件如何存放

| 内容 | 位置和同步方式 |
|---|---|
| 规划、代码、环境锁定文件、配置 | GitHub 仓库 |
| 小型结果表、图表、代表性轨迹、实验结论 | 审阅后提交 GitHub |
| 模型权重、checkpoint、完整数据和原始日志 | 服务器存储；仓库记录来源、版本与 SHA-256 |
| 需要公开的权重或大文件 | 后续选择模型托管或对象存储，并在仓库提供链接 |
| 凭据、个人环境文件和机器私有配置 | 服务器本地或环境变量 |

GitHub 普通 Git 存储会阻止大于 100 MiB 的单文件；大产物适合另行托管。[GitHub 大文件说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

`.gitignore` 已包含常见缓存、权重和私有配置模式，但不会移除已经跟踪的文件。发布时仍应检查具体暂存内容和产物的可公开范围。

## 仓库与分支

仓库所有者为 `scallion7`，可见性为私有。主分支为 `main`，首轮开发和实验使用 `codex/baseline`。此前阶段直接在 `main` 开发、验证后提交并推送；当前模型验证阶段只建立本地提交，不推送GitHub。保留 `codex/baseline` 作为历史实验分支。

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

完成一项工作后，使用明确的文件列表进行 `git add`，检查 `git diff --cached`，提交并 push 当前分支。当前默认推送主分支：

```bash
git push origin main
```

另一台机器首次查看更新时，在工作区干净的情况下执行：

```bash
git fetch origin
git switch main
git pull --ff-only
```

后续双端都以 `main` 为默认工作分支，依次工作、提交、推送和拉取；先保留各自未提交修改，出现分歧时检查双方提交，不强制覆盖远端。

启动长训练前固定代码提交、配置和数据版本，运行过程中使用独立 checkout（不自动创建重复源码快照）。每个结果记录启动时的代码版本；避免运行中拉取更新导致版本记录与实际执行不一致。

模型文件和未纳入 Git 的运行目录不会随这些命令同步，也不会被这些命令主动删除。大产物的备份与跨机复制另行安排。

## 交给服务器端助手的接续文本

> 这是一个面向大模型和 Agent 算法岗位的工具调用训练项目，私有远端为 scallion7/tool-calling-lab。先阅读 README.md、docs/PROJECT_PLAN.md 和 docs/EXPERIMENT_LOG.md，并核对当前文件与分支状态。服务器 GPU 用户报告为 3090，现场核验数量、显存、驱动和可用资源。初始交付只有规划文档，后续接续以仓库实际内容为准。先明确全项目 GPU 小时或费用上限，完成任务 schema、确定性沙箱、数据划分和评测器，再运行原始模型及随机选样 SFT 基线。首轮选样实验从同一个固定候选池取样，控制训练 token 预算，开发集用于改进，冻结测试集用于比较。所有实测结果记录版本、配置、随机种子、资源和原始产物索引。后续按用户在服务器会话中的授权提交代码、配置、规划更新和小型结果，保持仓库私有；权重、原始数据和运行日志保留在服务器并记录产物清单。

## 当前服务器运行入口

规范项目目录：`/home/mxc/projects/tool-calling-lab`；唯一虚拟环境：`.venv`，Python 3.11。声明式依赖规范为 `pyproject.toml` + `uv.lock`，不再导出重复 requirements。环境实测及版本见 [environment.json](../reports/environment.json)。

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

2026-11-17 收尾复查时，`nvidia-smi` 仅列出两张 3090：UUID `GPU-55e0bb86-64ec-f95a-1f74-0353410eb826` 与 `GPU-3e47ca47-4da9-3c19-9459-f699b6f9fa7e`。原训练 UUID `GPU-1d485f43-8e29-a240-21e7-535eabbe7d3e` 当前不可见；原因尚未诊断。42 个历史 run.json 保留实际运行时记录。接续时用户指定 GPU 1，重新核验该卡仅占用 15MiB 后，将预算配置显式绑定其 UUID `GPU-3e47ca47-4da9-3c19-9459-f699b6f9fa7e`；GPU 0 已有其他进程占用。每次新运行仍检查 UUID 与占用，不依赖索引稳定性。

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

`native` 使用固定 Qwen chat template 的工具协议，终止 answer/clarify 仍为本项目 JSON，并非完全自由语言原生评测。各协议解码上限相同，输入/生成 token 另计。旧测试已用于开发，新集合仍是同域自动模拟，不代表新工具泛化或人工审核完成。不要在活动期间修改源码或生成报告；脚本完成后统一更新唯一 reports/experiments.json。

该P1活动完成当时，复用入口验证未新增运行或消耗；当时累计账本为58次completed、约1.42072 GPU小时，剩余约10.57928小时。这是历史资源状态，当前余额见R3完成交接。两代测试均已进入结果分析；接续改进须另冻独立测试。原生工具协议仍采用每轮单调用合同，原生并行调用被该合同拒绝，不应解读为一般原生语法不合法。完整真实记录与下一步限制见 EXPERIMENT_LOG 和 EXPERIMENT_AUDIT.json。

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

人工审核清单在 `data/review_queue.json`，task引用可用下列只读命令查看；审核人员实际检查后填写状态/姓名/说明，自动程序不填写人工通过。显示历史案例同样不消耗GPU，不创建副本：

```bash
uv run --locked --extra train tool-lab review-task --task-id research-dev-compose:order_product_price_difference-000
uv run --locked --extra train tool-lab show-case --run-id P1-E1-seed42-test --task-id holdout-test-get_stock:warehouse,reserved-000
```

`native_multi`接纳同轮多个工具调用，但每个调用及终止均计入同一4动作上限；依赖前一步返回的任务必须有不同生成轮的观测证据。工具批次按确定性顺序执行，原始输出、token和action_turns均保存，可完整重放。

R2完成时为45/45项：6次新训练、39次评测。运行源码固定提交为 `93259befa3d4be821f3990b7a326b31c35fe29cf`；当时累计103次completed，无失败/超时。R2新增0.7542880568239427 GPU小时，当时累计2.1750077509880077、剩余9.824992249011991；收尾时GPU1空闲。原样重跑R2入口45项全复用，账本与两个规范报告字节不变，零额外GPU。后续源码变化仍需遵守复用哈希检查，不能改旧运行记录绕过。

R2测试当时已进入分析，不再用于后续改进的独立验证。R2完整独立审计当时因服务usage limit未完成，历史状态为REVIEW_UNAVAILABLE；确定性工程校验不作为替代。当时40条人工审核引用为pending，inventory_count的冗余product_ids排序提示列入审核；冻结数据和评分未改，详细案例引用见EXPERIMENT_LOG。当前审核队列和审计状态按下方R3完成交接及根目录规范审计文件读取。

### R3 历史入口

R3沿用同一Python环境、模型缓存、GPU1 UUID和累计账本；总预算起点103项/2.1750077509880077小时。每次启动重新检查占用，本轮准备期间曾有外部进程占用GPU1，进程自行退出后恢复空闲，没有操作其他项目进程。

```bash
uv run --locked --extra train tool-lab build-remediation-data
uv run --locked --extra train tool-lab audit-data
uv run --locked --extra train tool-lab review-queue
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_remediation.py --dry-run
```

dry-run应显示50项计划、6次新训练、44次评测、9个适配器和本轮剩余额度。数据质量报告唯一保存在`reports/data_quality.json`，机器警告引用原任务而不复制完整数据；历史问题不因此被静默修正。审核队列保留R2的40项并追加R3的78项，当前均pending。

确认工作区已提交且GPU1空闲后执行：

```bash
uv run --locked --extra train python scripts/run_remediation.py
```

失败记录不覆盖；只复用完成且输入、源码、适配器、输出哈希一致的结果。旧P1/R2运行的执行源码哈希与当前R3不同，原入口会拒绝复用；历史结果读取用`tool-lab report`，需要其原运行入口时使用原冻结提交，不修改旧记录绕过检查。新轨迹额外保留生成token IDs，支持对原文和生成计数的核验。

人工审核人员可先查看任务，再显式记录结论。以下第二条仅为人工操作模板，由审核人员替换身份及实际判断，不由自动开发流程执行：

```bash
uv run --locked --extra train tool-lab review-task --manifest data/manifests/remediation.json --task-id remediation-test-crossnight_net_minutes-000
uv run --locked --extra train tool-lab record-review --manifest data/manifests/remediation.json --task-id remediation-test-crossnight_net_minutes-000 --status needs_changes --reviewer '实际审核人' --notes '填写真实审核发现'
```

人工结论必须具名且有说明；覆盖已有结论需显式`--replace --replacement-reason`，旧结论保留在同一队列行的历史元数据中。该工具不认证人的身份，也不能让机器检查自动成为人工通过。

### R3完成交接

R3预定50项已全部completed：6次新训练、44次评测，原始模型两个协议与九个适配器均完成预定划分。累计账本现为153项completed，R3新增0.7864200174808507 GPU小时，总用量2.9614277684688584 / 12小时，剩余9.038572231531141小时，外部费用0。后续继续使用唯一resource_usage.json，不重置活动或全项目额度。

以上R3运行入口、dry-run和数据审核命令继续保留。复用只读取完成且输入、源码、适配器和输出哈希相符的记录；不得通过改写原始记录绕过校验。逐运行、token、失败案例与比较结果分别见规范reports/experiments.json、artifacts/manifests/runs.json和docs/EXPERIMENT_LOG.md。完成后的独立审计见根目录规范审计文件EXPERIMENT_AUDIT.json，不把工程复核当作独立审计结论。

本轮执行提交为`efef2d5c0cb26f647c338e11dcee719afc46c67c`。完成后原样运行当前R3命令，经独立文档见证50项全部复用、0新运行，账本及两个规范结果文件字节不变。项目没有仍运行的实验；收尾GPU1已有其他用户的VLLM进程，占用约23295MiB、100%，未操作该进程。再次启动前必须重新检查共享资源，不能依据此前空闲状态判断。

当前主比较targeted_added−random_added在test上均值差为0，未满足预定收益判据。随机新增相对original是辅助比较，不能据其改善宣称定向选样有效。新增六次训练只匹配输入token，loss token和优化步不同，不能称为完全等计算量。九个适配器的108个fault任务均触发错误，但没有观察到重试或成功恢复；clean/fault混合成功率不能用作恢复率。

审核队列118条仍pending，真实审核人员继续使用上述review-task与record-review命令。R3新测试已用于结果分析，后续开发先补受控跨轮重试、正确工具值后的运算及严格输出能力，并保留同输入预算随机对照；所有后续改进均需新的独立冻结测试，不修改本轮数据或评分。新运行前仍检查GPU1 UUID、占用与干净Git状态，验证后直接提交并推送main。

### R4 当前入口

R4沿用原Python环境、缓存和GPU1 UUID；`pyproject.toml`及`uv.lock`哈希与前述环境记录一致，直接复用，不新建环境。累计账本起点153项、2.9614277684688584 GPU小时；本轮新增最多2小时、每项最多0.25小时，总预算仍为12小时，外部费用0。GPU占用随共享任务变化，每次新运行重新核验。

```bash
uv run --locked --extra train tool-lab build-retry-data
uv run --locked --extra train tool-lab audit-data
uv run --locked --extra train tool-lab review-queue
uv run --locked --extra train pytest -q
uv run --locked --extra train python scripts/run_retry.py --dry-run
```

数据应为384训练、32开发、32正常测试、48恢复测试，共496题；dry-run为39项、6训练、33评测、9适配器。审核队列在旧118条上追加52条，共170条，自动命令只验证或追加pending引用。完整数据仍在既有artifact根目录的`data/retry-suite-v1`，唯一清单为`data/manifests/retry.json`。脚本拒绝覆盖已有的不同数据。

工作区已提交、输入冻结且GPU1空闲后执行：

```bash
uv run --locked --extra train python scripts/run_retry.py
```

当前源码变化后，旧R3入口也会拒绝复用；历史查看使用`tool-lab report`，要复现原运行命令须使用各自冻结提交。R4已完成项复用时检查执行源码、依赖锁、预算配置、模型/数据、适配器及输出哈希，失败不自动重试。结果写入唯一`reports/experiments.json`的`retry_comparison`，未完成项保持明确的缺失状态；正式主比较是fault分配成功率，不能改用clean/fault混合成功率。新诊断只解释保存的输出，不修改评分。

人审继续使用`review-task --manifest data/manifests/retry.json`及`record-review`命令，由真实审核人员提供任务ID、身份和判断。不要把机器通过改写为人工通过。当前完成状态与结果审计见README、EXPERIMENT_LOG和根目录规范审计文件；历史结论在Git中保留，不创建副本。

### R4完成交接

本轮39项预定运行全部completed：6次新训练、33次评测；执行提交固定为`74f835546d072682e2fc80941afb160d1e5616aa`。累计账本现为192项completed，R4新增条目合计0.636992004248831 GPU小时，总用量3.59841977271769 / 12小时，剩余8.40158022728231小时，外部费用0。继续使用唯一resource_usage.json和原总额；R3节的153项及余额是该阶段结束时的历史状态。

唯一主比较已达到冻结判据：retry_random−clean_random在全部fault分配任务上为+47.22个百分点，条件任务组区间[15.28,79.17]，三种子差值均正。retry三种子故障成功为10/24、12/24、12/24；每种子实际注入20次、观察重试20次，最终恢复分别10/20、12/20、12/20。clean与历史R3参照均为0/24故障成功。不得将34/60暴露条件恢复率替代34/72分配成功率，也不得把clean/fault混合成功率写成恢复率。

正常test均值retry17.71%、clean14.58%，按均值计算的5个百分点guardrail通过；seed43仍有下降，且两组均低于历史R3参照29.17%。正常test的算术与严格输出仍未解决，不能把局部恢复收益扩大成全面能力提高。输入预算匹配不等于监督token、优化步或选中pair完全相同；详细控制差异和案例引用见规范报告及EXPERIMENT_LOG。

170条人工审核仍pending。R4测试已经进入结果分析，后续研究必须新增独立冻结测试，并继续保留随机数据控制和对既有正常能力的保持检查。完成后的独立审计与复用命令见证，以根目录EXPERIMENT_AUDIT.json和EXPERIMENT_LOG实际记录为准，不将此交接文字代替审计完成证明。重新启动任何GPU工作前仍须检查GPU1 UUID与当前占用；验证后直接提交、推送main，不修改旧运行记录绕过复用校验。

完成后的独立文档见证已原样执行R4入口：39项全部reuse、0新运行，账本与两个规范结果文件字节不变。项目没有仍运行的实验；收尾GPU1为15MiB、0%、无计算进程。共享资源状态仍需下次启动时重新检查。

### R5本地开发入口

当前用户要求先不提交GitHub。本轮以`7dd2ca100f4816565c42af3c67a5fcb8e055dbb4`为本地开发起点，改动保留在main工作区，不创建Git提交或推送。下列命令只生成或校验本地数据及执行CPU预检，不启动模型；完整数据位于既有artifact根目录的`data/prompt-suite-v1`，唯一清单为`data/manifests/prompt.json`。

```bash
uv run --locked --extra train tool-lab build-prompt-data
uv run --locked --extra train tool-lab audit-data
uv run --locked --extra train tool-lab review-queue
uv run --locked --extra train tool-lab check-prompt-inputs
uv run --locked --extra train python scripts/run_prompt.py --dry-run
```

应见128道任务（32dev、48正常test、48恢复test）、206条pending人审引用；矩阵48eval、0train、6个历史适配器。check-prompt-inputs仅从原缓存离线加载固定revision的tokenizer，不加载模型或使用GPU。当前全部400项CPU测试通过；全部参考轨迹成功，legacy/native各两个profile的322个参考前缀均保留160-token生成余量。

正式入口为`scripts/run_prompt.py`，本轮未执行。它继续要求干净且已提交的代码来源；未提交工作区会在GPU查询、创建运行目录和账本预留之前被拒绝。不得为本轮开发跳过该检查。未来具备来源冻结条件再运行时，先核验GPU1 UUID及占用，并完成推理前审查；不要把当前工程交叉复核当作正式实验审计。

累计账本仍为192项completed、3.59841977271769 / 12 GPU小时，剩余8.40158022728231小时。R5配置只预设增量上限1.5小时、每项0.25小时，未产生实际预留或消耗，外部费用0。源码变化后，R4旧入口在当前工作区会拒绝历史复用；使用冻结提交查看其原运行条件，或用report命令查看已保存结果，不能改旧记录使其通过。

当前唯一reports/experiments.json追加prompt_comparison，完成0/48、判断incomplete；历史各节保持原值。EXPERIMENT_AUDIT.json仍针对R4完成状态及相应提交，不覆盖这批尚未运行的模型比较。数据清单、审核引用和工程检查过程见EXPERIMENT_LOG，不另建报告副本。

### 演示与外部评测交付入口

本阶段按简历展示目标完成工程交付，仍只保留本地修改。人工审核继续pending，不阻止CPU开发；没有把参考成功或历史回放写成新的模型成绩。

现有训练环境无需安装新依赖即可运行：

```bash
uv run --frozen --offline tool-lab smoke
uv run --frozen --offline tool-lab demo --mode reference --scenario retry
uv run --frozen --offline tool-lab demo --mode reference --scenario retry --variant omit_retry
uv run --frozen --offline tool-lab demo --mode saved --run-id R4-retry_random-train42-recovery_test --task-id retry-recovery_test-shipping_eta_buffer-000-fault
uv run --frozen --offline tool-lab serve-demo
```

页面默认仅监听127.0.0.1:8765，只提供GET读取/参考执行；没有通过网页启动GPU的接口。服务器上启动后，可在个人电脑执行`ssh -N -L 8765:127.0.0.1:8765 用户@服务器`，再访问个人电脑的127.0.0.1:8765。将用户/服务器替换为已有SSH连接信息，不把凭据写入仓库。界面含参考反例、历史同题对照、原始模型输出、工具返回及规范报告摘要；所有历史成绩保持原分母。

现场模型入口已接入原监督器，以下是代码来源已冻结、GPU1空闲时的使用示例，本阶段未执行：

```bash
uv run --locked --extra train tool-lab demo --mode live --scenario retry --run-id DEMO-retry-native-explicit --protocol native --prompt-profile retry_explicit --hours 0.1
```

现场请求固定为内置场景，避免自由输入沿用错误参考答案。每次run-id必须唯一且以DEMO-开头，可用`--adapter`选择已有适配器。输入位于artifact根目录demo_inputs，输出位于runs，同一累计账本计费；来源检查在准备输入前执行，当前未提交工作区不会启动模型。历史模式`--root`控制产物目录；现场模式目录由`--budget`配置控制。

外部数据已固定官方来源与许可，当前服务器可离线复核：

```bash
uv run --frozen --offline tool-lab external-fetch
```

下载不是默认行为。新机器需显式`--download`并指定本机的唯一数据清单，例如`tool-lab external-fetch --download --root ~/artifacts/tool-calling-lab --manifest ~/artifacts/tool-calling-lab/data/external/manifest.json --config configs/external.json`；仓库内服务器清单保留历史来源，本机运行只引用新机器清单。禁止覆盖不同的已有冻结清单，不自动创建备份或时间戳版本。原始questions/answers/LICENSE只在artifact目录保留一份。

以下完整40题模型入口也尚未运行；它与沙箱评测同样受GPU1占用、全项目12小时和干净Git来源检查约束：

```bash
uv run --locked --extra train tool-lab run --kind external_eval --run-id EXT-base-native-test --manifest data/manifests/external.json --split test --protocol native --prompt-profile standard --hours 0.25
```

external_eval要求test完整子集，不允许limit-tasks或多调用协议。输出predictions.jsonl保存原始文本、生成IDs、逐题token/耗时及生成上限情况；metrics.json只保存静态匹配分数，不冒充业务执行成功。`tool-lab report`将实际external_eval条目写入唯一报告external_comparison；当前完成数为0。CLI的external-score可单独核验自备JSONL预测，但该输出标为provided_predictions，不能未经来源核验称为模型成绩。

完整回归与安装验证：

```bash
uv run --frozen --offline pytest -q
uv run --frozen --offline python scripts/check_install.py --offline
```

新机器空缓存时去掉offline，按README建立独立CPU环境。check_install使用临时目录构建wheel与全新环境，在仓库外验证CLI、27项参考检查及静态页面资源，结束即删除临时产物。GitHub workflow仅配置手动自托管CPU运行，本轮未配置runner或执行远端任务；不将本地测试结果冒充CI运行记录。工程阶段证据维护在implement-stage/BUILD_NOTE.md，研究实验审计仍在原EXPERIMENT_AUDIT.json。

交付时纯CPU新环境452项测试、27项smoke及独立安装均通过；真实浏览器验证三个参考场景与三组历史对照，桌面/移动布局可用。最终GPU1采样仍为指定UUID，但已有其他项目python进程占用约929MiB/24%；没有本项目GPU任务在跑，下次执行需重新查询。账本仍192项、3.59841977271769小时。

### 模型验证执行阶段

用户要求利用现有GPU与本地模型进行真实验证。复用原.venv、固定Qwen revision及六个历史adapter；权重与环境锁均已核验，无需下载或重建。仅建立本地Git提交来冻结来源，不推送GitHub、不放宽显存/预算门禁。开始准备时GPU1已被VLLM占用约23295MiB，必须等其释放，不停止其他项目进程。

预定范围唯一配置为configs/validation_campaign.json：先运行原R5全部48项，再进行8项外部完整40题评测，最后2个固定retry场景现场验证，共58项、0训练。外部原始模型分别用legacy/native；R3 random与R4 retry各三个历史训练种子都用legacy、standard提示。外部只作描述性静态匹配，不用该子集调参，也不把它当官方BFCL成绩。两次demo为base/native/retry_explicit和R4 retry42/legacy/standard，均为公开夹具上的工程验证，不加入R5成绩。

沿用192项起点及12小时总账本。本验证阶段新增最多2GPU小时；R5继续使用已冻结1.5小时上限，external使用validation配置的同一起点2小时阶段上限。每项最多0.25小时；demo最多0.1小时，并在调用前按`campaign_remaining_hours(validation_spec, ledger)`再次裁剪可用额度。所有运行含加载、失败都计费，执行错误时停止检查，不以业务失败为由重跑。运行时设置HF_HUB_OFFLINE=1和TRANSFORMERS_OFFLINE=1，仅使用现有缓存。

R5正式入口仍为`uv run --frozen --offline python scripts/run_prompt.py`，按dev→test→recovery_test顺序运行。入口末尾会更新规范报告；接续external前只提交本地结果，使工作区恢复干净，执行代码和冻结输入不变。external各项使用配置中的run_id/seed/strategy/protocol/adapter，公共参数如下：

```bash
uv run --frozen --offline tool-lab run --kind external_eval --run-id EXT-base-native-test --manifest data/manifests/external.json --split test --protocol native --prompt-profile standard --hours 0.25 --campaign configs/validation_campaign.json
```

适配器参数使用配置内展开后的绝对路径，不向worker传入未展开的波浪号。两次demo使用配置中固定run-id，按剩余阶段预算裁剪`--hours`后调用`tool-lab demo --mode live`；原监督器另检查全局余额。完整矩阵与逐项来源只以实际run.json和账本为准，未启动的任务保持未完成；不要在GPU仍占用时直接调用模型入口。

# 服务器接续与 GitHub 同步

本项目采用本地与服务器各持有一份 Git 克隆、通过 GitHub 交换提交的方式。Git 同步已提交的文件；运行中的训练进程、环境和服务器硬件状态需要另外记录。

私有仓库地址为 [scallion7/tool-calling-lab](https://github.com/scallion7/tool-calling-lab)，创建日期为 2026-11-16。当前交付为规划文档，服务器连接、环境检查和训练实验尚未执行。以下服务器命令供后续接续使用。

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

仓库所有者为 `scallion7`，可见性为私有。主分支为 `main`，首轮开发和实验使用 `codex/baseline`。后续按任务创建分支，稳定的规划、代码和结果合并回 `main`。

本地 Mac 项目目录为 `/Users/mxc/Documents/实习，简历，项目/tool-calling-lab`。它是独立仓库，其他项目不属于本次同步范围。服务器直接克隆远端，无需重新初始化仓库。

## 服务器首次接续

私有仓库需要服务器自身具备 GitHub 访问权限。已配置 GitHub SSH 认证时，在服务器执行下列命令；目标目录若已存在，先检查其中内容和 Git remote，再决定复用或选择其他位置。

```bash
mkdir -p ~/projects
cd ~/projects
git clone git@github.com:scallion7/tool-calling-lab.git
cd tool-calling-lab
git switch -c codex/baseline
```

如果服务器尚未配置 SSH，但已安装 GitHub CLI，可以通过 HTTPS 登录和克隆。两种克隆方式选择一种即可；登录时使用有仓库访问权限的账号，通过交互式浏览器认证，不把令牌写入 URL：

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git --hostname github.com
mkdir -p ~/projects
cd ~/projects
gh repo clone scallion7/tool-calling-lab
cd tool-calling-lab
git switch -c codex/baseline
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

完成一项工作后，使用明确的文件列表进行 `git add`，检查 `git diff --cached`，提交并 push 当前分支。服务器首次推送实验分支使用：

```bash
git push -u origin codex/baseline
```

本地首次查看该分支时，在工作区干净的情况下执行：

```bash
git fetch origin
git switch --track origin/codex/baseline
```

若本地已有同名分支，改用 `git switch codex/baseline`，随后检查是否需要更新。后续双端在同一分支上依次工作、提交、推送和拉取；并行修改则各开分支后合并。

启动长训练前固定代码提交、配置和数据版本，运行过程中使用独立 checkout 或保存的源码快照。每个结果记录启动时的代码版本；避免运行中拉取更新导致版本记录与实际执行不一致。

模型文件和未纳入 Git 的运行目录不会随这些命令同步，也不会被这些命令主动删除。大产物的备份与跨机复制另行安排。

## 交给服务器端助手的接续文本

> 这是一个面向大模型和 Agent 算法岗位的工具调用训练项目，私有远端为 scallion7/tool-calling-lab。先阅读 README.md、docs/PROJECT_PLAN.md 和 docs/EXPERIMENT_LOG.md，并核对当前文件与分支状态。服务器 GPU 用户报告为 3090，现场核验数量、显存、驱动和可用资源。初始交付只有规划文档，后续接续以仓库实际内容为准。先明确全项目 GPU 小时或费用上限，完成任务 schema、确定性沙箱、数据划分和评测器，再运行原始模型及随机选样 SFT 基线。首轮选样实验从同一个固定候选池取样，控制训练 token 预算，开发集用于改进，冻结测试集用于比较。所有实测结果记录版本、配置、随机种子、资源和原始产物索引。后续按用户在服务器会话中的授权提交代码、配置、规划更新和小型结果，保持仓库私有；权重、原始数据和运行日志保留在服务器并记录产物清单。

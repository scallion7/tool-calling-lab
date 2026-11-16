# 分阶段实现记录

effort: balanced；最多 5 级、每级最多 5 次修复；假设审查最多 2 轮，same-family / provisional。

| Rung | 交付 | 验证命令 | Tier | 状态 |
|---|---|---|---|---|
| F0 | 隔离环境、CLI 到环境报告 | `uv run tool-lab inspect --output reports/environment.json` | MUST | passed |
| F1 | 确定性沙箱与评测器 | `uv run pytest tests/test_sandbox.py` | MUST | passed |
| F2 | 按组划分的数据及完整参考轨迹 | `uv run pytest tests/test_data.py` | MUST | passed |
| F3 | token 选样、资源门禁与模型运行入口 | `uv run --extra train pytest` | MUST | passed |
| F4 | 真实模型冒烟、基线和对照 | 依预算和试跑测量确定；必须记录实际命令 | DEFERRED | probe_pending |

## Run record

- F0：`uv run tool-lab inspect --output reports/environment.json` 退出 0。独立 Python 3.11.18 已建立；GPU 0 基本空闲。用户确认 12 GPU 小时、单次 2 小时、外部费用 0。

## Deferred

- F4：预算已确认，待真实小批次试跑；正式数据人工核验尚未完成。
- BFCL 外部评测、动态生成和强化学习不在本轮实现范围。

## Blockers

- 资源额度已确认。P0 仍需模型小批次测量。

- F1：12 项沙箱与评测测试通过，包括状态隔离、错工具/错参数、缺参、非法 JSON、越界调用、错误后恢复和禁止跳过执行直接猜答案；F0 复检退出 0。

- F2：15 项累计测试通过；432 train、72 dev、72 test、96 unseen_test，共 672 条参考轨迹通过执行验证。此成功率仅属于参考轨迹，非模型成绩。完整数据留服务器，版本及 SHA-256 见 data/manifests/synthetic.json。人工审核未完成。

- F3：19 项累计测试通过，依赖 import 成功。增加总预算/单次上限/失败计费/显存检查/源码版本门禁；token 预算完整轨迹、1% 容差。模型 kernel 和 LoRA 前反向尚待 F4 验证，不能仅凭 import 宣称训练环境可用。

- 首轮假设审查发现 5 个语义遗漏及 2 个不一致，记录见 SILENT_ASSUMPTION_SWEEP.json。已修正无工具骨架隔离、层内抽样归一化、completion token 目标归一化、禁止工具和重复调用统计；错误归因与恢复语义补入账本。资源账本改为紧凑引用，不复制 run.json。
- 独立文档执行验证：环境同步、19 项测试及 seeded CUDA witness 均退出 0；首次模型运行前待复审。

- F4 探测与 E0-dev：均退出 0；保存重载一致。E0-dev 8/72，尚未使用冻结测试；下一步候选池诊断及等 token 训练。规范小报告 reports/experiments.json，原始索引 artifacts/manifests/runs.json。

- 第二轮（最后一轮）审查提出 JSON 数值表示及 E0 诊断重复行/现有校验未使用两项。已增加数值语义、固定诊断校验和唯一性验证，并提供 CPU 原动作重放；修复后仅执行者验证，不能宣称经过第三轮复审。审查始终 same-family / provisional。

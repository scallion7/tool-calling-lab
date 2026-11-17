# 假设与接口选择

ASK mode: never；资源额度已由用户明确确认，见 A-007。

| ID | 未确定事项 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-001 | 动作输出格式 | 一步一个 JSON 对象；call(tool, arguments)、clarify(field)、answer(value)；原始与训练模型共用，无约束解码，非法输出计失败 | interface | default |
| A-002 | 成功判定 | 执行真实工具、检查成功调用证据及终止答案/缺参字段；接受允许范围内的替代顺序；初版工具只读，最终状态保持不变 | semantic | default |
| A-003 | 初版数据来源 | 本地确定性合成，模板簇先划分再实例化；自动验证数据不视为人工审核，不能据此宣称正式研究结果 | semantic | default |
| A-004 | 初版任务覆盖 | 6 个已知工具、2 个隔离未见工具；单步、澄清、无需调用、两步政策查询；错误恢复暂不作为已有能力 | semantic | default |
| A-005 | 运行和文件位置 | `.venv` 独立 Python 3.11；大产物统一 `~/artifacts/tool-calling-lab`；仓库只存小型报告及清单，不生成快照或重复格式 | interface | default |
| A-006 | 训练 token 口径 | 非 padding 输入 token 为主预算，另记 loss token；assistant completion-only loss，不 packing；不截断任务，超长拒绝，预算不足以容纳完整样本时停止 | semantic | default |
| A-007 | 项目资源预算 | 用户确认总计 12 GPU 小时、单次最多 2 小时、外部费用 0；含失败重跑；单卡运行 | semantic | user |
| A-008 | 模板簇定义 | 单步以工具及请求字段组合为簇，多步以目标计算为簇；相同簇所有实体实例留在同一 split；dev/test 隔离字段组合及目标计算骨架；无需工具分别使用复制字面值、整数求和、整数比较，不将改写当作独立模板 | semantic | default |
| A-009 | 模型候选 | Qwen/Qwen2.5-1.5B-Instruct，Apache-2.0，revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306；先 BF16 LoRA，测量后决定是否需要量化 | interface | default |
| A-010 | 首轮证据等级 | 首轮单种子仅为流程探索，随后按 A-021 完成三个训练种子与预定测试；自动数据仍只构成模拟探索，冻结测试不用于选策略或调参，人工审核待完成 | semantic | default |
| A-011 | 静态错误分层 | 固定 E0 同时诊断开发集及候选训练池；开发集错误类型分布决定 Laplace 平滑权重，候选池 E0 失败类型决定 stratum；正确样本单列 correct，先按可容纳错误层的权重抽层再层内均匀抽样，避免层大小乘入权重；E3 层内按 1/(1+已选同组数) 抽模板簇再均匀抽样；池诊断成本单列 | semantic | default |
| A-012 | 预算容差和采样单位 | 完整参考轨迹作为选样单位；无放回静态选择，训练一次；输入 token 预算容差 1%，超限拒绝；loss token 单独报告 | semantic | default |
| A-013 | 恢复策略 | 首版不支持中途恢复；失败保留配置、日志和已用额度，新运行重新开始；不声称可恢复检查点 | interface | default |
| A-014 | 允许的恢复与额外调用 | 工具任务允许合法工具中的参数/未找到错误恢复及额外合法调用，禁止工具使整轨迹失败；重复及失败调用都计额外调用；缺参和无需工具任务要求零调用 | semantic | sweep |
| A-015 | 错误归因 | 失败时采用最早错误；context_limit 覆盖该标签；成功恢复计 correct；错误标签是用于静态分层的操作性定义，非唯一因果解释 | semantic | sweep |
| A-016 | 训练目标归一化 | 完整轨迹拆成动作样本再打乱；每个梯度累积组按所有 completion loss token 总数归一化，末组按实际 token 数计算；非 padding 输入 token 仍为主预算 | semantic | sweep |
| A-017 | 长度与分层交互 | 每一步只从剩余预算可容纳的完整轨迹抽样，因此尾部受到长度约束；不补齐 padding、不截断来制造等预算 | semantic | sweep |
| A-018 | 跨种子的选样一致性 | config.seed=42 固定每种方法的选样；run seed 控制模型初始化、dropout 与动作样本顺序；多种子变化不同时更换训练子集 | semantic | default |
| A-019 | JSON 数值语义 | 整数和数值相等的浮点数视为等价；布尔不能和 0/1 混同，字符串不转换成数值；有限数值才可相等 | semantic | sweep |
| A-020 | E0 诊断固定性 | 消费前复用已有 trajectories_sha256 校验，要求 completed、每任务恰好一条结果且评测器版本一致；评测语义修正时只重放原始动作并在原记录注明，不重新生成或保留重复轨迹 | interface | sweep |
| A-021 | 本轮预定比较 | 固定配置后使用训练种子 42/43/44，每种方法训练一次固定子集；三方法全部在同一 dev、test、unseen_test 上评测，禁止看测试后调参；自动数据使证据仍属探索 | semantic | default |
| A-022 | 汇总与不确定性 | 分别报告三个训练种子的成功率与样本标准差；同任务配对差先在种子间平均，再按模板簇作 10000 次 percentile bootstrap（seed=2026，95% 区间）；条件于这三个已训练模型，区间不包含完整训练随机性；六项描述性比较不作多重检验结论 | semantic | default |
| A-023 | 自动生成文件去重 | PEFT 的重复 adapter README 不保留，来源与许可证统一引用项目 README 和模型配置；每个 adapter 的必要配置与独立权重保留，原始日志/运行记录按用途保留 | interface | default |

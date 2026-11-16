# 假设与接口选择

ASK mode: never；用户明确要求询问的资源额度单独待确认。

| ID | 未确定事项 | 本轮选择 | Class | Source |
|---|---|---|---|---|
| A-001 | 动作输出格式 | 一步一个 JSON 对象；call(tool, arguments)、clarify(field)、answer(value)；原始与训练模型共用，无约束解码，非法输出计失败 | interface | default |
| A-002 | 成功判定 | 执行真实工具、检查成功调用证据及终止答案/缺参字段；接受允许范围内的替代顺序；初版工具只读，最终状态保持不变 | semantic | default |
| A-003 | 初版数据来源 | 本地确定性合成，模板簇先划分再实例化；自动验证数据不视为人工审核，不能据此宣称正式研究结果 | semantic | default |
| A-004 | 初版任务覆盖 | 6 个已知工具、2 个隔离未见工具；单步、澄清、无需调用、两步政策查询；错误恢复暂不作为已有能力 | semantic | default |
| A-005 | 运行和文件位置 | `.venv` 独立 Python 3.11；大产物统一 `~/artifacts/tool-calling-lab`；仓库只存小型报告及清单，不生成快照或重复格式 | interface | default |
| A-006 | 训练 token 口径 | 非 padding 输入 token 为主预算，另记 loss token；assistant completion-only loss，不 packing；不截断任务，超长拒绝，预算不足以容纳完整样本时停止 | semantic | default |
| A-007 | 项目资源预算 | 用户确认总计 12 GPU 小时、单次最多 2 小时、外部费用 0；含失败重跑；单卡运行 | semantic | user |

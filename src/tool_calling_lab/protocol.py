import json
from .data import reference_actions
from .sandbox import Sandbox

SYSTEM = '''你是电商工具助手。每次只输出一个 JSON 对象，不要 Markdown，不要解释。
允许动作：{"type":"call","tool":"工具名","arguments":{"参数名":"参数值"}}；
缺少工具必需信息时输出 {"type":"clarify","field":"缺少的参数名"}；
完成后输出 {"type":"answer","value":所请求的JSON对象}。
工具调用后等待工具返回，再继续。必须实际调用工具获取业务信息，不要编造。
澄清或 answer 结束任务。必须遵循用户指定的字段和计算规则。'''


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def initial_messages(task):
    return [{"role": "system", "content": SYSTEM + "\n可用工具：" + encode_json(list(task["tools"].values()))},
            {"role": "user", "content": task["user"]}]


def append_observation(messages, action, result):
    messages.append({"role": "assistant", "content": encode_json(action)})
    messages.append({"role": "user", "content": "工具返回：" + encode_json(result)})


def training_examples(task, tokenizer, max_length):
    messages = initial_messages(task)
    env = Sandbox(task["state"], task["tools"])
    rows = []
    for action in reference_actions(task):
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        complete = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": encode_json(action)}], tokenize=True)
        if complete[:len(prompt)] != prompt:
            raise ValueError("chat template prefix mismatch; refusing incorrect loss mask")
        if len(complete) > max_length:
            raise ValueError(f"Task {task['id']} exceeds max_length; no truncation permitted")
        labels = [-100] * len(prompt) + complete[len(prompt):]
        if not any(x != -100 for x in labels[1:]):
            raise ValueError("empty assistant target")
        rows.append({"input_ids": complete, "labels": labels,
                     "input_tokens": len(complete), "loss_tokens": sum(x != -100 for x in labels[1:])})
        if action["type"] == "call":
            append_observation(messages, action, env.call(action["tool"], action["arguments"]))
    return rows

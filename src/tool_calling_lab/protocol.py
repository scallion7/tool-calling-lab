import json
import math
import re
from .data import reference_actions
from .evaluation import parse_action
from .sandbox import Sandbox

PROTOCOLS = ("legacy", "explicit_json", "native")
PROTOCOL_VERSION = "tool-protocols-v1"

SYSTEM = '''你是电商工具助手。每次只输出一个 JSON 对象，不要 Markdown，不要解释。
允许动作：{"type":"call","tool":"工具名","arguments":{"参数名":"参数值"}}；
缺少工具必需信息时输出 {"type":"clarify","field":"缺少的参数名"}；
完成后输出 {"type":"answer","value":所请求的JSON对象}。
工具调用后等待工具返回，再继续。必须实际调用工具获取业务信息，不要编造。
澄清或 answer 结束任务。必须遵循用户指定的字段和计算规则。'''

# Identical behavioral guidance for both new baselines. These instructions are
# task-independent; neither expected answers nor hidden state are consulted.
EXPLICIT_RULES = '''
处理顺序：
1. 先判断是否需要业务查询。用户明确要求不用工具的计算或文本任务，直接作答。
2. 需要查询但缺少必需参数时立即澄清，不猜测参数，不调用工具。
3. 参数齐全时先调用对应工具，收到真实工具结果后才能回答业务信息。
4. 每轮最多调用一个工具；多步查询在收到前一步结果后继续。
5. 最终 value 必须包含用户请求的全部字段且不添加其他字段，字段类型应正确。
6. 计算条件和业务规则以用户请求为准；不要把工具调用本身当作最终答案。
每轮只输出当前动作，不要解释、Markdown 或自己编造工具返回。'''

NATIVE_SYSTEM = '''你是电商工具助手，使用提供的工具查询业务信息。
工具调用使用原生 <tool_call> 协议，每次仅输出一个工具调用，之后等待工具返回。
缺少工具必需信息时输出 {"type":"clarify","field":"缺少的参数名"}；
完成后输出 {"type":"answer","value":所请求的JSON对象}。
澄清和最终答案只输出上述 JSON 对象，均结束任务。
必须实际调用工具获取业务信息，不要编造；必须遵循用户指定的字段和计算规则。'''


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _check_protocol(protocol):
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol: {protocol}")


def initial_messages(task, protocol="legacy"):
    _check_protocol(protocol)
    if protocol == "native":
        system = NATIVE_SYSTEM + EXPLICIT_RULES
    else:
        system = SYSTEM
        if protocol == "explicit_json":
            system += EXPLICIT_RULES
        system += "\n可用工具：" + encode_json(list(task["tools"].values()))
    return [{"role": "system", "content": system},
            {"role": "user", "content": task["user"]}]


def chat_template_kwargs(task, protocol="legacy"):
    """Let the pinned Qwen tokenizer render its own native tool template."""
    _check_protocol(protocol)
    if protocol == "native":
        return {"tools": [{"type": "function", "function": spec} for spec in task["tools"].values()]}
    return {}


def strict_json_loads(raw):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Non-finite JSON number: {value}")
        return number

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant,
                      parse_float=finite_float)


def parse_model_action(raw, protocol="legacy"):
    """Normalize a single native call without repairing model-generated JSON.

    Native calls follow Qwen2.5's Hermes template. Terminal actions deliberately
    retain the lab's JSON contract so the same execution evaluator can be used.
    Extra prose, parallel calls, JSON fences, and stringified arguments fail.
    """
    _check_protocol(protocol)
    if protocol == "legacy":
        return parse_action(raw)
    if protocol == "explicit_json":
        return parse_action(strict_json_loads(raw))
    if not isinstance(raw, str):
        raise ValueError("Native model output must be text")
    match = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", raw, re.DOTALL)
    if match:
        call = strict_json_loads(match.group(1))
        if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
                or not isinstance(call["name"], str) or not isinstance(call["arguments"], dict)):
            raise ValueError("Invalid native tool call")
        return parse_action({"type": "call", "tool": call["name"], "arguments": call["arguments"]})
    action = parse_action(strict_json_loads(raw))
    if action["type"] == "call":
        raise ValueError("Native tool calls require <tool_call> tags")
    return action


def append_observation(messages, action, result, protocol="legacy"):
    _check_protocol(protocol)
    if protocol == "native":
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": action["tool"], "arguments": action["arguments"]}}]})
        messages.append({"role": "tool", "name": action["tool"], "content": encode_json(result)})
        return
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

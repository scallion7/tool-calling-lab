import hashlib
import json
import math
import re
from .data import reference_actions
from .evaluation import parse_action
from .sandbox import Sandbox

PROTOCOLS = ("legacy", "explicit_json", "native", "native_multi")
PROTOCOL_VERSION = "tool-protocols-v1"
MULTI_PROTOCOL_VERSION = "tool-protocols-v2-multi"
PROMPT_PROFILES = ("standard", "retry_explicit")
PROMPT_PROFILE_VERSION = "tool-prompt-profiles-v1"

# A separate intervention from the call serialization protocol. No task state,
# expected answer, or example is used to construct these instructions.
RETRY_RULES = '''
工具错误后的处理规则：
只有实际收到的工具返回同时明确包含 error、retryable=true 和 retry_same_arguments=true 时，才重试。
此时不要把错误当作业务结果或最终答案，也不要更换工具或猜测新参数；在下一生成轮使用同一工具和完全相同的参数调用一次，然后等待真实工具返回。
收到成功返回后继续完成原任务，不要再次重复已成功的调用。其他错误不按此规则盲目重试。
每个工具调用和最终答复都计入同一个任务动作上限；重试没有额外动作额度。'''


def prompt_profile_metadata(prompt_profile="standard"):
    if prompt_profile not in PROMPT_PROFILES:
        raise ValueError(f"Unknown prompt profile: {prompt_profile}")
    rules = RETRY_RULES if prompt_profile == "retry_explicit" else ""
    return {"prompt_profile": prompt_profile,
            "prompt_profile_version": PROMPT_PROFILE_VERSION,
            "prompt_profile_sha256": hashlib.sha256(rules.encode("utf-8")).hexdigest()}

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

NATIVE_MULTI_SYSTEM = NATIVE_SYSTEM.replace(
    "每次仅输出一个工具调用，之后等待工具返回。",
    "同轮可输出多个相互独立的工具调用，之后等待全部工具返回。")
MULTI_RULES = EXPLICIT_RULES.replace(
    "每轮最多调用一个工具；多步查询在收到前一步结果后继续。",
    "同轮可以调用多个相互独立的工具；依赖前一步返回值的调用必须等收到该结果后另起一轮，不能猜测。"
    "每个工具调用和最终答复各计为一个动作，同轮多个调用不会增加任务的总动作预算。")


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _check_protocol(protocol):
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol: {protocol}")


def initial_messages(task, protocol="legacy", prompt_profile="standard"):
    _check_protocol(protocol)
    prompt_profile_metadata(prompt_profile)
    if protocol == "native_multi":
        system = NATIVE_MULTI_SYSTEM + MULTI_RULES
    elif protocol == "native":
        system = NATIVE_SYSTEM + EXPLICIT_RULES
    else:
        system = SYSTEM
        if protocol == "explicit_json":
            system += EXPLICIT_RULES
        system += "\n可用工具：" + encode_json(list(task["tools"].values()))
    if prompt_profile == "retry_explicit":
        system += RETRY_RULES
    return [{"role": "system", "content": system},
            {"role": "user", "content": task["user"]}]


def chat_template_kwargs(task, protocol="legacy"):
    """Let the pinned Qwen tokenizer render its own native tool template."""
    _check_protocol(protocol)
    if protocol in {"native", "native_multi"}:
        return {"tools": [{"type": "function", "function": spec} for spec in task["tools"].values()]}
    return {}


def _strict_json_decoder():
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

    return json.JSONDecoder(object_pairs_hook=unique_object, parse_constant=reject_constant,
                            parse_float=finite_float)


def strict_json_loads(raw):
    return _strict_json_decoder().decode(raw)


def parse_model_action(raw, protocol="legacy"):
    """Normalize a single native call without repairing model-generated JSON.

    Native calls follow Qwen2.5's Hermes template. Terminal actions deliberately
    retain the lab's JSON contract so the same execution evaluator can be used.
    Extra prose, parallel calls, JSON fences, and stringified arguments fail.
    """
    _check_protocol(protocol)
    if protocol == "native_multi":
        actions = parse_model_actions(raw, protocol)
        if len(actions) != 1:
            raise ValueError("Use parse_model_actions for a multiple-call turn")
        return actions[0]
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


def parse_model_actions(raw, protocol="legacy", *, answer_field=None):
    """Parse one real model turn; only native_multi may contain several calls.

    Decode each JSON payload before reading its closing delimiter, so literal
    tag strings inside argument values do not split an otherwise valid call.
    No free text, terminal/call mixtures, or malformed later calls are repaired.
    """
    if protocol == "chat_tools":
        message = strict_json_loads(raw)
        if (not isinstance(message, dict) or message.get("role") != "assistant"
                or message.get("function_call") is not None):
            raise ValueError("Expected an assistant chat message")
        calls = message.get("tool_calls")
        if calls is None or calls == []:
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError("Missing terminal content")
            action = parse_action(strict_json_loads(content.strip()))
            if action["type"] == "call":
                raise ValueError("Use a structured tool_call")
            if answer_field is not None and action["type"] == "answer":
                raise ValueError("Use submit_answer for the final answer")
            return [action]
        if not isinstance(calls, list):
            raise ValueError("Invalid tool_calls")
        ids, actions = set(), []
        for call in calls:
            if not isinstance(call, dict):
                raise ValueError("Invalid tool call")
            ident, function = call.get("id"), call.get("function")
            if (not isinstance(ident, str) or not ident or ident in ids or call.get("type") != "function"
                    or not isinstance(function, dict) or not isinstance(function.get("arguments"), str)):
                raise ValueError("Invalid call identity, type or arguments")
            ids.add(ident)
            actions.append(parse_action({"type": "call", "tool": function.get("name"),
                                         "arguments": strict_json_loads(function["arguments"])}))
        if answer_field is not None and any(action["tool"] == "submit_answer" for action in actions):
            value = actions[0]["arguments"]
            if len(actions) != 1 or value.keys() != {answer_field} or type(value[answer_field]) is not int:
                raise ValueError("submit_answer must be the only call and supply the required integer field")
            return [{"type": "answer", "value": value}]
        return actions
    _check_protocol(protocol)
    if protocol != "native_multi":
        return [parse_model_action(raw, protocol)]
    if not isinstance(raw, str):
        raise ValueError("Native model output must be text")
    text = raw.strip()
    if not text.startswith("<tool_call>"):
        return [parse_model_action(text, "native")]
    decoder = _strict_json_decoder()
    actions, cursor = [], 0
    while cursor < len(text):
        if not text.startswith("<tool_call>", cursor):
            raise ValueError("Only consecutive tool_call blocks are permitted")
        cursor += len("<tool_call>")
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        call, cursor = decoder.raw_decode(text, cursor)
        if (not isinstance(call, dict) or set(call) != {"name", "arguments"}
                or not isinstance(call["name"], str) or not isinstance(call["arguments"], dict)):
            raise ValueError("Invalid native tool call")
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith("</tool_call>", cursor):
            raise ValueError("Native tool call is missing its closing tag")
        cursor += len("</tool_call>")
        actions.append(parse_action({"type": "call", "tool": call["name"], "arguments": call["arguments"]}))
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
    return actions


def apply_generation_failure(result, actions):
    """Give generated-budget/context sentinels their explicit diagnostic meaning."""
    if actions and actions[-1] == "CONTEXT_LIMIT":
        result["failure"] = "context_limit"
    elif actions and actions[-1] in ("ACTION_LIMIT", "TOOL_UNAVAILABLE"):
        failure = {"ACTION_LIMIT": "action_limit", "TOOL_UNAVAILABLE": "tool_unavailable"}[actions[-1]]
        # Rejected batches were well-formed and did not execute.
        result["success"] = False
        result["format_valid"] = True
        result["failure"] = failure
        result["errors"] = [error for error in result["errors"] if error != "invalid_format"]
        if failure not in result["errors"]:
            result["errors"].append(failure)
    return result


def append_observation(messages, action, result, protocol="legacy"):
    _check_protocol(protocol)
    if protocol == "native_multi":
        append_observations(messages, [action], [result], protocol)
        return
    if protocol == "native":
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": action["tool"], "arguments": action["arguments"]}}]})
        messages.append({"role": "tool", "name": action["tool"], "content": encode_json(result)})
        return
    messages.append({"role": "assistant", "content": encode_json(action)})
    messages.append({"role": "user", "content": "工具返回：" + encode_json(result)})


def append_observations(messages, actions, results, protocol="legacy"):
    """Append one assistant turn and its observations without inventing turns."""
    _check_protocol(protocol)
    if not actions or len(actions) != len(results) or any(a["type"] != "call" for a in actions):
        raise ValueError("A nonempty call batch needs one observation per call")
    if protocol != "native_multi":
        if len(actions) != 1:
            raise ValueError("This protocol only supports one call per turn")
        append_observation(messages, actions[0], results[0], protocol)
        return
    messages.append({"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": a["tool"], "arguments": a["arguments"]}}
        for a in actions]})
    for action, result in zip(actions, results):
        messages.append({"role": "tool", "name": action["tool"], "content": encode_json(result)})


def rejected_batch(batch, remaining_actions, available_tools=None):
    if len(batch) > remaining_actions:
        return "ACTION_LIMIT"
    if available_tools is not None and any(
            action["type"] == "call" and action["tool"] not in available_tools for action in batch):
        return "TOOL_UNAVAILABLE"
    return None


def execute_model_turn(raw, protocol, actions, action_turns, messages, env, turn, max_actions,
                       *, available_tools=None, answer_field=None):
    """Parse a whole turn, then execute an accepted batch within a shared cap.

    Invalid or over-budget batches execute zero calls. Tool functions are local
    and read-only, so batch execution is deterministic and sequential; the
    assistant nevertheless receives the complete batch as one model turn.
    Return whether another model generation may take place.
    """
    if len(actions) >= max_actions:
        raise ValueError("No model turn is permitted after exhausting the action budget")
    try:
        batch = parse_model_actions(raw, protocol, answer_field=answer_field)
    except (ValueError, TypeError):
        actions.append(raw if protocol == "legacy" else "PROTOCOL_ERROR")
        action_turns.append(turn)
        return False
    rejected = rejected_batch(batch, max_actions - len(actions), available_tools)
    if rejected:
        actions.append(rejected)
        action_turns.append(turn)
        return False
    actions.extend([raw] if protocol == "legacy" else [encode_json(action) for action in batch])
    action_turns.extend([turn] * len(batch))
    if batch[0]["type"] != "call":
        return False
    results = [env.call(action["tool"], action["arguments"]) for action in batch]
    if protocol == "chat_tools":
        message = strict_json_loads(raw)
        messages.append({key: message[key] for key in ("role", "content", "tool_calls") if key in message})
        for call, result in zip(message["tool_calls"], results):
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": encode_json(result)})
    else:
        append_observations(messages, batch, results, protocol)
    return len(actions) < max_actions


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

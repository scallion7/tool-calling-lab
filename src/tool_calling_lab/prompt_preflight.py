"""Offline CPU reference-prefix checks for the R5 prompt comparison."""
import json
from pathlib import Path
import re

from .data import reference_actions
from .evaluation import evaluate
from .io import read_jsonl, sha256
from .prompt_data import COUNTS, DATA_VERSION
from .protocol import (append_observation, chat_template_kwargs, initial_messages,
                       prompt_profile_metadata)
from .sandbox import Sandbox


def _load_tokenizer(root, config):
    from transformers import AutoTokenizer
    # The supervisor sets HF_HOME=<artifact root>/hf. Its default hub cache is
    # precisely this directory; explicit cache_dir avoids import-time env state.
    return AutoTokenizer.from_pretrained(
        config["model_id"], revision=config["revision"],
        cache_dir=str(root / "hf" / "hub"), local_files_only=True,
        trust_remote_code=False)


def check_prompt_inputs(root="~/artifacts/tool-calling-lab", manifest="data/manifests/prompt.json",
                        config="configs/model.json"):
    """Check reference paths only; this is not model inference or a result run.

    Model-generated histories may differ, so the worker must still enforce its
    context cap on every actual generation. This command writes no files.
    """
    root = Path(root).expanduser()
    manifest_path, config_path = Path(manifest).expanduser(), Path(config).expanduser()
    data, model_config = json.loads(manifest_path.read_text()), json.loads(config_path.read_text())
    if (data.get("version") != DATA_VERSION or data.get("split_counts") != COUNTS
            or set(data.get("files", {})) != set(COUNTS)):
        raise ValueError("R5 input preflight requires the complete prompt-suite-v1 manifest")
    for key in ("max_length", "max_new_tokens", "max_actions"):
        if type(model_config.get(key)) is not int or model_config[key] <= 0:
            raise ValueError(f"Invalid model generation limit: {key}")
    if (not isinstance(model_config.get("model_id"), str)
            or not re.fullmatch(r"[0-9a-fA-F]{40}", model_config.get("revision", ""))):
        raise ValueError("Tokenizer must use the configured model and pinned commit revision")

    splits = {}
    for split, count in COUNTS.items():
        item = data["files"][split]
        path = Path(item["path"]).expanduser()
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Frozen prompt dataset checksum mismatch: {split}")
        tasks = read_jsonl(path)
        if len(tasks) != count or any(task.get("split") != split for task in tasks):
            raise ValueError(f"Prompt dataset coverage mismatch: {split}")
        splits[split] = tasks

    references, task_ids = {}, set()
    for split, tasks in splits.items():
        for task in tasks:
            if task["id"] in task_ids:
                raise ValueError("Duplicate prompt task identifier")
            task_ids.add(task["id"])
            actions = reference_actions(task)
            result = evaluate(task, actions, model_config["max_actions"],
                              action_turns=list(range(len(actions))))
            if not result["success"]:
                raise ValueError(f"Prompt reference execution fails: {task['id']}")
            references[task["id"]] = actions

    # Hashes, coverage and reference execution must pass before even loading a
    # tokenizer. This never imports or loads model weights or touches CUDA.
    tokenizer = _load_tokenizer(root, model_config)
    profiles = [prompt_profile_metadata(name) for name in ("standard", "retry_explicit")]
    summaries = []
    for protocol in ("legacy", "native"):
        for profile in profiles:
            summary = {"protocol": protocol, **profile, "tasks": len(task_ids),
                       "prefixes": 0, "max_input_tokens": 0, "total_input_tokens": 0,
                       "prefixes_by_split": {split: 0 for split in COUNTS}}
            for split, tasks in splits.items():
                for task in tasks:
                    messages = initial_messages(task, protocol, profile["prompt_profile"])
                    environment = Sandbox(task["state"], task["tools"])
                    for turn, action in enumerate(references[task["id"]]):
                        ids = tokenizer.apply_chat_template(
                            messages, tokenize=True, add_generation_prompt=True,
                            **chat_template_kwargs(task, protocol))
                        length = len(ids)
                        if length + model_config["max_new_tokens"] > model_config["max_length"]:
                            raise ValueError(
                                f"Reference prefix exceeds context: {task['id']}, {protocol}, "
                                f"{profile['prompt_profile']}, turn {turn}: "
                                f"{length}+{model_config['max_new_tokens']}>{model_config['max_length']}")
                        summary["prefixes"] += 1
                        summary["prefixes_by_split"][split] += 1
                        summary["total_input_tokens"] += length
                        summary["max_input_tokens"] = max(summary["max_input_tokens"], length)
                        if action["type"] == "call":
                            result = environment.call(action["tool"], action["arguments"])
                            append_observation(messages, action, result, protocol)
            summaries.append(summary)
    return {"status": "passed", "scope": "CPU offline reference prefixes; no model inference",
            "model_id": model_config["model_id"], "revision": model_config["revision"],
            "tokenizer_class": type(tokenizer).__name__,
            "tokenizer_cache": str(root / "hf" / "hub"), "local_files_only": True,
            "manifest_sha256": sha256(manifest_path), "config_sha256": sha256(config_path),
            "reference_tasks_verified": len(task_ids), "split_counts": dict(COUNTS),
            "max_length": model_config["max_length"], "max_new_tokens": model_config["max_new_tokens"],
            "max_actions": model_config["max_actions"], "inputs": summaries,
            "limitation": "Reference prefixes fit; actual generated histories still require runtime context checks."}

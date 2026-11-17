"""Single-turn model generation for external static calls, supervised by runtime."""
import time
from pathlib import Path

from .external import external_messages, load_external, prediction_costs, score_rows
from .io import sha256, write_json, write_jsonl
from .protocol import prompt_profile_metadata


def eval_external(record, config, model, tokenizer):
    """Never executes benchmark functions or feeds reference values to a model."""
    if (record.get("kind") != "external_eval" or record.get("split") != "test"
            or record.get("limit_tasks") is not None
            or record.get("prompt_profile", "standard") != "standard"):
        raise ValueError("External evaluation requires the complete test subset and standard profile")
    tasks, manifest = load_external(record["manifest"])
    if sha256(record["manifest"]) != record["manifest_sha256"]:
        raise ValueError("External worker manifest checksum mismatch")
    prompt_meta = prompt_profile_metadata("standard")
    if any(key in record and record[key] != value for key, value in prompt_meta.items()):
        raise ValueError("External standard profile evidence differs")
    protocol = record.get("protocol", "native")
    # Validate call protocols before opening outputs or entering GPU generation.
    external_messages(tasks[0], protocol)
    import torch
    model.eval()
    predictions = []
    for task in tasks:
        messages, kwargs = external_messages(task, protocol)
        started = time.perf_counter()
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            return_tensors="pt", **kwargs).to("cuda")
        input_tokens = int(ids.shape[1])
        raw, generated, failure = "", [], None
        if input_tokens + config["max_new_tokens"] > config["max_length"]:
            failure = "context_limit"
        else:
            with torch.inference_mode():
                output = model.generate(ids, attention_mask=torch.ones_like(ids),
                    max_new_tokens=config["max_new_tokens"], do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    pad_token_id=tokenizer.eos_token_id, use_cache=True)
            generated = output[0, ids.shape[1]:].tolist()
            raw = tokenizer.decode(generated, skip_special_tokens=True)
        torch.cuda.synchronize()
        predictions.append({"task_id": task["task_id"], "raw_output": raw,
            "generation_failure": failure, "generated_token_ids": generated,
            "token_counts": {"input_tokens": input_tokens, "generated_tokens": len(generated)},
            "generation_cap_hit": len(generated) >= config["max_new_tokens"],
            "latency_seconds": time.perf_counter() - started})
    metrics = score_rows(tasks, predictions, protocol)
    directory = Path(record["run_dir"])
    write_jsonl(directory / "predictions.jsonl", predictions)
    metrics.update(protocol=protocol, **prompt_meta, split="test", evidence_type="model_generated_static_calls",
        manifest_sha256=sha256(record["manifest"]), source_commit=manifest["commit"],
        predictions_sha256=sha256(directory / "predictions.jsonl"),
        **prediction_costs(predictions, config))
    write_json(directory / "metrics.json", metrics)
    return metrics

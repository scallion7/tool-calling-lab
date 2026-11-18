"""Invoked by the supervisor; use `tool-lab run`, not this module directly."""
import json
from pathlib import Path
import sys
import time

from .data import reference_actions
from .evaluation import EVALUATOR_VERSION, evaluate, evaluator_version, summarize
from .io import read_jsonl, sha256, write_json, write_jsonl
from .protocol import (PROTOCOL_VERSION, MULTI_PROTOCOL_VERSION, initial_messages, training_examples,
                       chat_template_kwargs, execute_model_turn, apply_generation_failure,
                       prompt_profile_metadata)
from .sandbox import Sandbox
from .selection import choose, error_weights


def load_model(config, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["revision"], trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["revision"],
                                                torch_dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=False).to("cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model, tokenizer


def load_split(record, split):
    manifest = json.loads(Path(record["manifest"]).read_text())
    item = manifest["files"][split]
    if sha256(item["path"]) != item["sha256"]:
        raise ValueError("Frozen dataset checksum mismatch")
    return read_jsonl(item["path"])


def eval_model(record, config, model, tokenizer):
    import torch
    tasks = load_split(record, record["split"])
    if record["limit_tasks"]:
        tasks = tasks[:record["limit_tasks"]]
    model.eval()
    protocol = record.get("protocol", "legacy")
    prompt_meta = prompt_profile_metadata(record.get("prompt_profile", "standard"))
    for key, value in prompt_meta.items():
        if key in record and record[key] != value:
            raise ValueError("Run prompt-profile metadata differs from the active instructions")
    results, latencies = [], []
    path = Path(record["run_dir"]) / "trajectories.jsonl"
    with path.open("w") as out:
        for task in tasks:
            messages = initial_messages(task, protocol, prompt_meta["prompt_profile"])
            env = Sandbox(task["state"], task["tools"])
            actions, raw_outputs, token_counts, action_turns, generated_token_ids = [], [], [], [], []
            started = time.perf_counter()
            for turn in range(config["max_actions"]):
                if len(actions) >= config["max_actions"]:
                    break
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_tensors="pt", **chat_template_kwargs(task, protocol)).to("cuda")
                if ids.shape[1] + config["max_new_tokens"] > config["max_length"]:
                    actions.append("CONTEXT_LIMIT")
                    action_turns.append(turn)
                    break
                with torch.inference_mode():
                    output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=config["max_new_tokens"],
                                            do_sample=False, temperature=None, top_p=None, top_k=None,
                                            pad_token_id=tokenizer.eos_token_id, use_cache=True)
                decoded = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
                raw_outputs.append(decoded)
                generated_token_ids.append(output[0, ids.shape[1]:].tolist())
                raw = decoded.strip()
                token_counts.append({"input_tokens": int(ids.shape[1]),
                                     "generated_tokens": int(output.shape[1] - ids.shape[1])})
                if not execute_model_turn(raw, protocol, actions, action_turns, messages, env,
                                          turn, config["max_actions"]):
                    break
            torch.cuda.synchronize()
            duration = time.perf_counter() - started
            result = apply_generation_failure(
                evaluate(task, actions, config["max_actions"], action_turns=action_turns), actions)
            result.update(actions=actions, raw_outputs=raw_outputs, token_counts=token_counts,
                          generated_token_ids=generated_token_ids,
                          protocol=protocol, action_turns=action_turns, latency_seconds=duration,
                          **prompt_meta)
            out.write(json.dumps(result, ensure_ascii=False)+"\n"); out.flush()
            results.append(result); latencies.append(duration)
            if len(results) % 12 == 0:
                print(f"evaluated {len(results)}/{len(tasks)} success={sum(r['success'] for r in results)}", flush=True)
    stats = summarize(results)
    stats.update(split=record["split"], limit_tasks=record["limit_tasks"], evaluator_version=evaluator_version(tasks),
                 protocol=protocol, protocol_version=(MULTI_PROTOCOL_VERSION if protocol == "native_multi" else PROTOCOL_VERSION),
                 total_input_tokens=sum(t["input_tokens"] for r in results for t in r["token_counts"]),
                 total_generated_tokens=sum(t["generated_tokens"] for r in results for t in r["token_counts"]),
                 mean_latency_seconds=sum(latencies)/len(latencies) if latencies else None,
                 trajectories_sha256=sha256(path), evidence_level="exploratory_automatic_data_single_seed",
                 **prompt_meta)
    write_json(Path(record["run_dir"])/"metrics.json", stats)


def prepare_bundles(record, config, tokenizer):
    if record["strategy"] in {"mix_random", "mix_focused"}:
        from .reliability_campaign import prepare_reliability_mixture
        examples, report = prepare_reliability_mixture(record, config, tokenizer)
        write_json(Path(record["run_dir"]) / "selection.json", report)
        return examples, report
    if record["strategy"] in {"clean_random", "retry_random"}:
        from .retry_selection import prepare_retry_mixture
        examples, report = prepare_retry_mixture(record, config, tokenizer)
        write_json(Path(record["run_dir"]) / "selection.json", report)
        return examples, report
    if record["strategy"] in {"random_added", "targeted_added"}:
        from .remediation_selection import prepare_mixture
        examples, report = prepare_mixture(record, config, tokenizer)
        write_json(Path(record["run_dir"]) / "selection.json", report)
        return examples, report
    pool = load_split(record, "train")
    assignments = {}
    weights, counts = None, None
    if record["strategy"] != "random":
        for key, split in [("dev_errors", "dev"), ("pool_errors", "train")]:
            path = Path(record[key] or "")
            if not path.is_file(): raise ValueError(f"{key} file is required")
            meta = json.loads((path.parent/"run.json").read_text())
            metrics = json.loads((path.parent/"metrics.json").read_text())
            if meta["status"] != "completed" or sha256(path) != metrics["trajectories_sha256"]:
                raise ValueError("E0 diagnostics are incomplete or changed")
            if metrics.get("evaluator_version") != EVALUATOR_VERSION:
                raise ValueError("Replay E0 actions with the current evaluator before selection")
            if (meta["kind"] != "eval" or meta["split"] != split or meta["adapter"] or meta["limit_tasks"]
                    or meta.get("protocol", "legacy") != "legacy"):
                raise ValueError("Weights require complete unadapted E0 dev and train runs")
            if meta["config_sha256"] != record["config_sha256"] or meta["manifest_sha256"] != record["manifest_sha256"]:
                raise ValueError("E0 diagnostics must use the same frozen model config and data")
            rows = read_jsonl(path)
            expected_ids = {t["id"] for t in load_split(record, split)}
            if len(rows) != len(expected_ids) or {r["task_id"] for r in rows} != expected_ids:
                raise ValueError("Diagnostic coverage mismatch")
            if split == "dev": weights, counts = error_weights(rows)
            else: assignments = {r["task_id"]: r["failure"] or "correct" for r in rows}
    bundles = []
    for task in pool:
        examples = training_examples(task, tokenizer, config["max_length"])
        bundles.append({"id": task["id"], "family": task["family"], "group": task["group"],
                        "stratum": assignments.get(task["id"], "unclassified"), "examples": examples,
                        "input_tokens": sum(e["input_tokens"] for e in examples),
                        "loss_tokens": sum(e["loss_tokens"] for e in examples)})
    selection_seed = record.get("selection_seed")
    if selection_seed is None:
        selection_seed = config["seed"]
    if type(selection_seed) is not int:
        raise ValueError("selection_seed must be an integer")
    selected, report = choose(bundles, record["strategy"], config["input_token_budget"], selection_seed, weights,
                              config["token_budget_tolerance"])
    report.update(error_weights=weights, dev_error_counts=counts,
                  selection_seed=selection_seed, train_seed=record["seed"])
    write_json(Path(record["run_dir"])/"selection.json", report)
    return [e for b in selected for e in b["examples"]], report


def train_model(record, config, model, tokenizer, probe=False):
    if record.get("prompt_profile", "standard") != "standard":
        raise ValueError("Prompt-profile interventions are evaluation-only")
    import random
    import torch
    from . import training_checkpoint
    from peft import LoraConfig, get_peft_model, PeftModel
    model = get_peft_model(model, LoraConfig(r=config["lora_rank"], lora_alpha=config["lora_alpha"],
                                            lora_dropout=config["lora_dropout"], target_modules=config["lora_targets"],
                                            task_type="CAUSAL_LM"))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if probe:
        # Cover longest teacher prefix and all task families without a large run.
        candidates = load_split(record, "train")
        examples = [e for t in candidates for e in training_examples(t, tokenizer, config["max_length"])]
        examples = sorted(examples, key=lambda e: len(e["input_ids"]), reverse=True)[:4]
        selection = {"probe": True, "examples": len(examples)}
    else:
        examples, selection = prepare_bundles(record, config, tokenizer)
        random.Random(record["seed"]).shuffle(examples)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config["learning_rate"])
    model.train(); optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    checkpoint = Path(record["run_dir"]) / "checkpoint.pt"
    interval = record.get("checkpoint_every")
    stop = record.get("stop_after_steps")
    parent = record.get("resume_from")
    identity = training_checkpoint.training_identity(record,examples) if interval or stop or parent else None
    progress = dict(next_example=0, optimizer_steps=0, tokens=0, loss_tokens=0, loss_sum=0.0,
                    first_loss=None, last_loss=None, seconds=0.0, peak_mib=0.0)
    if parent:
        if sha256(parent["path"]) != parent["sha256"]:
            raise ValueError("Resume checkpoint changed")
        progress = training_checkpoint.restore(parent["path"],model,optimizer,identity,device)
    cursor = progress["next_example"]
    accumulation = config["gradient_accumulation"]
    if not 0 <= cursor <= len(examples) or (cursor!=len(examples) and cursor%accumulation):
        raise ValueError("Checkpoint cursor is not an optimizer boundary")
    if stop is not None and not progress["optimizer_steps"] < stop < (len(examples)+accumulation-1)//accumulation:
        raise ValueError("Pause step must be after the cursor and before completion")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    prior_time = progress["seconds"]
    with (Path(record["run_dir"])/"training.jsonl").open("w") as log:
        for i in range(cursor,len(examples)):
            ex = examples[i]
            ids = torch.tensor([ex["input_ids"]], device=device)
            labels = torch.tensor([ex["labels"]], device=device)
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
            if not torch.isfinite(loss): raise ValueError("Non-finite training loss")
            group_size = min(accumulation, len(examples)-(i//accumulation)*accumulation)
            group_start = (i//accumulation)*accumulation
            group_loss_tokens = sum(e["loss_tokens"] for e in examples[group_start:group_start+group_size])
            (loss*ex["loss_tokens"]/group_loss_tokens).backward()
            progress["tokens"] += ex["input_tokens"]
            progress["loss_tokens"] += ex["loss_tokens"]
            progress["last_loss"] = float(loss.detach())
            progress["loss_sum"] += progress["last_loss"]
            if progress["first_loss"] is None:
                progress["first_loss"] = progress["last_loss"]
            boundary = (i+1)%accumulation == 0 or i+1 == len(examples)
            if boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                progress["optimizer_steps"] += 1
            progress["next_example"] = i+1
            steps = progress["optimizer_steps"]
            row = {"example":i+1, "optimizer_steps":steps, "loss":progress["last_loss"],
                   "input_tokens":progress["tokens"], "loss_tokens":progress["loss_tokens"]}
            log.write(json.dumps(row)+"\n")
            log.flush()
            if (i+1)%20 == 0:
                print(row, flush=True)
            if boundary and (steps == stop or (interval and steps%interval == 0)):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    progress["peak_mib"] = max(progress["peak_mib"],torch.cuda.max_memory_allocated(device)/2**20)
                progress["seconds"] = prior_time+time.perf_counter()-start
                training_checkpoint.save(checkpoint,model,optimizer,identity,progress,device)
                if steps == stop:
                    raise SystemExit(75)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        progress["peak_mib"] = max(progress["peak_mib"],torch.cuda.max_memory_allocated(device)/2**20)
    elapsed = prior_time+time.perf_counter()-start
    adapter = Path(record["run_dir"])/"adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    (adapter/"README.md").unlink(missing_ok=True)  # Canonical provenance lives in project README/config.
    # Reload the SAME saved adapter; compare a seeded teacher forward pass.
    model.eval()
    sample = torch.tensor([examples[0]["input_ids"]], device=device)
    with torch.inference_mode(): before = model(input_ids=sample).logits[:, -1, :].float().cpu()
    base = model.unload()
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reloaded = PeftModel.from_pretrained(base, adapter).eval()
    with torch.inference_mode(): after = reloaded(input_ids=sample).logits[:, -1, :].float().cpu()
    if not torch.allclose(before, after, atol=1e-3, rtol=1e-3):
        raise ValueError("Saved adapter reload changed logits")
    selection_detail = {"task_ids", "groups", "selected_pair_ids"}
    if record["strategy"] in {"mix_random", "mix_focused"}:
        selection_detail.add("sources")
    stats = {"probe": probe, "examples": len(examples), "optimizer_steps": progress["optimizer_steps"],
             "actual_input_tokens": progress["tokens"], "actual_loss_tokens": progress["loss_tokens"],
             "training_seconds": elapsed, "training_tokens_per_second": progress["tokens"]/elapsed,
             "peak_allocated_mib": progress["peak_mib"], "mean_loss": progress["loss_sum"]/len(examples),
             "first_loss": progress["first_loss"], "last_loss": progress["last_loss"], "save_reload_verified": True,
             "max_observed_length": max(len(e['input_ids']) for e in examples),
             "selection": {k: v for k, v in selection.items() if k not in selection_detail},
             "resume_supported": not probe, "resumed_from": parent["run_id"] if parent else None}
    write_json(Path(record["run_dir"])/"metrics.json", stats)
    checkpoint.unlink(missing_ok=True)


def main():
    import torch
    from transformers import set_seed
    record = json.loads(Path(sys.argv[1]).read_text())
    if sha256(record["config"]) != record["config_sha256"]: raise ValueError("Model config changed")
    if sha256(record["manifest"]) != record["manifest_sha256"]: raise ValueError("Data manifest changed")
    config = json.loads(Path(record["config"]).read_text())
    if torch.cuda.device_count() != 1: raise ValueError("Expected exactly one visible GPU")
    torch.set_num_threads(4); set_seed(record["seed"])
    if record["kind"] == "witness":
        x = torch.randn(8, 8, device="cuda")
        y = x @ x
        assert y.shape == (8, 8) and torch.isfinite(y).all()
        print("WITNESS", y.shape, torch.cuda.get_device_name(), flush=True)
        write_json(Path(record["run_dir"])/"metrics.json", {"kernel_witness": True, "shape": list(y.shape)})
        return
    model, tokenizer = load_model(config, record["adapter"])
    if record["kind"] == "eval":
        eval_model(record, config, model, tokenizer)
    elif record["kind"] == "external_eval":
        from .external_worker import eval_external
        eval_external(record, config, model, tokenizer)
    else:
        train_model(record, config, model, tokenizer, probe=record["kind"] == "probe")


if __name__ == "__main__":
    main()

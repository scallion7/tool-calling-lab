"""Pinned BFCL scalar subset and strict static-call scoring, never execution.

This intentionally does not implement the official BFCL checker. Its narrow
coverage, stricter string comparison and omission semantics are declared in
the manifest. Reference candidate lists are JSON, not executable Python.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.request import urlopen

from .evaluation import equal, parse_action
from .io import sha256, write_json
from .protocol import encode_json, parse_model_action, strict_json_loads

VERSION = "bfcl-simple-scalar-v1"
METRIC = "strict_static_call_match"
METRIC_VERSION = "strict-static-call-v1"
PROTOCOLS = ("legacy", "native")
SCALAR_TYPES = {"integer", "float", "number", "string", "boolean"}
ROOT_DIRECTORY = "data/external/bfcl-simple-python"


def _rows(path):
    rows = [strict_json_loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("External source rows must be JSON objects")
    return rows


def _indexed(rows, field="id"):
    if any(not isinstance(row.get(field), str) or not row[field] for row in rows):
        raise ValueError("Missing external task identifier")
    result = {row[field]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate external task identifier")
    return result


def _typed(value, kind):
    if kind == "boolean":
        return type(value) is bool
    if kind == "integer":
        return type(value) is int or (type(value) is float and math.isfinite(value) and value.is_integer())
    if kind in {"float", "number"}:
        return type(value) is int or (type(value) is float and math.isfinite(value))
    return type(value) is str if kind == "string" else False


def _eligible(question, answer):
    turns, functions = question.get("question"), question.get("function")
    if (not isinstance(turns, list) or len(turns) != 1 or not isinstance(turns[0], list)
            or len(turns[0]) != 1 or turns[0][0].get("role") != "user"
            or not isinstance(turns[0][0].get("content"), str)):
        return None, "not_single_user_turn"
    if not isinstance(functions, list) or len(functions) != 1:
        return None, "not_single_function"
    function = functions[0]
    name, parameters = function.get("name"), function.get("parameters", {})
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][\w.]*", name):
        return None, "unsupported_function_name"
    properties, required = parameters.get("properties"), parameters.get("required", [])
    if (parameters.get("type") not in {"dict", "object"} or not isinstance(properties, dict)
            or not isinstance(required, list) or len(set(required)) != len(required)
            or not set(required) <= properties.keys()):
        return None, "unsupported_parameter_schema"
    if any(not isinstance(prop, dict) or prop.get("type") not in SCALAR_TYPES
           for prop in properties.values()):
        return None, "non_scalar_parameter"
    truths = answer.get("ground_truth")
    if not isinstance(truths, list) or len(truths) != 1 or set(truths[0]) != {name}:
        return None, "unsupported_reference_calls"
    candidates = truths[0][name]
    if not isinstance(candidates, dict) or set(candidates) != set(properties):
        return None, "reference_schema_keys_differ"
    for key, values in candidates.items():
        if not isinstance(values, list) or not values:
            return None, "unsupported_reference_candidates"
        if "" in values and key in required:
            return None, "required_empty_string_ambiguous"
        if any(not _typed(value, properties[key]["type"]) for value in values if value != ""):
            return None, "reference_type_outside_scalar_schema"
        if key in required and not any(value != "" for value in values):
            return None, "required_reference_missing"
    converted = deepcopy(function)
    converted["parameters"]["type"] = "object"
    for prop in converted["parameters"]["properties"].values():
        if prop["type"] == "float":
            prop["type"] = "number"
    return {"task_id": question["id"], "user": turns[0][0]["content"],
            "function": converted, "candidates": deepcopy(candidates)}, None


def select_external(questions, answers, limit=40):
    """Select by source structure before any prediction is read."""
    if type(limit) is not int or limit < 1:
        raise ValueError("External subset limit must be a positive integer")
    qmap, amap = _indexed(questions), _indexed(answers)
    if qmap.keys() != amap.keys() or not qmap:
        raise ValueError("External question/reference coverage differs")
    if any(not re.fullmatch(r"simple_python_\d+", key) for key in qmap):
        raise ValueError("Expected simple_python identifiers")
    eligible, excluded = [], []
    for key in sorted(qmap, key=lambda name: int(name.rsplit("_", 1)[1])):
        task, reason = _eligible(qmap[key], amap[key])
        if reason:
            excluded.append({"task_id": key, "reason": reason})
        else:
            eligible.append(task)
    if len(eligible) < limit:
        raise ValueError("Too few eligible external tasks for the declared subset")
    return eligible[:limit], {"source_tasks": len(qmap), "eligible_tasks": len(eligible),
        "selected_tasks": limit, "eligible_not_selected": len(eligible) - limit,
        "excluded_tasks": len(excluded), "excluded_reason_counts": dict(sorted(Counter(x["reason"] for x in excluded).items())),
        "excluded": excluded, "selected_ids": [task["task_id"] for task in eligible[:limit]]}


def _config(path):
    config = strict_json_loads(Path(path).read_text())
    if (config.get("version") != VERSION or config.get("metric") != METRIC
            or config.get("metric_version") != METRIC_VERSION
            or config.get("repository") != "ShishirPatil/gorilla"
            or not re.fullmatch(r"[0-9a-f]{40}", config.get("commit", ""))
            or set(config.get("sources", {})) != {"questions", "answers", "license"}):
        raise ValueError("Invalid pinned external specification")
    for source in config["sources"].values():
        if (Path(source["filename"]).name != source["filename"]
                or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"])
                or ".." in Path(source["repository_path"]).parts):
            raise ValueError("Invalid external source reference")
    return config


def _manifest(config, config_path, sources, coverage):
    return {"version": VERSION, "metric": METRIC, "metric_version": METRIC_VERSION,
            "config": str(Path(config_path).resolve()), "config_sha256": sha256(config_path),
            "repository": config["repository"], "commit": config["commit"], "license": config["license"],
            "sources": sources, "selection": coverage, "split_counts": {"test": coverage["selected_tasks"]},
            "selection_rule": config["selection"], "checker_source": config["checker_source"],
            "scope": config["scope"], "model_evaluations": "not recorded by data preparation",
            "string_matching": "case-sensitive exact JSON scalar values; no punctuation or whitespace normalization",
            "omission": "Optional property may be absent only when its reference candidate list contains the empty-string sentinel; the sentinel is not an accepted supplied value."}


def fetch_external(root="~/artifacts/tool-calling-lab", manifest_path="data/manifests/external.json",
                   config_path="configs/external.json", download=False):
    """Use local pinned files; network is opt-in, never follows mutable refs."""
    config = _config(config_path)
    directory = Path(root).expanduser().resolve() / ROOT_DIRECTORY
    sources = {}
    for kind, source in config["sources"].items():
        path = directory / source["filename"]
        url = f"https://raw.githubusercontent.com/{config['repository']}/{config['commit']}/{source['repository_path']}"
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing pinned external source {path}; explicitly use --download to fetch it")
            with urlopen(url, timeout=30) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != source["sha256"]:
                raise ValueError("Downloaded external source checksum mismatch")
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        if sha256(path) != source["sha256"]:
            raise ValueError(f"Pinned external source checksum mismatch: {kind}")
        sources[kind] = {"path": str(path), "url": url, "sha256": source["sha256"], "bytes": path.stat().st_size}
    _, coverage = select_external(_rows(sources["questions"]["path"]), _rows(sources["answers"]["path"]), config["subset_limit"])
    result = _manifest(config, config_path, sources, coverage)
    path = Path(manifest_path)
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text() != encoded:
        raise ValueError("Refusing to replace a different frozen external manifest")
    if not path.exists():
        write_json(path, result)
    return result


def load_external(manifest="data/manifests/external.json"):
    data = strict_json_loads(Path(manifest).read_text())
    if data.get("version") != VERSION or sha256(data["config"]) != data["config_sha256"]:
        raise ValueError("External manifest/config version or checksum mismatch")
    config = _config(data["config"])
    for kind, expected in config["sources"].items():
        source = data["sources"][kind]
        url = f"https://raw.githubusercontent.com/{config['repository']}/{config['commit']}/{expected['repository_path']}"
        if (source["sha256"] != expected["sha256"] or source["url"] != url
                or sha256(source["path"]) != source["sha256"] or Path(source["path"]).stat().st_size != source["bytes"]):
            raise ValueError("External source provenance or checksum mismatch")
    tasks, coverage = select_external(_rows(data["sources"]["questions"]["path"]),
                                     _rows(data["sources"]["answers"]["path"]), config["subset_limit"])
    if data != _manifest(config, data["config"], data["sources"], coverage):
        raise ValueError("External selection or metadata differs from pinned sources")
    return tasks, data


def external_messages(task, protocol):
    if protocol not in PROTOCOLS:
        raise ValueError("External evaluation supports legacy or native single calls only")
    if protocol == "legacy":
        system = ('Select exactly one function call for the request. Output only one JSON object '
                  '{"type":"call","tool":"function_name","arguments":{...}}. '
                  'Use the supplied schema; no explanation or final answer. Functions: ' + encode_json([task["function"]]))
        kwargs = {}
    else:
        system = ('Select exactly one function call for the request using the native tool-call format. '
                  'Use the supplied schema; no explanation or final answer. Only one call is allowed.')
        kwargs = {"tools": [{"type": "function", "function": task["function"]}]}
    return [{"role": "system", "content": system}, {"role": "user", "content": task["user"]}], kwargs


def score_call(task, raw, protocol):
    if protocol not in PROTOCOLS:
        raise ValueError("Unsupported external protocol")
    result = {"task_id": task["task_id"], "matched": False, "format_valid": False, "failure": "invalid_format"}
    try:
        if not isinstance(raw, str):
            raise ValueError("Prediction must contain raw text")
        action = parse_action(strict_json_loads(raw)) if protocol == "legacy" else parse_model_action(raw, protocol)
        if action["type"] != "call":
            raise ValueError("Expected exactly one function call")
    except (ValueError, TypeError):
        return result
    result["format_valid"] = True
    if action["tool"] != task["function"]["name"]:
        result["failure"] = "wrong_function"
        return result
    parameters = task["function"]["parameters"]
    arguments, candidates = action["arguments"], task["candidates"]
    if not arguments.keys() <= candidates.keys():
        result["failure"] = "unexpected_argument"
        return result
    for key, values in candidates.items():
        if key not in arguments:
            if key in parameters.get("required", []) or "" not in values:
                result["failure"] = "missing_argument"
                return result
        elif (not _typed(arguments[key], parameters["properties"][key]["type"])
              or not any(value != "" and equal(arguments[key], value) for value in values)):
            result["failure"] = "wrong_argument"
            return result
    result.update(matched=True, failure=None)
    return result


def score_rows(tasks, predictions, protocol):
    expected, actual = _indexed(tasks, "task_id"), _indexed(predictions, "task_id")
    if not expected or actual.keys() != expected.keys():
        raise ValueError("External predictions must cover every selected task exactly once")
    results = []
    for key, task in expected.items():
        row = actual[key]
        if row.get("generation_failure") is not None:
            if row["generation_failure"] != "context_limit" or row.get("raw_output") != "":
                raise ValueError("Unknown external generation failure evidence")
            result = {"task_id": key, "matched": False, "format_valid": False, "failure": "context_limit"}
        else:
            result = score_call(task, row.get("raw_output"), protocol)
        results.append(result)
    matches, formatted = sum(r["matched"] for r in results), sum(r["format_valid"] for r in results)
    return {"metric": METRIC, "metric_version": METRIC_VERSION, "tasks": len(tasks), "matches": matches,
            "match_rate": matches / len(tasks), "format_valid": formatted,
            "format_valid_rate": formatted / len(tasks), "failures": dict(sorted(Counter(r["failure"] for r in results if r["failure"]).items())),
            "results": results, "scope": "Strict static call matching on the selected subset; no functions executed; not an official BFCL score."}


def score_predictions(manifest, predictions_path, protocol="native", output=None):
    tasks, data = load_external(manifest)
    result = score_rows(tasks, _rows(predictions_path), protocol)
    result.update(protocol=protocol, manifest_sha256=sha256(manifest), predictions_sha256=sha256(predictions_path),
                  predictions=str(Path(predictions_path).resolve()), source_commit=data["commit"], evidence_type="provided_predictions")
    if output:
        protected = [manifest, predictions_path, data["config"], *[v["path"] for v in data["sources"].values()]]
        if Path(output).resolve() in {Path(p).resolve() for p in protected}:
            raise ValueError("Score output cannot overwrite input evidence")
        write_json(output, result)
    return result


def prediction_costs(predictions, config):
    """Validate recorded generation costs, keeping rejected prefixes separate."""
    if not predictions:
        raise ValueError("Missing external predictions")
    inputs = generated = rejected = capped = 0
    latencies = []
    for row in predictions:
        counts, ids = row["token_counts"], row["generated_token_ids"]
        latency = row["latency_seconds"]
        if (type(counts.get("input_tokens")) is not int or counts["input_tokens"] <= 0
                or type(counts.get("generated_tokens")) is not int or not isinstance(ids, list)
                or counts["generated_tokens"] != len(ids) or len(ids) > config["max_new_tokens"]
                or any(type(token) is not int or token < 0 for token in ids)
                or type(latency) not in {int, float} or not math.isfinite(latency) or latency < 0
                or type(row.get("generation_cap_hit")) is not bool
                or row["generation_cap_hit"] != (len(ids) >= config["max_new_tokens"])):
            raise ValueError("Invalid external generation cost evidence")
        overflow = counts["input_tokens"] + config["max_new_tokens"] > config["max_length"]
        if row.get("generation_failure") == "context_limit":
            if ids or row["raw_output"] != "" or not overflow:
                raise ValueError("Invalid external context-limit evidence")
            rejected += counts["input_tokens"]
        elif row.get("generation_failure") is not None or overflow:
            raise ValueError("External generation violated the context allowance")
        else:
            inputs += counts["input_tokens"]
        generated += len(ids)
        capped += row["generation_cap_hit"]
        latencies.append(latency)
    return {"total_input_tokens": inputs, "rejected_context_input_tokens": rejected,
            "total_generated_tokens": generated, "generation_cap_hits": capped,
            "mean_latency_seconds": sum(latencies) / len(latencies),
            "cost_scope": "Generated-prefix tokens exclude rejected context-limit prefixes; rejected input lengths are reported separately."}


def external_comparison(rows):
    """Keep static external metrics separate from all execution success rates."""
    runs = []
    for row in rows:
        if row["kind"] != "external_eval":
            continue
        result = {key: row[key] for key in ("run_id", "status", "protocol", "record")}
        if row["status"] == "completed":
            record_path = Path(row["record"])
            record = strict_json_loads(record_path.read_text())
            directory = record_path.parent
            if any(record.get(k) != row[k] for k in ("run_id", "kind", "status", "protocol")):
                raise ValueError("External run summary differs from its record")
            if sha256(record["manifest"]) != record["manifest_sha256"]:
                raise ValueError("External run manifest checksum mismatch")
            if sha256(record["config"]) != record["config_sha256"]:
                raise ValueError("External run model configuration checksum mismatch")
            for name in ("metrics.json", "predictions.jsonl"):
                if sha256(directory / name) != record.get("output_sha256", {}).get(name):
                    raise ValueError("External run output checksum mismatch")
            metrics = strict_json_loads((directory / "metrics.json").read_text())
            tasks, _ = load_external(record["manifest"])
            predictions = _rows(directory / "predictions.jsonl")
            checked = score_rows(tasks, predictions, record["protocol"])
            checked.update(prediction_costs(predictions, strict_json_loads(Path(record["config"]).read_text())))
            if any(metrics.get(k) != v for k, v in checked.items()):
                raise ValueError("External metrics disagree with preserved predictions")
            if metrics.get("predictions_sha256") != sha256(directory / "predictions.jsonl"):
                raise ValueError("External prediction evidence checksum mismatch")
            if (metrics.get("evidence_type") != "model_generated_static_calls"
                    or metrics.get("protocol") != record["protocol"]
                    or metrics.get("manifest_sha256") != record["manifest_sha256"]):
                raise ValueError("External metric provenance differs from model run")
            result.update({k: metrics[k] for k in ("metric", "metric_version", "tasks", "matches", "match_rate", "format_valid_rate",
                          "total_input_tokens", "total_generated_tokens", "mean_latency_seconds")})
        runs.append(result)
    return {"metric": METRIC, "metric_version": METRIC_VERSION, "completed_runs": sum(r["status"] == "completed" for r in runs),
            "runs": runs, "scope": "External scalar-parameter static calls, kept separate from sandbox task execution and official BFCL scores."}

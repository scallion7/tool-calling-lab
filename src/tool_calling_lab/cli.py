import argparse
import json

from .io import write_json


def main():
    parser = argparse.ArgumentParser(description="Tool-calling lab")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="Portable CPU reference checks; no model inference")
    demo = commands.add_parser("demo", help="Reference execution, saved real outputs, or supervised live inference")
    demo.add_argument("--mode", choices=["reference", "saved", "live"], default="reference")
    demo.add_argument("--scenario", choices=["lookup", "dependency", "retry"], default="retry")
    demo.add_argument("--variant", choices=["reference", "omit_retry", "wrong_answer"], default="reference")
    demo.add_argument("--root", default="~/artifacts/tool-calling-lab")
    demo.add_argument("--run-id")
    demo.add_argument("--task-id")
    demo.add_argument("--budget", default="configs/budget.json")
    demo.add_argument("--config", default="configs/model.json")
    demo.add_argument("--protocol", choices=["legacy", "native"], default="native")
    demo.add_argument("--prompt-profile", choices=["standard", "retry_explicit"], default="standard")
    demo.add_argument("--adapter")
    demo.add_argument("--hours", type=float, default=.1)
    serve = commands.add_parser("serve-demo", help="Loopback-only read-only evidence viewer; never starts a model")
    serve.add_argument("--comparison", help="Open a comparison JSON and verify its saved cases offline")
    serve.add_argument("--root", default="~/artifacts/tool-calling-lab")
    serve.add_argument("--report", help="Override the canonical experiment report")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    external = commands.add_parser("external-fetch", help="Verify public benchmark cache; downloading is opt-in")
    external.add_argument("--root", default="~/artifacts/tool-calling-lab")
    external.add_argument("--manifest", default="data/manifests/external.json")
    external.add_argument("--config", default="configs/external.json")
    external.add_argument("--download", action="store_true")
    score = commands.add_parser("external-score", help="Strict static call matching, not tool execution or official BFCL score")
    score.add_argument("--manifest", default="data/manifests/external.json")
    score.add_argument("--predictions", required=True)
    score.add_argument("--protocol", choices=["legacy", "native"], default="native")
    score.add_argument("--output")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--output", default="reports/environment.json")
    data = commands.add_parser("build-data")
    data.add_argument("--root", default="~/artifacts/tool-calling-lab")
    data.add_argument("--manifest", default="data/manifests/synthetic.json")
    holdout = commands.add_parser("build-holdout")
    holdout.add_argument("--root", default="~/artifacts/tool-calling-lab")
    holdout.add_argument("--manifest", default="data/manifests/holdout.json")
    research = commands.add_parser("build-research-data")
    research.add_argument("--root", default="~/artifacts/tool-calling-lab")
    research.add_argument("--manifest", default="data/manifests/research.json")
    remediation = commands.add_parser("build-remediation-data")
    remediation.add_argument("--root", default="~/artifacts/tool-calling-lab")
    remediation.add_argument("--manifest", default="data/manifests/remediation.json")
    retry = commands.add_parser("build-retry-data")
    retry.add_argument("--root", default="~/artifacts/tool-calling-lab")
    retry.add_argument("--manifest", default="data/manifests/retry.json")
    prompt = commands.add_parser("build-prompt-data")
    prompt.add_argument("--root", default="~/artifacts/tool-calling-lab")
    prompt.add_argument("--manifest", default="data/manifests/prompt.json")
    reliability = commands.add_parser("build-reliability-data")
    reliability.add_argument("--root", default="~/artifacts/tool-calling-lab")
    reliability.add_argument("--manifest", default="data/manifests/reliability.json")
    prompt_check = commands.add_parser("check-prompt-inputs", help="CPU-only reference and cached tokenizer preflight")
    prompt_check.add_argument("--root", default="~/artifacts/tool-calling-lab")
    prompt_check.add_argument("--manifest", default="data/manifests/prompt.json")
    prompt_check.add_argument("--config", default="configs/model.json")
    review = commands.add_parser("inspect-task", aliases=["review-task"], help="Display a task from a verified dataset")
    review.add_argument("--manifest", default="data/manifests/research.json")
    review.add_argument("--task-id", required=True)
    quality = commands.add_parser("audit-data")
    quality.add_argument("--manifests", nargs="+", default=["data/manifests/synthetic.json", "data/manifests/holdout.json",
                                                           "data/manifests/research.json", "data/manifests/remediation.json",
                                                           "data/manifests/retry.json", "data/manifests/prompt.json",
                                                           "data/manifests/reliability.json"])
    quality.add_argument("--output", default="reports/data_quality.json")
    case = commands.add_parser("show-case")
    case.add_argument("--root", default="~/artifacts/tool-calling-lab")
    case.add_argument("--run-id", required=True)
    case.add_argument("--task-id", required=True)
    run = commands.add_parser("run")
    run.add_argument("--run-id", required=True)
    run.add_argument("--kind", choices=["witness", "probe", "eval", "external_eval", "train"], required=True)
    run.add_argument("--budget", default="configs/budget.json")
    run.add_argument("--config", default="configs/model.json")
    run.add_argument("--manifest", default="data/manifests/synthetic.json")
    run.add_argument("--hours", type=float, default=2)
    run.add_argument("--strategy", choices=["random", "error", "diverse", "random_added", "targeted_added",
                                          "clean_random", "retry_random", "mix_random", "mix_focused"], default="random")
    run.add_argument("--split", choices=["train", "dev", "test", "unseen_test", "recovery_test"], default="dev")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--selection-seed", type=int)
    run.add_argument("--campaign")
    run.add_argument("--adapter")
    run.add_argument("--checkpoint-every", type=int, help="Save training state every N optimizer steps")
    run.add_argument("--stop-after-steps", type=int, help="Pause training at an absolute optimizer step")
    run.add_argument("--resume-from", help="Resume the latest checkpoint of a prior training run ID")
    run.add_argument("--dev-errors")
    run.add_argument("--pool-errors")
    run.add_argument("--limit-tasks", type=int)
    run.add_argument("--protocol", choices=["legacy", "explicit_json", "native", "native_multi"], default="legacy")
    run.add_argument("--prompt-profile", choices=["standard", "retry_explicit"], default="standard")
    report = commands.add_parser("report")
    report.add_argument("--root", default="~/artifacts/tool-calling-lab")
    comparison = commands.add_parser("compare", help="Evaluate two model versions on the same tool tasks")
    comparison.add_argument("--baseline", required=True, help="Model config JSON, prediction JSONL, run directory, or reference")
    comparison.add_argument("--candidate", required=True, help="Same formats as baseline; omit-retry demonstrates a regression")
    inputs = comparison.add_mutually_exclusive_group()
    inputs.add_argument("--junit", help="pytest JUnit XML with embedded failure logs")
    inputs.add_argument("--tasks", help="Task JSONL; defaults to the three portable demo scenarios")
    comparison.add_argument("--fail-on-regression", action="store_true", help="Return 1 if any task regresses")
    regression = commands.add_parser("replay-regression", help="Replay the first regression offline from a comparison JSON")
    regression.add_argument("report")
    regression.add_argument("--task-id", help="Replay any preserved comparison case")
    replay = commands.add_parser("replay-eval")
    replay.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    if args.command == "smoke":
        from .smoke import run_smoke
        print(json.dumps(run_smoke(), ensure_ascii=False, indent=2))
    elif args.command == "demo":
        from .demo import reference_demo, saved_demo, live_demo
        if args.mode == "reference":
            result = reference_demo(args.scenario, args.variant)
        elif args.mode == "saved":
            if not args.run_id or not args.task_id:
                parser.error("saved demo requires --run-id and --task-id")
            result = saved_demo(args.root, args.run_id, args.task_id)
        else:
            if not args.run_id:
                parser.error("live demo requires a unique --run-id")
            result = live_demo(args.scenario, args.run_id, budget=args.budget, config=args.config,
                               protocol=args.protocol, prompt_profile=args.prompt_profile,
                               adapter=args.adapter, hours=args.hours)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "serve-demo":
        from .demo_server import serve_demo
        serve_demo(args.root, args.report, args.host, args.port, args.comparison)
    elif args.command == "external-fetch":
        from .external import fetch_external
        print(json.dumps(fetch_external(args.root, args.manifest, args.config, download=args.download), ensure_ascii=False, indent=2))
    elif args.command == "external-score":
        from .external import score_predictions
        print(json.dumps(score_predictions(args.manifest, args.predictions, args.protocol, args.output), ensure_ascii=False, indent=2))
    elif args.command == "inspect":
        from .environment import inspect_environment
        result = inspect_environment()
        write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "build-data":
        from .data import build_dataset
        print(json.dumps(build_dataset(args.root, args.manifest), ensure_ascii=False, indent=2))
    elif args.command == "run":
        from .runtime import supervise
        supervise(args)
    elif args.command == "build-holdout":
        from .holdout import build_holdout
        print(json.dumps(build_holdout(args.root, args.manifest), ensure_ascii=False, indent=2))
    elif args.command == "build-research-data":
        from .research_data import build_research_dataset
        print(json.dumps(build_research_dataset(args.root, args.manifest), ensure_ascii=False, indent=2))
    elif args.command in ("inspect-task", "review-task"):
        from .review import inspect_task
        print(json.dumps(inspect_task(args.manifest, args.task_id), ensure_ascii=False, indent=2))
    elif args.command == "build-remediation-data":
        from .remediation_data import build_remediation_dataset
        result = build_remediation_dataset(args.root, args.manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "build-retry-data":
        from .retry_data import build_retry_dataset
        result = build_retry_dataset(args.root, args.manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "build-reliability-data":
        from .reliability_data import build_reliability_data
        print(json.dumps(build_reliability_data(args.root, args.manifest), ensure_ascii=False, indent=2))
    elif args.command == "build-prompt-data":
        from .prompt_data import build_prompt_data
        result = build_prompt_data(args.root, args.manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "check-prompt-inputs":
        from .prompt_preflight import check_prompt_inputs
        print(json.dumps(check_prompt_inputs(args.root, args.manifest, args.config), ensure_ascii=False, indent=2))
    elif args.command == "audit-data":
        from .review import quality_audit
        result = quality_audit(args.manifests)
        write_json(args.output, result)
        print(json.dumps({k: result[k] for k in ("status", "tasks_checked", "finding_counts")}, ensure_ascii=False, indent=2))
    elif args.command == "show-case":
        from .diagnostics import show_case
        print(json.dumps(show_case(args.root, args.run_id, args.task_id), ensure_ascii=False, indent=2))
    elif args.command == "report":
        from .reporting import collect
        print(json.dumps(collect(args.root), ensure_ascii=False, indent=2))
    elif args.command in ("compare", "replay-regression"):
        from .comparison import compare, replay_regression
        try:
            result = (compare(args.baseline, args.candidate, args.tasks, args.junit) if args.command == "compare"
                      else replay_regression(args.report, args.task_id))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == "compare" and args.fail_on_regression and result["regressed_task_ids"]:
            raise SystemExit(1)
    elif args.command == "replay-eval":
        from .replay import replay
        print(json.dumps(replay(args.run_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

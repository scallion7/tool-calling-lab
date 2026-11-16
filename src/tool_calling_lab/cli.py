import argparse
import json

from .io import write_json


def main():
    parser = argparse.ArgumentParser(description="Tool-calling lab")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--output", default="reports/environment.json")
    data = commands.add_parser("build-data")
    data.add_argument("--root", default="~/artifacts/tool-calling-lab")
    data.add_argument("--manifest", default="data/manifests/synthetic.json")
    args = parser.parse_args()
    if args.command == "inspect":
        from .environment import inspect_environment
        result = inspect_environment()
        write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "build-data":
        from .data import build_dataset
        print(json.dumps(build_dataset(args.root, args.manifest), ensure_ascii=False, indent=2))

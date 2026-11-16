import argparse
import json

from .io import write_json


def main():
    parser = argparse.ArgumentParser(description="Tool-calling lab")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--output", default="reports/environment.json")
    args = parser.parse_args()
    if args.command == "inspect":
        from .environment import inspect_environment
        result = inspect_environment()
        write_json(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))

"""Build a wheel and verify it in a fresh CPU environment outside the checkout.

Temporary build/install files are removed after validation. Nothing is copied
to a second report or permanent environment. Use --offline with a warm uv cache.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    env["PYTHONNOUSERSITE"] = "1"
    network = ["--offline"] if args.offline else []
    with TemporaryDirectory(prefix="tool-lab-install-") as temporary:
        work = Path(temporary)
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(work / "dist"), *network],
                       cwd=repository, env=env, check=True)
        wheels = list((work / "dist").glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError("Expected exactly one built wheel")
        environment = work / "env"
        subprocess.run(["uv", "venv", "--python", sys.executable, str(environment), *network],
                       cwd=work, env=env, check=True)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheels[0]), *network],
                       cwd=work, env=env, check=True)
        smoke = subprocess.run([str(python), "-I", "-m", "tool_calling_lab.cli", "smoke"],
                               cwd=work, env=env, text=True, capture_output=True, check=True)
        result = json.loads(smoke.stdout)
        if result["status"] != "passed" or result["model_inference"]:
            raise ValueError("Installed-wheel smoke failed")
        code = """from importlib.resources import files
import importlib.util
import tool_calling_lab
assert importlib.util.find_spec('torch') is None
assert importlib.util.find_spec('transformers') is None
page=files('tool_calling_lab').joinpath('static/demo.html').read_text()
assert '<html' in page.lower()
from tool_calling_lab.demo import catalog, project_summary, saved_demo
from tool_calling_lab.comparison import compare
from pathlib import Path
empty = Path.cwd() / 'no-server-artifacts'
for pair in catalog(empty)['saved_comparisons']:
    for side in ('left', 'right'):
        ref = pair[side]
        trace = saved_demo(empty, ref['run_id'], ref['task_id'])
        assert trace['sources']['artifact'] == 'packaged_excerpt'
        if pair['id'] == 'recovery':
            assert trace['success'] is (side == 'right')
summary = project_summary()
assert Path(summary['source']).is_relative_to(Path(tool_calling_lab.__file__).parent)
import sys
assert summary['source_sha256'] == sys.argv[1]
assert summary['r6']['assessment'] and summary['r6']['comparisons']
assert compare('reference', 'omit-retry')['regressed_task_ids'] == ['demo-retry']
print(tool_calling_lab.__file__)
"""
        report_hash = hashlib.sha256((repository / "reports/experiments.json").read_bytes()).hexdigest()
        installed = subprocess.run([str(python), "-I", "-c", code, report_hash], cwd=work, env=env,
                                   text=True, capture_output=True, check=True)
        if str(environment) not in installed.stdout:
            raise ValueError("Import leaked back to source checkout")
        subprocess.run([str(python), "-I", "-m", "tool_calling_lab.cli", "--help"],
                       cwd=work, env=env, capture_output=True, check=True)
        print(json.dumps({"status": "passed", "installed_wheel": wheels[0].name,
                          "reference_checks": result["checks_passed"], "torch_installed": False,
                          "portable_model_traces": 6, "packaged_r6_report": True, "static_page_packaged": True, "outside_checkout": True,
                          "temporary_files_removed_on_exit": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Reproduce the held-out pytest failures against historical source commits."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from tool_calling_lab.test_diagnosis import junit_tasks


ROOT = Path(__file__).resolve().parents[1]
FIXES = (
    ("c6941f2", "tests/test_sandbox.py::test_numeric_equivalence_without_boolean_coercion"),
    ("da17124", "tests/test_remediation_analysis.py::test_complete_matrix_keeps_seed_and_category_denominators"),
    ("2eb36e6", "tests/test_test_diagnosis.py::test_all_regressions_in_report_and_viewer_including_legacy_reports"),
)
OUTPUT = ROOT / "examples/test_diagnosis/holdout.xml"


def checkout(revision, directory):
    directory.mkdir()
    with subprocess.Popen(["git", "archive", revision], cwd=ROOT, stdout=subprocess.PIPE) as archive:
        subprocess.run(["tar", "-x", "-C", directory], stdin=archive.stdout, check=True)
        if archive.wait():
            raise ValueError(f"Could not read {revision}")


def collect(directory, node, label, expect_failure):
    xml = directory / "junit.xml"
    env = os.environ | {"PYTHONPATH": str(directory / "src"), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                        "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider",
                             "-o", f"junit_suite_name={label}", f"--junitxml={xml}", node],
                            cwd=directory, env=env)
    if result.returncode != int(expect_failure):
        raise ValueError(f"{label} returned pytest status {result.returncode}")
    suite = ET.parse(xml).getroot().find("testsuite")
    if (suite.get("tests"), suite.get("errors"), suite.get("failures")) != ("1", "0", str(int(expect_failure))):
        raise ValueError(f"{label} has unexpected test counts")
    for element in suite.iter():
        for key in ("hostname", "timestamp", "time"):
            element.attrib.pop(key, None)
    return suite


def main():
    root = ET.Element("testsuites")
    with TemporaryDirectory(prefix="tool-lab-junit-") as scratch:
        scratch = Path(scratch)
        for fixed, node in FIXES:
            before, after = scratch / f"{fixed}-before", scratch / f"{fixed}-after"
            checkout(f"{fixed}^", before)
            checkout(fixed, after)
            test_file = node.split("::", 1)[0]
            shutil.copyfile(after / test_file, before / test_file)
            root.append(collect(before, node, f"{fixed}^", expect_failure=True))
            collect(after, node, fixed, expect_failure=False)
        temp_output = scratch / OUTPUT.name
        ET.indent(root)
        ET.ElementTree(root).write(temp_output, encoding="utf-8", xml_declaration=True)
        if len(junit_tasks(temp_output)) != 2 * len(FIXES):
            raise ValueError("The holdout must contain one clean/fault pair per historical test")
        OUTPUT.write_bytes(temp_output.read_bytes())
        print(f"Recorded {len(FIXES)} historical failures in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

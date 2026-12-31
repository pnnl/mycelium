"""Test contract: a bare pytest run at the repository root collects only the tests and evals suites.

How: copy the shipped pyproject.toml and root conftest.py into a disposable project that holds one
gate test under each intended root and a generated archive whose test file raises at import, then
collect with no path argument in a fresh interpreter. A second case runs the same project with the
testpaths setting alone overridden to empty on the command line, leaving the copied files as shipped.
Out of scope: the full repository inventory, explicitly named paths, runs started in a subdirectory,
and the separate bundle and browser runners.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


pytestmark = pytest.mark.gate

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
GATE_TEST_SOURCE = """import pytest

pytestmark = pytest.mark.gate


def test_intended_suite():
    pass
"""
INTENDED_NODE_IDS = [
    "evals/test_evals_suite.py::test_intended_suite",
    "tests/test_tests_suite.py::test_intended_suite",
]
# An archived repository copy has its own tests directory, so that name alone must not admit it.
ARCHIVED_TEST = "artifacts/generated-archive/tests/test_archived_copy.py"
ARCHIVE_IMPORT_ERROR = "generated archive was imported by default discovery"
# pytest's own override of one setting: an empty testpaths list is the same as declaring none, however
# the shipped file lays the list out.
WITHOUT_DISCOVERY_BOUND = ["-o", "testpaths="]


def build_project(project: Path) -> None:
    """Copy the shipped configuration at test time, so the run exercises it and not a paraphrase."""
    shutil.copy(REPOSITORY_ROOT / "pyproject.toml", project)
    shutil.copy(REPOSITORY_ROOT / "conftest.py", project)
    write_source(project / "tests/test_tests_suite.py", GATE_TEST_SOURCE)
    write_source(project / "evals/test_evals_suite.py", GATE_TEST_SOURCE)
    write_source(project / ARCHIVED_TEST, f"raise RuntimeError({ARCHIVE_IMPORT_ERROR!r})\n")


def write_source(path: Path, source: str) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(source)


def run_default_discovery(project: Path, overrides: list[str]) -> subprocess.CompletedProcess:
    """Collect from the project root with no path argument, in quiet mode so each node is one line.

    The environment holds only the executable search path, which keeps provider credentials and
    pytest overrides such as PYTEST_ADDOPTS out of the run. Bytecode and the pytest cache are
    switched off so the run writes nothing into the project.
    """
    command = [sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    command += overrides
    environment = {"PATH": os.environ.get("PATH", os.defpath)}
    return subprocess.run(command, cwd=project, env=environment, text=True, capture_output=True, timeout=120)


def sorted_node_ids(output: str) -> list[str]:
    return sorted(line for line in output.splitlines() if "::" in line)


def discovery_report(result: subprocess.CompletedProcess) -> str:
    return f"exit status {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_bare_run_collects_only_the_tests_and_evals_roots(tmp_path):
    """Default collection under the shipped configuration leaves the archive alone: its test file
    raises on import, so its message must not appear anywhere in the output. The run lists exactly the
    one gate test placed under tests/ and the one under evals/, in any order, and exits with pytest's
    clean status."""
    build_project(tmp_path)

    result = run_default_discovery(tmp_path, overrides=[])

    report = discovery_report(result)
    assert ARCHIVE_IMPORT_ERROR not in result.stdout + result.stderr, report
    assert sorted_node_ids(result.stdout) == INTENDED_NODE_IDS, report
    assert result.returncode == pytest.ExitCode.OK, report


def test_bare_run_imports_the_archive_once_the_bound_is_removed(tmp_path):
    """With the testpaths setting overridden to empty for this one run, and the copied configuration
    file left as shipped, the same bare run walks into the archive. The test passes when pytest reports
    the archive's import error as a collection error and exits with its interrupted status. This
    controlled fault shows that the bound is what keeps the first test green."""
    build_project(tmp_path)

    result = run_default_discovery(tmp_path, overrides=WITHOUT_DISCOVERY_BOUND)

    report = discovery_report(result)
    assert f"ERROR collecting {ARCHIVED_TEST}" in result.stdout, report
    assert ARCHIVE_IMPORT_ERROR in result.stdout, report
    assert result.returncode == pytest.ExitCode.INTERRUPTED, report

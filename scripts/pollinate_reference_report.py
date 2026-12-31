"""Turn Pollinate eval JUnit XML into the reference report later tasks compare against.

Pollinate v4's plan asks each task that changes what a model is shown to compare
its runs with a reference recorded before any change. This script reads the
JUnit files of those runs and writes one report: per case, how many runs passed,
with the kinds of non-pass that say nothing about the system's judgment — a
provider refusal, a reply that broke the response schema, a grader reply that
could not be parsed — counted apart from a real failure.

Entry point: `python scripts/pollinate_reference_report.py --out <dir>
--model <id> <junit.xml>...`, which writes `report.json` and `report.md` into
the output directory.

The model matters to every number here, so `--model` is required and recorded.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ElementTree
from collections import defaultdict
from pathlib import Path

REFUSAL_MARKERS = ("LLMRefusalError", "Stop reason: refusal")
MALFORMED_MARKERS = ("Schema violation at $", "Failed to parse LLM response")
# The grader's own reply, which arrives through the same parser as the batch's.
JUDGE_ERROR_MARKER = 'Failed to parse LLM response as JSON object. Response: {"grades"'


def main() -> None:
    args = _parse_args()
    outcomes = defaultdict(list)
    for path in args.junit:
        for case_name, outcome in _read_junit(path):
            outcomes[case_name].append(outcome)
    report = {
        "commit": _git_commit(),
        "tree": " with uncommitted changes" if _tree_is_dirty() else "",
        "model": args.model,
        "junit_files": [str(path) for path in args.junit],
        "cases": {
            name: _case_summary(results)
            for name, results in sorted(outcomes.items())
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    (args.out / "report.md").write_text(_render_markdown(report))
    print(f"wrote {args.out / 'report.json'} and {args.out / 'report.md'}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("junit", nargs="+", type=Path, help="JUnit XML files, one per run")
    parser.add_argument("--out", required=True, type=Path, help="directory for report.json and report.md")
    parser.add_argument("--model", required=True, help="Bedrock model id the runs used")
    return parser.parse_args()


def _read_junit(path: Path) -> list[tuple[str, dict]]:
    root = ElementTree.parse(path).getroot()
    return [(_case_name(element), _outcome(element)) for element in root.iter("testcase")]


def _case_name(element: ElementTree.Element) -> str:
    name = element.get("name", "")
    classname = element.get("classname", "").rsplit(".", 1)[-1]
    return f"{classname}::{name}"


def _outcome(element: ElementTree.Element) -> dict:
    """Classify one testcase, separating the kinds of non-pass that carry no
    information about the system's judgment."""
    properties = {
        item.get("name", ""): item.get("value", "")
        for item in element.iter("property")
    }
    for tag, status in (("failure", "failed"), ("error", "error"), ("skipped", "skipped")):
        found = element.find(tag)
        if found is None:
            continue
        if "xfail" in (found.get("type") or ""):
            return {"status": "xfailed", "properties": properties}
        detail = (found.get("message") or "") + (found.text or "")
        return {"status": _status_from_detail(detail, status), "properties": properties}
    return {"status": "passed", "properties": properties}


def _status_from_detail(detail: str, status: str) -> str:
    if any(marker in detail for marker in REFUSAL_MARKERS):
        return "refused"
    if JUDGE_ERROR_MARKER in detail:
        return "judge_error"
    if any(marker in detail for marker in MALFORMED_MARKERS):
        return "malformed"
    return status


def _case_summary(results: list[dict]) -> dict:
    statuses = [result["status"] for result in results]
    properties = [result["properties"] for result in results if result["properties"]]
    summary = {
        "runs": len(statuses),
        "passed": statuses.count("passed"),
        "failed": statuses.count("failed") + statuses.count("error"),
        "refused": statuses.count("refused"),
        "malformed": statuses.count("malformed"),
        "judge_error": statuses.count("judge_error"),
        "xfailed": statuses.count("xfailed"),
        "skipped": statuses.count("skipped"),
        "statuses": statuses,
    }
    if properties:
        summary["properties"] = properties
    return summary


def _render_markdown(report: dict) -> str:
    lines = [
        "# Pollinate v4 reference results",
        "",
        f"Commit `{report['commit']}`{report['tree']}, model `{report['model']}`.",
        "The commit is this report's HEAD, which need not be the commit the runs",
        "were made on; the reference README states what was in the tree.",
        "",
        "`Passed` is the count the plan's unchanged rule reads. Runs are pooled",
        "across the JUnit files given, so a denominator above three means a case",
        "was rerun. Three columns are not failures of the system's judgment and",
        "should be rerun before a comparison: `refused`, where the provider",
        "returned no content; `malformed`, where the batch reply broke the response",
        "schema; and `judge error`, where the grader's own reply could not be",
        "parsed. `Expected fail` is a case marked expected-to-fail that did fail.",
        "",
        "| Case | Passed | Failed | Refused | Malformed | Judge error | Expected fail | Skipped |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, summary in report["cases"].items():
        lines.append(
            f"| `{name}` | {summary['passed']}/{summary['runs']} | "
            f"{summary['failed']} | {summary['refused']} | {summary['malformed']} | "
            f"{summary['judge_error']} | {summary['xfailed']} | {summary['skipped']} |"
        )
    lines.extend(["", _render_properties(report), ""])
    return "\n".join(lines)


def _render_properties(report: dict) -> str:
    recorded = [
        f"- `{name}`: " + "; ".join(_rendered_property(item) for item in summary["properties"])
        for name, summary in report["cases"].items()
        if "properties" in summary
    ]
    if not recorded:
        return ""
    return "\n".join(["## Recorded observations", "", *recorded])


def _rendered_property(item: dict) -> str:
    """Render one recorded property, unwrapping a JSON string value so the
    report does not show escaped JSON inside JSON."""
    return "; ".join(f"{key} = {_unwrapped(value)}" for key, value in item.items())


def _unwrapped(value: str) -> str:
    try:
        return json.dumps(json.loads(value), sort_keys=True)
    except (TypeError, ValueError):
        return value


def _git_commit() -> str:
    return _git(["rev-parse", "HEAD"]) or "unknown"


def _tree_is_dirty() -> bool:
    return bool(_git(["status", "--porcelain"]))


def _git(arguments: list[str]) -> str:
    """Return git's output, or "" when git is missing or the command fails."""
    try:
        return subprocess.run(
            ["git", *arguments], capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


if __name__ == "__main__":
    main()

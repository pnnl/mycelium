#!/usr/bin/env python3
"""Cross-run rollup of OPAL eval grade artifacts.

Reads one or more completed simulation workspaces and prints means/pass-rates
for thread-grade categories, sprint qualitative-grade categories, sprint scalar
counters, and scenario junction pass rates. Stdout-first so the output is easy
to paste into an issue or MR; no JSON files are written by this script.

Usage:

    python scripts/summarize_eval_runs.py store/sim/scenario_*

Each positional argument is a workspace directory (the path that
`run_sprint.py` writes — contains `grades/thread_*.json`, `grades/sprint.json`,
and optionally `grades/junctions_*.json`). Shell globs are supported by the
shell, not by this script.

Workspaces with no `grades/` directory are skipped with a note. Workspaces
where a particular file is missing or unreadable contribute nothing to that
file's tally but do not abort the run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean


_THREAD_GRADE_CATEGORIES = (
    "user_experience",
    "recommendation_adoption",
    "background_task_quality",
    "tag_inference_quality",
    "idea_generation_quality",
    "engagement_quality",
)

_SPRINT_QUALITATIVE_CATEGORIES = (
    "semantic_cross_connection_quality",
    "autonomous_search_expansion_quality",
    "team_idea_generation_quality",
)

_SPRINT_SCALAR_NUMERIC = (
    "time_to_first_useful_result",
    "cross_user_flow_count",
    "cross_user_acknowledged_count",
    "cross_user_acknowledgment_rate",
)

_SPRINT_SCALAR_BOOL = (
    "novel_result_emerged",
    "novelty_from_cross_user",
)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _collect_thread_scores(workspaces: list[Path]) -> dict[str, list[float]]:
    """Cross-run mean per thread-grade category. Threads that errored or
    were refused (could_not_grade=True, see #48) contribute nothing —
    per the spec, refusals are treated as missing rather than zero, so
    they neither lift nor pull the mean."""
    by_cat: dict[str, list[float]] = {c: [] for c in _THREAD_GRADE_CATEGORIES}
    for ws in workspaces:
        for path in sorted((ws / "grades").glob("thread_*.json")):
            grade = _read_json(path)
            if not grade or "error" in grade or grade.get("could_not_grade"):
                continue
            for cat in _THREAD_GRADE_CATEGORIES:
                detail = grade.get(cat) or {}
                score = detail.get("score")
                if isinstance(score, (int, float)):
                    by_cat[cat].append(float(score))
    return by_cat


def _collect_sprint_grades(workspaces: list[Path]) -> list[dict]:
    """Sprint grades for cross-run aggregation. Skips errored or refused
    sprints (could_not_grade=True, see #48) so they do not contribute to
    means as zeros."""
    sprints = []
    for ws in workspaces:
        grade = _read_json(ws / "grades" / "sprint.json")
        if grade and "error" not in grade and not grade.get("could_not_grade"):
            sprints.append(grade)
    return sprints


def _collect_junctions(workspaces: list[Path]) -> dict:
    """Aggregate junction pass rates across runs.

    Per-junction pass rate is computed within a scenario (a junction id is
    only meaningful within its scenario), so the return shape is
    {scenario_name: {junction_id: pass_rate, ...,
                     "_load_bearing_pass_rate": rate,
                     "_overall_pass_rate": rate,
                     "_runs": count}}.
    """
    by_scenario: dict[str, dict] = {}
    for ws in workspaces:
        for path in sorted((ws / "grades").glob("junctions_*.json")):
            report = _read_json(path)
            if not report:
                continue
            scenario = report.get("scenario", path.stem.removeprefix("junctions_"))
            bucket = by_scenario.setdefault(scenario, {"_runs": 0,
                                                       "_load_bearing": [],
                                                       "_overall": [],
                                                       "_junctions": {}})
            bucket["_runs"] += 1
            bucket["_load_bearing"].append(bool(report.get("load_bearing_passed")))
            bucket["_overall"].append(bool(report.get("passed")))
            for result in report.get("results", []):
                jid = result.get("junction_id")
                if not jid:
                    continue
                bucket["_junctions"].setdefault(jid, []).append(bool(result.get("passed")))
    return by_scenario


def _print_thread_section(by_cat: dict[str, list[float]]) -> None:
    print("Thread grade categories (mean across all graded threads)")
    print("-" * 60)
    for cat in _THREAD_GRADE_CATEGORIES:
        scores = by_cat[cat]
        if not scores:
            print(f"  {cat}: NA (no graded threads)")
            continue
        print(f"  {cat}: mean={mean(scores):.3f}  n={len(scores)}")
    print()


def _print_sprint_section(sprints: list[dict]) -> None:
    print(f"Sprint grades (n={len(sprints)})")
    print("-" * 60)
    if not sprints:
        print("  no sprint grades found.")
        print()
        return

    for cat in _SPRINT_QUALITATIVE_CATEGORIES:
        scores = []
        for s in sprints:
            detail = s.get(cat) or {}
            score = detail.get("score")
            if isinstance(score, (int, float)):
                scores.append(float(score))
        if not scores:
            print(f"  {cat}: NA")
        else:
            print(f"  {cat}: mean={mean(scores):.3f}  n={len(scores)}")

    for f in _SPRINT_SCALAR_NUMERIC:
        vals = [s[f] for s in sprints if isinstance(s.get(f), (int, float))]
        if vals:
            print(f"  {f}: mean={mean(vals):.3f}  n={len(vals)}")

    for f in _SPRINT_SCALAR_BOOL:
        vals = [bool(s.get(f)) for s in sprints if f in s]
        if vals:
            rate = sum(vals) / len(vals)
            print(f"  {f}: true_rate={rate:.3f}  n={len(vals)}")
    print()


def _print_junctions_section(by_scenario: dict) -> None:
    print("Scenario junctions (pass rate per junction across runs)")
    print("-" * 60)
    if not by_scenario:
        print("  no junction reports found.")
        print()
        return
    for scenario in sorted(by_scenario):
        bucket = by_scenario[scenario]
        runs = bucket["_runs"]
        lb_rate = sum(bucket["_load_bearing"]) / runs
        overall_rate = sum(bucket["_overall"]) / runs
        print(f"  {scenario}  (n={runs})")
        print(f"    load_bearing_passed: {lb_rate:.3f}")
        print(f"    overall passed:      {overall_rate:.3f}")
        for jid in sorted(bucket["_junctions"]):
            results = bucket["_junctions"][jid]
            rate = sum(results) / len(results)
            print(f"    {jid}: {rate:.3f}  ({sum(results)}/{len(results)})")
    print()


def _resolve_workspaces(paths: list[str]) -> list[Path]:
    """Filter to directories that look like a sim workspace.

    A workspace is "graded" if its grades/ subdir exists. Non-workspace
    arguments are reported and skipped — the script keeps going so a stray
    path in a shell glob doesn't abort the rollup.
    """
    out = []
    for p in paths:
        path = Path(p)
        if not path.is_dir():
            print(f"  (skipping {p}: not a directory)", file=sys.stderr)
            continue
        if not (path / "grades").is_dir():
            print(f"  (skipping {p}: no grades/ subdir)", file=sys.stderr)
            continue
        out.append(path)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "workspaces", nargs="+",
        help="One or more workspace directories under store/sim/.",
    )
    args = parser.parse_args()

    workspaces = _resolve_workspaces(args.workspaces)
    if not workspaces:
        print("No workspaces with grades/ found.", file=sys.stderr)
        return 1

    print(f"Summarizing {len(workspaces)} workspace(s):")
    for ws in workspaces:
        print(f"  - {ws}")
    print()

    _print_thread_section(_collect_thread_scores(workspaces))
    _print_sprint_section(_collect_sprint_grades(workspaces))
    _print_junctions_section(_collect_junctions(workspaces))
    return 0


if __name__ == "__main__":
    sys.exit(main())

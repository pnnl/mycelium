#!/usr/bin/env python3
"""
Run a sprint simulation end-to-end: sim → transcripts → thread grades →
sprint grade. Everything the run produces lands inside one workspace dir
under $data_root.

Requires Bedrock credentials (the sim and the graders both call LLMs).
    aws sso login

Usage:
    # Full run: sim + grade, new timestamped workspace.
    python scripts/run_sprint.py

    # Same, but skip LLM grading (keep transcripts only).
    python scripts/run_sprint.py --no-grade

    # Re-grade an existing workspace (no sim re-run). Useful when graders
    # flake on their first attempt or when grader code has been fixed.
    python scripts/run_sprint.py --grade-only --workspace sim/jeff_lummy_week1_20260422T092649Z

    # Regrade only the thread/sprint graders that previously errored.
    python scripts/run_sprint.py --grade-only --only-failed \\
        --workspace sim/jeff_lummy_week1_20260422T092649Z
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from evals.simulator.network import NetworkSimulator
from evals.simulator.graders import (
    grade_cross_user_flow_logic, grade_session_completeness,
    safe_grade_thread as _safe_grade_thread,
    safe_grade_sprint as _safe_grade_sprint,
)
from evals.simulator.junctions import write_scenario_junctions
from opal.project_config import ProjectConfig
from opal.core_utils import get_api_call_count, get_token_counts


# Thread-grade categories printed to stdout. Order is preserved in the log
# so eyeballing one run against another lines up vertically. Adding a new
# category here is the one place to update.
_THREAD_GRADE_CATEGORIES = (
    "user_experience",
    "recommendation_adoption",
    "background_task_quality",
    "tag_inference_quality",
    "idea_generation_quality",
    "engagement_quality",
)

# Sprint qualitative (GradeDetail) categories added in #36.
_SPRINT_QUALITATIVE_CATEGORIES = (
    "semantic_cross_connection_quality",
    "autonomous_search_expansion_quality",
    "team_idea_generation_quality",
)

# Sprint scalar fields worth surfacing on stdout. The full sprint.json
# carries everything; this list is just what's helpful at a glance.
_SPRINT_SCALAR_FIELDS = (
    "novel_result_emerged",
    "novelty_from_cross_user",
    "time_to_first_useful_result",
    "cross_user_flow_count",
    "cross_user_acknowledged_count",
    "cross_user_acknowledgment_rate",
)


def _format_thread_grade_line(session_id: str, grade: dict) -> str:
    """One-line summary of a thread grade across all known categories.

    Missing categories print as 'NA'; this happens when a grader was added
    after the workspace was written (re-grade path) or when the grader
    errored entirely. An errored thread is summarized by its error text
    rather than by a row of NAs. A could_not_grade thread (Bedrock
    refusal / empty-content on the grading prompt — see #48) is
    summarized by its refusal reason so the run output makes the skip
    visible without conflating it with a hard error.
    """
    if grade.get("could_not_grade"):
        return (
            f"  {session_id}: could_not_grade reason={grade.get('reason')!r} "
            f"stop_reason={grade.get('stop_reason')!r} "
            f"transcript_chars={grade.get('transcript_chars')}"
        )
    if "error" in grade:
        return f"  {session_id}: error={grade['error']}"
    parts = []
    for cat in _THREAD_GRADE_CATEGORIES:
        detail = grade.get(cat) or {}
        score = detail.get("score")
        parts.append(f"{cat}={'NA' if score is None else score}")
    return f"  {session_id}: " + " ".join(parts)


def _print_sprint_summary(grade: dict) -> None:
    """Print every sprint-level field worth eyeballing — scalars then the
    qualitative GradeDetail scores added in #36. Full sprint.json on disk
    still carries rationale + evidence for each qualitative category. A
    could_not_grade sprint (#48) is summarized by its refusal reason so
    a refused sprint is visibly distinct from a graded sprint with low
    scores."""
    if grade.get("could_not_grade"):
        print(
            f"  could_not_grade: reason={grade.get('reason')!r} "
            f"stop_reason={grade.get('stop_reason')!r} "
            f"transcript_chars={grade.get('transcript_chars')}"
        )
        return
    if "error" in grade:
        print(f"  error: {grade['error']}")
        return
    for field_name in _SPRINT_SCALAR_FIELDS:
        if field_name in grade:
            print(f"  {field_name}: {grade[field_name]}")
    for cat in _SPRINT_QUALITATIVE_CATEGORIES:
        detail = grade.get(cat) or {}
        score = detail.get("score")
        print(f"  {cat}: {'NA' if score is None else score}")


def _print_token_usage() -> None:
    """One-line token-usage summary at end-of-run.

    Called from a `finally` so the line lands even when grading fails after
    simulation succeeds. Wrapped in its own try/except so a counter glitch
    can never mask the real traceback.
    """
    try:
        counts = get_token_counts()
        reasoning_tokens = counts["reasoning_tokens"]
        reasoning_display = (
            "unavailable" if reasoning_tokens is None else reasoning_tokens
        )
        print(
            f"Token usage: api_calls={get_api_call_count()} "
            f"input_tokens={counts['input_tokens']} "
            f"output_tokens={counts['output_tokens']} "
            f"total_tokens={counts['total_tokens']} "
            f"reasoning_tokens={reasoning_display}"
        )
    except Exception as exc:
        print(f"Token usage: (unavailable: {type(exc).__name__}: {exc})")


def _write_logic_grades(run_dict: dict, workspace_dir: Path) -> None:
    """Pure-logic metrics. Free, always safe to rewrite."""
    logic_path = workspace_dir / "grades_logic.json"
    logic_path.write_text(json.dumps({
        "cross_user_flow": grade_cross_user_flow_logic(run_dict),
        "session_completeness": [
            grade_session_completeness(s) for s in run_dict.get("sessions", [])
        ],
    }, indent=2))
    print(f"Wrote {logic_path}")


def _scenario_fixture_from_config(config_path: Path) -> str | None:
    if not config_path.exists():
        return None
    config = yaml.safe_load(config_path.read_text()) or {}
    return (config.get("simulation") or {}).get("scenario_fixture")


def _write_junction_grades(run_dict: dict, workspace_dir: Path, config_path: Path) -> None:
    fixture = _scenario_fixture_from_config(config_path)
    if not fixture:
        return
    out = write_scenario_junctions(
        run_dict=run_dict,
        scenario_fixture=fixture,
        project_root=REPO_ROOT,
        grades_dir=workspace_dir / "grades",
    )
    print(f"Wrote {out}")
    report = json.loads(out.read_text())
    print(
        "  junctions: "
        f"passed={report['passed']} "
        f"load_bearing_passed={report['load_bearing_passed']} "
        f"({report.get('passed_count', 0)}/{report.get('total_count', 0)} total, "
        f"{report.get('load_bearing_passed_count', 0)}/"
        f"{report.get('load_bearing_count', 0)} load-bearing)"
    )


def _grade_failed_or_refused(grade: dict) -> bool:
    """Return True when this grade row should be re-attempted under
    --only-failed: hard errors AND could_not_grade refusals both count
    as 'not OK', so a retry can pick up after a provider-side flake."""
    return "error" in grade or bool(grade.get("could_not_grade"))


def _grade_all(run_dict: dict, workspace_dir: Path, only_failed: bool) -> None:
    """Run LLM graders against a run_dict loaded from memory or disk.

    When only_failed=True, skip any thread grade that already exists on
    disk and has no 'error' AND no 'could_not_grade' marker; skip the
    sprint grade if it is similarly clean.
    """
    grades_dir = workspace_dir / "grades"
    grades_dir.mkdir(exist_ok=True)

    print("\n--- Grading threads ---")
    for session in run_dict.get("sessions", []):
        session_id = session["session_id"]
        out = grades_dir / f"thread_{session_id}.json"
        if only_failed and out.exists():
            existing = json.loads(out.read_text())
            if not _grade_failed_or_refused(existing):
                print(f"  {session_id}: already OK, skipping")
                continue
        grade = _safe_grade_thread(session)
        out.write_text(json.dumps(grade, indent=2))
        print(_format_thread_grade_line(session_id, grade))

    print("\n--- Grading sprint ---")
    sprint_out = grades_dir / "sprint.json"
    if only_failed and sprint_out.exists():
        existing = json.loads(sprint_out.read_text())
        if not _grade_failed_or_refused(existing):
            print("  already OK, skipping")
            return
    sprint_grade = _safe_grade_sprint(run_dict)
    sprint_out.write_text(json.dumps(sprint_grade, indent=2))
    _print_sprint_summary(sprint_grade)


def _resolve_workspace_dir(workspace_id: str) -> Path:
    """Resolve a workspace_id against project_config.data_root."""
    project_config = ProjectConfig(str(REPO_ROOT))
    return project_config.data_root / workspace_id


def main() -> int:
    try:
        return _main_inner()
    finally:
        _print_token_usage()


def _main_inner() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO_ROOT / "evals/simulator/configs/simulation.yaml"),
                        help="Path to sim config (default: evals/simulator/configs/simulation.yaml).")
    parser.add_argument("--workspace", default=None,
                        help="Workspace id. Required with --grade-only; optional otherwise "
                             "(defaults to sim/{name}_<UTC-ts>).")
    parser.add_argument("--no-grade", action="store_true",
                        help="Skip LLM grading (transcripts only).")
    parser.add_argument("--grade-only", action="store_true",
                        help="Skip the sim; re-grade an existing workspace's transcripts.json. "
                             "Requires --workspace.")
    parser.add_argument("--only-failed", action="store_true",
                        help="With --grade-only, re-grade only graders that previously errored. "
                             "Successful grades on disk are left alone.")
    args = parser.parse_args()

    # --- Re-grade mode: no sim, just replay graders against disk. ---
    if args.grade_only:
        if not args.workspace:
            parser.error("--grade-only requires --workspace")
        workspace_dir = _resolve_workspace_dir(args.workspace)
        transcripts_path = workspace_dir / "transcripts.json"
        if not transcripts_path.exists():
            parser.error(f"No transcripts.json at {transcripts_path}. "
                         f"Is '{args.workspace}' an existing sim workspace?")
        print(f"Workspace: {args.workspace}")
        print(f"Reading:   {transcripts_path}")
        run_dict = json.loads(transcripts_path.read_text())
        _write_logic_grades(run_dict, workspace_dir)
        _write_junction_grades(run_dict, workspace_dir, workspace_dir / "config.yaml")
        _grade_all(run_dict, workspace_dir, only_failed=args.only_failed)
        print(f"\nDone. Grades under {workspace_dir / 'grades'}")
        return 0

    if args.only_failed:
        parser.error("--only-failed only applies with --grade-only")

    # --- Normal mode: run the sim, then grade. ---
    print(f"Config: {args.config}")
    sim = NetworkSimulator(args.config, str(REPO_ROOT), workspace_id=args.workspace)
    workspace_dir = sim.workspace_root
    print(f"Workspace: {sim.workspace_id}")
    print(f"Output:    {workspace_dir}")

    # Copy the config so the run is self-describing.
    shutil.copy(args.config, workspace_dir / "config.yaml")

    print("\n--- Running simulation ---")
    run = sim.run()
    run_dict = asdict(run)
    transcripts_path = workspace_dir / "transcripts.json"
    transcripts_path.write_text(json.dumps(run_dict, indent=2, default=str))
    print(f"Wrote {transcripts_path}")
    print(f"Sessions: {len(run.sessions)}, store entries: {len(run.store_snapshot)}")

    _write_logic_grades(run_dict, workspace_dir)
    _write_junction_grades(run_dict, workspace_dir, Path(args.config))

    if args.no_grade:
        print("\n--no-grade: skipping LLM graders.")
        print(f"Run graders later with:")
        print(f"  python scripts/run_sprint.py --grade-only --workspace {sim.workspace_id}")
        return 0

    _grade_all(run_dict, workspace_dir, only_failed=False)
    print(f"\nDone. All outputs under {workspace_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

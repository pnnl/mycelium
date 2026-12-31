"""Test contract: OPAL-PPI's first application-level benchmark — run a
bounded multi-session Jeff/Lummy campaign through the real LLM-backed
simulator, persist transcripts + grader artifacts under
``store/sim/multi_user_campaign_v1[_light]_<utc-ts>/``, and assert the
v1 team-level pass contract from issue #34 (AC1-AC7).

How: two tests share the same artifact schema and acceptance reducers.
``test_campaign_v1_light_rehearsal`` runs a reduced-scope LLM-backed
rehearsal (first two scheduled sessions, three turns each, grade one
thread + the sprint) so harness wiring can be validated before paying
the full grading cost. ``test_campaign_v1_full_benchmark`` runs the
canonical ``evals/simulator/configs/simulation.yaml`` schedule with all
threads graded, then asserts the AC6 team-level claim or marks
expected-red via ``pytest.xfail`` with the upstream blocker id.

Out of scope: a no-LLM substitute (rehearsal still calls Bedrock); a
baseline arm or distributional comparison; grader calibration
fixtures; fixes to Context Graph Retrieval / Session Greeter from
issue #32.

Environment: both tests require LLM credentials (Anthropic API key or Bedrock). Without them
``skip_no_llm`` skips at collection so the benchmark never silently
passes with empty grades. Source ``~/.bash_profile`` and activate the
venv before running so the provider's credentials are set.

Run:
    # Light rehearsal first (cheap, ~2 sessions, 1 thread grade + sprint):
    pytest tests/components/application/test_multi_user_campaign_simulation.py \
        -m benchmark -k light -s

    # Full v1 benchmark (canonical schedule, all threads graded):
    pytest tests/components/application/test_multi_user_campaign_simulation.py \
        -m benchmark -k full -s
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
for p in (REPO_ROOT, SRC_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from evals.simulator.network import NetworkSimulator  # noqa: E402
from evals.simulator.graders import (  # noqa: E402
    grade_cross_user_flow_logic,
    grade_session_completeness,
    safe_grade_sprint,
    safe_grade_thread,
)
from opal.core_utils import llm_available  # noqa: E402

CANONICAL_CONFIG = REPO_ROOT / "evals" / "simulator" / "configs" / "simulation.yaml"
TURN_REF_RE = re.compile(r"\bTurn\s+\d+\b", re.IGNORECASE)

skip_no_llm = pytest.mark.skipif(
    not llm_available(),
    reason="No LLM credentials; benchmark must exercise the real LLM path.",
)

pytestmark = [pytest.mark.benchmark, pytest.mark.eval_pilot, skip_no_llm]


# ---------------------------------------------------------------------------
# Workspace id + config plumbing
# ---------------------------------------------------------------------------

def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _workspace_id(flavor: str) -> str:
    """Issue #34 AC1 naming convention.

    flavor is "full" or "light"; both share the multi_user_campaign_v1 prefix
    so artifacts from either flavor are greppable from a single root.
    """
    suffix = "" if flavor == "full" else f"_{flavor}"
    return f"sim/multi_user_campaign_v1{suffix}_{_utc_stamp()}"


def _build_light_config(tmp_path: Path) -> Path:
    """Slice the canonical campaign down to two sessions + 3 turns/user.

    Keeps the first two scheduled sessions (jeff opens, lummy follows) so the
    rehearsal still exercises one cross-user handoff opportunity. Writes the
    user yamls into tmp_path with ``turns_per_session: 3`` and zero variance
    so cost is bounded. Absolute paths are used in ``users[].config`` so
    NetworkSimulator's ``os.path.join(project_root, ...)`` resolves to the
    temp copies, not the originals.
    """
    canonical = yaml.safe_load(CANONICAL_CONFIG.read_text())

    light_users = []
    for user_cfg in canonical["users"]:
        src = REPO_ROOT / user_cfg["config"]
        agent_yaml = yaml.safe_load(src.read_text())
        agent_yaml.setdefault("session_behavior", {})
        agent_yaml["session_behavior"]["turns_per_session"] = 3
        agent_yaml["session_behavior"]["turn_variance"] = 0
        dst = tmp_path / src.name
        dst.write_text(yaml.safe_dump(agent_yaml, sort_keys=False))
        light_users.append({"config": str(dst.resolve())})

    canonical["users"] = light_users
    canonical["schedule"]["sessions"] = canonical["schedule"]["sessions"][:2]
    canonical["simulation"]["name"] = "multi_user_campaign_v1_light"

    out = tmp_path / "light_simulation.yaml"
    out.write_text(yaml.safe_dump(canonical, sort_keys=False))
    return out


# ---------------------------------------------------------------------------
# Campaign runner — same artifact writer for both flavors
# ---------------------------------------------------------------------------

def _run_campaign(
    config_path: Path,
    workspace_id: str,
    *,
    thread_grade_session_ids: set[str] | None,
) -> tuple[Path, dict]:
    """Run the simulator, write all AC1 artifacts, return (workspace_dir, run_dict).

    ``thread_grade_session_ids`` selects which session transcripts get LLM
    thread-graded. ``None`` means grade every session (full benchmark).
    Pure-logic grades and the sprint grade always run.
    """
    sim = NetworkSimulator(str(config_path), str(REPO_ROOT), workspace_id=workspace_id)
    workspace_dir = sim.workspace_root
    print(f"\nCampaign workspace: {sim.workspace_id}")
    print(f"Artifacts: {workspace_dir}")

    shutil.copy(config_path, workspace_dir / "config.yaml")

    run = sim.run()
    run_dict = asdict(run)
    (workspace_dir / "transcripts.json").write_text(
        json.dumps(run_dict, indent=2, default=str)
    )

    logic_path = workspace_dir / "grades_logic.json"
    logic_path.write_text(json.dumps({
        "cross_user_flow": grade_cross_user_flow_logic(run_dict),
        "session_completeness": [
            grade_session_completeness(s) for s in run_dict["sessions"]
        ],
    }, indent=2))

    grades_dir = workspace_dir / "grades"
    grades_dir.mkdir(exist_ok=True)

    for session in run_dict["sessions"]:
        if thread_grade_session_ids is not None and session["session_id"] not in thread_grade_session_ids:
            continue
        grade = safe_grade_thread(session)
        out = grades_dir / f"thread_{session['session_id']}.json"
        out.write_text(json.dumps(grade, indent=2))

    sprint_grade = safe_grade_sprint(run_dict)
    (grades_dir / "sprint.json").write_text(json.dumps(sprint_grade, indent=2))

    return workspace_dir, run_dict


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


# ---------------------------------------------------------------------------
# Acceptance reducers — one per AC, shared by both flavors
# ---------------------------------------------------------------------------

def _assert_ac1_artifacts(workspace_dir: Path, run_dict: dict, *, expected_thread_ids: set[str]) -> None:
    """AC1: artifact set is present and replayable."""
    required = [
        workspace_dir / "config.yaml",
        workspace_dir / "transcripts.json",
        workspace_dir / "grades_logic.json",
        workspace_dir / "grades" / "sprint.json",
    ]
    for path in required:
        assert path.exists(), f"AC1 missing artifact: {path}"

    for sid in expected_thread_ids:
        thread_path = workspace_dir / "grades" / f"thread_{sid}.json"
        assert thread_path.exists(), f"AC1 missing thread grade: {thread_path}"

    transcripts = _load(workspace_dir / "transcripts.json")
    assert "store_snapshot" in transcripts, "AC1 transcripts.json missing store_snapshot"
    assert "sessions" in transcripts and transcripts["sessions"], "AC1 transcripts.json missing sessions"

    for session in transcripts["sessions"]:
        for field in ("session_id", "user_id", "simulated_time", "scenario", "turns",
                       "greeting", "post_session_summary"):
            assert field in session, f"AC1 session missing field {field!r}: {session.get('session_id')}"


def _assert_ac2_logic(logic: dict, run_dict: dict) -> None:
    """AC2: structural logic checks from persisted run state."""
    completeness = logic["session_completeness"]
    assert len(completeness) == len(run_dict["sessions"]), "AC2 completeness count mismatch"
    for check, session in zip(completeness, run_dict["sessions"]):
        sid = session["session_id"]
        assert check["has_user_turns"], f"AC2 {sid}: no user turns"
        # Every executed session must have at least one assistant turn.
        # The simulator's bye path is always preceded by real turns inside
        # the same session, so a zero-assistant session means the agent
        # loop never produced a reply — a regression worth surfacing.
        assert check["has_assistant_turns"], f"AC2 {sid}: no assistant turns"
        assert check["balanced"], (
            f"AC2 {sid}: turn balance failed "
            f"(user={check['user_turn_count']}, assistant={check['assistant_turn_count']})"
        )

    store = run_dict["store_snapshot"]
    non_system = [e for e in store if e.get("source_user") not in (None, "system")]
    assert non_system, "AC2 store snapshot has no non-system user entries"

    def _has_provenance(e: dict) -> bool:
        if e.get("derived_from"):
            return True
        meta = e.get("metadata") or {}
        return bool(meta.get("computation") or meta.get("notebook_path"))

    assert any(_has_provenance(e) for e in store), (
        "AC2 store snapshot has no entry with provenance (derived_from / computation / notebook_path)"
    )


def _assert_ac3_cross_user(logic: dict) -> None:
    """AC3: cross-user flow measured from persisted state.

    v1 minimum: cross_user_entries >= 1. surfaced_entries is reported for
    visibility even when only the weaker threshold is required (the stronger
    check lights up once issue #32 is wired through).
    """
    flow = logic["cross_user_flow"]
    print(
        f"AC3 cross_user_entries={flow['cross_user_entries']} "
        f"surfaced_entries={flow['surfaced_entries']}"
    )
    assert flow["cross_user_entries"] >= 1, (
        f"AC3 cross_user_entries={flow['cross_user_entries']} (need >= 1)"
    )


def _assert_ac4_thread(grade: dict) -> None:
    """AC4: per-thread grade is parseable and evidence-bearing."""
    sid = grade.get("session_id", "<unknown>")
    assert "error" not in grade, f"AC4 {sid} grader errored: {grade.get('error')}"
    for dim in (
        "user_experience",
        "recommendation_adoption",
        "background_task_quality",
        "tag_inference_quality",
        "idea_generation_quality",
        "engagement_quality",
    ):
        detail = grade[dim]
        assert {"score", "rationale", "evidence"} <= set(detail), (
            f"AC4 {sid} dim {dim!r} missing required fields"
        )
        score = detail["score"]
        assert isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0, (
            f"AC4 {sid} dim {dim!r} score out of range: {score!r}"
        )
        evidence = detail["evidence"]
        assert isinstance(evidence, list), f"AC4 {sid} dim {dim!r} evidence not a list"
        rationale = detail.get("rationale", "")
        # Applicable dimensions cite a turn; not-applicable ones must say so
        # explicitly in the rationale (see grade_thread system prompt).
        if any(TURN_REF_RE.search(str(item)) for item in evidence):
            continue
        assert _looks_not_applicable(rationale, evidence), (
            f"AC4 {sid} dim {dim!r} has no parseable Turn N reference and no "
            f"explicit not-applicable rationale: rationale={rationale!r} evidence={evidence!r}"
        )


def _looks_not_applicable(rationale: str, evidence: list) -> bool:
    text = (rationale + " " + " ".join(str(e) for e in evidence)).lower()
    return any(token in text for token in (
        "no recommendation", "no background", "not applicable", "n/a",
    ))


def _assert_ac5_sprint(grade: dict) -> None:
    """AC5: sprint grade is parseable and maps to the matrix metrics."""
    assert "error" not in grade, f"AC5 sprint grader errored: {grade.get('error')}"
    required = {
        "novel_result_emerged": bool,
        "novel_result_description": str,
        "time_to_first_useful_result": int,
        "cross_user_flow_count": int,
        "cross_user_acknowledged_count": int,
        "cross_user_acknowledgment_rate": (int, float),
        "novelty_from_cross_user": bool,
        "novelty_attribution": str,
        "semantic_cross_connection_quality": dict,
        "autonomous_search_expansion_quality": dict,
        "team_idea_generation_quality": dict,
    }
    for key, expected_type in required.items():
        assert key in grade, f"AC5 sprint missing field {key!r}"
        assert isinstance(grade[key], expected_type), (
            f"AC5 sprint field {key!r} has type {type(grade[key]).__name__}, expected {expected_type}"
        )


def _assert_ac6_or_xfail(sprint: dict, logic: dict) -> None:
    """AC6: v1 team-level pass contract — fail loudly, or xfail with a
    grep-able upstream blocker id only when persisted evidence shows the
    #32 blocker (no entries reached the surfaced state).

    Hard checks (always assert): flow count >= 1, ttfr >= 0, attribution
    non-empty. The novelty OR-clause is satisfied either by a positive
    grader verdict OR by an evidence-gated expected-red:

      * If `cross_user_flow.surfaced_entries == 0`, the greeter never
        recorded a cross-user surface — that's the #32 footprint and
        the xfail is honest.
      * If `surfaced_entries > 0` and the novelty grade still fails, the
        blocker is no longer #32. Assert and let the benchmark go red
        so the real cause (scenario weakness, grader drift, simulator
        regression) surfaces and demands its own issue.
    """
    assert sprint["cross_user_flow_count"] >= 1, (
        f"AC6 cross_user_flow_count={sprint['cross_user_flow_count']} (need >= 1)"
    )
    assert sprint["time_to_first_useful_result"] >= 0, (
        f"AC6 time_to_first_useful_result={sprint['time_to_first_useful_result']} (need >= 0)"
    )
    assert sprint["novelty_attribution"].strip(), "AC6 novelty_attribution is empty"

    if sprint["novel_result_emerged"] and sprint["novelty_from_cross_user"]:
        return

    surfaced = logic["cross_user_flow"]["surfaced_entries"]
    if surfaced == 0:
        pytest.xfail(
            reason=(
                "blocked by #32: greeter material-change surfacing not wired "
                "through; persisted surfaced_entries=0 in grades_logic.json; "
                "novelty grade "
                f"(novel_result_emerged={sprint['novel_result_emerged']}, "
                f"novelty_from_cross_user={sprint['novelty_from_cross_user']}) "
                "cannot improve without surfaced cross-user evidence."
            )
        )
    raise AssertionError(
        "AC6 novelty clause failed but #32 footprint is gone "
        f"(surfaced_entries={surfaced}, novel_result_emerged={sprint['novel_result_emerged']}, "
        f"novelty_from_cross_user={sprint['novelty_from_cross_user']}). "
        "The blocker is no longer #32 — open a new issue for the real cause "
        "(scenario weakness, grader drift, or simulator regression) before "
        "reapplying any xfail."
    )


# ---------------------------------------------------------------------------
# Light rehearsal — first two sessions, 3 turns/user, grade one thread.
# ---------------------------------------------------------------------------

def test_campaign_v1_light_rehearsal(tmp_path):
    """Cheap LLM-backed rehearsal of the full benchmark.

    Reduces vs the full benchmark in three places: (1) two scheduled
    sessions instead of three, keeping one Jeff→Lummy handoff opportunity;
    (2) turns_per_session capped at 3 with zero variance via tmp-written
    user yamls; (3) only the second session's thread is LLM-graded (the
    handoff-bearing one), while the sprint grade still runs end-to-end.

    Validates AC1 (artifacts), AC2 (structural logic), AC3 (cross-user
    flow >= 1), AC4 (one thread grade parseable + evidence-bearing), and
    AC5 (sprint grade parseable). Does NOT assert AC6: the team-level
    pass contract is the full benchmark's claim, not the rehearsal's.
    """
    config_path = _build_light_config(tmp_path)
    light_config = yaml.safe_load(config_path.read_text())
    session_specs = light_config["schedule"]["sessions"]
    assert len(session_specs) == 2, "Light rehearsal must keep exactly two sessions"
    handoff_session_id = (
        f"{session_specs[1]['user_id']}_{session_specs[1]['simulated_time'].replace(':', '-')}"
    )

    workspace_dir, run_dict = _run_campaign(
        config_path,
        _workspace_id("light"),
        thread_grade_session_ids={handoff_session_id},
    )

    _assert_ac1_artifacts(workspace_dir, run_dict, expected_thread_ids={handoff_session_id})
    logic = _load(workspace_dir / "grades_logic.json")
    _assert_ac2_logic(logic, run_dict)
    _assert_ac3_cross_user(logic)
    _assert_ac4_thread(_load(workspace_dir / "grades" / f"thread_{handoff_session_id}.json"))
    _assert_ac5_sprint(_load(workspace_dir / "grades" / "sprint.json"))


# ---------------------------------------------------------------------------
# Full v1 benchmark — canonical schedule, every thread graded, AC6 contract.
# ---------------------------------------------------------------------------

def test_campaign_v1_full_benchmark():
    """First application-level benchmark of OPAL-PPI's collaborative claim.

    Runs the canonical ``evals/simulator/configs/simulation.yaml`` (currently the
    three active Jeff/Lummy sessions), grades every session thread plus the
    sprint, and asserts AC1-AC6. AC6 either passes outright (the LLM grader
    saw a novel cross-user result) or marks expected-red via ``pytest.xfail``
    citing issue #32 as the upstream blocker.
    """
    workspace_dir, run_dict = _run_campaign(
        CANONICAL_CONFIG,
        _workspace_id("full"),
        thread_grade_session_ids=None,
    )

    all_session_ids = {s["session_id"] for s in run_dict["sessions"]}
    _assert_ac1_artifacts(workspace_dir, run_dict, expected_thread_ids=all_session_ids)
    logic = _load(workspace_dir / "grades_logic.json")
    _assert_ac2_logic(logic, run_dict)
    _assert_ac3_cross_user(logic)
    for sid in sorted(all_session_ids):
        _assert_ac4_thread(_load(workspace_dir / "grades" / f"thread_{sid}.json"))
    sprint = _load(workspace_dir / "grades" / "sprint.json")
    _assert_ac5_sprint(sprint)
    _assert_ac6_or_xfail(sprint, logic)

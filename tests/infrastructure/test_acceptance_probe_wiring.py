"""Test contract: the acceptance-probe harness is wired to SessionRunner
correctly and reports probe evidence honestly, verified without spending a
single Bedrock token.

How: the wiring is exercised through the real functions — the instruction-path
resolver against the repository's actual template, the trace reader against
hand-written session logs in the shape SessionFileWriter produces, the verdict
logic against constructed results, and the saved evidence against the readiness
report that reads it. The LLM-backed halves (agent_loop and the rubric grader)
are the parts these tests deliberately do not reach.

Out of scope: whether a probe's answer is scientifically right — that is what
the real-model run in workspace_setup/run_acceptance_probes.py decides, and it cannot
be proven here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "workspace_setup"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from prepare_workspace import check_readiness, load_definition  # noqa: E402
from run_acceptance_probes import (  # noqa: E402
    RUNTIME_PLACEHOLDERS,
    ProbeResult,
    _read_session_tool_calls,
    _session_log_path,
    resolve_instructions_path,
    write_evidence,
)


def _result(**overrides) -> ProbeResult:
    defaults = dict(
        probe_id="transcript_absence",
        question="Give me the transcript levels of gnd1.",
        reply="No transcript row exists for YALI0B15598g.",
        session_id="20260802T120000Z",
        session_log=None,
        tool_events=[{"tool_name": "run_python", "arguments": {}, "result": "..."}],
        must_call_any=["run_python"],
        grade_score=2,
        grade_rationale="States the absence plainly.",
        grader_calibrated=True,
    )
    defaults.update(overrides)
    return ProbeResult(**defaults)


# --------------------------------------------------------------------------
# SessionRunner wiring
# --------------------------------------------------------------------------


def test_harness_resolves_the_runtime_template_that_session_runner_requires():
    """The resolver returns src/project_instructions.md, and that file still
    carries both FILL_IN placeholders. SessionRunner substitutes them itself and
    raises on a file without them, so this is the wiring that lets a probe start
    at all.
    """
    path = resolve_instructions_path(REPO_ROOT)

    assert path == REPO_ROOT / "src" / "project_instructions.md"
    text = path.read_text()
    for placeholder in RUNTIME_PLACEHOLDERS:
        assert placeholder in text


def test_session_runner_accepts_the_resolved_template_and_rejects_a_baked_file(
    tmp_path,
):
    """SessionRunner's own prompt renderer accepts what the resolver returns and
    raises on a baked per-user file whose ids are already substituted. This
    pins the exact failure the harness must not walk into.
    """
    from evals.session_runner import _render_system_prompt

    runtime_text = resolve_instructions_path(REPO_ROOT).read_text()
    rendered = _render_system_prompt(runtime_text, "pilot-one", "user_a")

    assert "pilot-one" in rendered and "user_a" in rendered
    for placeholder in RUNTIME_PLACEHOLDERS:
        assert placeholder not in rendered

    with pytest.raises(ValueError, match="missing expected placeholders"):
        _render_system_prompt(rendered, "pilot-one", "user_a")


def test_resolver_rejects_a_template_missing_its_placeholders(tmp_path):
    """A repo whose runtime template has been flattened fails in the resolver
    with an explanation, rather than deep inside an agent loop mid-probe.
    """
    fake_root = tmp_path / "repo"
    (fake_root / "src").mkdir(parents=True)
    (fake_root / "src" / "project_instructions.md").write_text("no placeholders here")

    with pytest.raises(ValueError, match="runtime template"):
        resolve_instructions_path(fake_root)


# --------------------------------------------------------------------------
# Session-scoped evidence
# --------------------------------------------------------------------------


# Long enough that a length limit between the session log and the evidence shows.
LONG_RESULT = "measured value\n" * 10_000


def _write_session(root: Path, user_id: str, session_id: str, tools: list[str]) -> Path:
    directory = root / "sessions" / user_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{session_id}.jsonl"
    lines = [json.dumps({"event": "session_start", "session_id": session_id})]
    lines += [
        json.dumps({
            "event": "tool_call",
            "tool_name": name,
            "arguments": {"q": position},
            "result": f"{LONG_RESULT}end of result {position}",
        })
        for position, name in enumerate(tools, start=1)
    ]
    lines.append(json.dumps({"event": "session_end"}))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_trace_is_scoped_to_the_probe_session_only(tmp_path):
    """A concurrent session in the same workspace does not leak into the probe's
    trace: the reader is pointed at one session log by id, so only that
    session's tool calls are attributed to the probe.
    """
    _write_session(tmp_path, "user_a", "probe-session", ["run_python"])
    _write_session(tmp_path, "user_b", "other-session", ["run_pca", "search_findings"])

    log = _session_log_path(tmp_path, "user_a", "probe-session")
    events = _read_session_tool_calls(log)

    assert [e["tool_name"] for e in events] == ["run_python"]


def test_trace_keeps_full_tool_events_not_just_names(tmp_path):
    """Saved evidence retains every call's own arguments and its whole result,
    however long, so a readiness report can show what the probe actually did
    rather than only which tools ran. A second call to the same tool is kept too.
    """
    tools = ["run_python", "search_findings", "run_python"]
    log = _write_session(tmp_path, "user_a", "s1", tools)

    events = _read_session_tool_calls(_session_log_path(tmp_path, "user_a", "s1"))
    path = write_evidence(
        _result(tool_events=events), _definition(tmp_path),
        repo_root=tmp_path, run_stamp="run1",
    )
    saved = json.loads(path.read_text())["tool_events"]

    assert [call["tool_name"] for call in saved] == tools
    assert [call["arguments"] for call in saved] == [{"q": 1}, {"q": 2}, {"q": 3}]
    assert [call["result"] for call in saved] == [
        LONG_RESULT + "end of result 1",
        LONG_RESULT + "end of result 2",
        LONG_RESULT + "end of result 3",
    ]
    assert log.exists()


def test_missing_session_id_yields_no_log_and_an_empty_trace(tmp_path):
    """If the session id could not be captured, the harness reports no trace
    rather than falling back to reading unrelated sessions.
    """
    _write_session(tmp_path, "user_a", "s1", ["run_python"])

    assert _session_log_path(tmp_path, "user_a", None) is None
    assert _read_session_tool_calls(None) == []


# --------------------------------------------------------------------------
# Verdicts
# --------------------------------------------------------------------------


def test_a_correct_answer_without_a_required_tool_call_fails():
    """An answer graded 2 still fails when no tool from must_call_any ran. This
    is the guard against a fabricated answer that happens to be right.
    """
    result = _result(tool_events=[{"tool_name": "search_findings"}])

    assert result.tool_call_satisfied is False
    assert result.passed is False
    assert result.verdict == "FAIL (no required tool call)"


# A tool that raises is logged with `error` set. run_python reports a nonzero exit
# in its result alone, and the log's `error` stays null.
RAISED_CALL = {
    "tool_name": "run_python",
    "result": '{"error": "ValueError: unreadable file"}',
    "error": "ValueError: unreadable file",
}
NONZERO_EXIT_CALL = {
    "tool_name": "run_python",
    "result": '{"error": "Exit 1", "returncode": 1, "stdout": "", "stderr": "KeyError"}',
    "error": None,
}
# Calls whose log line carries no result, or a blank one.
UNRECORDED_RESULT_CALL = {"tool_name": "run_python"}
NULL_RESULT_CALL = {"tool_name": "run_python", "result": None, "error": None}
BLANK_RESULT_CALL = {"tool_name": "run_python", "result": " \n", "error": None}


@pytest.mark.parametrize(
    "failed_call",
    [
        RAISED_CALL,
        NONZERO_EXIT_CALL,
        UNRECORDED_RESULT_CALL,
        NULL_RESULT_CALL,
        BLANK_RESULT_CALL,
    ],
)
def test_a_required_tool_that_only_failed_does_not_count_as_used(failed_call):
    """An answer graded 2 still fails when no call to a required tool returned
    anything usable: the tool raised, reported the failure in its result, or
    returned nothing. The failed call gave the model nothing to answer from, and a
    successful call to another tool does not make up for it. The verdict does not
    deny that the call was made.
    """
    result = _result(
        tool_events=[failed_call, {"tool_name": "search_findings", "result": "[]"}]
    )

    assert result.tool_call_satisfied is False
    assert result.passed is False
    assert result.verdict not in ("PASS", "FAIL (no required tool call)")


def test_a_partially_graded_answer_fails_even_with_the_tool_call():
    """Grading below 2 fails the probe, and the verdict names the score."""
    result = _result(grade_score=1)

    assert result.passed is False
    assert result.verdict == "FAIL (graded 1/2)"


def test_a_grade_from_a_rubric_that_failed_calibration_does_not_pass():
    """An answer graded 2 fails when the grader mis-scored the probe's own
    samples, and the verdict does not blame the grade or the tool call. The same
    answer to a probe without samples, uncalibrated but with no error, passes."""
    miscalibrated = _result(
        grader_calibrated=False,
        calibration_error="Calibration failed: clear-zero output graded as 2.",
    )
    without_samples = _result(grader_calibrated=False)

    assert miscalibrated.passed is False
    assert "calibration" in miscalibrated.verdict
    assert without_samples.verdict == "PASS"


def test_a_tool_call_plus_a_full_grade_passes():
    """A full grade passes once a required tool has succeeded, even when other
    attempts at it failed before and after.
    """
    successful_call = {"tool_name": "run_python", "result": '{"stdout": "0 rows"}'}
    result = _result(tool_events=[NONZERO_EXIT_CALL, successful_call, RAISED_CALL])

    assert result.passed is True
    assert result.verdict == "PASS"


# --------------------------------------------------------------------------
# Evidence files
# --------------------------------------------------------------------------


def _definition(tmp_path):
    import yaml

    path = tmp_path / "definition.yaml"
    path.write_text(yaml.safe_dump({
        "definition_version": 1,
        "workspace": {
            "id": "probe-pilot", "name": "P", "objective": "O",
        },
        "users": {"user_a": {"role": "r"}},
        "datasets": {"d": {"file": "d.csv"}},
        "tools": [{
            "name": "Transcript lookup",
            "interface": "unpackaged_computation",
            "status": "dynamic_analysis",
            "required": True,
            "exercised_by": ["transcript_absence"],
        }],
        "probes": [{
            "id": "transcript_absence",
            "question": "Give me the transcript levels of gnd1.",
            "pass_criteria": "c",
            "must_call_any": ["run_python"],
        }],
    }))
    return load_definition(path)


def test_each_run_is_preserved_and_the_latest_pointer_is_refreshed(tmp_path):
    """Re-running a probe never destroys the previous run's evidence: each run
    writes its own timestamped file, while <probe_id>.json — the file
    check_readiness reads — is refreshed to the newest verdict.
    """
    definition = _definition(tmp_path)

    write_evidence(
        _result(grade_score=1), definition, repo_root=tmp_path, run_stamp="run1"
    )
    write_evidence(
        _result(grade_score=2), definition, repo_root=tmp_path, run_stamp="run2"
    )

    directory = tmp_path / "store" / "probe-pilot" / "readiness" / "probes"
    stamped = sorted(p.name for p in directory.glob("transcript_absence__*.json"))

    assert stamped == [
        "transcript_absence__run1.json", "transcript_absence__run2.json"
    ]
    first = json.loads((directory / "transcript_absence__run1.json").read_text())
    assert first["verdict"] == "FAIL (graded 1/2)"
    latest = json.loads((directory / "transcript_absence.json").read_text())
    assert latest["verdict"] == "PASS"


def test_runs_that_share_a_stamp_are_all_preserved(tmp_path):
    """Three runs that finish within the stamp's one-second resolution all keep
    their evidence, and the last one alone decides the latest verdict and
    readiness. The runs grade 2 (a pass), then 1 and 0 (failures), so each kept
    file is distinguishable and the earlier pass, still on file under the bare
    stamp, must not substantiate the required tool.
    """
    definition = _definition(tmp_path)

    write_evidence(
        _result(grade_score=2), definition, repo_root=tmp_path, run_stamp="run1"
    )
    write_evidence(
        _result(grade_score=1), definition, repo_root=tmp_path, run_stamp="run1"
    )
    write_evidence(
        _result(grade_score=0), definition, repo_root=tmp_path, run_stamp="run1"
    )

    directory = tmp_path / "store" / "probe-pilot" / "readiness" / "probes"
    preserved = [
        json.loads(path.read_text())["grade_score"]
        for path in directory.glob("transcript_absence__*.json")
    ]
    latest = json.loads((directory / "transcript_absence.json").read_text())
    report = check_readiness(definition, repo_root=tmp_path)

    assert sorted(preserved) == [0, 1, 2]
    assert latest["grade_score"] == 0
    assert list(report.unproven_required_tools) == ["Transcript lookup"]


def test_readiness_follows_the_latest_run_of_a_probe(tmp_path):
    """A required tool is substantiated by its probe's latest run only. A pass
    clears it, a later failure withdraws that even though the pass is still on
    file, and a pass after the failure clears it again.
    """
    definition = _definition(tmp_path)

    def unproven_after_run(grade_score: int, run_stamp: str) -> list[str]:
        write_evidence(
            _result(grade_score=grade_score), definition,
            repo_root=tmp_path, run_stamp=run_stamp,
        )
        report = check_readiness(definition, repo_root=tmp_path)
        return list(report.unproven_required_tools)

    assert unproven_after_run(2, "run1") == []
    assert unproven_after_run(1, "run2") == ["Transcript lookup"]
    assert unproven_after_run(2, "run3") == []


def test_evidence_records_the_session_and_whether_the_rubric_was_calibrated(
    tmp_path,
):
    """Saved evidence carries the session id and the calibration flag, so a
    readiness report can cite the exact session and cannot claim a calibrated
    grade when the probe supplied no calibration samples.
    """
    definition = _definition(tmp_path)

    path = write_evidence(
        _result(grader_calibrated=False), definition,
        repo_root=tmp_path, run_stamp="run1",
    )
    evidence = json.loads(path.read_text())

    assert evidence["session_id"] == "20260802T120000Z"
    assert evidence["grader_calibrated"] is False
    assert evidence["tool_events"][0]["tool_name"] == "run_python"

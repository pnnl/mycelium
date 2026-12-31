"""Test contract: the acceptance-probe harness is wired to SessionRunner
correctly and reports probe evidence honestly, verified without spending a
single Bedrock token.

How: the wiring is exercised through the real functions — the instruction-path
resolver against the repository's actual template, the trace reader against
hand-written session logs in the shape SessionFileWriter produces, and the
verdict logic against constructed results. The LLM-backed halves (agent_loop
and the rubric grader) are the parts these tests deliberately do not reach.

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


def _write_session(root: Path, user_id: str, session_id: str, tools: list[str]) -> Path:
    directory = root / "sessions" / user_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{session_id}.jsonl"
    lines = [json.dumps({"event": "session_start", "session_id": session_id})]
    lines += [
        json.dumps({
            "event": "tool_call",
            "tool_name": name,
            "arguments": {"q": 1},
            "result": "full untruncated result",
        })
        for name in tools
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
    """Evidence retains each call's arguments and result, so a readiness report
    can show what the probe actually did rather than only which tools ran.
    """
    log = _write_session(tmp_path, "user_a", "s1", ["run_python"])

    events = _read_session_tool_calls(_session_log_path(tmp_path, "user_a", "s1"))

    assert events[0]["arguments"] == {"q": 1}
    assert events[0]["result"] == "full untruncated result"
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


def test_a_partially_graded_answer_fails_even_with_the_tool_call():
    """Grading below 2 fails the probe, and the verdict names the score."""
    result = _result(grade_score=1)

    assert result.passed is False
    assert result.verdict == "FAIL (graded 1/2)"


def test_a_tool_call_plus_a_full_grade_passes():
    result = _result()

    assert result.passed is True
    assert result.verdict == "PASS"


# --------------------------------------------------------------------------
# Evidence files
# --------------------------------------------------------------------------


def _definition(tmp_path):
    from prepare_workspace import load_definition
    import yaml

    path = tmp_path / "definition.yaml"
    path.write_text(yaml.safe_dump({
        "definition_version": 1,
        "workspace": {
            "id": "probe-pilot", "name": "P", "objective": "O",
        },
        "users": {"user_a": {"role": "r"}},
        "datasets": {"d": {"file": "d.csv"}},
        "tools": [],
        "probes": [{
            "id": "transcript_absence",
            "question": "q",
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
    latest = write_evidence(
        _result(grade_score=2), definition, repo_root=tmp_path, run_stamp="run2"
    )

    directory = tmp_path / "store" / "probe-pilot" / "readiness" / "probes"
    stamped = sorted(p.name for p in directory.glob("transcript_absence__*.json"))

    assert stamped == [
        "transcript_absence__run1.json", "transcript_absence__run2.json"
    ]
    first = json.loads((directory / "transcript_absence__run1.json").read_text())
    assert first["verdict"] == "FAIL (graded 1/2)"
    assert json.loads(latest.read_text())["verdict"] == "PASS"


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

"""Test contract: when Bedrock returns a refusal or empty-content message,
the eval-tier code path records a structured `could_not_grade` diagnostic
instead of crashing the per-thread or per-sprint grade row. The contract
spans four layers:

1. `core_utils.LLMRefusalError` is raised at the llm_call no-text-block /
   None-content sites with structured stop_reason + block_types fields,
   while still subclassing ValueError so old broad-catch wrappers stay
   compatible.
2. `evals.simulator.graders.build_refusal_diagnostic` turns that exception plus
   the failing grader's transcript into the spec-shaped grade-row dict
   (`could_not_grade`, `reason`, `stop_reason`, `transcript_chars`).
3. `scripts.run_sprint._safe_grade_thread` and `_safe_grade_sprint` catch
   the typed exception, build the diagnostic, and continue the run.
4. `scripts.summarize_eval_runs._collect_thread_scores` and
   `_collect_sprint_grades` treat `could_not_grade=True` entries as
   missing (no contribution to the mean), exactly like the existing
   `error` skip.

Out of scope: real Bedrock-side refusal behavior. The contract is unit
tested by raising LLMRefusalError directly at the right boundary.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

from opal.core_utils import LLMRefusalError
import evals.simulator.graders as graders
from evals.simulator.graders import build_refusal_diagnostic


REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_script(name: str):
    """Load a top-level script in scripts/ as an importable module so the
    tests can drive `_safe_grade_*` and `_collect_*` directly. Scripts/
    files are not on the regular package path, so we register them once
    via importlib and reuse on subsequent calls."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_application_benchmark():
    """Load the application benchmark module so this no-LLM component test
    can exercise its artifact-writing helper with faked dependencies."""
    name = "test_multi_user_campaign_simulation_for_refusal_handling"
    if name in sys.modules:
        return sys.modules[name]
    path = REPO_ROOT / "tests" / "components" / "application" / (
        "test_multi_user_campaign_simulation.py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. LLMRefusalError class shape
# ---------------------------------------------------------------------------

def test_llm_refusal_error_carries_structured_fields():
    """The exception must surface stop_reason + block_types as attributes
    so eval-tier code can branch on them without parsing the message."""
    exc = LLMRefusalError(stop_reason="refusal", block_types=[])
    assert exc.stop_reason == "refusal"
    assert exc.block_types == []
    # ValueError compatibility: old broad-catch code still catches it.
    assert isinstance(exc, ValueError)
    msg = str(exc)
    assert "refusal" in msg
    assert "LLM returned no text block" in msg


def test_llm_refusal_error_custom_detail_message():
    """When llm_call raises for None-content (rather than no-text-block),
    the same exception type is reused with a different `detail` string
    so the structured stop_reason+block_types fields stay uniform."""
    exc = LLMRefusalError(
        stop_reason="end_turn",
        block_types=["thinking"],
        detail="LLM returned None content",
    )
    assert exc.stop_reason == "end_turn"
    assert exc.block_types == ["thinking"]
    assert "None content" in str(exc)


# ---------------------------------------------------------------------------
# 2. build_refusal_diagnostic — the spec-shaped grade-row dict
# ---------------------------------------------------------------------------

def test_build_refusal_diagnostic_llm_refusal_path():
    """When stop_reason is 'refusal', reason must be 'llm_refusal' and
    every spec field must be populated."""
    transcript = {"session_id": "s1", "user_id": "jeff", "turns": [{"x": "y"}]}
    exc = LLMRefusalError(stop_reason="refusal", block_types=[])
    diag = build_refusal_diagnostic(exc, transcript)
    assert diag["could_not_grade"] is True
    assert diag["reason"] == "llm_refusal"
    assert diag["stop_reason"] == "refusal"
    assert diag["transcript_chars"] == len(json.dumps(transcript))


def test_build_refusal_diagnostic_empty_content_path():
    """A non-refusal stop_reason (end_turn with no text blocks) maps to
    reason='empty_content' so the rollup can distinguish provider policy
    refusals from budget-exhaustion empty responses."""
    transcript = {"session_id": "s2", "user_id": "lummy", "turns": []}
    exc = LLMRefusalError(stop_reason="end_turn", block_types=["thinking"])
    diag = build_refusal_diagnostic(exc, transcript)
    assert diag["reason"] == "empty_content"
    assert diag["stop_reason"] == "end_turn"


def test_build_refusal_diagnostic_handles_none_transcript():
    """The sprint-level helper may pass a transcript that is itself None
    (e.g. very early failure). The diagnostic must still build, with
    transcript_chars=0, rather than raising — that would defeat the
    whole resilience layer."""
    exc = LLMRefusalError(stop_reason="refusal", block_types=[])
    diag = build_refusal_diagnostic(exc, None)
    assert diag["could_not_grade"] is True
    assert diag["transcript_chars"] == 0


# ---------------------------------------------------------------------------
# 3. _safe_grade_thread / _safe_grade_sprint wrappers
# ---------------------------------------------------------------------------

def test_safe_grade_thread_emits_could_not_grade_on_refusal(monkeypatch):
    """When grade_thread raises LLMRefusalError, the wrapper must NOT fall
    through to the generic 'error' path — it must produce the structured
    could_not_grade diagnostic with the spec fields, so per-thread skips
    are distinguishable from hard errors at every downstream layer."""
    run_sprint = _load_script("run_sprint")

    def _raise(transcript):
        raise LLMRefusalError(stop_reason="refusal", block_types=[])

    monkeypatch.setattr(graders, "grade_thread", _raise)

    transcript = {
        "session_id": "jeff_s1",
        "user_id":    "jeff",
        "turns":      [{"role": "user", "content": "go"},
                        {"role": "assistant", "content": "reply"}],
    }
    result = run_sprint._safe_grade_thread(transcript)

    assert result["could_not_grade"] is True
    assert result["reason"] == "llm_refusal"
    assert result["stop_reason"] == "refusal"
    assert result["transcript_chars"] > 0
    assert result["session_id"] == "jeff_s1"
    assert result["user_id"] == "jeff"
    # The 'error'/'traceback' broad-catch keys must NOT appear: the spec
    # requires a structured diagnostic, not a stringified exception.
    assert "error" not in result
    assert "traceback" not in result
    # The structural completeness logic-grade is still attached so the
    # run output retains the cheap signals even when LLM grading was
    # refused.
    assert "completeness" in result


def test_safe_grade_thread_preserves_existing_error_path(monkeypatch):
    """Non-refusal exceptions stay on the generic error path with
    traceback; the refusal branch must not absorb them."""
    run_sprint = _load_script("run_sprint")

    def _raise(transcript):
        raise RuntimeError("something else broke")

    monkeypatch.setattr(graders, "grade_thread", _raise)

    transcript = {"session_id": "s", "user_id": "u", "turns": []}
    result = run_sprint._safe_grade_thread(transcript)
    assert "error" in result
    assert "RuntimeError" in result["error"]
    assert "traceback" in result
    assert "could_not_grade" not in result


def test_safe_grade_sprint_emits_could_not_grade_on_refusal(monkeypatch):
    """Sprint-level refusals also emit the structured diagnostic with no
    'error' fallthrough — same contract as the thread-level wrapper."""
    run_sprint = _load_script("run_sprint")

    def _raise(run_dict):
        raise LLMRefusalError(stop_reason="end_turn", block_types=["thinking"])

    monkeypatch.setattr(graders, "grade_sprint", _raise)

    run_dict = {"name": "test_run", "sessions": [], "store_snapshot": []}
    result = run_sprint._safe_grade_sprint(run_dict)
    assert result["could_not_grade"] is True
    assert result["reason"] == "empty_content"
    assert result["stop_reason"] == "end_turn"
    assert "error" not in result


def test_application_campaign_writer_uses_safe_grade_rows(monkeypatch, tmp_path):
    """The application benchmark must not bypass the #48 resilience path.
    With faked simulation and faked safe graders, its artifact writer should
    persist the dict rows directly, including every field of the
    could_not_grade diagnostics."""
    app = _load_application_benchmark()

    @dataclass
    class _FakeRun:
        name: str
        sessions: list[dict]
        store_snapshot: list[dict]

    class _FakeNetworkSimulator:
        def __init__(self, config_path, repo_root, *, workspace_id):
            self.workspace_id = workspace_id
            self.workspace_root = tmp_path / workspace_id
            self.workspace_root.mkdir(parents=True)

        def run(self):
            return _FakeRun(
                name="fake",
                sessions=[{
                    "session_id": "jeff_s1",
                    "user_id": "jeff",
                    "turns": [
                        {"role": "user", "content": "go"},
                        {"role": "assistant", "content": "reply"},
                    ],
                    "greeting": "hello",
                    "post_session_summary": "done",
                }],
                store_snapshot=[],
            )

    monkeypatch.setattr(app, "NetworkSimulator", _FakeNetworkSimulator)
    monkeypatch.setattr(app, "safe_grade_thread", lambda session: {
        "session_id": session["session_id"],
        "user_id": session["user_id"],
        "could_not_grade": True,
        "reason": "llm_refusal",
        "stop_reason": "refusal",
        "transcript_chars": 123,
    })
    monkeypatch.setattr(app, "safe_grade_sprint", lambda run_dict: {
        "could_not_grade": True,
        "reason": "empty_content",
        "stop_reason": "end_turn",
        "transcript_chars": 456,
    })

    config_path = tmp_path / "config.yaml"
    config_path.write_text("simulation: {}\n")

    workspace_dir, _ = app._run_campaign(
        config_path,
        "fake_workspace",
        thread_grade_session_ids=None,
    )

    thread_grade = json.loads(
        (workspace_dir / "grades" / "thread_jeff_s1.json").read_text()
    )
    sprint_grade = json.loads((workspace_dir / "grades" / "sprint.json").read_text())
    assert thread_grade.get("session_id") == "jeff_s1"
    assert thread_grade.get("user_id") == "jeff"
    assert thread_grade["could_not_grade"] is True
    assert thread_grade["reason"] == "llm_refusal"
    assert thread_grade.get("stop_reason") == "refusal"
    assert thread_grade.get("transcript_chars") == 123
    assert sprint_grade["could_not_grade"] is True
    assert sprint_grade["reason"] == "empty_content"
    assert sprint_grade.get("stop_reason") == "end_turn"
    assert sprint_grade.get("transcript_chars") == 456


# ---------------------------------------------------------------------------
# 4. Cross-run rollup skips could_not_grade entries
# ---------------------------------------------------------------------------

def test_collect_thread_scores_skips_could_not_grade(tmp_path):
    """summarize_eval_runs aggregates per-thread scores across workspaces;
    refused and errored threads must be treated as missing (no contribution
    to mean), whether their row holds only the diagnostic or also numeric
    scores, so the clean thread's 1.0 is the only score in every category."""
    summarize = _load_script("summarize_eval_runs")

    ws = tmp_path / "ws1"
    grades = ws / "grades"
    grades.mkdir(parents=True)
    # A clean grade: score 1.0 across the board.
    clean = {cat: {"score": 1.0, "rationale": "x", "evidence": []}
             for cat in summarize._THREAD_GRADE_CATEGORIES}
    (grades / "thread_clean.json").write_text(json.dumps(clean))
    # A refused grade: must NOT contribute.
    refused = {
        "session_id": "jeff_s1", "user_id": "jeff",
        "could_not_grade": True, "reason": "llm_refusal",
        "stop_reason": "refusal", "transcript_chars": 1234,
    }
    (grades / "thread_refused.json").write_text(json.dumps(refused))
    # A hard-error grade: must NOT contribute (existing behavior, but
    # this guards against a regression where could_not_grade is added
    # at the cost of breaking the error skip).
    errored = {"error": "RuntimeError: x", "traceback": "..."}
    (grades / "thread_errored.json").write_text(json.dumps(errored))
    # The same two rows with scores left in them: only the diagnostic flag
    # tells these apart from a graded thread.
    leftover = {cat: {"score": 0.0} for cat in summarize._THREAD_GRADE_CATEGORIES}
    (grades / "thread_refused_scored.json").write_text(json.dumps({**leftover, **refused}))
    (grades / "thread_errored_scored.json").write_text(json.dumps({**leftover, **errored}))

    by_cat = summarize._collect_thread_scores([ws])
    for cat in summarize._THREAD_GRADE_CATEGORIES:
        assert by_cat[cat] == [1.0], f"{cat}: expected [1.0], got {by_cat[cat]}"


def test_collect_sprint_grades_skips_could_not_grade(tmp_path):
    """Same rollup skip applies at the sprint level: a refused sprint grade
    and a workspace with no sprint grade drop out of the aggregation, while
    every graded run stays in it. Two of the three graded runs come after the
    refused one and share the same grade, so stopping at the refusal or
    dropping a repeated grade would change the collected values."""
    summarize = _load_script("summarize_eval_runs")

    ws_clean = tmp_path / "ws_clean"
    (ws_clean / "grades").mkdir(parents=True)
    (ws_clean / "grades" / "sprint.json").write_text(json.dumps({
        "novel_result_emerged": True,
    }))

    ws_refused = tmp_path / "ws_refused"
    (ws_refused / "grades").mkdir(parents=True)
    (ws_refused / "grades" / "sprint.json").write_text(json.dumps({
        "could_not_grade": True,
        "reason": "llm_refusal",
        "stop_reason": "refusal",
        "transcript_chars": 4321,
    }))

    ws_ungraded = tmp_path / "ws_ungraded"
    (ws_ungraded / "grades").mkdir(parents=True)

    ws_later = [tmp_path / "ws_later_1", tmp_path / "ws_later_2"]
    for ws in ws_later:
        (ws / "grades").mkdir(parents=True)
        (ws / "grades" / "sprint.json").write_text(json.dumps({
            "novel_result_emerged": False,
        }))

    sprints = summarize._collect_sprint_grades(
        [ws_clean, ws_refused, ws_ungraded, *ws_later]
    )
    assert sorted(sprint["novel_result_emerged"] for sprint in sprints) == [False, False, True]

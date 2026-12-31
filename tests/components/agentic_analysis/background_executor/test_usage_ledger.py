"""Test contract: every Bedrock call OPAL makes appends one well-formed line to
the process-global usage ledger, and a ledger write can never break the LLM call
it follows.

How: redirect the cached ledger path to a tmp file, drive the production
`_append_usage_ledger` helper with synthetic provider usage objects, and read
the file back. The input+output total, reasoning-token capture, thread-safe
appends under contention, and swallow-on-disk-failure are each asserted
directly. Caller attribution is checked at the boundary that actually sets it:
`agent_loop` is called from a named function with `_run_agent_iterations`
stubbed, and the test asserts the true caller name is threaded down rather than
an internal helper name — the failure mode where every loop call collapses to
`_run_agent_iterations`. The `--since` filter and grouping of
`usage_report.py` are exercised by loading the script module against a
hand-written ledger.

Out of scope: a live Bedrock round-trip; the provider call sites are wired to
the sink, but exercising them needs credentials.
"""

from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import opal.core_utils as core_utils

pytestmark = pytest.mark.gate


@pytest.fixture
def ledger(tmp_path, monkeypatch) -> Path:
    """Point the cached ledger path at a tmp file so the writer is isolated."""
    path = tmp_path / "store" / "usage" / "llm_usage.jsonl"
    monkeypatch.setattr(core_utils, "_usage_ledger_path_cache", path)
    return path


def _usage(input_tokens: int, output_tokens: int, reasoning: int | None = None):
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    if reasoning is not None:
        usage.output_token_details = SimpleNamespace(reasoning_tokens=reasoning)
    return usage


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_append_writes_one_complete_line_with_total(ledger):
    """One call appends exactly one line whose total_tokens is input+output and
    whose reasoning_tokens is null when the provider does not report them."""
    core_utils._append_usage_ledger(_usage(100, 50), "medium", "greeter")

    records = _read(ledger)
    assert len(records) == 1
    row = records[0]
    assert row["input_tokens"] == 100
    assert row["output_tokens"] == 50
    assert row["total_tokens"] == 150
    assert row["reasoning_tokens"] is None
    assert row["reasoning_effort"] == "medium"
    assert row["caller"] == "greeter"
    assert row["model"] == core_utils._BEDROCK_MODEL


def test_reasoning_tokens_captured_when_reported(ledger):
    """Reasoning tokens reported by the provider land in the line as a subset of
    output, leaving total_tokens as input+output only."""
    core_utils._append_usage_ledger(_usage(1000, 500, reasoning=200), "high", "investigator")

    row = _read(ledger)[0]
    assert row["reasoning_tokens"] == 200
    assert row["total_tokens"] == 1500


def test_explicit_model_is_recorded_for_capability_routing(ledger):
    """A routed call records its actual model instead of the process default."""
    core_utils._append_usage_ledger(
        _usage(20, 10),
        "medium",
        "biocyc_query",
        model="test.fast-model",
    )

    assert _read(ledger)[0]["model"] == "test.fast-model"


def test_internal_call_duration_is_recorded(ledger):
    """A measured provider call records its model-stage execution duration."""
    with core_utils.llm_usage_context(stage="schema_inference"):
        core_utils._append_usage_ledger(
            _usage(20, 10),
            "medium",
            "ingest_file",
            model="test.model",
            duration_ms=1234,
        )

    row = _read(ledger)[0]
    assert row["caller"] == "ingest_file"
    assert row["model"] == "test.model"
    assert row["stage"] == "schema_inference"
    assert row["duration_ms"] == 1234


def test_request_context_attributes_pollinate_usage(ledger):
    """Pollinate context adds workspace, task, candidate-set, and stage fields."""
    with core_utils.llm_usage_context(
        component="pollinate",
        workspace_id="pilot-a",
        task_id="task-123",
        candidate_fingerprint="abc",
    ):
        with core_utils.llm_usage_context(stage="belief_update"):
            core_utils._append_usage_ledger(_usage(20, 10), "high", "llm_call")

    row = _read(ledger)[0]
    assert row["component"] == "pollinate"
    assert row["workspace_id"] == "pilot-a"
    assert row["task_id"] == "task-123"
    assert row["candidate_fingerprint"] == "abc"
    assert row["stage"] == "belief_update"


def test_agent_loop_attributes_to_its_caller_not_an_internal_helper(ledger, monkeypatch):
    """agent_loop must record the function that called it (here `fake_greeter`),
    not the internal `_run_agent_iterations` where the create lives. The label
    is captured at the agent_loop boundary and threaded down, so stubbing the
    iteration helper to record what it received proves the propagation."""
    received = {}

    def fake_run(*_a, **kwargs):
        received["source_label"] = kwargs.get("source_label")
        return ("done", [], "objective")

    monkeypatch.setattr(core_utils, "_run_agent_iterations", fake_run)

    def fake_greeter():
        return core_utils.agent_loop("sys", [{"role": "user", "content": "hi"}], [], lambda n, a: "")

    fake_greeter()

    assert received["source_label"] == "fake_greeter"


def test_concurrent_appends_do_not_lose_or_tear_lines(ledger):
    """Fifty threads appending at once, each with its own caller name and input
    count, produce fifty independently parseable lines that hold every thread's
    call exactly once."""
    calls = [(f"worker-{index:02d}", 100 + index) for index in range(50)]
    threads = [
        threading.Thread(target=core_utils._append_usage_ledger, args=(_usage(input_tokens, 5), "low", caller))
        for caller, input_tokens in calls
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted((row["caller"], row["input_tokens"]) for row in _read(ledger)) == calls


def test_disk_write_failure_is_swallowed(ledger, monkeypatch, capsys):
    """A failing ledger write prints a non-fatal diagnostic and returns normally,
    so it can never propagate out of the LLM call it follows."""
    def boom(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(Path, "mkdir", boom)

    core_utils._append_usage_ledger(_usage(1, 1), "low", "greeter")

    assert "append failed (non-fatal)" in capsys.readouterr().out


def _load_report_module():
    spec = importlib.util.spec_from_file_location(
        "usage_report", Path(__file__).resolve().parents[4] / "scripts" / "usage_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_since_filter_drops_earlier_calls(tmp_path):
    """--since keeps only calls at or after the boundary; this is the 'reset'
    mechanism, so an older call before the boundary is excluded from the rows
    and a call stamped exactly at the boundary is kept."""
    report = _load_report_module()
    path = tmp_path / "llm_usage.jsonl"
    rows = [
        {"timestamp": "2026-05-30T12:00:00+00:00", "input_tokens": 10, "output_tokens": 5, "reasoning_tokens": None, "total_tokens": 15, "reasoning_effort": "low", "caller": "old"},
        {"timestamp": "2026-06-01T00:00:00+00:00", "input_tokens": 7, "output_tokens": 3, "reasoning_tokens": None, "total_tokens": 10, "reasoning_effort": "low", "caller": "at boundary"},
        {"timestamp": "2026-06-02T12:00:00+00:00", "input_tokens": 99, "output_tokens": 1, "reasoning_tokens": None, "total_tokens": 100, "reasoning_effort": "high", "caller": "new"},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    kept = report._load_rows(path, report._parse_since("2026-06-01"))

    assert [r["caller"] for r in kept] == ["at boundary", "new"]


def test_report_groups_calls_by_workspace_and_credential():
    """--by-workspace keys each call by its workspace and the credential it was
    billed to; a call recorded before workspace attribution existed lands in
    its own visible group instead of being merged into a team's total."""
    report = _load_report_module()
    rows = [
        {"workspace_id": "team-a", "credential": "team_a"},
        {"workspace_id": "team-a", "credential": "team_a"},
        {"workspace_id": "legacy", "credential": "server"},
        {},
    ]

    grouped = report._group(rows, report._workspace_and_credential)

    assert {key: len(group) for key, group in grouped.items()} == {
        "team-a / team_a": 2,
        "legacy / server": 1,
        "(no workspace) / (unrecorded)": 1,
    }

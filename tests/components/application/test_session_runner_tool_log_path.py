"""Test contract: SessionRunner wires agent_loop logging and owns lifecycle tools.

How: replace executor construction and agent_loop with recording fakes, then
assert the workspace log path and the ordered SessionManager lifecycle effects.

Out of scope: malformed-tool event serialization is tested with the
core_utils validator; this file verifies only SessionRunner wiring and dispatch.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import evals.session_runner as session_runner

pytestmark = pytest.mark.gate


class _FakeSessionManager:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, str | None]] = []

    def enable_automatic_review(self):
        pass

    def start_session(self, user_id: str) -> None:
        self.events.append(("start", user_id, None))
        return None

    def record_user_turn(self, user_id: str, message: str) -> None:
        self.events.append(("user", user_id, message))

    def record_assistant_turn(self, user_id: str, message: str) -> None:
        self.events.append(("assistant", user_id, message))

    def mark_idle(self, user_id: str) -> None:
        self.events.append(("idle", user_id, None))

    def end_session(self, user_id: str) -> None:
        self.events.append(("end", user_id, None))

    def log_tool_call(
        self,
        user_id: str,
        tool_name: str,
        arguments: dict,
        result: str,
        duration_ms: int,
    ) -> None:
        self.events.append(("tool", user_id, tool_name))


def _write_instruction_template(tmp_path: Path) -> Path:
    path = tmp_path / "project_instructions.md"
    path.write_text(
        "workspace=FILL_IN_YOUR_WORKSPACE_ID\nuser=FILL_IN_YOUR_USER_ID\n"
    )
    return path


def _build_runner(tmp_path: Path, monkeypatch, manager: _FakeSessionManager):
    workspace = SimpleNamespace(
        root=tmp_path,
        workspace_id="sim-test",
        store=object(),
        session_mgr=manager,
        project_config=None,
    )
    monkeypatch.setattr(session_runner, "build_tool_executors", lambda *a, **k: {})
    monkeypatch.setattr(session_runner, "wrap_for_session", lambda raw, **k: raw)
    return session_runner.SessionRunner(
        workspace,
        user_id="jeff",
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
        instructions_path=_write_instruction_template(tmp_path),
    )


def test_session_runner_passes_workspace_tool_log_path(tmp_path, monkeypatch):
    """A normal SessionRunner turn passes workspace/tool_executions.jsonl to
    agent_loop so malformed-tool events have a structured audit destination."""
    captured = {}
    workspace = SimpleNamespace(
        root=tmp_path,
        workspace_id="sim-test",
        store=object(),
        session_mgr=_FakeSessionManager(),
        project_config=None,
    )

    def fake_agent_loop(**kwargs):
        captured.update(kwargs)
        return "ok"

    monkeypatch.setattr(session_runner, "build_tool_executors", lambda *a, **k: {})
    monkeypatch.setattr(session_runner, "wrap_for_session", lambda raw, **k: raw)
    monkeypatch.setattr(session_runner, "agent_loop", fake_agent_loop)

    runner = session_runner.SessionRunner(
        workspace,
        user_id="jeff",
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
        instructions_path=_write_instruction_template(tmp_path),
    )

    runner.start()
    assert runner.turn("hello") == "ok"
    assert captured["tool_log_path"] == tmp_path / "tool_executions.jsonl"


def test_session_runner_excludes_internal_executors_from_public_dispatch(tmp_path, monkeypatch):
    """SessionRunner keeps scoped evidence but cannot dispatch the unscoped legacy reader."""
    workspace = SimpleNamespace(
        root=tmp_path,
        workspace_id="sim-test",
        store=object(),
        session_mgr=_FakeSessionManager(),
        project_config=None,
    )
    built = {
        "get_context_evidence": lambda **kwargs: "scoped",
        "get_investigation_notebook": lambda **kwargs: "unscoped",
    }
    monkeypatch.setattr(session_runner, "build_tool_executors", lambda *a, **k: built)
    monkeypatch.setattr(session_runner, "wrap_for_session", lambda raw, **k: raw)

    runner = session_runner.SessionRunner(
        workspace,
        user_id="jeff",
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
        instructions_path=_write_instruction_template(tmp_path),
    )

    assert "get_context_evidence" in runner._executors
    assert "get_investigation_notebook" not in runner._executors


def test_session_runner_handles_start_and_record_tools_without_duplicate_effects(
    tmp_path,
    monkeypatch,
):
    """Host-managed start and record calls acknowledge work SessionRunner already performs once."""
    manager = _FakeSessionManager()
    runner = _build_runner(tmp_path, monkeypatch, manager)

    runner.start()
    start_result = runner._execute_tool("session_start", {"user_id": "jeff"})
    record_result = runner._execute_tool(
        "session_record_turn",
        {"user_id": "jeff", "role": "user", "content": "hello"},
    )

    assert "already opened" in start_result
    assert "automatically" in record_result
    assert manager.events == [
        ("start", "jeff", None),
        ("tool", "jeff", "session_start"),
        ("tool", "jeff", "session_record_turn"),
    ]


def test_session_runner_defers_idle_and_end_until_after_assistant_recording(
    tmp_path,
    monkeypatch,
):
    """Idle and close take effect after the lifecycle-declared response is persisted."""
    manager = _FakeSessionManager()
    substantive = "The substantive response selected by the lifecycle contract."

    def fake_agent_loop(**kwargs):
        kwargs["tool_executor"](
            "session_record_turn",
            {
                "user_id": "jeff",
                "role": "assistant",
                "content": substantive,
                "tool_names": "",
            },
        )
        kwargs["tool_executor"]("session_mark_idle", {"user_id": "jeff"})
        kwargs["tool_executor"]("session_end", {"user_id": "jeff"})
        return kwargs["response_selector"]("finished pleasantry")

    monkeypatch.setattr(session_runner, "agent_loop", fake_agent_loop)
    runner = _build_runner(tmp_path, monkeypatch, manager)

    runner.start()
    response = runner.turn("goodbye")

    assert response == substantive
    assert manager.events == [
        ("start", "jeff", None),
        ("user", "jeff", "goodbye"),
        ("tool", "jeff", "session_record_turn"),
        ("tool", "jeff", "session_mark_idle"),
        ("tool", "jeff", "session_end"),
        ("assistant", "jeff", substantive),
        ("idle", "jeff", None),
        ("end", "jeff", None),
    ]
    assert runner.session_closed

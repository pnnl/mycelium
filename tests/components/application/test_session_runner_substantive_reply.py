"""Test contract: SessionRunner preserves the assistant response declared through its lifecycle tool.

How: stub the model responses around the real SessionRunner and agent_loop boundary,
then inspect the unified session log for the canonical response and tool-call order.
Out of scope: live-model compliance with the lifecycle prompt is covered by regression tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evals.session_runner as session_runner
import opal.core_utils as core_utils
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager

pytestmark = [pytest.mark.gate, pytest.mark.eval_core]


class _TextBlock(SimpleNamespace):
    type = "text"


class _ToolUse(SimpleNamespace):
    type = "tool_use"


class _StubResponse:
    def __init__(self, *, stop_reason: str, content: list) -> None:
        self.stop_reason = stop_reason
        self.content = content
        self.usage = SimpleNamespace(input_tokens=0, output_tokens=0)


class _StubMessages:
    def __init__(self, responses: list[_StubResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[dict] = []

    def create(self, **kwargs) -> _StubResponse:
        self.requests.append(kwargs)
        if not self._responses:
            raise AssertionError("SessionRunner made more model calls than expected.")
        return self._responses.pop(0)


def _write_instruction_template(tmp_path: Path) -> Path:
    path = tmp_path / "project_instructions.md"
    path.write_text(
        "workspace=FILL_IN_YOUR_WORKSPACE_ID\nuser=FILL_IN_YOUR_USER_ID\n"
    )
    return path


def _build_runner(
    tmp_path: Path,
    monkeypatch,
    executors: dict | None = None,
) -> tuple[session_runner.SessionRunner, Path]:
    sessions_dir = tmp_path / "sessions"
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    manager = SessionManager(store, {}, [], sessions_dir)
    workspace = SimpleNamespace(
        root=tmp_path,
        workspace_id="test-substantive-reply",
        store=store,
        session_mgr=manager,
        project_config=None,
    )
    monkeypatch.setattr(
        session_runner,
        "build_tool_executors",
        lambda *args, **kwargs: executors or {},
    )
    monkeypatch.setattr(session_runner, "wrap_for_session", lambda raw, **kwargs: raw)
    monkeypatch.setattr(
        session_runner,
        "artifact_completion_corrective",
        lambda final, objective, writes: None,
    )
    monkeypatch.setattr(core_utils, "_usage_ledger_path_cache", tmp_path / "usage.jsonl")
    runner = session_runner.SessionRunner(
        workspace,
        user_id="jeff",
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
        instructions_path=_write_instruction_template(tmp_path),
        verbose=False,
    )
    return runner, sessions_dir


def _read_session_events(sessions_dir: Path) -> list[dict]:
    session_files = list((sessions_dir / "jeff").glob("*.jsonl"))
    assert len(session_files) == 1
    return [json.loads(line) for line in session_files[0].read_text().splitlines()]


def _stub_model(monkeypatch, responses: list[_StubResponse]) -> _StubMessages:
    messages = _StubMessages(responses)
    client = SimpleNamespace(messages=messages)
    monkeypatch.setattr(core_utils, "_get_client", lambda: client)
    return messages


def _record_response(
    content: object,
    *,
    role: str = "assistant",
    user_id: str = "jeff",
    record_id: str = "record-assistant",
) -> _ToolUse:
    return _ToolUse(
        name="session_record_turn",
        input={
            "user_id": user_id,
            "role": role,
            "content": content,
            "tool_names": "differential_analysis",
        },
        id=record_id,
    )


def _tool_then_terminal_responses(
    tool_use: _ToolUse,
    terminal_response: str,
) -> list[_StubResponse]:
    return [
        _StubResponse(stop_reason="tool_use", content=[tool_use]),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text=terminal_response)],
        ),
    ]


def test_assistant_lifecycle_record_selects_substantive_response(tmp_path, monkeypatch):
    """A declared assistant response wins over a later terminal pleasantry and is persisted once."""
    substantive = "The analysis found five reproducible features with corrected q-values below 0.05."
    pleasantry = "Let me know if you would like anything else."
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[
                _TextBlock(text=substantive),
                _record_response(substantive),
            ],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text=pleasantry)],
        ),
    ]
    _stub_model(monkeypatch, responses)
    runner, sessions_dir = _build_runner(tmp_path, monkeypatch)

    runner.start()
    returned = runner.turn("Summarize the corrected analysis.")
    events = _read_session_events(sessions_dir)
    assistant_events = [
        event for event in events
        if event.get("event") == "turn" and event.get("role") == "assistant"
    ]
    record_index = next(
        index for index, event in enumerate(events)
        if event.get("event") == "tool_call"
        and event.get("tool_name") == "session_record_turn"
    )
    assistant_index = events.index(assistant_events[0])

    assert returned == substantive
    assert len(assistant_events) == 1
    assert assistant_events[0]["content"] == substantive
    assert assistant_events[0]["content"] != pleasantry
    assert events[record_index]["arguments"] == {
        "user_id": "jeff",
        "role": "assistant",
        "content": substantive,
        "tool_names": "differential_analysis",
    }
    assert record_index < assistant_index


def test_substantive_response_reaches_the_next_model_turn(tmp_path, monkeypatch):
    """The next model request sees the canonical response at the prior turn boundary."""
    substantive = "The first turn's substantive response."
    responses = [
        *_tool_then_terminal_responses(
            _record_response(substantive),
            "Closing pleasantry.",
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="The second turn response.")],
        ),
    ]
    model_messages = _stub_model(monkeypatch, responses)
    runner, _sessions_dir = _build_runner(tmp_path, monkeypatch)

    runner.start()
    runner.turn("First question.")
    runner.turn("Second question.")
    second_turn_request = model_messages.requests[2]["messages"]

    assert second_turn_request[-2] == {"role": "assistant", "content": substantive}
    assert second_turn_request[-1]['role'] == 'user'
    assert second_turn_request[-1]['content'].split('\n\nSupplementary workspace memory', 1)[0] == 'Second question.'


def test_history_repair_is_bounded_to_the_current_turn(tmp_path, monkeypatch):
    """An exit without a plain assistant message cannot rewrite an earlier turn."""
    observed_assistant_history: list[str] = []
    call_count = 0

    def fake_agent_loop(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            kwargs["messages"].append({"role": "assistant", "content": "turn one"})
            return "turn one"
        if call_count == 2:
            kwargs["tool_executor"](
                "session_record_turn",
                _record_response("turn two declared answer").input,
            )
            selector = kwargs.get("response_selector", lambda response: response)
            return selector("turn two terminal response")

        observed_assistant_history.extend(
            message["content"]
            for message in kwargs["messages"]
            if message.get("role") == "assistant" and "tool_calls" not in message
        )
        kwargs["messages"].append({"role": "assistant", "content": "turn three"})
        return "turn three"

    monkeypatch.setattr(session_runner, "agent_loop", fake_agent_loop)
    runner, _sessions_dir = _build_runner(tmp_path, monkeypatch)

    runner.start()
    runner.turn("First question.")
    runner.turn("Second question.")
    runner.turn("Third question.")

    assert observed_assistant_history == ["turn one", "turn two declared answer"]


def test_artifact_floor_diagnostic_outranks_assistant_declaration(tmp_path, monkeypatch):
    """A polished declaration cannot suppress the loud missing-artifact diagnostic."""
    declared = "Here is a polished experiment design, nothing persisted."
    responses = [
        *_tool_then_terminal_responses(
            _record_response(declared),
            "Finished.",
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="Still not persisted.")],
        ),
    ]
    _stub_model(monkeypatch, responses)
    runner, sessions_dir = _build_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(
        session_runner,
        "artifact_completion_corrective",
        lambda final, objective, writes: "Persist an experiment_proposal.",
    )

    runner.start()
    returned = runner.turn("Design and persist the experiment.")
    assistant_events = [
        event for event in _read_session_events(sessions_dir)
        if event.get("event") == "turn" and event.get("role") == "assistant"
    ]

    assert returned.startswith("ARTIFACT CONTRACT NOT MET")
    assert [event["content"] for event in assistant_events] == [returned]


def test_successful_artifact_retry_replaces_stale_assistant_declaration(
    tmp_path,
    monkeypatch,
):
    """A successful artifact retry returns and logs its corrected answer, not the first draft."""
    declared = "Here is a polished experiment design. Nothing was persisted."
    corrected = "Persisted the experiment_proposal as entry-42."
    stored_content = "A bounded experiment proposal."
    responses = [
        *_tool_then_terminal_responses(
            _record_response(declared),
            "Finished.",
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[
                _ToolUse(
                    name="store_write",
                    input={
                        "entry_type": "experiment_proposal",
                        "content": stored_content,
                    },
                    id="store-proposal",
                ),
            ],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text=corrected)],
        ),
    ]
    _stub_model(monkeypatch, responses)

    def store_write(**_arguments) -> str:
        return json.dumps({"entry_id": "entry-42", "status": "stored"})

    runner, sessions_dir = _build_runner(
        tmp_path,
        monkeypatch,
        executors={"store_write": store_write},
    )
    monkeypatch.setattr(
        session_runner,
        "artifact_completion_corrective",
        lambda _final, _objective, writes: (
            None if writes else "Persist an experiment_proposal."
        ),
    )

    runner.start()
    returned = runner.turn("Design and persist the experiment.")
    assistant_events = [
        event for event in _read_session_events(sessions_dir)
        if event.get("event") == "turn" and event.get("role") == "assistant"
    ]

    assert returned == (
        f"{corrected}\n\n"
        "Recorded summary (entry-42):\n"
        f"{stored_content}"
    )
    assert declared not in returned
    assert [event["content"] for event in assistant_events] == [returned]


def test_store_write_corrections_apply_to_assistant_declaration(tmp_path, monkeypatch):
    """Stored content and provenance remain visible when the declared response is terse."""
    declared = "I recorded the finding."
    stored_content = "Q877S7 changed by 1.25 log2 units with q=0.004."
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[
                _ToolUse(
                    name="store_write",
                    input={"entry_type": "finding", "content": stored_content},
                    id="store-finding",
                ),
                _record_response(declared),
            ],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="Let me know if you need anything else.")],
        ),
    ]
    _stub_model(monkeypatch, responses)

    def store_write(**_arguments) -> str:
        return json.dumps({
            "entry_id": "finding-1",
            "status": "stored",
            "derived_from": ["abc-123"],
        })

    runner, sessions_dir = _build_runner(
        tmp_path,
        monkeypatch,
        executors={"store_write": store_write},
    )

    runner.start()
    returned = runner.turn("Persist the differential result.")
    assistant_events = [
        event for event in _read_session_events(sessions_dir)
        if event.get("event") == "turn" and event.get("role") == "assistant"
    ]

    assert returned == (
        f"{declared}\n\n"
        "Recorded summary (finding-1):\n"
        f"{stored_content}\n\n"
        "Source context: ctx:abc-123"
    )
    assert [event["content"] for event in assistant_events] == [returned]


def test_terminal_response_is_fallback_without_assistant_record(tmp_path, monkeypatch):
    """With no assistant lifecycle declaration, the terminal agent_loop text remains canonical."""
    terminal = "The ordinary terminal response remains available."
    _stub_model(
        monkeypatch,
        [_StubResponse(stop_reason="end_turn", content=[_TextBlock(text=terminal)])],
    )
    runner, sessions_dir = _build_runner(tmp_path, monkeypatch)

    runner.start()
    returned = runner.turn("Give me the ordinary response.")
    assistant_events = [
        event for event in _read_session_events(sessions_dir)
        if event.get("event") == "turn" and event.get("role") == "assistant"
    ]

    assert returned == terminal
    assert [event["content"] for event in assistant_events] == [terminal]


@pytest.mark.parametrize(
    "arguments",
    [
        {"user_id": "jeff", "role": "user", "content": "the user message"},
        {"user_id": "jeff", "role": "system", "content": "wrong role"},
        {"user_id": "jeff", "role": "assistant", "content": ""},
        {"user_id": "jeff", "role": "assistant", "content": "   "},
        {"user_id": "jeff", "role": "assistant", "content": None},
        {"user_id": "jeff", "role": "assistant"},
    ],
)
def test_invalid_assistant_declarations_preserve_terminal_fallback(
    tmp_path,
    monkeypatch,
    arguments,
):
    """User, wrong-role, empty, missing, and non-string records cannot replace the fallback."""
    terminal = "The validated terminal response."
    tool_use = _ToolUse(
        name="session_record_turn",
        input=arguments,
        id="invalid-record",
    )
    _stub_model(monkeypatch, _tool_then_terminal_responses(tool_use, terminal))
    runner, sessions_dir = _build_runner(tmp_path, monkeypatch)

    runner.start()
    returned = runner.turn("Keep the fallback response.")
    assistant_events = [
        event for event in _read_session_events(sessions_dir)
        if event.get("event") == "turn" and event.get("role") == "assistant"
    ]

    assert returned == terminal
    assert [event["content"] for event in assistant_events] == [terminal]


def test_missing_user_id_fails_explicitly(tmp_path, monkeypatch):
    """A lifecycle declaration without its required user_id is rejected explicitly."""
    runner, _sessions_dir = _build_runner(tmp_path, monkeypatch)

    with pytest.raises(ValueError, match="requires user_id"):
        runner._execute_tool(
            "session_record_turn",
            {"role": "assistant", "content": "missing required user"},
        )


def test_latest_valid_assistant_declaration_wins_deterministically(tmp_path, monkeypatch):
    """When the model records twice unexpectedly, the latest valid declaration is canonical."""
    first = "A preliminary response."
    revised = "The revised and final substantive response."
    terminal = "Done."
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[
                _record_response(first, record_id="record-first"),
                _record_response(revised, record_id="record-revised"),
            ],
        ),
        _StubResponse(stop_reason="end_turn", content=[_TextBlock(text=terminal)]),
    ]
    _stub_model(monkeypatch, responses)
    runner, sessions_dir = _build_runner(tmp_path, monkeypatch)

    runner.start()
    returned = runner.turn("Revise the answer if needed.")
    events = _read_session_events(sessions_dir)
    record_events = [
        event for event in events
        if event.get("event") == "tool_call"
        and event.get("tool_name") == "session_record_turn"
    ]
    assistant_events = [
        event for event in events
        if event.get("event") == "turn" and event.get("role") == "assistant"
    ]

    assert returned == revised
    assert [event["arguments"]["content"] for event in record_events] == [first, revised]
    assert [event["content"] for event in assistant_events] == [revised]


def test_malformed_or_wrong_user_arguments_fail_explicitly(
    tmp_path,
    monkeypatch,
):
    """Wrong-user and non-object lifecycle arguments fail before acknowledgement."""
    runner, _sessions_dir = _build_runner(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="scoped to 'jeff'"):
        runner._execute_tool(
            "session_record_turn",
            _record_response("wrong user", user_id="lummy").input,
        )
    with pytest.raises(ValueError, match="requires an argument object"):
        runner._execute_tool("session_record_turn", ["not", "an", "object"])

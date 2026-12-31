"""Test contract: when the model returns a tool_use block whose name is not
in TOOL_DEFINITIONS, agent_loop does NOT crash the scenario runner. Instead
the diagnostic is recorded as a machine-readable `malformed_tool_use` event
in the tool log, and a synthetic is_error tool_result is paired with the
malformed block so the model gets one corrective retry to call a real tool
or answer without tools. If the retry iteration is also fully malformed,
agent_loop appends a deterministic assistant turn and returns it.

How: the helper-level tests build a SimpleNamespace tool_use block whose
name is the malformed XML-flavored string observed in the Scenario A
failure log and call `_diagnose_tool_use_block` directly. The
integration-level test stubs the Anthropic SDK client to drive agent_loop
through (malformed → corrective recovery → end_turn) and through
(malformed → malformed → giveup), confirming no tool_executor dispatch on
the malformed names, no traceback, and the right deterministic result.

Out of scope: real Bedrock-side requests. The corrective-retry policy is
tested at the agent_loop API boundary via a stubbed client, not against
the live provider.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from opal.core_utils import (
    _diagnose_tool_use_block,
    _format_malformed_giveup_message,
    _format_malformed_tool_result,
    _sanitize_assistant_blocks_for_replay,
    agent_loop,
)

pytestmark = pytest.mark.gate


# The exact malformed name observed in the Scenario A failure log
# (/tmp/opal_scenarios_abc_full_grade_20260526T004117Z.log).
MALFORMED_NAME = 'search_findings" >\n<parameter name="contains'


def _malformed_block() -> SimpleNamespace:
    return SimpleNamespace(
        name=MALFORMED_NAME,
        input={},
        id="toolu_test_malformed_01",
    )


# ---------------------------------------------------------------------------
# Helper-level contract: diagnose, don't raise
# ---------------------------------------------------------------------------

def test_diagnose_tool_use_block_returns_diagnostic_without_raising():
    """A name not in known_tool_names must produce a diagnostic dict carrying
    every field needed for triage. The function returns the dict — it does
    NOT raise, because agent_loop runs a controlled corrective retry."""
    known = {"search_findings", "get_finding", "store_summary"}

    diagnostic = _diagnose_tool_use_block(
        _malformed_block(),
        known,
        stop_reason="tool_use",
        iteration=3,
        user_message_text="Look up findings about 48hr Oscillation",
        tool_log_path=None,
        model="test.capability-model",
    )

    assert diagnostic is not None
    assert diagnostic["raw_block_name"] == MALFORMED_NAME
    assert diagnostic["raw_block_input"] == {}
    assert diagnostic["stop_reason"] == "tool_use"
    assert diagnostic["iteration"] == 3
    assert "48hr Oscillation" in diagnostic["recent_user_message"]
    assert diagnostic["model"] == "test.capability-model"
    assert "search_findings" in diagnostic["known_tool_names"]


def test_diagnose_tool_use_block_accepts_known_name():
    """A name that is an exact known tool returns None and writes no
    malformed_tool_use event."""
    known = {"search_findings"}
    block = SimpleNamespace(name="search_findings", input={"query": "x"}, id="ok")
    assert _diagnose_tool_use_block(
        block,
        known,
        stop_reason="tool_use",
        iteration=0,
        user_message_text="",
        tool_log_path=None,
        model="test.capability-model",
    ) is None


def test_diagnose_tool_use_block_writes_log_event(tmp_path: Path):
    """When a tool_log_path is supplied, the malformed event must be
    appended to the log before the function returns — post-mortem inspection
    of a workspace tool log must capture every malformed_tool_use event
    even when agent_loop later bails out."""
    log_path = tmp_path / "events" / "tool_log.jsonl"
    known = {"search_findings"}

    diagnostic = _diagnose_tool_use_block(
        _malformed_block(),
        known,
        stop_reason="tool_use",
        iteration=2,
        user_message_text="anything",
        tool_log_path=log_path,
        model="test.capability-model",
    )

    assert diagnostic is not None
    assert log_path.exists(), "malformed-tool event must be persisted"
    events = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    assert len(events) == 1
    event = events[0]
    assert event["event_type"] == "malformed_tool_use"
    assert event["raw_block_name"] == MALFORMED_NAME
    assert event["iteration"] == 2
    assert event["model"] == "test.capability-model"
    assert "timestamp" in event


def test_diagnose_tool_use_block_does_not_attempt_repair():
    """Prefix-match style recovery is explicitly out of scope. A name that
    starts with a known tool name but is not exactly equal must still be
    flagged as malformed — this prevents silent repair from sneaking back in
    via a 'helpful' future refactor."""
    known = {"search_findings"}
    diagnostic = _diagnose_tool_use_block(
        _malformed_block(),
        known,
        stop_reason="tool_use",
        iteration=0,
        user_message_text="",
        tool_log_path=None,
        model="test.capability-model",
    )
    assert diagnostic is not None
    assert diagnostic["raw_block_name"] == MALFORMED_NAME


def test_format_malformed_tool_result_lists_known_tools():
    """The synthetic tool_result body sent to the model on the corrective
    retry iteration must (a) call out the bad name explicitly, (b) list the
    known tool names, and (c) tell the model it can answer without tools."""
    text = _format_malformed_tool_result(MALFORMED_NAME, {"search_findings", "get_finding"})
    assert MALFORMED_NAME in text or repr(MALFORMED_NAME) in text
    assert "search_findings" in text
    assert "get_finding" in text
    assert "without tools" in text


def test_format_malformed_giveup_message_points_at_tool_log_when_configured(tmp_path: Path):
    """When the corrective retry also returns malformed tool_use AND a tool
    log path is configured, the give-up turn names the bad tool string and
    points readers at the malformed_tool_use event in the tool log."""
    diagnostic = {"raw_block_name": MALFORMED_NAME}
    msg = _format_malformed_giveup_message(diagnostic, tool_log_path=tmp_path / "tool_log.jsonl")
    assert "malformed" in msg.lower()
    assert "tool log" in msg.lower()
    assert repr(MALFORMED_NAME) in msg or MALFORMED_NAME in msg


def test_format_malformed_giveup_message_omits_tool_log_pointer_when_none():
    """Some callers such as ask.py pass tool_log_path=None. The
    give-up text must not promise readers a tool-log event that was never
    written. It must still name the malformed name for triage and state
    explicitly that the diagnostic was not persisted."""
    diagnostic = {"raw_block_name": MALFORMED_NAME}
    msg = _format_malformed_giveup_message(diagnostic, tool_log_path=None)
    assert "malformed" in msg.lower()
    # Must not direct readers to "see the malformed_tool_use event" since no
    # such event exists when no tool_log_path was configured.
    assert "see the malformed_tool_use event" not in msg.lower()
    assert "see malformed_tool_use event" not in msg.lower()
    # Must explicitly acknowledge that no diagnostic was persisted, so a
    # reader who searches the (non-existent) tool log understands why.
    assert "not persisted" in msg.lower() or "no tool log path" in msg.lower()
    assert repr(MALFORMED_NAME) in msg or MALFORMED_NAME in msg


# ---------------------------------------------------------------------------
# Replay safety: malformed tool_use must NOT survive into the message
# history that gets re-sent on the next API call.
# ---------------------------------------------------------------------------

def test_sanitize_assistant_blocks_replaces_malformed_tool_use_with_text():
    """A captured assistant block list with one malformed tool_use and one
    valid tool_use must become a list where the malformed one is a text
    block describing the suppression, and the valid one is unchanged."""
    blocks = [
        {"type": "thinking", "thinking": "...", "signature": "sig"},
        {"type": "tool_use", "id": "ok_id", "name": "search_findings", "input": {"q": "x"}},
        {"type": "tool_use", "id": "bad_id", "name": MALFORMED_NAME, "input": {}},
        {"type": "text", "text": "trailing"},
    ]
    sanitized = _sanitize_assistant_blocks_for_replay(blocks, {"search_findings"})
    # thinking + valid tool_use + text retained
    assert sanitized[0]["type"] == "thinking"
    assert sanitized[1]["type"] == "tool_use"
    assert sanitized[1]["name"] == "search_findings"
    # malformed tool_use rewritten to text describing the suppression.
    # Model-facing scaffolding only — must name the malformed string for the
    # model to understand context, must NOT promise a tool-log lookup since
    # the sanitizer has no signal about whether a log path was configured.
    assert sanitized[2]["type"] == "text"
    assert "malformed" in sanitized[2]["text"]
    assert MALFORMED_NAME in sanitized[2]["text"] or repr(MALFORMED_NAME) in sanitized[2]["text"]
    assert "tool log" not in sanitized[2]["text"].lower()
    assert sanitized[3]["type"] == "text"
    assert sanitized[3]["text"] == "trailing"


def test_sanitize_assistant_blocks_passes_through_when_all_valid():
    """No malformed tool_use → output identical to input."""
    blocks = [
        {"type": "thinking", "thinking": "x", "signature": "y"},
        {"type": "tool_use", "id": "ok", "name": "search_findings", "input": {}},
    ]
    sanitized = _sanitize_assistant_blocks_for_replay(blocks, {"search_findings"})
    assert sanitized == blocks


# ---------------------------------------------------------------------------
# Integration-level contract: agent_loop survives malformed tool_use
# ---------------------------------------------------------------------------

class _ToolUse(SimpleNamespace):
    type = "tool_use"


class _TextBlock(SimpleNamespace):
    type = "text"


class _StubResponse:
    """Mimics the subset of an Anthropic Messages response that agent_loop
    reads: stop_reason, content blocks, and usage counters."""

    def __init__(self, *, stop_reason: str, content: list):
        self.stop_reason = stop_reason
        self.content = content
        self.usage = SimpleNamespace(input_tokens=0, output_tokens=0)


def _make_stub_client(responses: list[_StubResponse]):
    """Return (client, captured) where each .create() call pops the next
    queued response and appends the request kwargs to `captured`."""
    captured: list[dict] = []
    queue = list(responses)

    class _StubMessages:
        def create(self, **kwargs):
            captured.append(kwargs)
            if not queue:
                raise AssertionError(
                    "agent_loop made more API calls than the stub had queued. "
                    f"Captured so far: {len(captured)} calls."
                )
            return queue.pop(0)

    class _StubClient:
        messages = _StubMessages()

    return _StubClient(), captured


def _dispatch_tracker():
    """Tool-executor that records each call and returns a constant result.
    Used to assert the malformed name is never dispatched."""
    calls: list[tuple[str, dict]] = []

    def _exec(name: str, args: dict) -> str:
        calls.append((name, args))
        return json.dumps({"ok": True, "name": name})

    return _exec, calls


def test_agent_loop_recovers_from_malformed_then_valid(monkeypatch, tmp_path):
    """Provider emits a malformed tool_use on iteration 0. agent_loop must:
    (a) not call tool_executor with the malformed name,
    (b) record a malformed_tool_use event to the tool log,
    (c) on the retry request: NOT replay the malformed name in any
        assistant tool_use block, instead deliver the corrective directive
        as a leading text block in the next user message,
    (d) on iteration 1, accept the model's plain end_turn answer.

    Replay safety is the load-bearing assertion here: Anthropic validates
    assistant-history tool_use names against the declared tools parameter,
    so leaving the malformed name in the assistant content would convert
    the original crash into a provider-side rejection on retry.
    """
    tool_log = tmp_path / "tool_log.jsonl"
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name=MALFORMED_NAME, input={}, id="toolu_bad")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="recovered: answering without tools.")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, dispatched = _dispatch_tracker()
    tools = [
        {"function": {"name": "search_findings", "description": "",
                       "parameters": {"type": "object", "properties": {}}}},
    ]
    messages = [{"role": "user", "content": "Look up findings about 48hr Oscillation."}]

    final = agent_loop(
        system_prompt="sys",
        messages=messages,
        tools=tools,
        tool_executor=tool_exec,
        max_iterations=5,
        verbose=False,
        tool_log_path=tool_log,
    )

    assert final.startswith("recovered:"), final
    # The malformed name must never be dispatched.
    assert dispatched == [], f"tool_executor was called with: {dispatched}"
    # The malformed event must be persisted to the tool log.
    events = [json.loads(line) for line in tool_log.read_text().splitlines() if line.strip()]
    malformed_events = [e for e in events if e.get("event_type") == "malformed_tool_use"]
    assert len(malformed_events) == 1
    assert malformed_events[0]["raw_block_name"] == MALFORMED_NAME

    # The retry request must NOT contain the malformed name in any
    # assistant tool_use block — that is the Anthropic API replay
    # rejection risk this sanitization fixes.
    retry_request = captured[1]
    retry_assistant_tool_use_names = [
        block.get("name")
        for msg in retry_request["messages"]
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "tool_use"
    ]
    assert MALFORMED_NAME not in retry_assistant_tool_use_names, (
        f"malformed name leaked into retry assistant tool_use history: "
        f"{retry_assistant_tool_use_names}"
    )

    # And the retry request must NOT contain any tool_result paired with
    # the malformed id — the synthetic corrective directive is a leading
    # user-message text block instead.
    retry_user_blocks = [
        block
        for msg in retry_request["messages"]
        if msg.get("role") == "user" and isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict)
    ]
    retry_tool_results = [b for b in retry_user_blocks if b.get("type") == "tool_result"]
    assert not retry_tool_results, (
        f"no tool_result should pair with a sanitized malformed tool_use; got: "
        f"{retry_tool_results}"
    )
    retry_text_blocks = [b for b in retry_user_blocks if b.get("type") == "text"]
    assert any("not a valid tool" in (b.get("text") or "") for b in retry_text_blocks), (
        f"corrective directive must reach the model as a leading text block "
        f"in the next user message; got: {retry_text_blocks}"
    )


def test_agent_loop_giveup_after_two_malformed_iterations(monkeypatch, tmp_path):
    """If the corrective-retry iteration is ALSO fully malformed, agent_loop
    must stop the loop, append a deterministic giveup assistant turn naming
    the malformed name and the tool log, and return that turn — never call
    tool_executor with a malformed name and never raise a Python exception.
    """
    tool_log = tmp_path / "tool_log.jsonl"
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name=MALFORMED_NAME, input={}, id="toolu_bad_1")],
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name=MALFORMED_NAME, input={}, id="toolu_bad_2")],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, dispatched = _dispatch_tracker()
    tools = [
        {"function": {"name": "search_findings", "description": "",
                       "parameters": {"type": "object", "properties": {}}}},
    ]
    messages = [{"role": "user", "content": "go"}]

    final = agent_loop(
        system_prompt="sys",
        messages=messages,
        tools=tools,
        tool_executor=tool_exec,
        max_iterations=5,
        verbose=False,
        tool_log_path=tool_log,
    )

    assert "malformed" in final.lower()
    assert "tool log" in final.lower()
    assert dispatched == [], f"tool_executor was called with: {dispatched}"
    events = [json.loads(line) for line in tool_log.read_text().splitlines() if line.strip()]
    malformed_events = [e for e in events if e.get("event_type") == "malformed_tool_use"]
    assert len(malformed_events) == 2, malformed_events


def test_agent_loop_dispatches_valid_tools_unchanged(monkeypatch, tmp_path):
    """Regression guard: in the absence of malformed tool_use blocks, the
    existing happy path is unchanged — agent_loop dispatches the tool, sends
    the result back, and returns the model's end_turn text."""
    tool_log = tmp_path / "tool_log.jsonl"
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={"q": "x"}, id="toolu_ok")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="answer.")],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, dispatched = _dispatch_tracker()
    tools = [
        {"function": {"name": "search_findings", "description": "",
                       "parameters": {"type": "object", "properties": {}}}},
    ]
    messages = [{"role": "user", "content": "go"}]

    final = agent_loop(
        system_prompt="sys",
        messages=messages,
        tools=tools,
        tool_executor=tool_exec,
        max_iterations=5,
        verbose=False,
        tool_log_path=tool_log,
    )

    assert final == "answer."
    assert dispatched == [("search_findings", {"q": "x"})]
    # No malformed events should land in the log on the happy path.
    if tool_log.exists():
        events = [json.loads(line) for line in tool_log.read_text().splitlines() if line.strip()]
        assert not any(e.get("event_type") == "malformed_tool_use" for e in events)


def test_mixed_valid_and_malformed_iteration_orders_tool_results_before_corrective(monkeypatch, tmp_path):
    """A single iteration with one valid tool_use AND one malformed tool_use
    must produce a next-user-message whose tool_result block comes BEFORE
    any corrective text block. Anthropic's tool protocol expects tool_result
    blocks to immediately follow the assistant's tool_use blocks; trailing
    corrective text for the sanitized malformed entry must not push the
    tool_result down. The valid call is replayed under its own id with the
    result it returned, and no result is sent for the malformed one."""
    tool_log = tmp_path / "tool_log.jsonl"
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[
                _ToolUse(name="search_findings", input={"q": "x"}, id="toolu_ok"),
                _ToolUse(name=MALFORMED_NAME, input={}, id="toolu_bad"),
            ],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="recovered after mixed iter.")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, dispatched = _dispatch_tracker()
    tools = [
        {"function": {"name": "search_findings", "description": "",
                       "parameters": {"type": "object", "properties": {}}}},
    ]
    messages = [{"role": "user", "content": "go"}]

    final = agent_loop(
        system_prompt="sys",
        messages=messages,
        tools=tools,
        tool_executor=tool_exec,
        max_iterations=5,
        verbose=False,
        tool_log_path=tool_log,
    )

    assert final.startswith("recovered after mixed iter."), final
    # Only the valid tool was dispatched.
    assert dispatched == [("search_findings", {"q": "x"})], dispatched

    # Inspect the user message on the retry request: tool_result must precede
    # any corrective text block.
    retry_request = captured[1]
    user_msgs = [m for m in retry_request["messages"] if m.get("role") == "user"]
    # The most recent user message before the retry call carries the tool
    # results + corrective directive.
    user_content = user_msgs[-1]["content"]
    assert isinstance(user_content, list)
    types_in_order = [b["type"] for b in user_content if isinstance(b, dict)]
    assert "tool_result" in types_in_order
    assert "text" in types_in_order
    tr_index = types_in_order.index("tool_result")
    txt_index = next(
        i for i, b in enumerate(user_content)
        if isinstance(b, dict) and b["type"] == "text"
        and "not a valid tool" in (b.get("text") or "")
    )
    assert tr_index < txt_index, (
        f"tool_result must precede corrective text in the retry user message; "
        f"got order: {types_in_order}"
    )
    requested = [b["id"] for m in retry_request["messages"] if m["role"] == "assistant"
                 for b in m["content"] if b["type"] == "tool_use"]
    returned = [(b["tool_use_id"], b["content"]) for b in user_content if b["type"] == "tool_result"]
    assert requested == ["toolu_ok"]
    assert returned == [("toolu_ok", '{"ok": true, "name": "search_findings"}')]


def test_malformed_does_not_poison_session_history_across_turns(monkeypatch, tmp_path):
    """SessionRunner shares its `messages` list across user turns. If a
    malformed tool_use survives in that list, every subsequent agent_loop
    call replays it — turning a single provider glitch into a permanent
    Anthropic API rejection for that session.

    Setup: two consecutive agent_loop calls share the same messages list,
    simulating two user turns in one SessionRunner session. The first turn
    sees a malformed tool_use, a valid one and then an end_turn. The second
    turn must NOT replay the malformed name in any tool_use block when it
    issues its first messages.create call — the sanitization step must have
    rewritten the malformed block to text before persistence. The rest of the
    first turn must still be there: its question, its valid tool call and its
    answer.
    """
    tool_log = tmp_path / "tool_log.jsonl"
    responses = [
        # --- Turn 1
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name=MALFORMED_NAME, input={}, id="toolu_bad_1")],
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={"q": "x"}, id="toolu_ok")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="turn1 answer.")],
        ),
        # --- Turn 2
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="turn2 answer.")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, _ = _dispatch_tracker()
    tools = [
        {"function": {"name": "search_findings", "description": "",
                       "parameters": {"type": "object", "properties": {}}}},
    ]
    messages = [{"role": "user", "content": "user turn 1."}]

    agent_loop(system_prompt="sys", messages=messages, tools=tools,
               tool_executor=tool_exec, max_iterations=5, verbose=False,
               tool_log_path=tool_log)

    messages.append({"role": "user", "content": "user turn 2."})
    agent_loop(system_prompt="sys", messages=messages, tools=tools,
               tool_executor=tool_exec, max_iterations=5, verbose=False,
               tool_log_path=tool_log)

    # Walk every assistant tool_use block sent in the FIRST request of turn 2
    # (captured[3]) and assert the malformed name is not among them. This is
    # the load-bearing check: replaying the malformed name across user turns
    # would crash the session even though turn 1 succeeded.
    turn2_first_request = captured[3]
    turn2_history_tool_use_names = [
        block.get("name")
        for msg in turn2_first_request["messages"]
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), list)
        for block in msg["content"]
        if isinstance(block, dict) and block.get("type") == "tool_use"
    ]
    assert MALFORMED_NAME not in turn2_history_tool_use_names, (
        f"malformed name persisted into turn-2 history; sanitization failed. "
        f"All tool_use names in turn-2 history: {turn2_history_tool_use_names}"
    )
    spoken = [m["content"] for m in turn2_first_request["messages"] if isinstance(m["content"], str)]
    assert turn2_history_tool_use_names == ["search_findings"]
    assert spoken == ["user turn 1.", "turn1 answer.", "user turn 2."]

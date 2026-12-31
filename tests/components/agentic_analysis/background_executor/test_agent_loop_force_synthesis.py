"""Test contract: when agent_loop exhausts its iteration budget after at
least one tool call returned a real result, it makes ONE additional
tool-disabled API call ("final synthesis") and returns the model's text.
The bare "(max iterations reached)" sentinel is reserved for runs that
never produced any useful tool result. If the synthesis call itself raises
returns no text content, agent_loop retries once without extended thinking.
If the retry also fails, agent_loop returns a diagnostic string naming the
failure mode so the session JSONL records a real assistant turn rather than
the sentinel. The same exhausted-budget path must not return a promise to
persist something when the tools have already been disabled.

How: stub the Anthropic SDK client with a queue of canned responses,
exhaust max_iterations on tool_use→tool_result cycles, then check what
agent_loop returns and what kwargs the synthesis call carried. The fake
tool_executor returns a constant JSON blob — we just need at least one
non-error tool result to flip the synthesis gate on.

Out of scope: live Bedrock-side acceptance of the synthesis request shape
(tool_choice={"type":"none"} plus echoed tool_use blocks). The control
flow is unit-tested here; live behavior is covered by scenario runs.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import opal.core_utils as core_utils
from opal.core_utils import (
    _MAX_ITERATIONS_NO_PROGRESS_SENTINEL,
    _promises_persistence_without_store_write,
    agent_loop,
)

pytestmark = pytest.mark.gate


class _ToolUse(SimpleNamespace):
    type = "tool_use"


class _TextBlock(SimpleNamespace):
    type = "text"


class _StubResponse:
    def __init__(self, *, stop_reason: str, content: list):
        self.stop_reason = stop_reason
        self.content = content
        self.usage = SimpleNamespace(input_tokens=0, output_tokens=0)


def _make_stub_client(responses: list):
    """Return (client, captured) where every .create() call pops the next
    queued response and appends the full request kwargs to `captured`."""
    captured: list[dict] = []
    queue = list(responses)

    class _StubMessages:
        def create(self, **kwargs):
            captured.append(kwargs)
            if not queue:
                raise AssertionError(
                    "agent_loop made more API calls than the stub had queued. "
                    f"Captured so far: {len(captured)}."
                )
            nxt = queue.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt

    class _StubClient:
        messages = _StubMessages()

    return _StubClient(), captured


def _tool_executor():
    """A fake search_findings executor that records each call."""
    calls: list[tuple[str, dict]] = []

    def _exec(name: str, args: dict) -> str:
        calls.append((name, args))
        return json.dumps({"results": [{"entry_id": "e1", "summary": "useful info"}]})

    return _exec, calls


_TOOLS = [
    {"function": {"name": "search_findings", "description": "",
                   "parameters": {"type": "object", "properties": {}}}},
]

_TOOLS_WITH_STORE_WRITE = [
    *_TOOLS,
    {"function": {"name": "store_write", "description": "",
                   "parameters": {"type": "object", "properties": {}}}},
]

_TOOLS_WITH_CONTEXT_AND_STORE_WRITE = [
    *_TOOLS_WITH_STORE_WRITE,
    {"function": {"name": "get_context", "description": "",
                   "parameters": {"type": "object", "properties": {}}}},
]


def test_synthesis_triggers_after_exhaustion_with_useful_results(monkeypatch):
    """max_iterations=2, both iterations end in tool_use, no end_turn. The
    third (synthesis) API call returns plain text. agent_loop must return
    that text, not the "(max iterations reached)" sentinel."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={"q": "1"}, id="t1")],
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={"q": "2"}, id="t2")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="Synthesized: combining e1 with prior context.")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, calls = _tool_executor()
    messages = [{"role": "user", "content": "Find findings about X."}]

    final = agent_loop(
        system_prompt="sys prompt",
        messages=messages,
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=2,
        verbose=False,
    )

    assert final == "Synthesized: combining e1 with prior context."
    assert final != _MAX_ITERATIONS_NO_PROGRESS_SENTINEL
    assert len(captured) == 3, f"expected 3 API calls (2 iter + 1 synthesis), got {len(captured)}"
    assert len(calls) == 2, f"both tool_use blocks should have been dispatched: {calls}"


def test_explicit_model_reaches_iterations_and_final_synthesis(monkeypatch):
    """A capability-specific model is used for both tool calls and forced synthesis."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={}, id="t1")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="answer")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)
    tool_exec, _ = _tool_executor()

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=1,
        verbose=False,
        model="test.capability-model",
    )

    assert final == "answer"
    assert [request["model"] for request in captured] == [
        "test.capability-model",
        "test.capability-model",
    ]


def test_agent_loop_without_model_keeps_process_default(monkeypatch):
    """A caller that selects no model still sends the process-wide default."""
    responses = [
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="answer")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)
    tool_exec, _ = _tool_executor()

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        verbose=False,
    )

    assert final == "answer"
    assert captured[0]["model"] == core_utils._BEDROCK_MODEL


def test_synthesis_call_disables_tools_and_extends_system_prompt(monkeypatch):
    """The synthesis call must (a) carry tool_choice={"type":"none"} so the
    model cannot request more tools, and (b) extend the system prompt with
    the exhausted-budget instruction so the model knows to synthesize
    from the transcript above."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={}, id="t1")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="ok")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, _ = _tool_executor()
    agent_loop(
        system_prompt="ORIGINAL_SYSTEM",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=1,
        verbose=False,
    )

    synthesis_request = captured[1]
    assert synthesis_request.get("tool_choice") == {"type": "none"}, (
        f"synthesis call must disable tools, got: {synthesis_request.get('tool_choice')}"
    )
    sys = synthesis_request["system"]
    assert sys.startswith("ORIGINAL_SYSTEM"), "synthesis must preserve the caller's system prompt"
    assert "exhausted" in sys.lower()
    assert "synthesize" in sys.lower()


def test_malformed_giveup_supersedes_synthesis_path(monkeypatch):
    """The malformed-giveup branch returns its own deterministic message
    BEFORE the iteration loop exhausts, so the synthesis path never sees
    these runs. This regression guard pins that boundary: two consecutive
    fully-malformed iterations must return the giveup message (not the
    exhaustion sentinel, not a synthesis call) and must not have dispatched
    anything."""
    bad = 'search_findings" >\n<parameter name="x'
    responses = [
        _StubResponse(stop_reason="tool_use",
                       content=[_ToolUse(name=bad, input={}, id="t1")]),
        _StubResponse(stop_reason="tool_use",
                       content=[_ToolUse(name=bad, input={}, id="t2")]),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, calls = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=5,
        verbose=False,
    )

    assert final != _MAX_ITERATIONS_NO_PROGRESS_SENTINEL
    assert "malformed" in final.lower()
    assert calls == []  # malformed names never dispatched
    # Exactly two iteration calls, then giveup — no synthesis call.
    assert len(captured) == 2


def test_exhaustion_with_no_useful_results_returns_sentinel(monkeypatch):
    """With max_iterations=1 and a single malformed-only iteration, the
    give-up branch does not fire (its threshold is consecutive-malformed >
    one retry). The loop exits with useful_tool_result_count=0 — there is
    no evidence to synthesize from, so agent_loop must return the bare
    exhaustion sentinel and must NOT make a synthesis call."""
    bad = 'search_findings" >\n<parameter name="x'
    responses = [
        _StubResponse(stop_reason="tool_use",
                       content=[_ToolUse(name=bad, input={}, id="t1")]),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, calls = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=1,
        verbose=False,
    )

    assert final == _MAX_ITERATIONS_NO_PROGRESS_SENTINEL
    assert calls == []
    assert len(captured) == 1  # no synthesis call


def test_exhaustion_with_only_error_shape_results_returns_sentinel(monkeypatch):
    """The synthesis gate is "non-error" tool results. When every executor
    call returns a JSON {"error": ...} payload — the shape produced by
    BackgroundInvestigator._execute_tool when the underlying tool raises —
    useful_tool_result_count must stay at 0 and agent_loop must return the
    bare exhaustion sentinel, even though the model called valid tools."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={"q": "1"}, id="t1")],
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={"q": "2"}, id="t2")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    error_calls: list[tuple[str, dict]] = []

    def _err_executor(name: str, args: dict) -> str:
        error_calls.append((name, args))
        return json.dumps({"error": "tool blew up: simulated"})

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=_err_executor,
        max_iterations=2,
        verbose=False,
    )

    assert final == _MAX_ITERATIONS_NO_PROGRESS_SENTINEL
    assert len(error_calls) == 2  # both tool calls were dispatched...
    assert len(captured) == 2  # ...but no synthesis call was triggered


def test_synthesis_still_runs_when_mix_of_error_and_real_results(monkeypatch):
    """If at least one valid tool call returned a non-error result, the
    synthesis path must run even when other calls in the same turn returned
    error-shape JSON. The gate is "at least one useful result," not "every
    result was useful."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={"q": "1"}, id="t1")],
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={"q": "2"}, id="t2")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="Synthesized despite mixed errors.")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    counter = {"n": 0}

    def _mixed_executor(name: str, args: dict) -> str:
        counter["n"] += 1
        if counter["n"] == 1:
            return json.dumps({"error": "first call failed"})
        return json.dumps({"results": [{"entry_id": "e1"}]})

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=_mixed_executor,
        max_iterations=2,
        verbose=False,
    )

    assert final == "Synthesized despite mixed errors."
    assert len(captured) == 3  # 2 iterations + 1 synthesis call


def test_synthesis_api_failure_returns_diagnostic_not_sentinel(monkeypatch):
    """If the synthesis API call itself raises, agent_loop must return a
    diagnostic string carrying the exception type and message, NOT the
    bare exhaustion sentinel. The session JSONL records a real assistant
    turn either way."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={}, id="t1")],
        ),
        RuntimeError("bedrock 500 simulated"),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, _ = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=1,
        verbose=False,
    )

    assert final.startswith("ERROR during final synthesis")
    assert "RuntimeError" in final
    assert "bedrock 500 simulated" in final
    assert final != _MAX_ITERATIONS_NO_PROGRESS_SENTINEL


def test_synthesis_persistence_promise_returns_diagnostic(monkeypatch):
    """If forced synthesis promises a store write after the tool budget is
    exhausted, agent_loop must replace that promise with a diagnostic. At that
    point tools are disabled, so a corrective retry cannot actually write."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={}, id="t1")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="Let me record the consolidated finding, then explain it.")],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, calls = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=tool_exec,
        max_iterations=1,
        verbose=False,
    )

    assert len(calls) == 1
    assert "did not persist" in final
    assert "should not have promised" in final


def test_synthesis_returning_no_text_retries_without_thinking(monkeypatch):
    """If the first synthesis call returns only non-text content, agent_loop
    retries once without adaptive thinking and returns that retry text. The
    retry request keeps tools disabled."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={}, id="t1")],
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={}, id="t2")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="Synthesized on retry.")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, _ = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=1,
        verbose=False,
    )

    assert final == "Synthesized on retry."
    assert len(captured) == 3
    assert captured[2].get("tool_choice") == {"type": "none"}
    assert "thinking" not in captured[2]


def test_synthesis_retry_returning_no_text_returns_diagnostic(monkeypatch):
    """If both final-synthesis attempts return non-text content only, the
    diagnostic names each attempt's own stop reason and block types. The two
    attempts differ in both, so a value reported for the wrong one fails."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={}, id="t1")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="thinking", thinking="Weighing e1.")],
        ),
        _StubResponse(
            stop_reason="pause_turn",
            content=[_ToolUse(name="search_findings", input={}, id="t2")],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, _ = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=1,
        verbose=False,
    )

    assert final.startswith("ERROR during final synthesis")
    assert "no text content" in final
    assert "first_stop_reason" in final
    assert "retry_stop_reason" in final
    first_attempt, retry_attempt = final.split("retry_stop_reason")
    assert "end_turn" in first_attempt and "thinking" in first_attempt
    assert "pause_turn" in retry_attempt and "tool_use" in retry_attempt


def test_happy_path_end_turn_does_not_trigger_synthesis(monkeypatch):
    """Regression guard: when the model ends the turn normally before
    exhausting max_iterations, agent_loop returns the end_turn text directly
    and makes no extra synthesis call. The existing successful-flow
    behavior is unchanged."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="search_findings", input={}, id="t1")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="here is the answer.")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, calls = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS,
        tool_executor=tool_exec,
        max_iterations=5,
        verbose=False,
    )

    assert final == "here is the answer."
    assert len(captured) == 2  # no synthesis call
    assert len(calls) == 1


def test_unfulfilled_persistence_promise_gets_corrective_retry(monkeypatch):
    """If a final answer promises to record something but no store_write call
    happened, agent_loop adds one corrective user message and gives the model a
    chance to perform the write before ending the turn. The write returns an
    entry ID, so the final claim that it was recorded reaches the user."""
    responses = [
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="Let me record the prioritization, then explain it.")],
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="store_write", input={"entry_type": "recommendation"}, id="t1")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="I have recorded the recommendation.")],
        ),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    calls: list[tuple[str, dict]] = []

    def _exec(name: str, args: dict) -> str:
        calls.append((name, args))
        return json.dumps({"entry_id": "r1", "status": "stored"})

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "prioritize candidates"}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=_exec,
        max_iterations=3,
        verbose=False,
    )

    assert final == "I have recorded the recommendation."
    assert calls == [("store_write", {"entry_type": "recommendation"})]
    assert len(captured) == 3
    corrective = captured[1]["messages"][-1]["content"]
    assert "no store_write tool call" in corrective


@pytest.mark.parametrize(
    "write_result",
    [
        {"error": "content is required"},
        {"status": "premise_changed"},
        {"status": "guidance_changed"},
        {"entry_id": ""},
        {},
    ],
)
def test_write_that_saved_nothing_does_not_license_a_persistence_claim(monkeypatch, write_result):
    """These store_write results saved nothing: an error, a notice that a premise or guidance changed, an empty
    entry ID and an empty object. The answer that follows it claiming the recommendation was recorded is treated like any
    unfulfilled persistence claim: the claim does not reach the user, and the substantive answer does."""
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="store_write", input={"entry_type": "recommendation"}, id="t1")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="PtxS is the first target. I have recorded the recommendation.")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="PtxS is the first target.")],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "prioritize candidates"}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=lambda _name, _args: json.dumps(write_result),
        max_iterations=4,
        verbose=False,
    )

    assert "PtxS is the first target." in final
    assert "I have recorded the recommendation" not in final


def test_staged_write_licenses_a_persistence_claim_without_a_corrective_turn(monkeypatch):
    """A browser calculation's store_write returns only a staged status, because its run publishes the report
    after the loop ends. An answer that then says the finding was recorded is returned unchanged after two model
    calls. A third call would ask the model to repeat a write that had already succeeded."""
    answer = "A minus B is 3 mV. I have recorded the finding."
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(name="store_write", input={"calculation_ids": ["c1"]}, id="t1")],
        ),
        _StubResponse(stop_reason="end_turn", content=[_TextBlock(text=answer)]),
        _StubResponse(stop_reason="end_turn", content=[_TextBlock(text="A minus B is 3 mV.")]),
    ]
    client, captured = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "compare A with B"}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=lambda _name, _args: json.dumps({"status": "staged"}),
        max_iterations=4,
        verbose=False,
    )

    assert final == answer
    assert len(captured) == 2


@pytest.mark.parametrize(
    "answer",
    [
        "Lummy's interpretation has been recorded in Project Memory since May.",
        "Using only that stored evidence, the feature increased 1.21 log2-fold.",
        "I did not persist anything because this was a read-only lookup.",
        "Saved a draft file profile with the workbook's four-sheet layout.",
        "This finding was already stored as a project artifact in the prior turn.",
        "I will not record this as a finding because you asked for a read-only answer.",
        "I have not recorded this finding.",
    ],
)
def test_prior_storage_language_is_not_a_current_turn_write_claim(answer):
    """Descriptions of existing storage and explicit past or future non-writes remain valid read-only answers."""
    detected = _promises_persistence_without_store_write(
        answer,
        executed_tool_names={"get_context"},
        known_tool_names={"get_context", "store_write"},
    )

    assert detected is False


@pytest.mark.parametrize(
    "answer",
    [
        "I'll record the consolidated finding now.",
        "I have persisted the recommendation as a project artifact.",
        "Recorded as a finding with its source context.",
        "I am going to save this comparison next.",
        "I will now store the result.",
    ],
)
def test_current_turn_write_claim_without_store_write_is_detected(answer):
    """First-person promises and receipts still trigger correction when no write occurred."""
    detected = _promises_persistence_without_store_write(
        answer,
        executed_tool_names={"get_context"},
        known_tool_names={"get_context", "store_write"},
    )

    assert detected is True


def test_terse_post_write_reply_surfaces_the_stored_scientific_content(monkeypatch):
    """A substantive write followed by a throwaway reply returns the stored content and ID."""
    stored_content = (
        "Jeff's lower-Gcd explanation and Lummy's higher-Gts explanation remain "
        "live; direct Gcd activity or isotope tracing would distinguish them."
    )
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(
                name="store_write",
                input={"entry_type": "recommendation", "content": stored_content},
                id="t1",
            )],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="Ready when you are to run the differential.")],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    def _exec(name: str, args: dict) -> str:
        return json.dumps({
            "entry_id": "r1",
            "status": "stored",
            "derived_from": [
                "4e858fa3-4980-5316-9f75-345752bc3658",
                "ctx:de739b2b-7ead-51ed-920c-5c61e7901dea",
            ],
        })

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "Compare the live explanations."}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=_exec,
        max_iterations=2,
        verbose=False,
    )

    assert final == (
        "Ready when you are to run the differential.\n\n"
        "Recorded summary (r1):\n"
        f"{stored_content}\n\n"
        "Source context: ctx:4e858fa3-4980-5316-9f75-345752bc3658, "
        "ctx:de739b2b-7ead-51ed-920c-5c61e7901dea"
    )


def test_long_post_write_reply_cannot_replace_stored_measurements_with_next_steps(monkeypatch):
    """A long receipt still surfaces stored identifiers and measurements omitted from its prose."""
    stored_content = (
        "Q877S7 p=0.000562, Q877V8 p=0.0023, Q877J9 p=0.030, "
        "Q877Q0 p=0.045 were depleted in the engineered strain."
    )
    generic_next_steps = (
        "Finding stored successfully. Next, confirm whether the pattern holds on "
        "another carbon source, run enrichment on the depleted set, compare the "
        "other chassis variants, inspect time dependence, and validate the result "
        "with an orthogonal assay before drawing a mechanistic conclusion. These "
        "follow-ups would distinguish a stable strain effect from a condition-specific response."
    )
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(
                name="store_write",
                input={"entry_type": "finding", "content": stored_content},
                id="t1",
            )],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text=generic_next_steps)],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "Report and persist the differential."}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=lambda _name, _args: json.dumps({"entry_id": "r1"}),
        max_iterations=2,
        verbose=False,
    )

    assert generic_next_steps in final
    assert stored_content in final


def test_post_write_reply_restores_missing_author_evidence_mapping(monkeypatch):
    """A persisted source remains visibly attributed when final prose drops its author."""
    context_id = "ctx:4e858fa3-4980-5316-9f75-345752bc3658"
    generic_answer = (
        "The integrated mechanism links reduced direct glucose uptake to increased "
        "periplasmic oxidation and gluconate overflow. The branch-point placement "
        "and anti-correlated protein modules make this coherent, while the missing "
        "flux measurement, regulator, and perturbation leave causality unresolved. "
        "A matched time course would distinguish cause from consequence."
    )
    responses = [
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(
                name="get_context",
                input={"context_id": context_id},
                id="t1",
            )],
        ),
        _StubResponse(
            stop_reason="tool_use",
            content=[_ToolUse(
                name="store_write",
                input={"entry_type": "interpretation", "content": generic_answer},
                id="t2",
            )],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text=generic_answer)],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    def _exec(name: str, args: dict) -> str:
        if name == "get_context":
            return json.dumps({
                "context_id": context_id,
                "entry": {
                    "entry_type": "finding",
                    "content": "Gts transporter abundance fell while oxidation remained active.",
                    "source_user": "jeff",
                    "metadata": {"tldr": "Jeff's Gts proteomics supports reduced uptake."},
                },
            })
        return json.dumps({
            "entry_id": "r1",
            "status": "stored",
            "derived_from": [context_id.removeprefix("ctx:")],
        })

    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "Synthesize the team mechanism."}],
        tools=_TOOLS_WITH_CONTEXT_AND_STORE_WRITE,
        tool_executor=_exec,
        max_iterations=3,
        verbose=False,
    )

    assert final == (
        f"{generic_answer}\n\n"
        f"Source context: {context_id}\n\n"
        "Source attribution:\n"
        f"Jeff — Jeff's Gts proteomics supports reduced uptake. ({context_id})"
    )


def test_repeated_unfulfilled_persistence_promise_returns_diagnostic(monkeypatch):
    """The corrective retry is one-shot. If the model again promises a future
    write without using store_write, agent_loop returns a diagnostic answer
    rather than ending on another unfulfilled promise."""
    responses = [
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="I'll record the proposal next.")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="I will save that now.")],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, calls = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "go"}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=tool_exec,
        max_iterations=3,
        verbose=False,
    )

    assert calls == []
    assert "did not persist" in final
    assert "should not have promised" in final


def test_repeated_persistence_promise_does_not_erase_substantive_answer(monkeypatch):
    """The second corrective response loses only its unsupported write promise."""
    responses = [
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text="I'll record the interpretation next.")],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text=(
                "Lummy found a 1.8-fold C16:0 ceramide increase. "
                "I will save this finding now."
            ))],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, calls = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "what did Lummy find?"}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=tool_exec,
        max_iterations=3,
        verbose=False,
    )

    assert calls == []
    assert final == "Lummy found a 1.8-fold C16:0 ceramide increase."


def test_persistence_corrective_decline_keeps_the_original_substantive_answer(monkeypatch):
    """A no-write corrective cannot replace a complete data answer with persistence commentary."""
    substantive_answer = (
        "Comp Strain compares strains, Comp Time compares timepoints, and "
        "Comp Carbon compares substrates. I'll record this as a finding now."
    )
    responses = [
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text=substantive_answer)],
        ),
        _StubResponse(
            stop_reason="end_turn",
            content=[_TextBlock(text=(
                "Nothing needs to be persisted because this was only a "
                "descriptive workbook walkthrough."
            ))],
        ),
    ]
    client, _ = _make_stub_client(responses)
    monkeypatch.setattr("opal.core_utils._get_client", lambda: client)

    tool_exec, calls = _tool_executor()
    final = agent_loop(
        system_prompt="sys",
        messages=[{"role": "user", "content": "What does each sheet contain?"}],
        tools=_TOOLS_WITH_STORE_WRITE,
        tool_executor=tool_exec,
        max_iterations=3,
        verbose=False,
    )

    assert calls == []
    assert final == (
        "Comp Strain compares strains, Comp Time compares timepoints, and "
        "Comp Carbon compares substrates."
    )

"""Test contract: reasoning effort never imposes OPAL's old 8K output ceiling.

How: capture synthetic Bedrock requests, exercise both one-shot and agent-loop
paths, and verify producer-selected limits, truncation errors, and usage records.
Out of scope: provider enforcement of Claude Opus 4.8's documented 128K maximum.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import opal.core_utils as core_utils


pytestmark = pytest.mark.gate


def _usage(input_tokens: int = 10, output_tokens: int = 5) -> SimpleNamespace:
    return SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)


def _text_response(text: str = "done") -> SimpleNamespace:
    block = SimpleNamespace(type="text", text=text)
    return SimpleNamespace(stop_reason="end_turn", content=[block], usage=_usage())


def _truncated_response() -> SimpleNamespace:
    block = SimpleNamespace(type="thinking", thinking="unfinished")
    return SimpleNamespace(
        stop_reason="max_tokens",
        content=[block],
        usage=_usage(output_tokens=128_000),
    )


class _CapturingMessages:
    def __init__(self, response: SimpleNamespace):
        self.response = response
        self.requests: list[dict] = []

    @contextmanager
    def stream(self, **kwargs):
        self.requests.append(kwargs)
        final = SimpleNamespace(get_final_message=lambda: self.response)
        yield final

    def create(self, **_kwargs):
        raise AssertionError("Production-capacity calls must use streaming")


def _install_client(monkeypatch, response: SimpleNamespace) -> _CapturingMessages:
    messages = _CapturingMessages(response)
    client = SimpleNamespace(messages=messages)
    monkeypatch.setattr(core_utils, "_get_client", lambda: client)
    return messages


def test_one_shot_defaults_to_128k_independently_of_reasoning(monkeypatch) -> None:
    """A low-effort one-shot call retains the full provider output ceiling."""
    messages = _install_client(monkeypatch, _text_response())

    result = core_utils.llm_call("answer briefly", reasoning_effort="low")

    assert result == "done"
    assert messages.requests[0]["max_tokens"] == 128_000
    assert "thinking" not in messages.requests[0]


def test_explicit_output_limit_does_not_change_adaptive_effort(monkeypatch) -> None:
    """A producer can lower capacity while high effort still enables adaptive thinking."""
    messages = _install_client(monkeypatch, _text_response())

    core_utils.llm_call(
        "analyze",
        reasoning_effort="high",
        max_output_tokens=32_000,
    )

    request = messages.requests[0]
    assert request["max_tokens"] == 32_000
    assert request["thinking"] == {"type": "adaptive"}
    assert request["output_config"] == {"effort": "high"}


@pytest.mark.parametrize("invalid", [0, -1, 128_001, True, 1.5])
def test_invalid_output_limits_fail_before_a_provider_call(monkeypatch, invalid) -> None:
    """Non-positive, non-integer, or above-provider limits never reach Bedrock."""
    messages = _install_client(monkeypatch, _text_response())

    with pytest.raises((TypeError, ValueError), match="max_output_tokens"):
        core_utils.llm_call("invalid", max_output_tokens=invalid)

    assert messages.requests == []


def test_truncated_one_shot_is_accounted_before_it_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A thinking-only max-token response writes usage and raises a typed error."""
    ledger = tmp_path / "usage.jsonl"
    monkeypatch.setattr(core_utils, "_usage_ledger_path_cache", ledger)
    _install_client(monkeypatch, _truncated_response())

    with pytest.raises(core_utils.LLMOutputTruncatedError) as caught:
        core_utils.llm_call("large structured task", reasoning_effort="high")

    records = [json.loads(line) for line in ledger.read_text().splitlines()]
    assert caught.value.stop_reason == "max_tokens"
    assert records[0]["output_tokens"] == 128_000
    assert records[0]["max_output_tokens"] == 128_000


def test_agent_loop_rejects_truncation_before_accepting_an_empty_answer(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """A truncated agent turn raises instead of becoming a successful empty reply."""
    ledger = tmp_path / "usage.jsonl"
    monkeypatch.setattr(core_utils, "_usage_ledger_path_cache", ledger)
    messages = _install_client(monkeypatch, _truncated_response())

    with pytest.raises(core_utils.LLMOutputTruncatedError):
        core_utils.agent_loop(
            system_prompt="investigate",
            messages=[{"role": "user", "content": "trace the mechanism"}],
            tools=[],
            tool_executor=lambda _name, _arguments: "{}",
            max_iterations=20,
            verbose=False,
        )

    assert messages.requests[0]["max_tokens"] == 128_000
    assert json.loads(ledger.read_text())["max_output_tokens"] == 128_000


def test_complete_structured_forwards_a_producer_limit(monkeypatch) -> None:
    """Structured producers can choose capacity without changing their schema contract."""
    received = {}

    def fake_llm_call(**kwargs):
        received.update(kwargs)
        return {}

    monkeypatch.setattr(core_utils, "llm_call", fake_llm_call)

    result = core_utils.complete_structured(
        "return an object",
        schema={"type": "object"},
        reasoning_effort="high",
        max_output_tokens=64_000,
    )

    assert result == {}
    assert received["reasoning_effort"] == "high"
    assert received["max_output_tokens"] == 64_000

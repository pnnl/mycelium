"""Test contract: API and token accounting remain exact across concurrent calls.

How: reset the in-process counters, feed representative usage objects into
the production accounting helpers, and inspect their public snapshots. The
tests fail if reasoning-token availability is misreported or concurrent
updates lose API calls or any token category.

Out of scope: live Bedrock responses are not exercised here; this file only
verifies the local accounting contract shared by llm_call and agent_loop.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import sys
from types import SimpleNamespace

import pytest

import opal.core_utils as core_utils

pytestmark = pytest.mark.gate


def _reset_accounting_counters(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core_utils, "api_call_counter", 0)
    monkeypatch.setattr(core_utils, "input_token_counter", 0)
    monkeypatch.setattr(core_utils, "output_token_counter", 0)
    monkeypatch.setattr(core_utils, "reasoning_token_counter", None)


def _record_usage_batch(call_count: int) -> None:
    usage = SimpleNamespace(
        input_tokens=2,
        output_tokens=3,
        output_token_details=SimpleNamespace(reasoning_tokens=1),
    )
    for _ in range(call_count):
        core_utils._increment_api_call_counter()
        core_utils._record_token_usage(usage)


def test_reasoning_tokens_remain_unavailable_when_usage_omits_them(monkeypatch):
    """A response with only input and output token counts must not imply that
    reasoning tokens were measured as zero."""
    _reset_accounting_counters(monkeypatch)
    usage = SimpleNamespace(input_tokens=11, output_tokens=7)

    core_utils._record_token_usage(usage)

    counts = core_utils.get_token_counts()
    assert counts["input_tokens"] == 11
    assert counts["output_tokens"] == 7
    assert counts["total_tokens"] == 18
    assert counts["reasoning_tokens"] is None
    assert counts["reasoning_pct"] is None


def test_reasoning_tokens_accumulate_when_usage_reports_them(monkeypatch):
    """Reasoning-token metadata reported on multiple API responses is summed
    alongside the visible input and output token counters."""
    _reset_accounting_counters(monkeypatch)
    first_usage = SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        output_token_details=SimpleNamespace(reasoning_tokens=3),
    )
    second_usage = SimpleNamespace(
        input_tokens=2,
        output_tokens=6,
        output_token_details=SimpleNamespace(reasoning_tokens=4),
    )

    core_utils._record_token_usage(first_usage)
    core_utils._record_token_usage(second_usage)

    counts = core_utils.get_token_counts()
    assert counts["input_tokens"] == 12
    assert counts["output_tokens"] == 11
    assert counts["reasoning_tokens"] == 7
    assert counts["reasoning_pct"] == "63.6%"


def test_concurrent_requests_preserve_exact_api_and_token_totals(monkeypatch):
    """Eight concurrent workers recording 250 calls each must retain all 2,000
    API calls and their input, output, and reasoning tokens without lost updates.
    """
    _reset_accounting_counters(monkeypatch)

    previous_switch_interval = sys.getswitchinterval()
    try:
        sys.setswitchinterval(1e-6)
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(_record_usage_batch, [250] * 8))
    finally:
        sys.setswitchinterval(previous_switch_interval)

    counts = core_utils.get_token_counts()
    assert core_utils.get_api_call_count() == 2_000
    assert counts["input_tokens"] == 4_000
    assert counts["output_tokens"] == 6_000
    assert counts["reasoning_tokens"] == 2_000
    assert counts["total_tokens"] == 10_000

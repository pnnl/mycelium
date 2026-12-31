"""Test contract: calls through the configured LLM provider (Anthropic API or Bedrock) return usable responses.

How: make live low-, medium-, and high-reasoning calls plus one JSON call.
Out of scope: deterministic configuration parsing and Pollinate behavior.
"""

import os
import sys
import time
import pytest

pytestmark = [pytest.mark.regression, pytest.mark.eval_core]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from opal.core_utils import (
    llm_call,
    llm_available,
    llm_credentials_configured,
    _BEDROCK_MODEL,
    get_token_counts,
)

# ── Single-shot calls via llm_call ──


def test_config_present():
    """A model is configured and the configured provider has credentials set,
    whether that is an Anthropic API key, a Bedrock token, or an AWS profile."""
    assert _BEDROCK_MODEL, "Model is empty"
    assert llm_credentials_configured(), "No credentials for the configured provider"


def test_reasoning_low():
    """Low reasoning call completes and returns non-empty text."""
    t0 = time.time()
    result = llm_call(
        "Tell me a one-liner science joke.",
        sys_prompt="You are a witty scientist. Reply with exactly one joke, nothing else.",
        reasoning_effort="low",
    )
    elapsed = time.time() - t0
    print(f"  low ({elapsed:.1f}s): {result}")
    assert len(result) > 5


def test_reasoning_medium():
    """Medium reasoning call completes and returns non-empty text."""
    t0 = time.time()
    result = llm_call(
        "Tell me a one-liner science joke.",
        sys_prompt="You are a witty scientist. Reply with exactly one joke, nothing else.",
        reasoning_effort="medium",
    )
    elapsed = time.time() - t0
    print(f"  medium ({elapsed:.1f}s): {result}")
    assert len(result) > 5


def test_reasoning_high():
    """High reasoning call completes and returns non-empty text."""
    t0 = time.time()
    result = llm_call(
        "Tell me a one-liner science joke.",
        sys_prompt="You are a witty scientist. Reply with exactly one joke, nothing else.",
        reasoning_effort="high",
    )
    elapsed = time.time() - t0
    print(f"  high ({elapsed:.1f}s): {result}")
    assert len(result) > 5


def test_json_parsing():
    """llm_call with parse_json=True returns a dict."""
    result = llm_call(
        'Return a JSON object with one key "greeting" and value "hello".',
        sys_prompt="You are a helpful assistant. Return only valid JSON, nothing else.",
        parse_json=True,
        reasoning_effort="low",
    )
    assert isinstance(result, dict)
    assert "greeting" in result

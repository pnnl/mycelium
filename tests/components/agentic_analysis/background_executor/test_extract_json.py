"""Test contract: _extract_json must return the first JSON object from an
LLM response even when the model continues with trailing prose (and a
second JSON attempt) after the first object. It must keep failing loudly
when no JSON object is parseable, or when the first parseable value is
not an object — list/scalar leading values are rejected because every
caller expects a dict.

How: drive _extract_json directly with literal fixtures. The trailing-prose
fixture mirrors the exact "Wait, let me correct the format..." shape from
the Scenario C run that crashed _run_intent_review in a background thread.

Out of scope: the real Bedrock-side path inside llm_call; this is the
parser-level contract that protects every llm_call(parse_json=True)
consumer.
"""

from __future__ import annotations

import json

import pytest

from opal.core_utils import _extract_json

pytestmark = pytest.mark.gate


# Exact shape observed in the live Scenario C run
# (workspace store/sim/scenario_c_accumulated_signal_20260526T070757Z):
# the model emitted a valid intent-review JSON object, then continued with
# a "Wait, let me correct..." self-correction and a second JSON attempt.
# The first object was perfectly usable; the prior parser threw it away.
_SCENARIO_C_FIRST_OBJECT = {
    "new_statements": [],
    "resolutions": [],
    "merges": [],
    "implicit_intents": [
        {"description": "broad QC review of unowned accumulated signals."}
    ],
    "task_scopes": [],
    "notes": [],
}
_SCENARIO_C_RESPONSE = (
    json.dumps(_SCENARIO_C_FIRST_OBJECT, indent=2)
    + "\n\n\nWait, let me correct the format — there's no \"notes\" field allowed.\n\n"
    + json.dumps({
        "new_statements": [],
        "resolutions": [],
        "merges": [],
        "implicit_intents": [],
        "task_scopes": [],
    }, indent=2)
)


def test_extract_json_returns_first_object_with_trailing_prose_and_second_object():
    """Scenario C fixture: valid JSON, then "Wait, let me correct..." prose,
    then a second JSON object. _extract_json must return the first object;
    the trailing prose + second attempt must not poison the parse."""
    result = _extract_json(_SCENARIO_C_RESPONSE)
    assert result == _SCENARIO_C_FIRST_OBJECT


def test_extract_json_returns_clean_object():
    """Fast path: a bare JSON object with no surrounding text."""
    assert _extract_json('{"a": 1, "b": [2, 3]}') == {"a": 1, "b": [2, 3]}


def test_extract_json_returns_object_with_leading_prose():
    """Backward-compat path: prose may precede the JSON object. The helper
    scans forward for the first '{' and parses from there."""
    response = "Here is the review:\n\n{\"new_statements\": []}\n"
    assert _extract_json(response) == {"new_statements": []}


def test_extract_json_returns_object_with_leading_markdown_fences_stripped():
    """llm_call strips ```json fences before calling _extract_json. This
    test pins the post-strip contract: leading whitespace plus the object
    parses cleanly."""
    response = "\n\n{\"k\": \"v\"}\n\n"
    assert _extract_json(response) == {"k": "v"}


def test_extract_json_raises_when_no_object_present():
    """No '{' anywhere → ValueError with the response text in the message
    so the async intent_review thread's stack trace identifies what came
    back. Must not silently return an empty dict or None."""
    with pytest.raises(ValueError, match="Failed to parse LLM response"):
        _extract_json("I cannot produce valid JSON for this transcript.")


def test_extract_json_raises_when_braces_wrap_nothing_parseable():
    """A '{' followed by malformed content (not a valid JSON object after
    raw_decode) raises rather than silently returning a partial parse."""
    with pytest.raises(ValueError, match="Failed to parse LLM response"):
        _extract_json("preamble { not really json here")


def test_extract_json_raises_when_leading_value_is_a_list():
    """Spec: 'where the leading content is not a JSON object' must still
    fail. A response that begins with a JSON array is not what callers
    expect — they all read named keys off the returned dict."""
    with pytest.raises(ValueError, match="Failed to parse LLM response"):
        _extract_json('[1, 2, 3]')


def test_extract_json_raises_when_leading_value_is_a_scalar():
    """Scalars (numbers, strings, booleans, null) at the leading position
    are also rejected. The helper's contract is 'return a dict.'"""
    with pytest.raises(ValueError, match="Failed to parse LLM response"):
        _extract_json('"just a string"')


def test_extract_json_handles_object_with_nested_braces():
    """Make sure raw_decode is parsing balanced braces correctly: nested
    objects and arrays inside string values must not derail the parse."""
    response = (
        '{"outer": {"inner": "}{ tricky string }{ "}, "list": [{"x": 1}]}'
        ' trailing prose with } and { characters'
    )
    result = _extract_json(response)
    assert result == {
        "outer": {"inner": "}{ tricky string }{ "},
        "list": [{"x": 1}],
    }

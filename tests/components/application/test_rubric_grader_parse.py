"""Test contract: rubric grader parsing recovers valid scores from sloppy JSON.

How: feed the private parser the malformed response shapes seen in real
calibration runs and assert it preserves the score and usable rationale text.
Out of scope: LLM calibration quality, which is covered by regression tests.
"""

from __future__ import annotations

import pytest

from evals.rubric_grader import _parse

pytestmark = pytest.mark.gate


def test_rubric_parser_accepts_trailing_text_after_json() -> None:
    """A valid first JSON object passes even when the model appends prose."""
    grade = _parse(
        '{"score": 2, "rationale": "clear success"}\n\nExtra commentary.',
        "criterion",
    )

    assert grade.score == 2
    assert grade.rationale == "clear success"


def test_rubric_parser_recovers_unescaped_quotes_in_rationale() -> None:
    """An unescaped quote inside rationale does not hide the valid score."""
    grade = _parse(
        '{"score": 1, "rationale": "The output asserts a "joint hypothesis" but lacks detail."}',
        "criterion",
    )

    assert grade.score == 1
    assert "joint hypothesis" in grade.rationale

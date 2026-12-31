"""Test contract: rubric grader parsing recovers valid scores from sloppy JSON and refuses invalid grades.

How: feed the private parser the malformed response shapes seen in real
calibration runs and assert it preserves the score and usable rationale text,
and feed it scores outside 0, 1 and 2 or missing rationales and assert it raises.
Out of scope: LLM calibration quality, which is covered by regression tests.
"""

from __future__ import annotations

import pytest

from evals.rubric_grader import _parse

pytestmark = pytest.mark.gate


@pytest.mark.parametrize("trailing_text", ["", "\n\nExtra commentary."])
def test_rubric_parser_accepts_trailing_text_after_json(trailing_text: str) -> None:
    """A valid JSON object passes as the whole reply and when the model appends prose after it."""
    grade = _parse(
        '{"score": 2, "rationale": "clear success"}' + trailing_text,
        "criterion",
    )

    assert grade.score == 2
    assert grade.rationale == "clear success"


@pytest.mark.parametrize(
    ("reply", "score", "rationale"),
    [
        (
            '{"score": 1, "rationale": "The output asserts a "joint hypothesis" but lacks detail."}',
            1,
            'The output asserts a "joint hypothesis" but lacks detail.',
        ),
        ('{"score": 2, "rationale": "cites "the" output"}', 2, 'cites "the" output'),
    ],
)
def test_rubric_parser_recovers_unescaped_quotes_in_rationale(reply: str, score: int, rationale: str) -> None:
    """An unescaped quote inside rationale does not hide the valid score of 1 or 2 or cut the rationale short."""
    grade = _parse(reply, "criterion")

    assert grade.score == score
    assert grade.rationale == rationale


@pytest.mark.parametrize(
    "reply",
    [
        '{"score": 2\n"rationale": "cites the output"}',
        '{"score": 2 "rationale": "cites the output"}',
        '{"rationale": "cites the output", "score": 2',
    ],
)
def test_rubric_parser_recovers_a_complete_score_without_its_comma_or_closing_brace(reply: str) -> None:
    """A whole score of 2 is kept, with its rationale, when the comma after it or the final brace is missing."""
    grade = _parse(reply, "criterion")

    assert grade.score == 2
    assert "cites the output" in grade.rationale


@pytest.mark.parametrize(
    "reply",
    [
        '{"score": 2.7, "rationale": "cites the output"}',
        '{"score": 0.8, "rationale": "cites the output"}',
        '{"score": true, "rationale": "cites the output"}',
        '{"score": 2, "rationale": ""}',
        '{"score": 2, "rationale": "  "}',
        '{"score": 2, "rationale": null}',
        '{"score": 1}',
        '{"score": 2.7, "rationale": "cites "the" output"}',
        '{"score": 0.8, "rationale": "cites "the" output"}',
        '{"score": 2oops, "rationale": "cites the output"}',
        '{"score": 2/3, "rationale": "cites the output"}',
        '{"score": 2 of 2, "rationale": "cites the output"}',
    ],
)
def test_rubric_parser_refuses_scores_outside_the_rubric_and_missing_rationales(reply: str) -> None:
    """A fractional or boolean score, or an empty, blank, null or absent rationale, raises ValueError.

    The rubric allows only the integer scores 0, 1 and 2 with a sentence citing the output, so 2.7 and
    0.8 must not be cut or rounded to a valid score and true must not pass as 1. The second 2.7 and 0.8 replies
    carry an unescaped quote in the rationale, so they reach the malformed-JSON repair instead of the
    JSON parser. The last three carry a score token that starts with a rubric digit and continues with
    other characters, so recovering the leading digit would award full credit to 2oops, to the fraction
    2/3 and to 2 of 2, none of which is one of the three scores the rubric defines.
    """
    with pytest.raises(ValueError):
        _parse(reply, "criterion")

"""Test contract: semantic grading fails closed on incomplete model output.

How: feed the post-LLM validation helper complete and malformed parsed payloads
and require exact criterion coverage, boolean verdicts, and useful rationales.
Out of scope: whether a real grader model judges scientific prose correctly.
"""

from __future__ import annotations

import pytest

from evals.conftest import GradeResult, _validated_grades, assert_all_pass


pytestmark = pytest.mark.gate

CRITERIA = [("fidelity", "faithful"), ("citation", "cites context")]


def test_grader_validation_accepts_each_requested_criterion_exactly_once() -> None:
    """A complete response with one result per requested ID is accepted unchanged."""
    grades = [
        {"criterion": "fidelity", "passed": True, "rationale": "Matches evidence."},
        {"criterion": "citation", "passed": False, "rationale": "Missing ID."},
    ]

    assert _validated_grades({"grades": grades}, CRITERIA) == grades


@pytest.mark.parametrize(
    "payload, match",
    [
        ({"grades": []}, "no grades"),
        ({"grades": [{"criterion": "fidelity", "passed": True, "rationale": "ok"}]}, "missing"),
        ({"grades": [
            {"criterion": "fidelity", "passed": True, "rationale": "ok"},
            {"criterion": "fidelity", "passed": True, "rationale": "again"},
        ]}, "duplicates"),
        ({"grades": [
            {"criterion": "fidelity", "passed": True, "rationale": "ok"},
            {"criterion": "extra", "passed": True, "rationale": "wrong"},
        ]}, "extra"),
    ],
)
def test_grader_validation_rejects_empty_partial_duplicate_and_extra_results(
    payload,
    match,
) -> None:
    """A grader cannot silently omit, repeat, or invent criterion results."""
    with pytest.raises(ValueError, match=match):
        _validated_grades(payload, CRITERIA)


@pytest.mark.parametrize(
    "grade, match",
    [
        ({"criterion": "fidelity", "passed": 1, "rationale": "ok"}, "non-boolean"),
        ({"criterion": "fidelity", "passed": True, "rationale": ""}, "no rationale"),
    ],
)
def test_grader_validation_rejects_invalid_verdict_or_rationale(grade, match) -> None:
    """Every accepted grade carries a boolean decision and non-empty explanation."""
    companion = {"criterion": "citation", "passed": True, "rationale": "present"}

    with pytest.raises(ValueError, match=match):
        _validated_grades({"grades": [grade, companion]}, CRITERIA)


def test_assert_all_pass_rejects_an_empty_grade_list() -> None:
    """The final assertion cannot turn an absent grader response into a green test."""
    with pytest.raises(pytest.fail.Exception, match="no criterion results"):
        assert_all_pass([])


def test_assert_all_pass_accepts_non_empty_successes() -> None:
    """A non-empty set of passing validated results remains green."""
    assert_all_pass([GradeResult("fidelity", True, "Matches evidence.")])

"""Shared LLM grading helpers for explicitly tiered evaluation files."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from opal.core_utils import llm_call, llm_available


skip_no_llm = pytest.mark.skipif(
    not llm_available(),
    reason="LLM credentials unavailable — skipping eval",
)


@dataclass
class GradeResult:
    criterion: str
    passed: bool
    rationale: str


_GRADER_SYSTEM = """\
You are a strict test grader for a scientific AI system.

You receive:
1. A scenario description (what was set up).
2. The system output being graded.
3. A list of grading criteria, each with an ID and description.

For EACH criterion, return a JSON object:
{
  "grades": [
    {"criterion": "<ID>", "passed": true/false, "rationale": "why"}
  ]
}

Rules:
- Be strict.  "Close enough" is a fail.
- Evaluate ONLY the criteria given — do not add your own.
- When a criterion asks for synthesis, connection, explanation, or action, a
  paraphrase of source observations without the required relationship or
  implication fails. Do not impose novelty on fidelity, uncertainty,
  attribution, routing, or safety criteria that do not ask for synthesis.
- rationale must be specific — quote or reference the output.
- Output ONLY the JSON object."""


def grader_llm_call(
    system_prompt: str,
    user_message: str,
    reasoning_effort: str = "low",
) -> dict:
    return llm_call(
        user_message,
        sys_prompt=system_prompt,
        parse_json=True,
        reasoning_effort=reasoning_effort,
    )


def grade(
    scenario_desc: str,
    system_output: str,
    criteria: list,
    reasoning_effort: str = "low",
) -> list[GradeResult]:
    """Grade system output against criteria using the LLM grader.

    criteria: list of (criterion_id, description) tuples.
    """
    criteria_block = "\n".join(f"- {c[0]}: {c[1]}" for c in criteria)
    user_msg = (
        f"## Scenario\n{scenario_desc}\n\n"
        f"## System output\n{system_output}\n\n"
        f"## Criteria\n{criteria_block}"
    )

    parsed = grader_llm_call(_GRADER_SYSTEM, user_msg, reasoning_effort)
    grades = _validated_grades(parsed, criteria)
    return [
        GradeResult(grade["criterion"], grade["passed"], grade["rationale"])
        for grade in grades
    ]


def _validated_grades(parsed: dict, criteria: list) -> list[dict]:
    expected_ids = [criterion[0] for criterion in criteria]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError(f"Grading criteria contain duplicate IDs: {expected_ids}")

    grades = parsed.get("grades") if isinstance(parsed, dict) else None
    if not isinstance(grades, list) or not grades:
        raise ValueError("LLM grader returned no grades.")
    if not all(isinstance(grade, dict) for grade in grades):
        raise ValueError("LLM grader returned a non-object grade.")

    returned_ids = [grade.get("criterion") for grade in grades]
    duplicates = sorted({item for item in returned_ids if returned_ids.count(item) > 1})
    missing = sorted(set(expected_ids) - set(returned_ids))
    extra = sorted(set(returned_ids) - set(expected_ids), key=str)
    if duplicates or missing or extra or len(returned_ids) != len(expected_ids):
        raise ValueError(
            "LLM grader criterion mismatch: "
            f"missing={missing}, extra={extra}, duplicates={duplicates}."
        )

    for grade in grades:
        if not isinstance(grade.get("passed"), bool):
            raise ValueError(
                f"LLM grader returned non-boolean passed for {grade.get('criterion')!r}."
            )
        if not isinstance(grade.get("rationale"), str) or not grade["rationale"].strip():
            raise ValueError(
                f"LLM grader returned no rationale for {grade.get('criterion')!r}."
            )
    return grades


def assert_all_pass(grades: list[GradeResult]):
    if not grades:
        pytest.fail("LLM grader returned no criterion results.")
    failures = [g for g in grades if not g.passed]
    for g in grades:
        status = "PASS" if g.passed else "FAIL"
        print(f"  [{status}] {g.criterion}: {g.rationale}")
    if failures:
        pytest.fail(
            "Grading failures:\n"
            + "\n".join(f"  [{f.criterion}] {f.rationale}" for f in failures)
        )

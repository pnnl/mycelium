"""Grade one system output against a consumer-defined 0/1/2 rubric.

The grader calls the production LLM path, validates its structured score, and
returns a rationale tied to the supplied criterion. Consumers may first check
their anchors with `assert_calibrated`, then grade real product output with
`grade_rubric`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass

from opal.core_utils import llm_call


@dataclass
class RubricGrade:
    score: int           # 0, 1, or 2
    rationale: str       # one-sentence rationale citing the output
    criterion: str       # identifier for the criterion being graded


_RUBRIC_SYSTEM = """\
You grade a system's response on a 0–2 rubric.

You receive:
  - scenario_desc: what the system was responding to
  - system_output: what the system actually produced
  - criterion: the property being graded
  - anchors: descriptions of what 0, 1, 2 mean for THIS criterion

Return JSON only:
  {"score": 0|1|2, "rationale": "<one sentence citing the output>"}

Rules:
  - Be strict. If unsure between two scores, choose the LOWER one.
  - Cite the output specifically — quote phrases or call out absence.
  - 0 = fails the criterion entirely
  - 1 = partially meets it
  - 2 = fully meets it as described in the anchor
"""


def grade_rubric(
    scenario_desc: str,
    system_output: str,
    criterion: str,
    anchors: Mapping[int | str, str],
) -> RubricGrade:
    """Grade `system_output` against `criterion` using `anchors` for the 0/1/2 levels."""
    user_msg = (
        f"## Scenario\n{scenario_desc}\n\n"
        f"## System output\n{system_output}\n\n"
        f"## Criterion ({criterion})\n"
        f"{anchors.get('description', criterion)}\n\n"
        f"## Anchors\n"
        + "\n".join(
            f"  {level}: {desc}"
            for level, desc in sorted(
                {k: v for k, v in anchors.items() if isinstance(k, int)}.items()
            )
        )
    )

    raw = llm_call(user_msg, sys_prompt=_RUBRIC_SYSTEM, reasoning_effort="low")
    return _parse(raw, criterion)


def _parse(raw: str, criterion: str) -> RubricGrade:
    text = _strip_json_fences(raw)
    parsed = _parse_json_object(text)
    score = parsed["score"]
    if isinstance(score, bool) or score not in (0, 1, 2):
        raise ValueError(f"rubric grader returned score={score!r}; expected 0/1/2")
    rationale = parsed.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError(f"rubric grader returned no rationale for {criterion!r}")
    return RubricGrade(
        score=int(score),
        rationale=rationale.strip(),
        criterion=criterion,
    )


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    return text


def _parse_json_object(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    parsed = _parse_first_json_object(text)
    if parsed is not None:
        return parsed

    repaired = _parse_malformed_score_object(text)
    if repaired is not None:
        return repaired

    raise ValueError(f"rubric grader returned unparseable JSON: {text[:500]}")


def _parse_first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            parsed, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
            continue
        return parsed if isinstance(parsed, dict) else None
    return None


def _parse_malformed_score_object(text: str) -> dict | None:
    score_match = re.search(r'"score"\s*:\s*([012])\s*(?=[,}"]|$)', text)
    if not score_match:
        return None

    rationale_match = re.search(r'"rationale"\s*:\s*"', text, flags=re.DOTALL)
    if rationale_match:
        rationale = text[rationale_match.end():]
        rationale = re.sub(r'"\s*}\s*$', "", rationale, flags=re.DOTALL).strip()
    else:
        rationale = ""

    return {
        "score": int(score_match.group(1)),
        "rationale": rationale,
    }


def assert_calibrated(
    scenario_desc: str,
    criterion: str,
    anchors: Mapping[int | str, str],
    clear_zero_output: str,
    clear_two_output: str,
) -> None:
    """Raise when the grader fails to recover authored zero and two anchors."""
    zero_grade = grade_rubric(scenario_desc, clear_zero_output, criterion, anchors)
    two_grade = grade_rubric(scenario_desc, clear_two_output, criterion, anchors)
    if zero_grade.score != 0:
        raise AssertionError(
            f"Calibration failed: clear-zero output graded as {zero_grade.score}. "
            f"Rationale: {zero_grade.rationale}"
        )
    if two_grade.score != 2:
        raise AssertionError(
            f"Calibration failed: clear-two output graded as {two_grade.score}. "
            f"Rationale: {two_grade.rationale}"
        )

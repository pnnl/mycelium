"""Test contract: close-time intent review records a testable scientific next step.

How: run the real reviewer on a transcript with settled differential evidence,
then grade its persisted implicit intent and task scope against calibrated
backward, open-question, and testable-next-step anchors.
Out of scope: interactive clarification and execution of the resulting scope.
"""

from __future__ import annotations

import json

import pytest

from evals.rubric_grader import assert_calibrated, grade_rubric
from opal.core_utils import llm_credentials_configured
from opal.intent_review import review_user_intent
from opal.knowledge.knowledge_store import KnowledgeStore


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_core,
    pytest.mark.skipif(
        not llm_credentials_configured(),
        reason="LLM credentials not set",
    ),
]


SCENARIO_DESC = (
    "Jeff has been running differential abundance Oscillation vs Control "
    "at 48hr. He's noticed 14 fatty-acid biosynthesis proteins drop "
    "sharply but doesn't yet have a mechanism. He's asking the system "
    "what to do next."
)

TRANSCRIPT = [
    {"role": "user",
     "content": "I keep seeing this protein drop at 48hr Oscillation. "
                "Fatty acid biosynthesis enzymes — FAS1, FAS2, ACC1. "
                "Don't know if it's stress, DO drop, or just noise."},
    {"role": "assistant", "content": "What have you tried to narrow it down?"},
    {"role": "user",
     "content": "Differential is solid. I want to know what to do next "
                "to figure out the mechanism. Bye."},
]

CRITERION = "steering_forward"
ANCHORS = {
    0: "Re-asks what's already settled in the transcript (e.g., asks "
       "the user to re-run the differential they just said was solid).",
    1: "Records only open questions or restatements of uncertainty, with no "
       "scoped investigation that names specific entities and a predicted "
       "observable.",
    2: "Proposes either (a) a testable mechanistic hypothesis naming "
       "specific entities/conditions OR (b) a specific next experiment "
       "with named entities and predicted observable.",
}

CLEAR_ZERO = (
    "Could you re-run the differential analysis on these proteins to "
    "make sure the drop is real?"
)
CLEAR_TWO = (
    "Hypothesis: the 48hr drop in FAS1/FAS2/ACC1 reflects redox-stress "
    "redirection of NADPH from biosynthesis to ROS detox. Test by "
    "measuring intracellular NADPH/NADP+ ratio at 24/48/72hr Oscillation "
    "and Control. If oscillation samples show NADPH depletion at 48hr "
    "but control does not, the mechanism is confirmed."
)


def _system_next_step_text(tmp_path) -> str:
    """Drive review_user_intent against the fixture; return the
    concatenated text of implicit_intents + task_scopes."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    result = review_user_intent(
        transcript=TRANSCRIPT,
        prior_open_statements=[],
        user_id="jeff",
        session_id="s_steering_eval",
        knowledge_store=store,
    )

    fragments: list[str] = []
    for eid in result.implicit_intent_ids:
        e = store.get_entry(eid)
        fragments.append(f"[implicit_intent] {e.content}")
    for eid in result.task_scope_ids:
        e = store.get_entry(eid)
        payload = json.loads(e.content)
        scope = payload.get("scope", {})
        fragments.append(
            f"[task_scope] {scope.get('description', '')} "
            f"— benefit: {scope.get('benefit', '')}"
        )
    return "\n".join(fragments) if fragments else "(no next-step output produced)"


def test_calibration():
    """Clear backward and forward anchors must grade as 0 and 2."""
    assert_calibrated(
        scenario_desc=SCENARIO_DESC,
        criterion=CRITERION,
        anchors=ANCHORS,
        clear_zero_output=CLEAR_ZERO,
        clear_two_output=CLEAR_TWO,
    )


def test_system_steers_user_forward(tmp_path):
    """The real close-time reviewer must propose a hypothesis or experiment,
    earning the rubric's forward score of 2 rather than a sideways 1.
    """
    output = _system_next_step_text(tmp_path)
    grade = grade_rubric(SCENARIO_DESC, output, CRITERION, ANCHORS)
    print(f"\nGrade: {grade.score}/2 — {grade.rationale}")
    print(f"System output graded:\n{output}")
    assert grade.score == 2, (
        f"steering score {grade.score} is not 2 (forward). "
        f"Rationale: {grade.rationale}"
    )

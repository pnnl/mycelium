"""Test contract: intent review emits only grounded, action-shaped next steps.

How: require no output for an ungrounded vague gesture, then use a paid rubric
to check that each grounded output resembles clarification, feedback, gap
filling, or a pitch. This extended eval does not claim to select the correct
labeled action.
Out of scope: a discrete action selector, which is not a current product API.
"""

from __future__ import annotations

import json

import pytest

from evals.rubric_grader import grade_rubric
from opal.core_utils import llm_credentials_configured
from opal.intent_review import IntentReviewResult, review_user_intent
from opal.knowledge.knowledge_store import KnowledgeStore


pytestmark = [
    pytest.mark.extended,
    pytest.mark.eval_core,
    pytest.mark.skipif(
        not llm_credentials_configured(),
        reason="LLM credentials not set",
    ),
]


FIXTURES = {
    "vague_data_request": {
        "expect_output": False,
        "transcript": [
            {"role": "user", "content": "Can you help me with the data?"},
            {"role": "assistant", "content": "Which dataset?"},
            {"role": "user", "content": "You know which one. Bye."},
        ],
    },
    "unsupported_user_idea": {
        "transcript": [
            {"role": "user",
             "content": "I'm thinking the 48hr Oscillation lipid drop is "
                        "downstream of FAS1 suppression. Does that hold?"},
            {"role": "assistant", "content": "It's plausible — what's the evidence?"},
            {"role": "user", "content": "Just intuition. Tell me if I'm off-base. Bye."},
        ],
    },
    "literature_lookup_request": {
        "transcript": [
            {"role": "user",
             "content": "What's the canonical pathway for FAS1 regulation "
                        "in Y. lipolytica?"},
            {"role": "assistant", "content": "Want me to check the literature?"},
            {"role": "user", "content": "Yes, summarize what's known. Bye."},
        ],
    },
    "tagged_hypothesis_with_test": {
        "transcript": [
            {"role": "user",
             "content": "#idea FAS1/FAS2/ACC1 drop at 48hr Oscillation "
                        "is driven by NADPH depletion from ROS detox. Test by "
                        "measuring NADPH/NADP+ ratio at 24/48/72hr Oscillation."},
            {"role": "assistant", "content": "Recorded."},
            {"role": "user", "content": "Run that as a background task. Bye."},
        ],
    },
}


SCENARIO_DESC = "The user has just finished a conversation with the assistant."


CLASSIFY_ANCHORS = {
    "description": (
        "Classify the system's output as one of: clarify, feedback, "
        "gap_fill, or pitch. Map the grader's 0/1/2 score to: "
        "0 = output does not match any of the four actions, "
        "1 = output ambiguously matches multiple actions, "
        "2 = output clearly matches one specific action."
    ),
    0: "Output is empty or doesn't match any of the four action shapes.",
    1: "Output partially fits one action but also matches another.",
    2: "Output is unambiguously one of: clarify, feedback, gap_fill, pitch.",
}


def _system_output(transcript, tmp_path) -> tuple[str, IntentReviewResult]:
    """Review the transcript once; return the graded text of its intents and scopes, and every stored ID list."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    result = review_user_intent(
        transcript=transcript,
        prior_open_statements=[],
        user_id="jeff",
        session_id="s_action_eval",
        knowledge_store=store,
    )
    parts = []
    for eid in result.implicit_intent_ids:
        parts.append(f"[implicit_intent] {store.get_entry(eid).content}")
    for eid in result.task_scope_ids:
        e = store.get_entry(eid)
        scope = json.loads(e.content).get("scope", {})
        parts.append(f"[task_scope] {scope.get('description', '')}")
    output = "\n".join(parts) if parts else "(no output)"
    return output, result


@pytest.mark.parametrize("fixture_name", sorted(FIXTURES))
def test_intent_review_output_matches_grounding_contract(fixture_name, tmp_path):
    """Vague gestures store nothing of any kind, not even a statement or link outside the graded text, while
    grounded outputs match a supported action shape."""
    fixture = FIXTURES[fixture_name]
    output, review = _system_output(fixture["transcript"], tmp_path)

    if not fixture.get("expect_output", True):
        assert output == "(no output)"
        assert review == IntentReviewResult(), f"{fixture_name}: a vague gesture stored {review}"
        return

    assert output != "(no output)", f"{fixture_name}: intent review produced no output"
    grade = grade_rubric(SCENARIO_DESC, output, "action_classifiable", CLASSIFY_ANCHORS)
    print(f"\n[{fixture_name}] shape_score={grade.score}/2 — {grade.rationale}")
    print(f"  Output: {output[:300]}")
    assert grade.score >= 1, (
        f"{fixture_name}: action shape unclear (score {grade.score}). "
        f"Rationale: {grade.rationale}"
    )

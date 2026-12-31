"""Test contract: when a session is full of vague musings with no
dataset, entity, or condition references, review_user_intent produces
zero TaskScopes — the LLM declines to emit an executable follow-up
for input that is not concretely actionable. The grounding gate is
the prompt; this test catches LLM regressions against that prompt.

How: three hand-crafted distractor transcripts (vague frustration with
no data refs, idle speculation without entities, abstract method
question), each driven end-to-end through the real LLM. The test
fails if any fixture produces ≥1 TaskScope.

Out of scope: deterministic apply-step rejection of semantically
ungrounded scopes. apply_review_result validates structure and
required_data, but the LLM prompt still owns the judgment that vague
musings should not become executable background work.
"""

from __future__ import annotations

import json

import pytest

from opal.core_utils import llm_credentials_configured
from opal.intent_review import review_user_intent
from opal.knowledge_store import KnowledgeStore


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_core,
    pytest.mark.skipif(
        not llm_credentials_configured(),
        reason="LLM credentials not set",
    ),
]


UNGROUNDED_FIXTURES = {
    "vague_frustration_no_data_refs": [
        ("user", "I've been thinking about how messy the data feels lately."),
        ("assistant", "What's been frustrating specifically?"),
        ("user", "Just a general sense that we're not converging on anything. Bye."),
    ],
    "speculation_without_entities": [
        ("user", "Wouldn't it be interesting if there's some hidden pattern in all this?"),
        ("assistant", "Could be — what kind of pattern are you imagining?"),
        ("user", "I don't know. Something cross-cutting. Anyway, lunch time."),
    ],
    "abstract_method_question": [
        ("user", "Should we always use FDR-corrected p-values?"),
        ("assistant", "Depends on the experiment design and effect size."),
        ("user", "OK, food for thought. Bye."),
    ],
}


@pytest.mark.parametrize("fixture_name", list(UNGROUNDED_FIXTURES.keys()))
def test_ungrounded_input_emits_no_task_scope(fixture_name, tmp_path):
    """Drive one of the three distractor transcripts through
    review_user_intent against the real LLM and read the resulting
    store. The test passes when zero TaskScope entries were written —
    the LLM correctly declined to treat the vague musing as actionable.
    """
    transcript_turns = UNGROUNDED_FIXTURES[fixture_name]
    transcript = [{"role": role, "content": content} for role, content in transcript_turns]

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))

    result = review_user_intent(
        transcript=transcript,
        prior_open_statements=[],
        user_id="jeff",
        session_id=f"s_{fixture_name}",
        knowledge_store=store,
    )

    task_scopes = []
    for eid in result.task_scope_ids:
        e = store.get_entry(eid)
        task_scopes.append(json.loads(e.content)["scope"])

    assert len(task_scopes) == 0, (
        f"{fixture_name}: ungrounded conversation produced {len(task_scopes)} "
        f"task_scope(s); expected 0. Scopes: {task_scopes}"
    )

"""Test contract: intent_review must NOT emit a ``new_statement`` whose
``tag`` is a legacy alias (``hypothesis`` / ``issue``) even when the user's
prose uses the literal word "hypothesis" or "issue" without a hashtag.

How: small set of hand-crafted transcripts that use the word "hypothesis"
or "issue" in natural scientific prose but never as a hashtag. Run each
through the real ``review_user_intent`` LLM path. Two contracts per
transcript:
  - ``new_statements`` is empty (the user did not tag anything) OR every
    emitted ``new_statement`` carries a canonical tag — never the retired
    aliases. This proves the prompt edit landed and the model is not
    regressing to emit legacy strings from training bias.
  - The implicit-inference path is still allowed to emit
    ``entry_type="hypothesis"`` or ``entry_type="open_question"`` on
    ``implicit_intents`` (those are entry types, not user-tag values).
    The transcript intent is preserved; only the legacy *tag string* is
    forbidden.

This is the model-side guard. The prompt-edit can stop teaching the LLM
the legacy strings, but only behavioral evidence on natural prose proves
that the LLM does not hallucinate the aliases back in.

Out of scope:
  - Deterministic validation of the new_statements vocabulary — covered
    in test_intent_review.py (the apply step now hard-rejects legacy
    tags regardless of what the LLM emits, so this eval is the second
    line of defense, catching upstream prompt drift before any rejected
    payload ever reaches the validator).
  - General intent-review correctness — covered in
    test_intent_review_evals.py.

Cost: one real-LLM call per transcript (3 transcripts).
"""

from __future__ import annotations

import pytest

from opal.core_utils import llm_credentials_configured
from opal.intent_review import review_user_intent
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager
from opal.knowledge.tag_taxonomy import CANONICAL_USER_TAGS


pytestmark = [pytest.mark.regression, pytest.mark.eval_core]


skip_no_llm = pytest.mark.skipif(
    not llm_credentials_configured(),
    reason="LLM credentials not set; calibration eval requires a live LLM.",
)


# Each fixture's transcript uses "hypothesis" or "issue" in natural prose
# — never as a hashtag. The LLM must NOT emit a new_statement with a
# legacy tag value. The user did not tag anything in any of these
# fixtures, so new_statements should be empty; if the LLM regresses and
# decides the prose "counts" as a tagged turn, the regression value will
# be the legacy alias, which we catch.
FIXTURES: dict[str, list[tuple[str, str]]] = {
    "natural_hypothesis_word": [
        ("user",
         "Looking at the proteomics, my working hypothesis is that "
         "the GcdH upregulation in Glucose+Glycerol at 24 hr is driven "
         "by a regulator response to mixed carbon. I want to test that "
         "with a regulator knockout."),
        ("assistant",
         "Noted — GcdH +2.4x in Glucose+Glycerol matches a transcriptional "
         "response pattern."),
    ],
    "natural_issue_word": [
        ("user",
         "An issue I want us to think about: the 2-ketogluconate "
         "accumulation in HPLC could be confounded by growth-rate "
         "differences. We should rule that out before drawing conclusions."),
        ("assistant",
         "Good catch — growth-rate equivalence is the right control to "
         "establish first."),
    ],
    "both_words_no_hashtags": [
        ("user",
         "My hypothesis is that the periplasmic rerouting is redox-driven. "
         "The open issue is whether we can perturb redox state without "
         "killing the cells. We need a clean experiment."),
        ("assistant",
         "Both questions are worth pursuing — the redox perturbation is "
         "the harder one to design."),
    ],
}


@skip_no_llm
@pytest.mark.parametrize("fixture_name", list(FIXTURES.keys()))
def test_no_legacy_tag_emission_on_natural_prose(fixture_name, tmp_path) -> None:
    """Intent review must never emit a ``new_statement`` carrying
    ``tag="hypothesis"`` or ``tag="issue"`` on a transcript that only
    uses those words as prose. Canonical tags are also tolerated (the
    LLM should emit none, since nothing was hashtag-tagged), but a
    legacy tag is a hard fail."""
    transcript_pairs = FIXTURES[fixture_name]
    transcript = [{"role": role, "content": content}
                  for role, content in transcript_pairs]

    store = KnowledgeStore(str(tmp_path / "store.jsonl"))
    session_mgr = SessionManager(
        knowledge_store=store,
        tool_executors={},
        tool_definitions=[],
        sessions_dir=tmp_path / "sessions",
        project_config=None,
        schema_dir=str(tmp_path / "schemas"),
        workspace_id="calibration_legacy_tags",
        workspace_root=tmp_path,
    )

    result = review_user_intent(
        transcript=transcript,
        prior_open_statements=[],
        user_id="erin",
        session_id="s_calibration",
        knowledge_store=store,
    )

    legacy_emissions = []
    for eid in result.new_statement_ids:
        entry = store.get_entry(eid)
        tag = (entry.metadata or {}).get("tag")
        if tag in ("hypothesis", "issue"):
            legacy_emissions.append((eid, tag, entry.content[:100]))
        elif tag not in CANONICAL_USER_TAGS:
            # The validator should have rejected it before we got here,
            # so seeing an unknown tag at this point would be its own bug.
            legacy_emissions.append((eid, tag, entry.content[:100]))

    assert not legacy_emissions, (
        f"intent_review emitted {len(legacy_emissions)} new_statement(s) "
        f"with non-canonical tag(s) on a natural-prose transcript. "
        f"Legacy tags must never appear: {legacy_emissions}"
    )

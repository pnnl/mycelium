"""Test contract: when intent_review generates a TaskScope from a
grounded user hypothesis that explicitly names a dataset, the resulting
scope's required_data field is a non-empty list.

How: send a transcript that includes a #idea turn citing the
proteomics dataset through review_user_intent against the real LLM,
then read the scope payload back from the store and check
required_data for non-emptiness.

Out of scope: whether the elements of required_data are canonical
dataset IDs. review_user_intent does not receive a dataset catalog and
the apply step has no validation against one, so a hallucinated string
like "proteomics" would pass this test. Catalog-grounded validation
requires plumbing the project's dataset list through review_user_intent.
"""

from __future__ import annotations

import json

import pytest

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


def test_task_scope_required_data_populated(tmp_path):
    """Send a transcript with a #idea turn that names the
    proteomics dataset through review_user_intent, then read the
    TaskScope payload from the store. The test passes when
    scope.required_data is a list with at least one element.
    """
    transcript = [
        {"role": "user",
         "content": "I want to verify whether the citrate yield difference at 24hr Oscillation is driven by DO oscillation, using the proteomics dataset."},
        {"role": "assistant", "content": "Recorded. Anything else?"},
        {"role": "user",
         "content": "#idea DO oscillation triggers oxidative stress proteins (SOD1, CAT, GPX1) at 24hr Oscillation, suppressing citrate accumulation. Test with the proteomics dataset and the citrate metabolomics measurements."},
        {"role": "assistant", "content": "Got it. Bye."},
    ]

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))

    result = review_user_intent(
        transcript=transcript,
        prior_open_statements=[],
        user_id="jeff",
        session_id="s1",
        knowledge_store=store,
    )

    assert len(result.task_scope_ids) >= 1, "expected ≥1 task_scope for a grounded #idea"

    scope_entry = store.get_entry(result.task_scope_ids[0])
    scope = json.loads(scope_entry.content)["scope"]

    required = scope.get("required_data", [])
    assert isinstance(required, list) and len(required) >= 1, (
        f"TaskScope.required_data is {required!r}; expected a non-empty "
        f"list of dataset or entry references."
    )

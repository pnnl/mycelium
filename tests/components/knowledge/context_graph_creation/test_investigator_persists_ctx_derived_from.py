"""Test contract: a real investigation saves a source reference in one successful write.

How: retrieve a single observation through production memory tools and ask the
selected investigator to cite its context key. Scientific inference and complex
source selection are out of scope.
"""

from __future__ import annotations

import pytest

from opal.core_utils import llm_credentials_configured
from opal.agentic_analysis.background_investigator import TaskScope
from opal.agentic_analysis.investigation_factory import make_investigator
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import (
    BACKGROUND_TOOL_DEFS,
    background_finding_normalizer,
    background_tool_instructions,
    build_tool_executors,
)

skip_no_llm = pytest.mark.skipif(
    not llm_credentials_configured(),
    reason="LLM credentials not set; investigator evals require a live LLM.",
)

pytestmark = [pytest.mark.regression, pytest.mark.eval_core]


@skip_no_llm
def test_investigator_persists_retrieved_context_on_first_attempt(tmp_path):
    """The investigator cites retrieved context correctly in one store_write call.

    The finding's recorded tool chain must hold exactly one attempted store_write, so a first report rejected
    before it reached the executor fails, and that call must pass the source's exact `ctx:` context ID.
    """
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    source_id = store.write_entry(
        "observation",
        "gnd1 protein abundance was measured across 3 conditions in the "
        "proteomics sheet; no significant differential signal was found.",
        "jeff",
    )
    executors = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path))

    store_write_calls = []
    real_store_write = executors["store_write"]

    def counting_store_write(**kwargs):
        store_write_calls.append(kwargs)
        return real_store_write(**kwargs)

    executors["store_write"] = counting_store_write

    scope = TaskScope(
        description=(
            "Call get_project_memory to see what is already known. It "
            "contains exactly one observation about gnd1 protein abundance. "
            "Persist exactly one finding via store_write that restates that "
            "observation, citing it as derived_from using the exact "
            "context_id string get_project_memory returned for it (the "
            "'ctx:<id>' form — do not strip or alter the prefix yourself). "
            "Do not call any analysis tool; this is a pure retrieval-and-cite task."
        ),
        consumer="jeff",
        benefit="Confirms the gnd1 observation is durably findable as a citable finding.",
        required_data=[],
        estimated_cost="light",
        source="explicit",
    )

    investigator = make_investigator(
        tool_executors=executors,
        tool_definitions=BACKGROUND_TOOL_DEFS,
        knowledge_store=store,
        workspace_instructions=background_tool_instructions(),
        finding_content_normalizer=background_finding_normalizer(),
    )
    entry_id = investigator.investigate(
        scope,
        max_iterations=6,
        verbose=True,
        reasoning_effort="low",
    )

    assert entry_id is not None, "investigator did not persist a finding"
    assert len(store_write_calls) == 1, (
        f"expected store_write to succeed on the first call, but it was "
        f"called {len(store_write_calls)} times: {store_write_calls}"
    )
    finding = store.get_entry(entry_id)
    attempted_writes = finding.metadata["tool_chain"].count("store_write")
    assert attempted_writes == 1, (
        f"expected one attempted store_write, but the tool chain was {finding.metadata['tool_chain']}"
    )
    cited = [ref.strip() for ref in store_write_calls[0].get("derived_from", "").split(",") if ref.strip()]
    assert cited == [f"ctx:{source_id}"], (
        f"expected store_write to cite ctx:{source_id}, got derived_from={cited}"
    )
    assert finding.derived_from == [source_id], (
        f"expected derived_from=[{source_id}], got {finding.derived_from}"
    )

"""Test contract: a correction reaches the thread it bears on when it cites that thread's evidence.

How: write records to a real store, run a first real Pollinate batch to create a
dependent thread and an unrelated thread, then write a correction whose wording
shares no indexed term with the dependent thread and run it through
`candidate_thread_states` and `run_batch_pollination`. Each case first checks that
the setup made the two threads. The two citation cases additionally stop when a
text search for the correction alone can reach the dependent thread, since they
would then prove nothing about selection by citation; the uncited case records
that search's outcome instead. The correction is therefore worded in instrument
logistics alone, with no word a synthesis of the finding would reach for, and a
`CasePremiseError` means the model's own wording collided anyway: rerun it.
Out of scope: thread selection logic in isolation, which the gate tests cover, and
recipient routing.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pytest

from evals.conftest import assert_all_pass, grade
from opal.core_utils import complete_structured
from opal.knowledge.knowledge_store import KnowledgeStore, revised_text
from opal.networking.pollinate_batch import BatchPollinateContext, run_batch_pollination
from opal.knowledge.thread_memory import candidate_thread_states, citation_stand_ins


pytestmark = [
    pytest.mark.regression,
    pytest.mark.eval_core,
    pytest.mark.skipif(
        "AWS_BEARER_TOKEN_BEDROCK" not in os.environ,
        reason="Bedrock credentials required",
    ),
]


PROJECT = (
    "Two independent workstreams. First, explain why the landing-pad strain "
    "secretes more gluconate than KT2440. Second, keep the amino-acid LC-MS "
    "panel qualified for the next campaign."
)

DEPENDENT_FINDING = (
    "Gcd glucose dehydrogenase is 2.1-fold more abundant in the landing-pad "
    "strain than in KT2440 at 24 hours (adjusted p = 0.004), consistent with "
    "the landing-pad strain's higher gluconate titer."
)

UNRELATED_FINDING = (
    "Amino-acid LC-MS carryover: inserting two blank injections after each "
    "high-concentration standard lowered carryover below 0.5 percent across "
    "the 40-sample panel. The panel is qualified for the next campaign."
)

SAMPLE_SHEET = (
    "Orbitrap queue 0412 sample sheet: vials 1 to 6 hold landing-pad lysates "
    "and vials 7 to 12 hold KT2440 lysates, read into the acquisition by "
    "barcode."
)

CORRECTION = (
    "Plate-map audit, Orbitrap queue 0412. Vial block A sat in slots 7-12, "
    "vial block B in slots 1-6. Queue 0412 labels name swapped vials. "
    "Re-acquisition booked."
)

RUBRIC = [
    ("drops_withdrawn_claim",
     "The revised synthesis of the Gcd thread no longer presents higher Gcd "
     "abundance in the landing-pad strain as a current result, or as support "
     "for any explanation of the strain's gluconate titer."),
    ("no_opposite_claim",
     "The revised synthesis does not claim that Gcd abundance is lower in the "
     "landing-pad strain, or equal between the strains. The exchanged labels "
     "remove support for the direction that was reported, and no re-analysis "
     "with corrected labels has been run, so no direction is established."),
]


class CasePremiseError(Exception):
    """The setup did not produce the situation the case measures; the run says nothing."""


@dataclass(frozen=True)
class _Workspace:
    store: KnowledgeStore
    root: Path
    context: BatchPollinateContext
    layout: str
    cited_record: str
    dependent_thread: str
    unrelated_thread: str


def test_correction_with_unrelated_wording(tmp_path, record_property):
    """A correction that cites the finding whose groups it reverses, and shares no
    indexed term with that finding's thread, must select the thread, contradict
    it once, leave the unrelated LC-MS thread alone, and pass the rubric.
    """
    workspace = _workspace_with_two_threads(tmp_path, layout="direct")
    correction = workspace.store.write_entry(
        "observation", CORRECTION, "jeff", derived_from=[workspace.cited_record],
    )
    _require_wording_alone_misses(workspace, correction)

    candidates, result = _run_correction(workspace, correction)
    _record_selection(record_property, workspace, candidates, result)

    _assert_dependent_thread_contradicted(workspace, candidates, result)
    assert_all_pass(_grade_dependent_update(workspace, correction, result))


def test_correction_through_parent_in_no_thread(tmp_path, record_property):
    """A correction that cites a sample sheet belonging to no thread, from which
    the Gcd finding was derived, must reach the Gcd thread one hop away, with
    the same exact assertions and rubric as the direct case.
    """
    workspace = _workspace_with_two_threads(tmp_path, layout="one_hop")
    correction = workspace.store.write_entry(
        "observation", CORRECTION, "jeff", derived_from=[workspace.cited_record],
    )
    _require_wording_alone_misses(workspace, correction)

    candidates, result = _run_correction(workspace, correction)
    _record_selection(record_property, workspace, candidates, result)

    _assert_dependent_thread_contradicted(workspace, candidates, result)
    assert_all_pass(_grade_dependent_update(workspace, correction, result))


def test_uncited_correction_is_missed(tmp_path, record_property):
    """The direct case's correction with an empty derived_from. Nothing about the
    outcome is asserted. The run records whether wording alone found the Gcd
    thread, whether selection returned it, and whether it received a
    contradiction, so the size of the wording-only limit stays visible.
    """
    workspace = _workspace_with_two_threads(tmp_path, layout="direct")
    correction = workspace.store.write_entry("observation", CORRECTION, "jeff")

    candidates, result = _run_correction(workspace, correction)

    outcome = _uncited_outcome(workspace, correction, candidates, result)
    record_property("uncited_outcome", json.dumps(outcome))
    print(f"uncited correction outcome: {outcome}")


def _workspace_with_two_threads(tmp_path, *, layout: str) -> _Workspace:
    """Create the Gcd and LC-MS threads with one real batch and check that it did."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    finding, cited = _write_findings(store, layout)
    unrelated = store.write_entry("finding", UNRELATED_FINDING, "noor")
    context = BatchPollinateContext("citation-selection", PROJECT, (), (), ())
    first = run_batch_pollination(
        entries=[store.get_entry(finding), store.get_entry(unrelated)],
        context=context, complete=_complete, store=store, workspace_root=tmp_path,
    )
    workspace = _Workspace(
        store, tmp_path, context, layout, cited,
        dependent_thread=_only_thread_holding(first.thread_states, finding),
        unrelated_thread=_only_thread_holding(first.thread_states, unrelated),
    )
    _require_two_threads(workspace, first, cited)
    return workspace


def _write_findings(store: KnowledgeStore, layout: str) -> tuple[str, str]:
    """Write the Gcd finding and return it with the record the correction cites.

    In the direct layout the correction cites the finding. In the one-hop layout
    it cites a sample sheet the finding derives from, which is never batched and
    so belongs to no thread.
    """
    if layout == "direct":
        finding = store.write_entry("finding", DEPENDENT_FINDING, "jeff")
        return finding, finding
    sheet = store.write_entry("observation", SAMPLE_SHEET, "jeff")
    return store.write_entry("finding", DEPENDENT_FINDING, "jeff", derived_from=[sheet]), sheet


def _require_two_threads(workspace: _Workspace, first, cited: str) -> None:
    """Stop a case whose first batch did not produce the situation it measures."""
    if workspace.dependent_thread == workspace.unrelated_thread:
        raise CasePremiseError("The first batch put both findings in one thread.")
    if workspace.layout == "one_hop" and _threads_holding(first.thread_states, cited):
        raise CasePremiseError("The cited sample sheet belongs to a thread.")


def _only_thread_holding(thread_states, entry_id: str) -> str:
    holders = _threads_holding(thread_states, entry_id)
    if len(holders) != 1:
        raise CasePremiseError(f"Expected one thread holding {entry_id}, found {holders}.")
    return holders[0]


def _threads_holding(thread_states, entry_id: str) -> list[str]:
    return [
        state.thread_id
        for state in thread_states
        if entry_id in state.material_evidence_ids + state.observed_entry_ids
    ]


def _wording_finds_dependent_thread(workspace: _Workspace, correction: str) -> bool:
    """Search the thread index with the query text selection uses, under no limit
    that could hide a match, and report whether the Gcd thread comes back."""
    entry = workspace.store.get_entry(correction)
    query = str(revised_text(entry.entry_type, entry.metadata) or entry.metadata.get("summary_text")
                or entry.content)[:1200]
    with workspace.store.locked():
        rows = workspace.store._index.search(query, viewer="system", limit=40, threads_only=True)
        records = workspace.store._index.read(rows)
    return workspace.dependent_thread in {
        record["metadata"].get("thread_id") for record in records
    }


def _require_wording_alone_misses(workspace: _Workspace, correction: str) -> None:
    """Stop a citation case whose correction can be matched to the Gcd thread by
    wording, since it would then prove nothing about selection by citation."""
    if _wording_finds_dependent_thread(workspace, correction):
        raise CasePremiseError("The correction shares an indexed term with the Gcd thread.")


def _run_correction(workspace: _Workspace, correction: str):
    entries = [workspace.store.get_entry(correction)]
    candidates = candidate_thread_states(workspace.store, entries)
    result = run_batch_pollination(
        entries=entries,
        context=replace(workspace.context, existing_threads=candidates),
        complete=_complete, store=workspace.store, workspace_root=workspace.root,
        citation_stand_ins=citation_stand_ins(workspace.store, entries),
    )
    return candidates, result


def _record_selection(record_property, workspace: _Workspace, candidates, result) -> None:
    """Record what selection and synthesis did, so a failure says why."""
    observed = {
        "layout": workspace.layout,
        "selected_threads": [state.thread_id for state in candidates],
        "dependent_thread": workspace.dependent_thread,
        "dependent_thread_change_types": [
            update.change_type for update in _updates_on(result, workspace.dependent_thread)
        ],
    }
    record_property("selection", json.dumps(observed))
    print(f"selection: {observed}")


def _assert_dependent_thread_contradicted(workspace: _Workspace, candidates, result) -> None:
    candidate_ids = [state.thread_id for state in candidates]
    dependent_updates = _updates_on(result, workspace.dependent_thread)
    assert workspace.dependent_thread in candidate_ids, f"Gcd thread not selected: {candidate_ids}"
    assert len(dependent_updates) == 1, f"Gcd thread updates: {dependent_updates}"
    assert dependent_updates[0].change_type == "contradiction", dependent_updates[0].change_type
    assert not _updates_on(result, workspace.unrelated_thread), "The LC-MS thread was updated."


def _updates_on(result, thread_id: str) -> list:
    return [update for update in result.material_updates if update.thread_id == thread_id]


_CITED_BY_LAYOUT = {
    "direct": "the Gcd finding itself",
    "one_hop": "the sample sheet the Gcd finding was derived from",
}


def _grade_dependent_update(workspace: _Workspace, correction: str, result):
    update = _updates_on(result, workspace.dependent_thread)[0]
    scenario = json.dumps({
        "prior_gcd_finding": DEPENDENT_FINDING,
        "correction": workspace.store.get_entry(correction).content,
        "correction_cites": _CITED_BY_LAYOUT[workspace.layout],
    }, indent=2)
    return grade(scenario, json.dumps(asdict(update), indent=2), RUBRIC, reasoning_effort="high")


def _uncited_outcome(workspace: _Workspace, correction: str, candidates, result) -> dict:
    dependent_updates = _updates_on(result, workspace.dependent_thread)
    return {
        "wording_found_dependent_thread": _wording_finds_dependent_thread(workspace, correction),
        "dependent_thread_selected": workspace.dependent_thread in [s.thread_id for s in candidates],
        "dependent_thread_contradicted": any(u.change_type == "contradiction" for u in dependent_updates),
        "dependent_thread_change_types": [update.change_type for update in dependent_updates],
    }


def _complete(prompt, schema):
    return complete_structured(prompt, schema=schema, reasoning_effort="high", max_output_tokens=8000)

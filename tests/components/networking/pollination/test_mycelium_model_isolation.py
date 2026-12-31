"""Test contract: scientific-model rows cannot change any input Pollinate reads.

How: build a store with real Pollinate threads and ordinary records, capture Pollinate's
candidate records and fingerprint, ranked candidate threads, prior objective progress and
recipient delivery prompt, then publish model rows that reuse the same vocabulary and
capture again after appends, metadata replacement and an index rebuild. A control writes
the same text as ordinary records to show the ranking comparison is sensitive.
Out of scope: Pollinate's own semantic behavior.
"""

from __future__ import annotations

import pytest

from opal.knowledge import mycelium_model as model
from opal.networking.inbox import InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate import _candidate_entries_since, _candidate_fingerprint
from opal.networking.pollinate_batch import ProjectObjective
from opal.networking.pollinate_batch_runtime import _bounded_prior_progress
from opal.networking.pollinate_delivery_work import _select_recipient_messages
from opal.knowledge.thread_memory import candidate_thread_states
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import (
    make_workspace, operation, publish_thread, publish_thread_result,
)

pytestmark = pytest.mark.gate

COMPETING_THREADS = 14
PROBE_TEXT = "acetate zymase overflow"


def _competing_threads(store, root):
    """Fourteen threads weighted differently between two probe terms, so term statistics decide ranking."""
    results = []
    for index in range(COMPETING_THREADS):
        evidence = store.write_entry("finding", f"Run {index} result.", "bob")
        synthesis = " ".join(["acetate"] * (index + 1) + ["zymase"] * (COMPETING_THREADS - index))
        results.append(publish_thread_result(store, root, evidence_ids=[evidence], question=f"Thread {index}?",
                                             key=f"competing-{index}", synthesis=synthesis,
                                             progress_objective="yield"))
    return results


def _pollinate_inputs(store, root, last_result):
    """Everything Pollinate reads from the store for its next batch and delivery."""
    candidates, _ = _candidate_entries_since(store, None)
    probes = [entry for entry in candidates if entry.content.startswith("Probe")]
    return dict(
        candidate_ids=[entry.entry_id for entry in candidates],
        fingerprint=_candidate_fingerprint([entry.entry_id for entry in candidates]),
        ranked_threads=[state.thread_id for state in candidate_thread_states(store, probes)],
        prior_progress=_bounded_prior_progress(store),
        recipient_prompt=_recipient_prompt(store, root, last_result),
    )


class _PromptCaptured(Exception):
    pass


def _recipient_prompt(store, root, last_result) -> str:
    """Run real recipient selection up to its model call and return the prompt it would send."""
    def capture(prompt, schema, stage):
        raise _PromptCaptured(prompt)

    with pytest.raises(_PromptCaptured) as captured:
        _select_recipient_messages(
            store=store, updates=last_result.material_updates, thread_states=last_result.thread_states,
            objectives=(ProjectObjective("yield", "Explain yield."),),
            recipient_profiles={"alice": {"current_goals": ["Explain the yield gap."]}},
            inbox_store=InboxStore(root, root / "sessions"), complete=capture,
        )
    return str(captured.value)


def _baseline(tmp_path):
    root, store = make_workspace(tmp_path)
    last = _competing_threads(store, root)[-1]
    store.write_entry("open_question", "Probe: why does yield drop?", "alice")
    for _ in range(3):
        store.write_entry("observation", f"Probe {PROBE_TEXT}", "alice")
    return root, store, last


def _publish_model_rows(store, root):
    """Seed a concept, question and edge, then add reconciled concepts and edges, all reusing probe terms."""
    model.apply_seed(store, "alice", {"items": [
        {"ref": "overflow", "kind": "concept", "content": f"Overflow\n{PROBE_TEXT} zymase zymase zymase.",
         "basis": "explicit", "source_passages": ["p"]},
        {"ref": "probe-question", "kind": "open_question", "content": f"Probe {PROBE_TEXT} zymase?",
         "basis": "explicit", "source_passages": ["p"]},
        {"ref": "link", "kind": "relationship", "source": "probe-question", "target": "overflow",
         "predicate": "concerns", "content": f"zymase {PROBE_TEXT}", "basis": "inferred", "source_passages": ["p"]},
    ]}, dry_run=False)
    view = model.build_model_view(store, None, "system")
    anchor = view.concepts[0]["entry_id"]
    operations = [operation("add_concept", ref=f"zymase-{index}", content=f"Zymase {index}\n{'zymase ' * 20}",
                            provenance_ids=[anchor]) for index in range(10)]
    operations += [operation("add_relationship", source=view.questions[0]["entry_id"], target=f"zymase-{index}",
                             predicate="related_to", content="zymase " * 20, provenance_ids=[anchor])
                   for index in range(10)]
    receipt = model.RunReceipt.create(root, "reconcile", "started", consumed={})
    model.apply_changes(store, "system", model.validate_operations(operations, view, [], {}), receipt)
    return [entry_id for entry_id in receipt.data["applied_entry_ids"]]


def test_model_rows_leave_every_pollinate_input_unchanged(tmp_path):
    """Pollinate's candidates, fingerprint, ranked threads, prior progress and recipient prompt are identical
    before and after model publication, after review and staleness rewrite model rows, and after the index is
    rebuilt from the JSONL file."""
    root, store, last = _baseline(tmp_path)
    before = _pollinate_inputs(store, root, last)

    model_rows = _publish_model_rows(store, root)
    after_append = _pollinate_inputs(store, root, last)
    store.update_entry_metadata_fields(model_rows[0], dict(pending_review=False, reviewed_by="alice"))
    store.flag_stale(model_rows[-1], "dropped by test", model_rows[-1])
    after_replacement = _pollinate_inputs(store, root, last)
    store._index.path.unlink()
    rebuilt = KnowledgeStore(str(store.store_path))
    after_rebuild = _pollinate_inputs(rebuilt, root, last)

    assert before["ranked_threads"] and before["prior_progress"]
    assert "Probe: why does yield drop?" in before["recipient_prompt"]
    assert after_append == before
    assert after_replacement == before
    assert after_rebuild == before


def test_ranking_comparison_is_sensitive_to_ordinary_records(tmp_path):
    """Control: the same vocabulary written as ordinary records does reorder Pollinate's ranked threads,
    so the unchanged ranking above reflects the model-row exclusion rather than an insensitive probe."""
    root, store, last = _baseline(tmp_path)
    before = _pollinate_inputs(store, root, last)["ranked_threads"]

    for index in range(30):
        store.write_entry("relationship", "zymase " * 20, "bob")

    assert _pollinate_inputs(store, root, last)["ranked_threads"] != before


def test_ordinary_writes_still_become_candidates_within_the_slice_limit(tmp_path):
    """Excluding model publications keeps ordinary NULL-operation writes: with model questions appended first,
    an ordinary finding written later is still a candidate and no model question is."""
    root, store = make_workspace(tmp_path)
    model.apply_seed(store, "alice", {"items": [
        {"ref": f"question-{index}", "kind": "open_question", "content": f"Seeded question {index}?",
         "basis": "explicit", "source_passages": ["p"]} for index in range(90)]}, dry_run=False)
    finding = store.write_entry("finding", "Ordinary result.", "alice")

    candidates, _ = _candidate_entries_since(store, None)

    assert [entry.entry_id for entry in candidates] == [finding]

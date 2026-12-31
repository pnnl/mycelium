"""Test contract: a worker proposal adds one attributed question and its exact provisional links.

How: publish into an isolated Knowledge Store, rebuild its index and inspect real readers and receipts.
Out of scope: planning judgment, scientific review and external delivery.
"""

import json

import pytest

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.knowledge_store import KnowledgeStore, current_plan
from opal.knowledge.mycelium_model import ModelError, build_model_view, render_reconciliation_prompt
from opal.knowledge.planning_questions import publish_question
from opal.networking.pollinate import _candidate_entries_since
from opal.networking.pollinate_batch import _evidence_item
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import (
    make_workspace, publish_thread, thread_version_id,
)

pytestmark = pytest.mark.gate


def _proposal(store, *entry_ids):
    return dict(
        workspace_id="pilot", request_id="comparison",
        text="Do the two photometers agree?", settlement="Compare both readings against the reference.",
        objectives=["calibration"],
        sources={key: effective_version(store.get_entry(key)) for key in entry_ids},
    )


def _thread(root, store, key, evidence):
    state = publish_thread(store, root, evidence_ids=[evidence], key=key,
                           question=f"How stable is photometer {key}?")
    return thread_version_id(store, state)


def _rebuild(store):
    store._index.connection.close()
    store._index.path.unlink()
    return KnowledgeStore(str(store.store_path))


def _model_rows(store, operation):
    return [entry for entry in store.read_entries() if entry.metadata.get("publication_operation") == operation]


def _commit(store, proposal):
    with store.atomic_publication() as staged:
        return publish_question(staged, **proposal)


def test_two_threads_and_same_wording_preserve_both_questions_after_replay(tmp_path):
    """Two published threads address one inferred question even when a person asked it in the same words.

    The human's tag and edge survive unchanged. Reversing the input mapping after rebuilding the index
    reuses the exact question, both pending edges and the worker's receipt without changing the store.
    """
    root, store = make_workspace(tmp_path)
    first = _thread(root, store, "north", store.write_entry("observation", "North reading 3.", "alice"))
    second = _thread(root, store, "south", store.write_entry("observation", "South reading 4.", "bob"))
    proposal = _proposal(store, first, second)
    authored = store.write_entry("open_question", proposal["text"], "alice",
                                 metadata={"tag": "question", "capture": "explicit"})
    store.write_entry("relationship", "North reading needs verification.", "alice",
                      metadata=dict(source_id=first, target_id=authored, predicate="addresses"))
    original = store.get_entry(authored).to_dict()

    inferred = _commit(store, proposal)
    original_view = build_model_view(store, None, "bob")
    original_bytes = store.store_path.read_bytes()
    rebuilt = _rebuild(store)
    replay = _commit(rebuilt, _proposal(rebuilt, second, first))

    view = build_model_view(rebuilt, None, "bob")
    question = rebuilt.get_entry(inferred)
    operation = question.metadata["publication_operation"]
    rows = _model_rows(rebuilt, operation)
    receipt = rebuilt.get_publication(operation, "receipt")
    links = {edge["entry_id"]: edge for edge in view.edges if edge["target_id"] == inferred}
    assert replay == inferred != authored
    assert rebuilt.store_path.read_bytes() == original_bytes
    assert rebuilt.get_entry(authored).to_dict() == original
    assert view == original_view
    assert [(q["entry_id"], q["source_user"], q["pending_review"]) for q in view.questions] == [
        (authored, "alice", False), (inferred, "system", True),
    ]
    assert {(e["source_id"], e["predicate"], e["target_id"]) for e in view.edges} == {
        (first, "addresses", authored), (first, "addresses", inferred), (second, "addresses", inferred),
    }
    assert len(links) == 2
    assert operation.startswith("mycelium-model:question:v1:")
    assert {row.entry_id for row in rows} == {inferred, *links, receipt.entry_id}
    for row in rows:
        assert row.source_user == "system"
        assert row.metadata["origin"] == "mycelium_model"
        assert row.metadata["pending_review"] is True
        assert row.metadata["sources"] == {key: effective_version(rebuilt.get_entry(key)) for key in row.derived_from}
    assert question.metadata["format"] == "mycelium.question.v1"
    assert question.metadata["sources"] == proposal["sources"]
    assert question.metadata["objectives"] == ["calibration"]
    assert current_plan(question.entry_type, question.metadata) == question.metadata["settlement"] == proposal["settlement"]
    for edge in links.values():
        assert set(edge["derived_from"]) == {edge["source_id"], inferred}
    assert receipt.metadata["format"] == "mycelium.question-receipt.v1"
    assert receipt.metadata["question_id"] == inferred
    assert set(receipt.metadata["edge_ids"]) == set(links)
    assert set(receipt.derived_from) == {inferred, *links}
    assert not (root / "mycelium_model" / "runs").exists()


def test_unlinked_observation_can_raise_a_question_outside_pollinate_and_ranking(tmp_path):
    """A new observation needs no existing thread. Only the human question enters intake and full-text ranking."""
    _, store = make_workspace(tmp_path)
    observation = store.write_entry("observation", "Repeated offset.", "bob")
    authored = store.write_entry("open_question", "Which photometers were used?", "alice")

    inferred = _commit(store, _proposal(store, observation))

    rebuilt = _rebuild(store)
    question = rebuilt.get_entry(inferred)
    operation = question.metadata["publication_operation"]
    candidates, _ = _candidate_entries_since(rebuilt, None)
    ranked = rebuilt._index.search("photometers", viewer="bob")
    indexed = rebuilt._index.connection.execute(
        "SELECT id FROM entries JOIN entry_search ON position=entry_search.rowid WHERE operation=?", (operation,),
    ).fetchall()
    assert rebuilt.get_publication(operation, "receipt").metadata["edge_ids"] == []
    assert {entry.entry_id for entry in candidates} == {observation, authored}
    assert _evidence_item(question) is None
    assert [row["id"] for row in ranked] == [authored]
    assert indexed == []


def test_reconciliation_sees_provisional_questions_and_links(tmp_path):
    """A pending question and its thread link must reach reconciliation with attribution and review warnings.

    The link must be the published one, from the cited thread and with its predicate, not from the uncited thread.
    """
    root, store = make_workspace(tmp_path)
    _thread(root, store, "south", store.write_entry("observation", "Drift.", "bob"))
    thread = _thread(root, store, "north", store.write_entry("observation", "Offset.", "alice"))
    inferred = _commit(store, _proposal(store, thread))
    operation = store.get_entry(inferred).metadata["publication_operation"]
    link, = store.get_publication(operation, "receipt").metadata["edge_ids"]
    thread_id = store.get_entry(thread).metadata["thread_state"]["thread_id"]
    view = build_model_view(store, None, "system")

    prompt = render_reconciliation_prompt(view, list(view.threads), {})
    context, _ = json.JSONDecoder().raw_decode(prompt.split("Context (JSON):\n", 1)[1])

    assert [row["entry_id"] for row in context["questions"]] == [inferred]
    assert [(row["entry_id"], row["source_id"], row["source_thread_id"], row["predicate"], row["target_id"])
            for row in context["edges"]] == [(link, thread, thread_id, "addresses", inferred)]
    for item in context["questions"] + context["edges"]:
        assert item.get("pending_review") is True
        assert item.get("source_user") == "system"


@pytest.mark.parametrize("change", ["settlement", "text"])
def test_request_identity_rejects_different_payload(tmp_path, change):
    """A changed settlement or even whitespace in the wording conflicts before changing the published result."""
    _, store = make_workspace(tmp_path)
    proposal = _proposal(store, store.write_entry("observation", "Offset.", "alice"))
    _commit(store, proposal)
    before = store.store_path.read_bytes()

    proposal[change] = "Accept without comparison." if change == "settlement" else proposal["text"] + " "
    with pytest.raises(ValueError, match="changed payload"):
        _commit(store, proposal)

    assert store.store_path.read_bytes() == before


@pytest.mark.parametrize("change", ["stale", "revoked", "private", "revised", "superseded", "missing"])
def test_unavailable_basis_blocks_publication(tmp_path, change):
    """Stale, revoked, private, revised, superseded or absent evidence blocks all writes."""
    root, store = make_workspace(tmp_path)
    observation = store.write_entry("observation", "Offset.", "alice")
    thread = publish_thread(store, root, evidence_ids=[observation], key="north", question="Stable readings?")
    proposal = _proposal(store, thread_version_id(store, thread))
    if change == "stale":
        store.flag_stale(observation, "Calibration error", observation)
    elif change == "revoked":
        store.update_entry_metadata(observation, "revoked", True)
    elif change == "private":
        private = store.write_entry("observation", "Unpublished offset.", "system", share_scope="private")
        proposal = _proposal(store, private)
    elif change == "revised":
        proposal = _proposal(store, observation)
        store.update_entry_metadata(observation, "result", "Corrected reading.")
    elif change == "superseded":
        update = store.write_entry("observation", "New reading.", "bob")
        publish_thread(store, root, evidence_ids=[update], previous=thread, question=thread.open_question)
    elif change == "missing":
        proposal["sources"] = {}
    before = store.store_path.read_bytes()

    with pytest.raises(ModelError, match="unavailable"):
        _commit(store, proposal)

    assert store.store_path.read_bytes() == before


def test_withdrawn_ancestor_removes_derived_content_from_the_model(tmp_path):
    """After permission is revoked even the worker must lose the derived thread, question, edge and receipt."""
    root, store = make_workspace(tmp_path)
    observation = store.write_entry("observation", "Offset.", "alice")
    thread = _thread(root, store, "north", observation)
    inferred = _commit(store, _proposal(store, thread))
    operation = store.get_entry(inferred).metadata["publication_operation"]
    outputs = [row.entry_id for row in _model_rows(store, operation)]
    assert len(outputs) == 3
    assert len(build_model_view(store, None, "bob").questions) == 1

    store.update_entry_metadata(observation, "revoked", True)
    rebuilt = _rebuild(store)

    for viewer in ("system", "bob"):
        view = build_model_view(rebuilt, None, viewer)
        assert view.threads == view.questions == view.edges == ()
        assert view.records == {}
        assert rebuilt.get_entries(outputs, viewer=viewer) == []


def test_interrupted_plan_leaves_no_question_or_receipt(tmp_path):
    """Interrupt the enclosing plan after staging the receipt. A retry must publish exactly the staged identities."""
    root, store = make_workspace(tmp_path)
    thread = _thread(root, store, "north", store.write_entry("observation", "Offset.", "alice"))
    proposal = _proposal(store, thread)
    before = store.store_path.read_bytes()

    with pytest.raises(RuntimeError, match="interrupted"):
        with store.atomic_publication() as staged:
            question_id = publish_question(staged, **proposal)
            operation = staged.get_entry(question_id).metadata["publication_operation"]
            outputs = [row.entry_id for row in _model_rows(staged, operation)]
            assert len(outputs) == 3
            assert build_model_view(store, None, "bob").questions == ()
            raise RuntimeError("interrupted before the planning journal")

    rebuilt = _rebuild(store)
    assert rebuilt.store_path.read_bytes() == before
    assert not (root / "mycelium_model" / "runs").exists()
    assert _model_rows(rebuilt, operation) == []
    assert _commit(rebuilt, proposal) == question_id
    assert [row.entry_id for row in _model_rows(rebuilt, operation)] == outputs

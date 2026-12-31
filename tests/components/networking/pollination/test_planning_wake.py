"""Test contract: each planning consumer sees committed changes and due work once.

How: write actual store publications, change sources, rebuild from JSONL and compare receipts.
Out of scope: model judgment, worker claims and downstream delivery.
"""

from dataclasses import asdict, replace
import hashlib
import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import Plan, digest, source_pins
from opal.knowledge.planning_integrity import producer_digest
from opal.knowledge.thread_memory import publish_memberships
from opal.networking.planning_runtime import release_inherited_reviews
from opal.networking.planning_wake import acknowledge, pending
from opal.networking.pollinate_batch import (
    BatchPollinateResult, EntryDecision, PublicationBasis, ThreadState, ThreadUpdate, publish_thread_updates,
)


pytestmark = pytest.mark.gate
BEFORE = "2026-06-30T17:59:59Z"
DUE = "2026-06-30T11:00:00-07:00"
AFTER = "2026-06-30T18:00:00Z"
CONSUMERS = ("germinate", "signal", "model")


@pytest.fixture
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))


def _restart(store):
    store._index.connection.close()
    store._index.path.unlink()
    return KnowledgeStore(str(store.store_path))


def _material(source):
    thread = "t-" + source
    version = "v-" + source
    state = ThreadState(thread, "Comparison", "The two records agree.", "Repeat?", (source,),
                        ("objective",), version, BEFORE)
    update = ThreadUpdate(thread, None, version, state.title, state.synthesis, state.open_question,
                          "support", "Added the second comparison.", (source,), state.objective_ids,
                          0, 0, 0, 0, "", BEFORE)
    decision = EntryDecision(source, "material_update", thread, None, "Supports comparison.", thread)
    return BatchPollinateResult((source,), (decision,), (update,), (state,), ())


def _operation(candidates, authored, planning):
    prefix = "pollinate-authored-v4:" if authored else "pollinate-prepared:"
    if planning:
        return prefix + "planning-v1:" + digest(["lab", sorted(candidates)])
    return prefix + hashlib.sha256(json.dumps(sorted(candidates)).encode()).hexdigest()


def _save(store, result, candidates, *, authored=False, membership=None, supplement=None):
    operation = _operation(candidates, authored, bool(membership))
    metadata = dict(origin="pollinate_prepared", pollinate_eligible=False)
    if membership:
        exposed = candidates + ([supplement] if supplement else [])
        outputs = [*result.published_entry_ids, membership]
        metadata.update(planning_version=1, processed_entry_ids=candidates, membership_entry_id=membership,
                        published_thread_ids=list(result.published_entry_ids),
                        output_digests={key: producer_digest(store.get_entry(key)) for key in outputs},
                        source_versions=source_pins(store, exposed), federation_input_ids=exposed,
                        supplement_id=supplement)
    output = dict(output_id="result", entry_type="relationship", metadata=metadata,
                  content=json.dumps(dict(result=asdict(result), objectives=[])))
    return store.publish(operation, [output], source_user="system")[0]


def _commit(store, result, candidates, *, supplement=None):
    result_id = store.publication_entry_id(_operation(candidates, False, True), "result")
    exposed = candidates + ([supplement] if supplement else [])
    basis = PublicationBasis({}, tuple(exposed), supplement, result_id)
    threads = publish_thread_updates(store, result.material_updates, result.thread_states, (), planning=basis)
    membership = publish_memberships(store, result, processed_entry_ids=candidates, planning=basis)
    return _save(store, replace(result, published_entry_ids=threads), candidates,
                 membership=membership, supplement=supplement)


def _drain(store, consumer):
    seen = []
    receipts = set()
    for _ in range(6):
        page = pending(store, consumer, BEFORE, limit=7)
        if not page:
            return seen, receipts
        assert len(page) <= 7
        for wake in page:
            receipts.add(acknowledge(store, consumer, wake, outcome="checked"))
            seen.append(wake.details["result_id"])
        store = _restart(store)
    pytest.fail("Unbounded replay after the fifth page")


def test_authored_backlog_and_older_release_are_independent_per_consumer(store):
    """One authored result precedes 33 ordinary results, beyond the former 32-row cutoff.
    Seven per page takes five pages. Each consumer then receives one release under the original source ID.
    """
    original = store.write_entry("observation", "First record.", "sam")
    result = _material(original)
    first = _save(store, result, [original], authored=True)
    thread, = publish_thread_updates(store, result.material_updates, result.thread_states, ())
    publish_memberships(store, result)
    store.update_entry_metadata(original, "pending_review", True)
    results = [first]
    for n in range(33):
        source = store.write_entry("finding", f"Comparison {n}", "jay")
        results.append(_commit(store, _material(source), [source]))

    receipts = set()
    for consumer in CONSUMERS:
        store = KnowledgeStore(str(store.store_path))
        held, = pending(store, consumer, BEFORE, limit=1)
        assert held.kind == "change" and set(held.held) == {original, thread}
        acknowledge(store, consumer, held, outcome="review")
        first_page = pending(store, consumer, BEFORE, limit=7)
        assert first_page[0].details["result_id"] == first
        assert set(first_page[0].held) == {original, thread}
        assert first_page[0].details["thread_entry_ids"] == []
        seen, ids = _drain(store, consumer)
        assert seen == results
        assert len(ids) == len(results) and receipts.isdisjoint(ids)
        receipts.update(ids)

    store = KnowledgeStore(str(store.store_path))
    store.update_entry_metadata_fields(original, dict(pending_review=False, reviewed_by="jay"))
    for consumer in CONSUMERS:
        release, = pending(store, consumer, AFTER)
        assert release.kind == "change" and release.held == ()
        assert release.details == dict(entry_id=original, reason="review", thread_entry_ids=[thread])
        assert release.sources == source_pins(store, [original, thread])
        acknowledge(store, consumer, release, outcome="released")
        store = _restart(store)
        assert pending(store, consumer, AFTER) == []


@pytest.mark.parametrize("missing", ["thread", "membership"])
def test_legacy_preparation_needs_both_publications(store, missing):
    """A legacy preparation omits a nonsemantic candidate. Require both the expected thread
    and the matching membership naming both locked IDs before presenting only the semantic input.
    """
    source = store.write_entry("observation", "Candidate.", "sam")
    ignored = store.write_entry("finding", "Unusable summary.", "jay", metadata={"auto_captured": True})
    candidates = [source, ignored]
    result = _material(source)
    prepared = _save(store, result, candidates)
    assert pending(store, "signal", BEFORE) == []
    if missing == "membership":
        publish_thread_updates(store, result.material_updates, result.thread_states, ())
        publish_memberships(store, result, processed_entry_ids=[source])
    else:
        publish_memberships(store, result, processed_entry_ids=candidates)
    store = _restart(store)
    assert pending(store, "signal", BEFORE) == []

    thread, = publish_thread_updates(store, result.material_updates, result.thread_states, ())
    membership = publish_memberships(store, result, processed_entry_ids=candidates)
    wake, = pending(store, "signal", BEFORE)

    assert wake.details == dict(result_id=prepared, membership_id=membership, processed_entry_ids=candidates,
                                new_entry_ids=[source], thread_entry_ids=[thread])
    assert wake.sources == source_pins(store, [source, thread])


def test_unmatched_evidence_differs_from_a_quiet_pass_and_replays_exactly(store):
    """An unmatched observation needs attention while a nonsemantic pass is quiet.
    Reads and repeated receipts leave bytes unchanged. Only the original outcome replays.
    """
    ignored = store.write_entry("finding", "No summary.", "jay", metadata={"auto_captured": True})
    _commit(store, BatchPollinateResult((), (), (), (), ()), [ignored])
    unlinked = store.write_entry("observation", "An unexpected new pattern.", "jay")
    decision = EntryDecision(unlinked, "ignore_irrelevant", None, None, "No thread yet.")
    _commit(store, BatchPollinateResult((unlinked,), (decision,), (), (), ()), [unlinked])
    before = store.store_path.read_bytes()

    quiet, batch = pending(store, "germinate", BEFORE)
    assert store.store_path.read_bytes() == before
    assert quiet.kind == "quiet" and quiet.sources == {} and quiet.held == ()
    assert batch.kind == "batch" and batch.sources == source_pins(store, [unlinked])
    assert batch.details["new_entry_ids"] == [unlinked]
    acknowledge(store, "germinate", quiet, outcome="quiet")
    receipt = acknowledge(store, "germinate", batch, outcome="considered")
    complete = store.store_path.read_bytes()
    store = _restart(store)

    assert acknowledge(store, "germinate", batch, outcome="considered") == receipt
    with pytest.raises(ValueError, match="Changed"):
        acknowledge(store, "germinate", batch, outcome="quiet")
    assert pending(store, "germinate", BEFORE) == []
    assert store.store_path.read_bytes() == complete
    assert store.get_visible_entry(receipt, "jay") is None
    assert json.loads(store.get_entry(receipt).content)["sources"] == batch.sources


def test_legacy_membership_keeps_lock_order_after_evidence_sort(store):
    """The semantic result uses chronological order, but the original locked membership
    used the reverse. Preserve both orders when rebuilding the consumer's work.
    """
    first = store.write_entry("observation", "Earlier.", "sam")
    second = store.write_entry("observation", "Later.", "sam")
    decisions = tuple(EntryDecision(k, "ignore_irrelevant", None, None, "Unmatched.") for k in [first, second])
    result = BatchPollinateResult((first, second), decisions, (), (), ())
    _save(store, result, [second, first])
    publish_memberships(store, result, processed_entry_ids=[second, first])

    wake, = pending(_restart(store), "germinate", BEFORE)

    assert wake.details["processed_entry_ids"] == [second, first]
    assert wake.details["new_entry_ids"] == [first, second]


def test_a_review_and_its_inherited_thread_release_wake_once(store):
    """A review clears the system's inherited thread hold. Only the originating review
    wakes consumers, and an unrelated pending source keeps its own hold.
    """
    source = store.write_entry("finding", "For review.", "sam", metadata={"pending_review": True})
    other = store.write_entry("finding", "Still held.", "jay", metadata={"pending_review": True})
    _commit(store, _material(source), [source])
    _commit(store, _material(other), [other])
    first, second = pending(store, "signal", BEFORE)
    thread, = set(first.sources) - {source}
    retained, = set(second.sources) - {other}
    assert set(first.held) == {source, thread} and set(second.held) == {other, retained}
    for event in [first, second]:
        acknowledge(store, "signal", event, outcome="awaiting review")

    store.update_entry_metadata_fields(source, dict(pending_review=False, reviewed_by="jay"))
    release_inherited_reviews(store)
    store = _restart(store)
    release, = pending(store, "signal", AFTER)

    assert release.details == dict(entry_id=source, reason="review", thread_entry_ids=[thread])
    assert release.held == ()
    assert store.get_entry(retained).metadata["pending_review"] is True


def test_supplement_has_membership_without_becoming_a_new_input(store):
    """A retrieved source may support a change but only a declared supplemental ID
    can fall outside the original processed inputs. A falsely extended result stays silent.
    """
    supplement = store.write_entry("finding", "Previously cited.", "jay")
    valid = store.write_entry("finding", "New input.", "sam")
    invalid = store.write_entry("finding", "Another input.", "sam")
    for source in (valid, invalid):
        base = _material(source)
        extra = replace(base.decisions[0], entry_id=supplement)
        update = replace(base.material_updates[0], material_evidence_ids=(source, supplement))
        result = replace(base, decisions=(*base.decisions, extra), material_updates=(update,))
        declared = supplement if source == valid else None
        _commit(store, result, [source], supplement=declared)

    wake, = pending(store, "germinate", AFTER)

    assert wake.details["processed_entry_ids"] == wake.details["new_entry_ids"] == [valid]
    assert supplement not in wake.sources


def test_ancestor_revocation_hides_pending_work_and_rejects_stale_receipts(store):
    """A remote ancestor falls beyond twelve displayed links. Revocation suppresses
    the entire dependent wake without suppressing the unrelated completion.
    """
    ancestor = store.write_entry("observation", "Original premise.", "sam")
    source = ancestor
    for n in range(14):
        source = store.write_entry("observation", f"Link {n}", "sam", derived_from=[source])
    _commit(store, _material(source), [source])
    prior, = pending(store, "germinate", BEFORE)
    other = store.write_entry("observation", "Independent.", "jay")
    expected = _commit(store, _material(other), [other])
    store.update_entry_metadata(ancestor, "revoked", True)

    with pytest.raises(ValueError):
        acknowledge(store, "germinate", prior, outcome="checked")
    visible, = pending(_restart(store), "germinate", AFTER)

    assert visible.details["result_id"] == expected
    assert source not in str(visible) and ancestor not in str(visible)


def _plan(store, *, deadline=None, request="offer"):
    plan = Plan(store, "lab", ["sam", "jay"])
    question = store.write_entry("open_question", "Is the comparison complete?", "sam")
    task = dict(owner="jay", reviewer="sam", output="summary", check="Review both.", inputs=[],
                questions=[question], reason="Resolve the comparison.", deadline=deadline)
    key = plan.propose("system", request, task, source_pins(store, [question]))
    return plan, question, key


def test_direct_submission_decision_and_revision_wake_without_worker_feedback(store):
    """After a system proposal, user actions and a later revision produce distinct current pins.
    Trigger identities and reviewed status must survive a restart and conflict on an obsolete read.
    """
    plan, question, task = _plan(store)
    report = store.write_entry("finding", "Incomplete comparison.", "jay")
    store.publish("mycelium-model:question:v1:link", [
        dict(output_id="edge", entry_type="relationship", content="Support.",
             derived_from=[report, question], metadata=dict(predicate="supports", source_id=report,
                                                           target_id=question))
    ], source_user="system")
    assert pending(store, "germinate", BEFORE) == []
    accept = plan.event("jay", "accept", task, task, "accept")
    start = plan.event("jay", "start", task, accept, "start")
    submit = plan.event("jay", "submit", task, start, "submit", sources=source_pins(store, [report]))
    reject = plan.event("sam", "reject", task, submit, "reject", reason="Missing second record.")
    decision = plan.resolve("sam", "stop", question, question, "withdraw", reason="No more data.",
                            sources=source_pins(store, [question]))
    changes = pending(store, "germinate", BEFORE)
    assert [w.details["entry_id"] for w in changes] == [accept, start, submit, reject, decision]
    for wake in changes:
        acknowledge(store, "germinate", wake, outcome="reviewed")
    store.update_entry_metadata(question, "need", "What records are comparable?")
    revision, = pending(store, "germinate", BEFORE)
    store.update_entry_metadata(question, "need", "What can still be concluded?")

    with pytest.raises(ValueError):
        acknowledge(store, "germinate", revision, outcome="reviewed")
    store = _restart(store)
    current, = pending(store, "germinate", AFTER)

    assert current.key != revision.key and current.kind == "change"
    assert current.sources == source_pins(store, [question])


def test_expired_wait_and_deadline_fire_once_without_new_input(store):
    """An agreed offset time equals the UTC check. A replacement condition suppresses
    the old wait, and a system journal or forecast wakes only Germinate once when due.
    """
    plan, _, task = _plan(store, deadline=DUE)
    wait = plan.event("system", "wait", task, task, "wait", reason="Review due.", wake=DUE)
    _, _, other = _plan(store, request="second-offer")
    old = plan.event("system", "old", other, other, "wait", reason="Expected today.", wake=DUE)
    plan.event("system", "later", other, old, "wait", reason="Needs new data.", wake="new data")
    journals = []
    for origin in ("planning_decision", "planning_forecast"):
        body = dict(output_id="journal", entry_type="relationship", content="Review this assumption.",
                    metadata=dict(origin=origin, wait_until=DUE))
        journals.extend(store.publish("mycelium-plan:journal:" + origin, [body], source_user="system"))

    assert pending(store, "germinate", BEFORE) == []
    assert pending(store, "signal", AFTER) == [] and pending(store, "model", AFTER) == []
    due = pending(store, "germinate", AFTER)

    assert len(due) == 4
    assert {wake.details["entry_id"] for wake in due} == {wait, task, *journals}
    for wake in due:
        assert wake.kind == "due" and wake.details["due_at"] == DUE
        acknowledge(store, "germinate", wake, outcome="reconsidered")
    assert pending(_restart(store), "germinate", AFTER) == []


def test_skipping_a_claimed_page_preserves_every_pending_trigger(store):
    """An expired deadline, a manual decision and a held batch fill a page of three.
    Skipping that page exposes independent work while preserving all three triggers across restart.
    """
    _plan(store, deadline=DUE)
    store.write_entry("decision", "Check the next comparison.", "sam")
    prior = store.write_entry("finding", "Wait for review.", "jay", metadata={"pending_review": True})
    _commit(store, _material(prior), [prior])
    other = store.write_entry("observation", "Independent result.", "sam")
    ready = _commit(store, _material(other), [other])
    first = pending(store, "germinate", AFTER, limit=3)
    assert [wake.kind for wake in first] == ["due", "change", "batch"]

    independent, = pending(store, "germinate", AFTER, limit=3, skip=[wake.key for wake in first])
    assert independent.details["result_id"] == ready
    acknowledge(store, "germinate", independent, outcome="considered")

    assert pending(_restart(store), "germinate", AFTER) == first

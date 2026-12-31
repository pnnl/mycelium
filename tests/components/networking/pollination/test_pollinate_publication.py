"""Test contract: Pollinate reveals a whole authorized organization batch exactly once.

How: Interrupt real store publication, rebuild the index and compare shared readers and a fresh worker.
Out of scope: Model judgment and live provider or federation traffic. The completion is scripted.
"""

from types import SimpleNamespace

import pytest

from opal.distributed.federation_release_sources import source_edition
from opal.distributed.relay_protocol import InvalidFeed
from opal.distributed.release_basis import observe_provider_request
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.mycelium_model import build_model_view
from opal.knowledge.planning import digest, source_pins
from opal.knowledge.thread_memory import read_thread_members
from opal.networking import planning_context, pollinate_publication
from opal.networking.planning_wake import pending
from opal.networking.pollinate import _candidate_entries_since
from opal.networking.pollinate_batch import load_batch_state
from opal.networking.pollinate_batch_runtime import dispatch_batch_task
from opal.optimization.browser_reader import BrowserReader
from tests.components.networking.pollination.test_pollinate_synthesis import _change, _edit, _start, workspace


pytestmark = pytest.mark.gate


def _dispatch(store, ids, answer, *, claim=lambda: None, objectives=()):
    def complete(prompt, schema, stage):
        assert stage == "thread_batch_synthesis"
        assert not store.locked()._is_owned()
        return answer(prompt) if callable(answer) else answer

    return dispatch_batch_task(
        store=store, workspace_root=store.store_path.parent, workspace_id="site",
        project_description="Compare timings", objectives=list(objectives), candidate_ids=ids,
        scan_cursor=None, complete=complete, planning_claim=claim,
    )


def _row(key, name="timing", **extra):
    return dict(new_thread_key=name, synthesis=f"Observed {name} difference.", update_summary=f"Compare {name}.",
                change_type="new_connection", objective_ids=[], material_evidence_ids=[key], **extra)


def _restart(store):
    store._index.path.unlink(missing_ok=True)
    return KnowledgeStore(store.store_path)


def _readers(store, viewer="two"):
    root = store.store_path.parent
    ctx = SimpleNamespace(workspace_id="site", store=store, root=root,
                          project_config=SimpleNamespace(users={"two": {}, "one": {}}, project_objectives=[]))
    view = build_model_view(store, ctx.project_config, viewer)
    overview = BrowserReader(ctx, viewer).overview()
    old = load_batch_state(root, store)
    model = {t["thread_id"]: t["entry_id"] for t in view.threads}
    browser = {t["id"]: t["current_record_id"] for t in overview["topics"]}
    legacy = {thread.thread_id: store.publication_entry_id("thread-version:" + thread.version, "thread")
              for thread in old["threads"]}
    assert model == browser == legacy
    intake = [entry.entry_id for entry in _candidate_entries_since(store, None)[0]]
    wakes = [item.details["result_id"] for item in pending(store, "germinate", "2026-12-01T00:00:00Z")
             if item.kind == "batch"]
    return model, intake, wakes


def _interrupt(monkeypatch, after):
    if after in {"preparation", "commit"}:
        name = "_save_preparation" if after == "preparation" else "_bind_questions"
        original = getattr(pollinate_publication, name)

        def stop(*args):
            original(*args)
            raise InterruptedError(after)

        monkeypatch.setattr(pollinate_publication, name, stop)
        return
    publish = KnowledgeStore.publish

    def interrupt(self, operation, outputs, **kwargs):
        keys = publish(self, operation, outputs, **kwargs)
        if outputs[0]["output_id"] == after:
            raise InterruptedError(after)
        return keys

    monkeypatch.setattr(KnowledgeStore, "publish", interrupt)


@pytest.mark.parametrize("after", ["preparation", "thread", "membership", "result", "commit"])
def test_restart_reuses_one_answer_across_each_publication_boundary(tmp_path, monkeypatch, after):
    """Only the final commit reveals two versions and three memberships. Replay needs no second generation."""
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    first = store.write_entry("finding", "Timing varied.", "one")
    second = store.write_entry("finding", "Cost varied.", "two")
    ids = [first, second]
    original = store.store_path.read_bytes()
    answer = dict(changes=[_row(first), _row(second, "cost")],
                  inputs=[dict(entry_id=first, new_thread_key="cost")])
    before = _readers(store)
    assert before == ({}, ids, [])

    with monkeypatch.context() as patch:
        _interrupt(patch, after)
        with pytest.raises(InterruptedError, match=after):
            _dispatch(store, ids, answer)

    rebuilt = _restart(store)
    if after != "commit":
        assert rebuilt.store_path.read_bytes() == original
        assert _readers(rebuilt) == before
    else:
        assert len(_readers(rebuilt)[0]) == 2
    preparation, = (tmp_path / "pollinate-preparations").glob("*.json")
    assert preparation.stat().st_mode & 0o077 == 0
    report = _dispatch(rebuilt, ids, lambda _: pytest.fail("Repeated generation"))
    manifest = rebuilt.get_entry(report["organization_entry_id"])
    threads = rebuilt.read_entries(entry_type="thread")
    assert all(t.metadata["pollinate_result_id"] == manifest.entry_id for t in threads)
    assert manifest.metadata["published_thread_ids"] == [t.entry_id for t in threads]
    assert manifest.metadata["processed_entry_ids"] == ids and manifest.metadata["planning_version"] == 1
    assert [t.derived_from for t in threads] == [[first], [second]]
    timing, cost = [thread.metadata["thread_id"] for thread in threads]
    membership = rebuilt.get_entry(manifest.metadata["membership_entry_id"])
    assert membership.metadata["membership_changes"] == [
        dict(thread_id=timing, entry_id=first, kind="material"),
        dict(thread_id=cost, entry_id=second, kind="material"),
        dict(thread_id=cost, entry_id=first, kind="observed"),
    ]
    assert [e.entry_id for e in read_thread_members(rebuilt, cost, viewer="two")["entries"]] == [second, first]
    expected = {timing: threads[0].entry_id, cost: threads[1].entry_id}
    assert _readers(rebuilt) == (expected, [], [manifest.entry_id])
    committed = rebuilt.store_path.read_bytes()
    preparation.unlink()
    assert _dispatch(_restart(rebuilt), ids, lambda _: pytest.fail("Repeated generation")) == report
    assert rebuilt.store_path.read_bytes() == committed


@pytest.mark.parametrize("when", ["before_save", "before_commit"])
def test_lost_claim_cannot_save_or_commit(tmp_path, monkeypatch, when):
    """A replacement owner fences a running model at return and after a staged membership write."""
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    key = store.write_entry("finding", "Timing varied.", "one")
    valid = True
    original = pollinate_publication.publish_memberships

    def check():
        assert store.locked()._is_owned()
        if not valid:
            raise planning_context.LostClaim()

    def answer(_):
        nonlocal valid
        valid = when != "before_save"
        return dict(changes=[_row(key)], inputs=[])

    def replace_owner(*args, **kwargs):
        nonlocal valid
        valid = False
        return original(*args, **kwargs)

    monkeypatch.setattr(pollinate_publication, "publish_memberships", replace_owner)
    with pytest.raises(planning_context.LostClaim):
        _dispatch(store, [key], answer, claim=check)
    preparations = list((tmp_path / "pollinate-preparations").glob("*.json"))
    assert bool(preparations) == (when == "before_commit")
    assert _readers(_restart(store)) == ({}, [key], [])


@pytest.mark.parametrize("change", ["pending_review", "revoked", "limits"])
def test_inherited_change_fences_synthesis_before_preparation(tmp_path, change):
    """An ancestor's new review hold, withdrawn access or scientific limitation prevents a stale completion."""
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    ancestor = store.write_entry("dataset", "Shared observations.", "two")
    key = store.write_entry("finding", "Timing varied.", "one", derived_from=[ancestor])

    def amend(_):
        store.update_entry_metadata(ancestor, change, True if change != "limits" else "One run.")
        return dict(changes=[_row(key)], inputs=[])

    with pytest.raises(ValueError, match="changed|unavailable"):
        _dispatch(store, [key], amend)
    assert not list((tmp_path / "pollinate-preparations").glob("*.json"))
    assert store.count() == 2 and not store.read_entries(entry_type="thread")


@pytest.mark.parametrize("field", ["supersedes", "authored_sources", "thread_state", "membership_changes"])
def test_replay_rejects_replaced_producer_payload(tmp_path, field):
    """Even with unchanged version and summary, a changed provenance, state or membership field conflicts."""
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    key = store.write_entry("finding", "Timing varied.", "one")
    report = _dispatch(store, [key], dict(changes=[_row(key)], inputs=[]))
    manifest = store.get_entry(report["organization_entry_id"])
    target = manifest.metadata["published_thread_ids"][0]
    if field == "membership_changes":
        target = manifest.metadata["membership_entry_id"]
    record = store.get_entry(target)
    altered = dict(record.metadata[field], open_question="A different question?") if field == "thread_state" else []
    if field == "supersedes":
        altered = ["unrelated"]
    if field == "authored_sources":
        altered = [dict(id="unrelated", author="other")]
    store.update_entry_metadata(target, field, altered)

    with pytest.raises(ValueError, match="changed payload"):
        _dispatch(store, [key], lambda _: pytest.fail("Repeated generation"))


def test_mixed_signed_batch_keeps_exact_previous_publication_and_author(workspace):
    """A signed revision retains its exact parent and review basis while another change keeps its own wording."""
    store = workspace.store
    original = store.write_entry("hypothesis", "All runs are comparable.", "one")
    basis = store.write_entry("observation", "Calibration changed.", "two")
    prior, = _start(workspace, original)
    parent = store.get_publication("thread-version:" + prior.version, "thread")
    edit, command = _edit(workspace, original, basis)
    other = store.write_entry("finding", "Timing varied.", "two")
    ids = [edit, other]
    revision = _change(edit, thread=prior.thread_id, supersedes=[prior.version])
    independent = _change(other, handle="timing", text="Timing may have varied.")
    answer = dict(inputs=[], changes=[revision, independent])
    objectives = [dict(id="goal", outcome="Timing")]

    report = _dispatch(store, ids, answer, objectives=objectives)
    resumed = _dispatch(_restart(store), ids, lambda _: pytest.fail("Repeated generation"), objectives=objectives)

    manifest = store.get_entry(report["organization_entry_id"])
    assert manifest.metadata["publication_operation"].startswith("pollinate-authored-v4:")
    updated, separate = [store.get_entry(key) for key in manifest.metadata["published_thread_ids"]]
    source, = updated.metadata["authored_sources"]
    assert (source["id"], source["wording"], source["author"]) == (edit, command["text"], "one")
    assert source["target_version"] == command["record_token"]
    assert updated.metadata["supersedes"] == [prior.version] and updated.metadata["pending_review"]
    assert edit in updated.metadata["inherited_pending_ids"] and parent.entry_id in updated.derived_from
    assert separate.content == independent["synthesis"] and separate.derived_from == [other]
    assert not separate.metadata["authored_sources"] and resumed == report


def _question_workspace(tmp_path):
    policy = dict(federation_feed={}, model="test-model", inputs=[])
    config = SimpleNamespace(project_description="Compare timings", project_objectives=[],
                             users={"one": {}, "two": {}}, raw=dict(release_destinations={"partner": policy}))
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl", browser_config=lambda: config)
    ctx = SimpleNamespace(store=store, root=tmp_path, workspace_id="site", project_config=config)
    return ctx, policy


def _observed_question(change):
    def complete(prompt):
        observe_provider_request(dict(model="test-model", system="", messages=[dict(role="user", content=prompt)]))
        return dict(inputs=[], changes=[change])
    return complete


def test_only_captured_wording_can_use_question_export_authority(tmp_path):
    """A permitted new question is exportable. Its successor cannot use the earlier proof even on the same thread."""
    ctx, policy = _question_workspace(tmp_path)
    store = ctx.store
    first = store.write_entry("finding", "Timing varied.", "one")
    policy["inputs"] = [
        ("record", first, digest(store.get_entry(first).to_dict())),
        ("configuration", "question_context", digest(["Compare timings", []])),
    ]
    question = "Did timing vary?"
    _dispatch(store, [first], _observed_question(_row(first, open_question=question)))
    old, = store.read_entries(entry_type="thread")
    page, _ = source_edition(ctx, old, "partner", policy, "one")
    assert page["text"] == question
    next_input = store.write_entry("finding", "The timing report needs revision.", "two", derived_from=[first])
    change = _row(next_input, open_question="Did timing vary by location?")
    del change["new_thread_key"]
    change["thread_id"] = old.metadata["thread_id"]

    _dispatch(store, [next_input], _observed_question(change))

    _, new = store.read_entries(entry_type="thread")
    assert new.metadata["thread_state"]["open_question"] == change["open_question"]
    with pytest.raises(InvalidFeed, match="superseded_question"):
        source_edition(ctx, old, "partner", policy, "one")
    with pytest.raises(InvalidFeed, match="missing_question_capture"):
        source_edition(ctx, new, "partner", policy, "one")


def test_continuation_is_pinned_without_exporting_a_simple_question(tmp_path):
    """A supplemental observation reaches the lineage even when uncited, without entering intake receipts or proof."""
    ctx, _ = _question_workspace(tmp_path)
    store = ctx.store
    key = store.write_entry("finding", "Timing varied.", "one")
    extra = store.write_entry("observation", "An earlier report.", "two")
    pins = source_pins(store, [extra])
    token = planning_context._context.set(dict(id=extra, version=pins[extra], text="An earlier report.", author="two"))
    try:
        report = _dispatch(store, [key], _observed_question(_row(key, open_question="Did timing vary?")))
    finally:
        planning_context._context.reset(token)
    manifest = store.get_entry(report["organization_entry_id"])
    thread, = store.read_entries(entry_type="thread")

    assert manifest.metadata["source_versions"][extra] == pins[extra]
    assert manifest.metadata["processed_entry_ids"] == [key] and extra in thread.derived_from
    assert "question_capture" not in manifest.metadata
    store.update_entry_metadata(extra, "revoked", True)
    for viewer in ("one", "two"):
        assert store.get_visible_entry(thread.entry_id, viewer) is None
        assert not _readers(store, viewer)[0]


@pytest.mark.parametrize("field", ["supersedes", "authored_sources", "thread_state", "membership_changes"])
def test_mutated_batch_cannot_reenter_consumers_or_readers(tmp_path, field):
    """Reject a changed producer field on restart, including membership even when the thread is unchanged."""
    from opal.networking.planning_wake import acknowledge

    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    key = store.write_entry("finding", "Timing varied.", "one")
    report = _dispatch(store, [key], dict(changes=[_row(key)], inputs=[]))
    manifest = store.get_entry(report["organization_entry_id"])
    thread, = store.read_entries(entry_type="thread")
    wake, = pending(store, "germinate", "2026-12-01T00:00:00Z")
    changes = dict(supersedes=["invented"], authored_sources=[dict(id=key, author="other")],
                   thread_state=dict(thread.metadata["thread_state"], open_question="Different question?"),
                   membership_changes=[])
    target = manifest.metadata["membership_entry_id"] if field == "membership_changes" else thread.entry_id
    store.update_entry_metadata(target, field, changes[field])

    store = _restart(store)

    for consumer in ("germinate", "model", "signal"):
        assert pending(store, consumer, "2026-12-01T00:00:00Z") == []
    assert _readers(store) == ({}, [], [])
    assert read_thread_members(store, thread.metadata["thread_id"], viewer="two")["entries"] == []
    with pytest.raises(ValueError, match="changed"):
        acknowledge(store, "germinate", wake, outcome="checked")


@pytest.mark.parametrize("priority", ["supplement", "citation"])
def test_exact_target_can_replace_an_older_thread_outside_the_initial_window(workspace, priority):
    """Thirteen owners overflow the twelve shown. A retrieved or explicitly cited oldest version gets first place."""
    import json

    store = workspace.store
    earlier = store.write_entry("finding", "Cost varied.", "one")
    _start(workspace, earlier, 13)
    oldest = store.read_entries(entry_type="thread")[0]
    owner = oldest.metadata["thread_id"]
    citations = [earlier]
    extra = {}
    if priority == "supplement":
        extra = dict(id=oldest.entry_id, text=oldest.content, author=oldest.source_user,
                     version=source_pins(store, [oldest.entry_id])[oldest.entry_id])
    else:
        citations.append(oldest.entry_id)
    key = store.write_entry("observation", "Timing varied.", "two", derived_from=citations)

    def update(prompt):
        threads = json.loads(prompt.split("\n", 1)[1])["data"]["selected_threads"]
        assert len(threads) == 12 and threads[0]["thread_id"] == owner
        change = _row(key)
        del change["new_thread_key"]
        return dict(changes=[dict(change, thread_id=owner)], inputs=[])

    token = planning_context._context.set(extra)
    try:
        report = _dispatch(store, [key], update)
    finally:
        planning_context._context.reset(token)
    manifest = store.get_entry(report["organization_entry_id"])
    version, = manifest.metadata["published_thread_ids"]
    updated = store.get_entry(version)
    assert updated.metadata["thread_id"] == owner and updated.derived_from == [key, oldest.entry_id]


def test_explicitly_empty_supersession_survives_replay_separately_from_omission(tmp_path):
    """An absent answer is ambiguous. An empty list expressly leaves prior guidance intact."""
    import json
    from opal.networking.pollinate_batch_runtime import _result_from_payload

    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl")
    key = store.write_entry("finding", "Timing varied.", "one")
    changes = [_row(key), _row(key, "cost", supersedes=[])]
    report = _dispatch(store, [key], dict(changes=changes, inputs=[]))
    manifest = store.get_entry(report["organization_entry_id"])
    result = _result_from_payload(json.loads(manifest.content)["result"])

    omitted, explicit = result.material_updates
    assert omitted.supersedes is None and explicit.supersedes == ()
    first, second = store.read_entries(entry_type="thread")
    assert "supersedes" not in first.metadata and second.metadata["supersedes"] == []

"""Test contract: a session review and its exposure receipt share the same visible sources.

How: publish competing progress editions, narrow their lineage and compare the actual
direction and its canonical receipt for each speaker before and after an index rebuild.
Out of scope: model judgment, carrying work and authorizing external release.
"""

import json
import shutil

import pytest

from opal.distributed.session_release_basis import direction_receipt
from opal.knowledge.browser_basis import canonical, sha256
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.mycelium_model import build_model_view
from opal.networking.session_direction import direction
from opal.networking.pollinate_batch import ObjectiveProgress, publish_thread_updates
from tests.components.intent_extraction.test_review_direction import _thread

pytestmark = pytest.mark.gate

OBJECTIVES = [{"id": "yield", "outcome": "Check the reported result."}]


def _read(store, viewer, *, references=(), objectives=OBJECTIVES):
    receipts = []

    def capture(block, *selection):
        receipts.append(direction_receipt(store, viewer, block, *selection))

    block = direction(store, objectives=objectives, user_id=viewer,
                      referenced_entry_ids=references, capture=capture)
    receipt, = receipts
    assert receipt["bytes_sha256"] == sha256(canonical(block))
    return block, receipt


def _editions(store, receipt, expected_ids):
    actual = {r["id"]: r["version"] for r in receipt["sources"] if "kind" not in r}
    expected = {key: sha256(canonical(store.get_entry(key).to_dict())) for key in expected_ids}
    assert not receipt["unknown"] and actual == expected


def _publish(store, number, evidence, gap, *, question="", priority=1, progress_evidence=None):
    update, state = _thread(number, priority=priority, evidence_ids=(evidence,), open_question=question)
    progress = ObjectiveProgress("yield", "open", "Report", (gap,), (progress_evidence or evidence,))
    key, = publish_thread_updates(store, (update,), (state,), (progress,))
    return key


def _narrow(store, key):
    source = store.get_entry(key)
    source.share_scope = "private"
    with store.locked():
        store._replace_entry(source)


def _rebuild(store, root):
    cold = root / "rebuilt.jsonl"
    shutil.copyfile(store.store_path, cold)
    return KnowledgeStore(cold)


def test_progress_uses_the_speakers_exact_closed_thread_and_evidence(tmp_path):
    """A closed thread contributes only progress. Each speaker must pin their own latest visible edition."""
    store = KnowledgeStore(tmp_path / "original.jsonl")
    public = store.write_entry("finding", "Shared measurement.", "bea")
    first = _publish(store, 1, public, "Shared gap")
    limited = store.write_entry("finding", "Restricted measurement.", "ana")
    second = _publish(store, 2, limited, "Restricted gap")
    _narrow(store, limited)

    for reader in (store, _rebuild(store, tmp_path)):
        for person, gap, inputs in (("bea", "Shared gap", [first, public]),
                                    ("ana", "Restricted gap", [second, limited])):
            block, receipt = _read(reader, person)
            assert not block["open_threads"]
            assert block["objectives"][0]["unresolved_gaps"] == [gap]
            _editions(reader, receipt, inputs)
    store.update_entry_metadata(limited, "revoked", True)
    assert _read(store, "ana") == _read(store, "bea")


def _investigation(store, label, needs, *, private=False):
    scope = dict(consumer="ana", description=label, required_data=needs)
    task = dict(output_id="task", entry_type="background_task", metadata={"thread_id": "thread-01"},
                content=json.dumps(dict(pending_investigation=True, scope=scope)))
    scope = "private" if private else "workspace"
    key, = store.publish("job:" + label, [task], source_user="system", share_scope=scope)
    return key


def test_investigation_capture_tracks_private_consumer_and_only_retained_job_inputs(tmp_path):
    """Only four recent jobs fit per thread. A private job needs its consumer and its still-authorized input."""
    store = KnowledgeStore(tmp_path / "store.jsonl")
    evidence = store.write_entry("finding", "Shared measurement.", "bea")
    thread = _publish(store, 1, evidence, "A gap", question="Verify?")
    required = store.write_entry("finding", "Required record.", "ana")
    shared = [_investigation(store, str(i), []) for i in range(5)]
    private = _investigation(store, "Restricted", [required], private=True)

    owner, captured = _read(store, "ana", objectives=[])
    colleague, other = _read(store, "bea", objectives=[])
    assert [j["what"] for j in owner["open_threads"][0]["in_flight"]] == ["2", "3", "4", "Restricted"]
    assert [j["what"] for j in colleague["open_threads"][0]["in_flight"]] == ["1", "2", "3", "4"]
    _editions(store, captured, [thread, *shared[-3:], private, required])
    assert next(r["scope"] for r in captured["sources"] if r["id"] == private) == "private"
    _editions(store, other, [thread, *shared[-4:]])
    store.update_entry_metadata(required, "revoked", True)
    assert _read(store, "ana", objectives=[]) == (colleague, other)


def test_revocation_hides_open_history_notes_and_work_even_when_the_task_is_shared(tmp_path):
    """A lost parent must remove a derived note, a thread and a shared job that were all shown before, while
    independent work stays visible."""
    store = KnowledgeStore(tmp_path / "store.jsonl")
    common = store.write_entry("finding", "Shared evidence.", "bea")
    visible = _publish(store, 1, common, "Shared gap", question="Public?")
    control = _read(store, "bea")
    source = store.write_entry("finding", "Restricted evidence.", "ana")
    hidden = store.write_entry("finding", "Restricted conclusion.", "ana", derived_from=[source])
    derived = _publish(store, 2, hidden, "Restricted gap", question="Restricted?")
    _investigation(store, "Restricted", [hidden])
    store.write_entry("observation", "Restricted note.", "bea", derived_from=[hidden],
                      metadata={"tag": "note", "capture": "explicit"})
    before, _ = _read(store, "bea")
    jobs = {thread["thread_id"]: [job["what"] for job in thread["in_flight"]] for thread in before["open_threads"]}
    assert jobs == {"thread-01": ["Restricted"], "thread-02": []}
    assert before["notes"] == ["Restricted note."]
    assert {row["entry_id"] for row in build_model_view(store, None, "bea").threads} == {visible, derived}

    store.update_entry_metadata(source, "revoked", True)
    for reader in (store, _rebuild(store, tmp_path)):
        assert _read(reader, "bea", references=[hidden]) == control
        model = build_model_view(reader, None, "bea")
        assert [row["entry_id"] for row in model.threads] == [visible]


def test_hidden_membership_cannot_promote_a_low_priority_thread(tmp_path):
    """A membership whose authoring source became restricted cannot influence the eight retained threads."""
    store = KnowledgeStore(tmp_path / "store.jsonl")
    common = store.write_entry("finding", "Shared evidence.", "bea")
    for number in range(1, 10):
        _publish(store, number, common, "Gap", question="Verify?", priority=1 / number)
    ref = store.write_entry("finding", "Referenced evidence.", "bea")
    hidden = store.write_entry("finding", "Membership basis.", "ana")
    membership = dict(thread_id="thread-09", entry_id=ref, kind="material")
    store.write_entry("relationship", "Basis of membership.", "system", derived_from=[hidden],
                      metadata={"membership_changes": [membership]})
    _narrow(store, hidden)

    shown, _ = _read(store, "ana", references=[ref])
    assert shown["open_threads"][0]["thread_id"] == "thread-09"
    assert _read(store, "bea", references=[ref]) == _read(store, "bea")


@pytest.mark.parametrize("independent", [False, True])
def test_only_visible_material_upgrades_promote_an_observed_reference(tmp_path, independent):
    """An earlier observation grants no promotion. An independent public upgrade supplies its own proof."""
    store = KnowledgeStore(tmp_path / "original.jsonl")
    shared = store.write_entry("finding", "Shared evidence.", "bea")
    for number in range(1, 10):
        _publish(store, number, shared, "Gap", question="Verify?", priority=1 / number)
    ref = store.write_entry("finding", "Referenced evidence.", "bea")
    basis = store.write_entry("finding", "Restricted membership basis.", "ana")
    link = dict(thread_id="thread-09", entry_id=ref, kind="material")
    observed = store.write_entry("relationship", "Observed.", "system",
                                 metadata={"membership_changes": [dict(link, kind="observed")]})
    hidden = store.write_entry("relationship", "First upgrade.", "system", derived_from=[basis],
                               metadata={"membership_changes": [link]})
    _narrow(store, basis)
    if independent:
        public = store.write_entry("relationship", "Independent upgrade.", "system",
                                   metadata={"membership_changes": [link]})

    for reader in (store, _rebuild(store, tmp_path)):
        block, receipt = _read(reader, "bea", references=[ref])
        ids = {row["id"] for row in receipt["sources"]}
        assert not ids.intersection({hidden, observed, basis})
        if independent:
            assert block["open_threads"][0]["thread_id"] == "thread-09"
            assert {public, ref}.issubset(ids)
        else:
            assert (block, receipt) == _read(reader, "bea")
            owner, own = _read(reader, "ana", references=[ref])
            assert owner["open_threads"][0]["thread_id"] == "thread-09"
            assert hidden in {row["id"] for row in own["sources"]}


@pytest.mark.parametrize(("held", "expected"), [
    ("parent", (True, True, True)),
    ("evidence", (True, True, True)),
    ("thread", (True, True, False)),
    ("progress", (True, False, False)),
    ("job", (False, False, True)),
    ("job_input", (False, False, True)),
])
def test_review_warnings_follow_only_the_affected_session_rows(tmp_path, held, expected):
    """An inherited or direct hold marks exactly the dependent objective, thread and job, in that order."""
    store = KnowledgeStore(tmp_path / "original.jsonl")
    parent = store.write_entry("finding", "Initial measurement.", "ana")
    evidence = store.write_entry("finding", "Comparison.", "bea", derived_from=[parent])
    progress = store.write_entry("finding", "Progress support.", "ana")
    thread = _publish(store, 1, evidence, "Gap", question="Unreviewed?", progress_evidence=progress)
    job_input = store.write_entry("finding", "Job input.", "ana")
    job = _investigation(store, "Check the comparison.", [job_input, evidence])
    sources = dict(parent=parent, evidence=evidence, thread=thread, progress=progress, job=job, job_input=job_input)
    store.update_entry_metadata(sources[held], "pending_review", True)

    for reader in (store, _rebuild(store, tmp_path)):
        block, receipt = _read(reader, "bea")
        goal, = block["objectives"]
        shown, = block["open_threads"]
        work, = shown["in_flight"]
        assert tuple(item.get("pending_review", False) for item in (goal, shown, work)) == expected
        assert not receipt["unknown"]


def test_revised_premise_qualifies_dependent_direction_and_work(tmp_path):
    """A changed source warns on work relying on its prior edition, leaving independent jobs untouched."""
    store = KnowledgeStore(tmp_path / "original.jsonl")
    evidence = store.write_entry("finding", "Initial measurement.", "ana")
    _publish(store, 1, evidence, "Gap", question="Compare?")
    _investigation(store, "Recheck.", [evidence])
    _investigation(store, "Independent.", [])
    store.update_entry_metadata(evidence, "effective_text", "Corrected measurement.")

    for reader in (store, _rebuild(store, tmp_path)):
        block, _ = _read(reader, "bea")
        goal, = block["objectives"]
        shown, = block["open_threads"]
        dependent, other = shown["in_flight"]
        assert [item.get("basis_changed", False) for item in (goal, shown, dependent, other)] == [
            True, True, True, False]


def test_progress_pins_all_its_evidence_and_drops_an_unavailable_basis(tmp_path):
    """A separate progress citation must be captured and a revoked citation must remove the unsupported gap."""
    store = KnowledgeStore(tmp_path / "store.jsonl")
    material = store.write_entry("finding", "Shared measurement.", "bea")
    support = store.write_entry("finding", "Progress observation.", "ana")
    thread = _publish(store, 1, material, "Check comparison", progress_evidence=support)

    block, receipt = _read(store, "bea")
    assert block["objectives"][0]["unresolved_gaps"] == ["Check comparison"]
    _editions(store, receipt, [thread, support])
    store.update_entry_metadata(support, "revoked", True)
    block, receipt = _read(store, "bea")
    assert block["objectives"][0]["status"] is None and not block["objectives"][0]["unresolved_gaps"]
    _editions(store, receipt, [])


def _record_review(**kwargs):
    """Exercise the pre-dispatch observer locally without claiming provider evidence."""
    from opal.distributed.release_basis import observe_provider_request

    request = dict(model="test-only", system=kwargs["sys_prompt"],
                   messages=[dict(role="user", content=kwargs["task_prompt"])])
    observe_provider_request(request)
    return dict(new_statements=[], resolutions=[], merges=[], implicit_intents=[],
                task_scopes=[], cross_user_links=[], no_new_work=True)


def _reviewed_direction(manager, root, viewer):
    manager.start_session(viewer)
    manager.record_user_turn(viewer, "Check the status of the measurement.")
    manager.end_session(viewer)
    manager.wait_for_reviews(raise_errors=True)
    folder = root / "sessions" / viewer / ".review-exposure"
    path, = folder.glob("*.json")
    request, = folder.glob("*.bin")
    state = json.loads(path.read_bytes())
    assert state["request_sha256"] == sha256(request.read_bytes())
    assert state["complete"] and state["provider_bound"]
    return state, json.loads(request.read_bytes())["messages"][0]["content"]


@pytest.mark.parametrize("reference", ["measurements", "restricted.csv"])
def test_session_close_honors_a_private_dataset_named_by_its_id_or_its_file(tmp_path, monkeypatch, reference):
    """A configured private input restricts the prepared task text and its captured release scope.

    Both a dataset ID and its configured file identify the same input. A local observer exercises
    request assembly and the persisted receipt without contacting a model.
    """
    from opal.project_config import ProjectConfig
    from opal.session_integration import SessionManager

    dataset = dict(file="restricted.csv", share_scope="private", source_user="ana")
    config = dict(project=dict(name="Measurement check", objectives=OBJECTIVES),
                  users={"ana": {}, "bea": {}}, datasets=dict(measurements=dataset),
                  pollinate=dict(enabled=True), germinate=dict(enabled=True),
                  release_destinations={"local": dict(actors=["ana", "bea"])})
    (tmp_path / "project.yaml").write_text(json.dumps(config))
    settings = ProjectConfig(str(tmp_path))
    store = KnowledgeStore(tmp_path / "store.jsonl", browser_config=settings.reload)
    manager = SessionManager(store, {}, [], tmp_path / "sessions", settings, workspace_root=tmp_path)
    evidence = store.write_entry("finding", "Shared measurement.", "bea")
    thread = _publish(store, 1, evidence, "Shared gap", question="Verify?")
    task = _investigation(store, "Protected comparison", [reference])
    monkeypatch.setattr("opal.intent_review.llm_call", _record_review)

    peer, peer_prompt = _reviewed_direction(manager, tmp_path, "bea")
    owner, owner_prompt = _reviewed_direction(manager, tmp_path, "ana")

    assert "Protected comparison" not in peer_prompt and "Protected comparison" in owner_prompt
    assert not peer["private"] and owner["private"]
    assert {row[1] for row in peer["items"] if row[0] == "record"} == {thread, evidence}
    assert {row[1] for row in owner["items"] if row[0] == "record"} == {thread, evidence, task}

"""Test contract: optional Signal messages use frozen, current, scoped decisions.

How: run the worker boundary over isolated publications, inboxes, receipts and a controlled clock.
Out of scope: live model judgment, provider costs and mandatory work.
"""

from contextlib import contextmanager
from datetime import timedelta
import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import source_pins
from opal.knowledge.planning_preferences import Preferences
from opal.networking import planning_delivery, planning_effects, planning_signal, planning_signal_view, pollinate
from opal.networking.inbox import InboxStore
from opal.networking.planning_runtime import release_inherited_reviews
from opal.networking.planning_wake import pending
from opal.networking.signal_stage import current_items
from tests.components.networking.pollination.test_planning_worker import _Workspace
from tests.components.networking.pollination.test_pollinate_publication import _dispatch, _row


pytestmark = pytest.mark.gate
_EMPTY = dict(deliveries=[], escalations=[])


@pytest.fixture
def site(tmp_path, monkeypatch):
    ctx = _Workspace(tmp_path)
    ctx.workspace_id = "site"
    ctx.sessions_dir = tmp_path / "sessions"
    ctx.inbox = InboxStore(tmp_path)
    ctx.config.users = {"pat": {"role": "Coordinator"}, "lee": {"role": "Owner"}}
    ctx.options = ctx.config.raw["planning"] = dict(mode="active", signal=True, authorizers=["lee"],
                                                    contacts={"pat": ["update"]})
    ctx.calls = []
    ctx.answer = lambda data: _EMPTY

    def complete(prompt, **kwargs):
        assert not ctx.store.locked()._is_owned()
        instruction, body = prompt.split("\n", 1)
        request = json.loads(body)
        ctx.calls.append((instruction, request, kwargs))
        return ctx.answer(request["data"])

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    return ctx


def _run(site):
    return planning_signal.route(site.worker(), site, site.config, site.options)


def _restart(site):
    site.store._index.connection.close()
    site.store._index.path.unlink()
    site.store = KnowledgeStore(site.root / "knowledge_store.jsonl")


def _pending(site):
    return pending(site.store, "signal", site.time.isoformat())


def _publish(site, topic="timing", **fields):
    source = site.store.write_entry("finding", "Observed " + topic, "lee", **fields)
    _dispatch(site.store, [source], dict(inputs=[], changes=[_row(source, topic)]))
    thread = site.store.read_entries(entry_type="thread")[-1]
    return source, thread.entry_id


def _update(data, recipient="pat", sources=None):
    changes = list(data["changes"])
    return dict(recipient=recipient, changes=changes, sources=sources or changes, message="A window changed.")


def _display(site, actor="pat"):
    with site.store.locked():
        items = site.inbox.unread(actor, limit=None)
        return list(current_items(site.store, site.inbox, actor, items, workspace_id=site.workspace_id,
                                  config=site.config, now=site.time.isoformat()))


def _surfaced(site, actor):
    folder = site.sessions_dir / actor
    folder.mkdir(parents=True, exist_ok=True)
    ids = [item.delivery_id for item in site.inbox.prepared_items(actor)]
    event = dict(event="turn", role="assistant", surfaced_delivery_ids=ids)
    (folder / "actual.jsonl").write_text(json.dumps(event) + "\n")


@pytest.mark.parametrize("withdrawn", [0, 1])
def test_familiar_cross_thread_implication_is_supported_once(site, withdrawn):
    """Two earlier notices were shown independently. One new change can connect them once.
    Revocation of either earlier premise (first or second) hides the combined notice.
    """
    familiar = []
    for topic in ("timing", "records"):
        source, thread = _publish(site, topic)
        familiar.append(source)
        site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data, sources=[source])])
        assert _run(site)["inbox_rows"] == 1
    _surfaced(site, "pat")
    latest, trigger = _publish(site, "deadline")

    def connect(data):
        notice = _update(data, sources=familiar + [latest])
        rephrased = dict(notice, sources=list(reversed(notice["sources"])), message="A different wording.")
        return dict(_EMPTY, deliveries=[notice, rephrased])

    site.answer = connect
    result = _run(site)
    _, request, _ = site.calls[-1]
    item, = _display(site)
    site.store.update_entry_metadata(familiar[withdrawn], "revoked", True)
    _restart(site)

    assert result == dict(status="completed", inbox_rows=1)
    assert set(familiar) <= set(request["data"]["previously_shown"])
    assert {trigger, latest, *familiar} <= request["data"]["records"].keys()
    assert item.source_entry_id == trigger and item.purpose == "update"
    assert set(item.evidence_entry_ids) == {latest, *familiar}
    assert len(site.inbox.prepared_items("pat")) == 3 and not _display(site)


@pytest.mark.parametrize("withdrawn", ["earlier", "separate"])
def test_change_can_connect_earlier_material_across_threads(site, withdrawn):
    """A new version can cite old evidence and a separate thread without reusing the old synthesis.
    Withdrawing either earlier finding hides the combined message after rebuilding the index.
    """
    earlier, old_head = _publish(site, "confirmed timing", metadata={"qualification": "Tentative."})
    assert _run(site)["status"] == "completed"
    separate, other_head = _publish(site, "separate schedule")
    assert _run(site)["status"] == "completed"
    later = site.store.write_entry("finding", "Cutoff adjusted.", "lee", derived_from=[old_head])
    topic = site.store.get_entry(old_head).metadata["thread_id"]
    change = _row(later, "clarified", thread_id=topic)
    del change["new_thread_key"]
    _dispatch(site.store, [later], dict(inputs=[], changes=[change]))
    new_head = site.store.read_entries(entry_type="thread")[-1].entry_id
    _restart(site)
    evidence = [earlier, separate, later]
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data, sources=evidence)])

    result = _run(site)
    data = site.calls[-1][1]["data"]
    records = data["records"]
    assert set(evidence) <= records.keys()
    assert records[earlier]["qualification"] == "Tentative."
    assert set(data["changes"]) == {new_head}
    assert {key for key, item in records.items() if item["type"] == "thread"} == {new_head, other_head}
    item, = _display(site)
    site.store.update_entry_metadata(earlier if withdrawn == "earlier" else separate, "revoked", True)
    _restart(site)

    assert result == dict(status="completed", inbox_rows=1)
    assert item.source_entry_id == new_head and set(item.evidence_entry_ids) == set(evidence)
    assert not _display(site)


def test_scoped_context_and_independent_invalid_messages(site):
    """Only one of four messages has a supplied change, a permitted recipient and shown references.
    Neither an outsider's private note, a permitted contact's private note nor an unknown profile field
    may enter the call.
    """
    site.config.users["pat"]["secret"] = "hidden dossier"
    site.config.users["amy"] = {"role": "Analyst"}
    site.options["contacts"]["amy"] = ["update"]
    site.options["effort"] = {"signal": "medium"}
    notes = Preferences(site.store, "site", site.config.users)
    preference = notes.edit("pat", "request", subject="pat", topic="contact", text="Brief updates.", shared=True)
    hidden = notes.edit("lee", "private", subject="lee", topic="contact", text="Never include private notes.")
    personal = notes.edit("amy", "private", subject="amy", topic="contact", text="Away on Fridays.")
    source, thread = _publish(site, metadata={"qualification": "Preliminary only."})

    def responses(data):
        update = _update(data, sources=[source])
        return dict(_EMPTY, deliveries=[dict(update, recipient="lee"), dict(update, sources=[hidden]),
                                        dict(update, changes=[source]), update])

    site.answer = responses
    result = _run(site)
    instruction, request, args = site.calls[0]
    data = request["data"]
    item, = _display(site)
    notes.edit("pat", "withdraw", subject="pat", topic="contact", text=None, head=preference)

    assert result == dict(status="held", inbox_rows=1) and item.source_entry_id == thread
    assert not site.inbox.prepared_items("lee") and not _display(site)
    assert instruction == planning_signal_view._PROMPT
    assert args["reasoning_effort"] == "medium" and request["response_schema"] == args["schema"]
    assert data["recipients"] == {"amy": {"role": "Analyst"}, "pat": {"role": "Coordinator"}}
    assert data["records"][source]["qualification"] == "Preliminary only."
    assert [note["text"] for note in data["preferences"]] == ["Brief updates."]
    assert hidden not in str(data) and "Never include" not in str(data) and "hidden dossier" not in str(data)
    assert personal not in str(data) and "Away on Fridays" not in str(data)


def test_recover_only_unfinished_groups_after_roster_change(site, monkeypatch):
    """Groups of two permit a first silence, a later failure and a replacement contact.
    The surviving member alone receives an update. No new member enters the saved manifest.
    """
    monkeypatch.setattr(planning_signal_view, "MAX_ROUTING_USERS", 2)
    site.config.users.update(amy={}, ben={}, cam={})
    site.options["contacts"] = {who: ["update"] for who in ("amy", "ben", "cam", "pat")}
    _publish(site)

    def complete(data):
        if len(site.calls) == 1:
            return _EMPTY
        if len(site.calls) == 2:
            raise RuntimeError("Do not expose this provider detail")
        return dict(_EMPTY, deliveries=[_update(data)])

    site.answer = complete
    first, failed = _run(site), _run(site)
    wake, = _pending(site)
    operation = planning_signal._operation(site, wake)
    stored = site.store.get_publication(operation, "answer-0")
    assert stored.share_scope == "private" and not json.loads(stored.content)["requests"]
    del site.config.users["cam"]
    site.config.users["new"] = {}
    site.options["contacts"]["new"] = ["update"]
    _restart(site)
    recovered = _run(site)
    replay = _run(site)

    assert first["status"] == "pending" and failed["status"] == "failed"
    assert "provider detail" not in str(failed)
    assert recovered == dict(status="completed", inbox_rows=1) and replay["status"] == "idle"
    assert [list(body["data"]["recipients"]) for _, body, _ in site.calls] == [
        ["amy", "ben"], ["cam", "pat"], ["pat"]]
    assert not _pending(site) and len(_display(site)) == 1 and not _display(site, "new")


@pytest.mark.parametrize("boundary", ["answer", "enqueue", "outcome", "commit"])
def test_crash_after_durable_write_never_regenerates(site, monkeypatch, boundary):
    """After saving the answer, enqueuing, sealing the group or committing that seal, replay must leave exactly one
    original notice. The wake stays open until the seal commits, so only that last interruption leaves nothing to redo.
    """
    _, thread = _publish(site)
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data)])
    original = planning_signal._publish
    enqueue = InboxStore.enqueue
    commit = KnowledgeStore.atomic_publication

    def stop(ctx, store, claim, operation, output, body, **kwargs):
        original(ctx, store, claim, operation, output, body, **kwargs)
        if output == boundary + "-0":
            raise InterruptedError()

    def interrupt(inbox, item):
        enqueue(inbox, item)
        raise InterruptedError()

    @contextmanager
    def interrupt_after_commit(store):
        with commit(store) as staged:
            yield staged
        raise InterruptedError()

    with monkeypatch.context() as patch:
        patch.setattr(planning_signal, "_publish", stop)
        if boundary == "enqueue":
            patch.setattr(InboxStore, "enqueue", interrupt)
        if boundary == "commit":
            patch.setattr(KnowledgeStore, "atomic_publication", interrupt_after_commit)
        failed = _run(site)
    assert failed["status"] == "failed" and bool(_pending(site)) == (boundary != "commit")
    _restart(site)
    recovered = _run(site)
    replay = _run(site)
    notice, = _display(site)

    assert recovered["status"] == ("idle" if boundary == "commit" else "completed") and replay["status"] == "idle"
    assert len(site.calls) == len(site.inbox.prepared_items("pat")) == 1
    assert (notice.source_entry_id, notice.message) == (thread, "A window changed.")
    assert not _pending(site)


def _defer(change, source):
    return dict(defer=dict(target=change, reason="Check the archived record.", source=source))


@pytest.mark.parametrize("access", ["available", "denied", "revoked"])
def test_additional_context_never_turns_denial_or_lost_access_into_silence(site, access):
    """The changed finding refers to an archive by ID, so the first request can name it without showing it.
    Only a current shared archive resumes the decision. Private retrieval makes no second call.
    Revoking the supplemental record during the second call discards its answer and keeps the wake pending.
    """
    scope = "private" if access == "denied" else "workspace"
    archive = site.store.write_entry("dataset", "Archive qualification.", "lee", share_scope=scope)
    source, thread = _publish(site, "timing, qualified in ctx:" + archive)

    def lookup(data):
        if len(site.calls) == 1:
            reference = data["records"][source]["text"].partition("ctx:")[2]
            return _defer(thread, reference)
        if access == "revoked":
            site.store.update_entry_metadata(archive, "revoked", True)
        return dict(_EMPTY, deliveries=[_update(data, sources=[archive])])

    site.answer = lookup
    first = _run(site)
    assert first["status"] == "deferred" and len(_pending(site)) == 1
    _restart(site)
    second = _run(site)

    assert archive not in site.calls[0][1]["data"]["records"] and "Archive qualification." not in str(site.calls[0])
    assert second["status"] == {"available": "completed", "denied": "held", "revoked": "claim_lost"}[access]
    assert len(site.calls) == (1 if access == "denied" else 2)
    assert bool(_display(site)) == (access == "available")
    assert bool(_pending(site)) == (access != "available")
    if access != "denied":
        assert site.calls[1][1]["data"]["records"][archive]["text"] == "Archive qualification."


def test_expired_worker_cannot_replace_a_newer_silence(site):
    """After the thirty-second lease, a replacement worker can abstain and the original cannot deliver."""
    _publish(site)
    replacement = []

    def delayed(data):
        if len(site.calls) == 1:
            site.time += timedelta(seconds=31)
            replacement.append(_run(site))
            return dict(_EMPTY, deliveries=[_update(data)])
        return _EMPTY

    site.answer = delayed
    stale = _run(site)

    assert stale["status"] == "claim_lost" and replacement == [dict(status="completed", inbox_rows=0)]
    assert not site.inbox.prepared_items("pat") and not _pending(site)


def test_malformed_envelope_exhausts_attempts_but_preserves_unrelated_work(site):
    """Three invalid attempts exhaust the epoch. An independent change and a fresh epoch can still proceed."""
    _, first = _publish(site)
    site.answer = lambda data: dict(deliveries=[])
    attempts = [_run(site)["status"] for _ in range(4)]
    site.answer = lambda data: _EMPTY
    _, second = _publish(site, "records")
    independent = _run(site)
    remaining, = _pending(site)
    site.options["context_epoch"] = 1
    resumed = _run(site)

    assert attempts == ["failed", "failed", "failed", "held"]
    assert independent["status"] == resumed["status"] == "completed"
    assert list(site.calls[3][1]["data"]["changes"]) == [second]
    assert remaining.details["thread_entry_ids"] == [first] and len(site.calls) == 5 and not _pending(site)


def _incident(site):
    source = site.store.write_entry("observation", "Archiving failed.", "lee")
    return planning_effects.report_blocker(
        site, site.config, "lee", "outage", responsibility="archive", description="Archive unavailable.",
        sources=source_pins(site.store, [source]))


def test_confirmed_incident_waits_for_responsibility_and_never_grants_work(site):
    """A confirmed outage has no destination until an authorized contact exists.
    A wrong contact and a substituted incident are held, and reporter removal stops display.
    """
    site.options["contacts"] = {"pat": ["escalate"], "lee": ["escalate"]}
    report = _incident(site)
    held = _run(site)
    wake, = _pending(site)
    operation = planning_signal._operation(site, wake)
    unresolved = site.store.get_publication(operation, "unassigned")
    assert held["status"] == "held" and not site.calls
    assert unresolved.share_scope == "private" and json.loads(unresolved.content) == {"unassigned": "archive"}
    site.options["technical_contacts"] = {"archive": ["pat"]}
    decision = dict(recipient="pat", blocker=report, decision="Can the archive be restored?", sources=[report])
    site.answer = lambda data: dict(_EMPTY, escalations=[dict(decision, recipient="lee"),
                                                        dict(decision, blocker="other"), decision])
    _restart(site)
    result = _run(site)
    item, = _display(site)
    payload = planning_delivery.committed_intent(site.store, site.workspace_id, item)["payload"]
    site.options["authorizers"] = []

    assert result == dict(status="held", inbox_rows=1) and not _pending(site)
    assert site.calls[0][1]["data"]["recipients"].keys() == {"pat"}
    assert item.purpose == "escalate" and item.source_entry_id == report
    assert payload["subject"] == "archive" and payload["trigger_ids"] == [report]
    assert not _display(site) and not _display(site, "lee") and not site.store.read_entries(entry_type="background_task")


def test_mandatory_incident_and_unconfirmed_report_do_not_trigger_discretionary_contact(site):
    """A named required notice already covers the permitted contact.
    A second decision merely resembling an authenticated incident cannot trigger another route.
    """
    site.options.update(contacts={"pat": ["notice", "escalate"]}, technical_contacts={"archive": ["pat"]},
                        required_notices={"archive": ["pat"]})
    _incident(site)
    required = _run(site)
    del site.options["required_notices"]
    site.store.write_entry("decision", "Archive unavailable.", "lee",
                           metadata=dict(origin="planning_blocker", responsibility="archive"))
    fake = _run(site)

    assert required["status"] == fake["status"] == "completed"
    assert not site.calls and not _pending(site) and not site.inbox.prepared_items("pat")


def test_paused_and_review_pending_sources_are_not_silence(site):
    """A disabled switch retains the original wake. A review hold is recorded in Signal's receipt as a review.
    A separate review releases the same version for exactly one new model request.
    """
    source, thread = _publish(site, metadata={"pending_review": True})
    site.options["signal"] = False
    paused = _run(site)
    assert paused["status"] == "held" and len(_pending(site)) == 1
    site.options["signal"] = True
    held = _run(site)
    assert held["status"] == "held" and not site.calls and not _pending(site)
    receipts = [json.loads(entry.content) for entry in site.store.read_entries(entry_type="relationship")
                if entry.metadata.get("origin") == "planning_wake"]
    assert [receipt["outcome"] for receipt in receipts if receipt["consumer"] == "signal"] == ["review"]
    site.store.update_entry_metadata_fields(source, dict(pending_review=False, reviewed_by="pat"))
    release_inherited_reviews(site.store)
    _restart(site)
    released = _run(site)

    assert released["status"] == "completed" and len(site.calls) == 1
    assert list(site.calls[0][1]["data"]["changes"]) == [thread] and not _pending(site)


def test_no_contact_or_no_input_needs_no_model(site):
    """An empty queue stays idle, and a roster alone cannot make a person contactable."""
    idle = _run(site)
    _publish(site)
    del site.options["contacts"]
    disabled = _run(site)

    assert idle["status"] == "idle" and disabled["status"] == "completed"
    assert not site.calls and not _pending(site)


def test_repeat_release_of_one_unchanged_notice_skips_generation(site):
    """A fresh review can restore visibility without giving the original recipient another copy."""
    source, _ = _publish(site)
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data)])
    _run(site)
    first, = _display(site)
    site.store.update_entry_metadata(source, "pending_review", True)
    assert _run(site)["status"] == "held" and not _display(site)
    site.store.update_entry_metadata_fields(source, dict(pending_review=False, reviewed_by="pat"))
    released = _run(site)

    assert released == dict(status="completed", inbox_rows=0)
    assert len(site.calls) == 1 and _display(site) == [first] and not _pending(site)


def test_distinct_receipts_keep_personal_context_out_of_other_requests(site):
    """Only one colleague saw the earlier notice. The other colleague's request has an empty history,
    and nothing in it repeats the first person's contact preference.
    """
    site.options["contacts"]["lee"] = ["update"]
    notes = Preferences(site.store, "site", site.config.users)
    note = notes.edit("pat", "style", subject="pat", topic="contact", text="One sentence.", shared=True)
    source, first = _publish(site)
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data, sources=[source])])
    assert _run(site)["inbox_rows"] == 1
    _surfaced(site, "pat")
    _publish(site, "archive")
    site.answer = lambda data: _EMPTY
    earlier, later = _run(site), _run(site)
    groups = [request["data"] for _, request, _ in site.calls[1:]]

    assert earlier["status"] == "pending" and later["status"] == "completed"
    assert [list(group["recipients"]) for group in groups] == [["lee"], ["pat"]]
    assert groups[0]["previously_shown"] == [] and groups[0]["preferences"] == []
    assert note not in str(site.calls[1]) and "One sentence." not in str(site.calls[1])
    assert set(groups[1]["previously_shown"]) == {source, first}
    assert groups[1]["preferences"][0]["text"] == "One sentence."


def test_context_budget_defers_without_spending_or_losing_the_wake(site, monkeypatch):
    """A one-byte budget cannot contain even the instruction. Replenishing the epoch reopens the same change."""
    _, thread = _publish(site)
    with monkeypatch.context() as patch:
        patch.setattr(planning_signal_view, "_MAX_BYTES", 1)
        first = _run(site)
    held = _run(site)
    assert first["status"] == "deferred" and held["status"] == "held" and not site.calls
    site.options["context_epoch"] = 1
    resumed = _run(site)

    assert resumed["status"] == "completed" and not _pending(site)
    assert len(site.calls) == 1 and list(site.calls[0][1]["data"]["changes"]) == [thread]


def test_recovered_answer_cannot_cross_a_changed_contact_grant(site, monkeypatch):
    """Removing a contact after preparation leaves no delivery and cannot retarget the saved answer."""
    _publish(site)
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data)])

    def interrupt(*args):
        raise InterruptedError()

    with monkeypatch.context() as patch:
        patch.setattr(planning_signal, "_carry", interrupt)
        assert _run(site)["status"] == "failed"
    site.options["contacts"] = {"lee": ["update"]}
    _restart(site)
    result = _run(site)

    assert result == dict(status="held", inbox_rows=0)
    assert not site.inbox.prepared_items("pat") and not site.inbox.prepared_items("lee")
    assert len(site.calls) == 1 and not _pending(site)


def test_qualification_correction_withholds_a_previously_authorized_notice(site):
    """A caveat can change independently of scientific version identity. Recheck it before display."""
    source, _ = _publish(site, metadata={"qualification": "Preliminary only."})
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data, sources=[source])])
    assert _run(site)["inbox_rows"] == 1 and len(_display(site)) == 1
    pins = source_pins(site.store, [source])
    site.store.update_entry_metadata(source, "qualification", "Rechecked for one subset only.")
    _restart(site)

    assert not _display(site)
    assert source_pins(site.store, [source]) != pins


@pytest.mark.parametrize("inherited", [False, True])
def test_corrected_premise_can_replace_a_notice_under_the_same_thread_head(site, inherited):
    """Changing the direct or inherited qualification reopens this exact thread once.
    The replacement cites the corrected premise and uses a new delivery ID, even if wording repeats.
    """
    if inherited:
        premise = site.store.write_entry("observation", "Archive check.", "lee")
        source, thread = _publish(site, derived_from=[premise])
    else:
        source, thread = _publish(site)
        premise = source
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data, sources=[source])])
    assert _run(site)["inbox_rows"] == 1
    original, = _display(site)
    site.store.update_entry_metadata(premise, "qualification", "Only dated records.")
    _restart(site)
    assert not _display(site)
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data, sources=[premise])])
    result = _run(site)

    assert result == dict(status="completed", inbox_rows=1) and len(site.calls) == 2
    data = site.calls[-1][1]["data"]
    assert list(data["changes"]) == [thread]
    assert data["records"][premise]["qualification"] == "Only dated records."
    replacement, = _display(site)
    assert replacement.delivery_id != original.delivery_id and replacement.source_entry_id == thread
    assert replacement.evidence_entry_ids == (premise,) and replacement.message == "A window changed."
    assert _run(site)["status"] == "idle" and len(site.inbox.prepared_items("pat")) == 2


def test_uncited_context_keeps_disclosure_scope_without_becoming_support(site):
    """Correcting an uncited comparison preserves a separate notice. Revoking the comparison
    must withhold that notice because the model saw the comparison when writing it.
    """
    ambient, _ = _publish(site)
    _run(site)
    source, _ = _publish(site, "deadline")
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data, sources=[source])])
    assert _run(site)["inbox_rows"] == 1 and ambient in site.calls[-1][1]["data"]["records"]
    item, = _display(site)
    site.store.update_entry_metadata(ambient, "qualification", "Only dated records.")
    _restart(site)
    assert _display(site) == [item]
    site.store.update_entry_metadata(ambient, "revoked", True)

    assert not _display(site)


def test_new_contact_notes_affect_their_own_recipient_only(site):
    """The first new note belongs to an unaddressed group member. Only the recipient's own
    newly added contact preference must withhold the prepared item.
    """
    site.options["contacts"]["lee"] = ["update"]
    _publish(site)
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data)])
    assert _run(site)["inbox_rows"] == 1
    item, = _display(site)
    notes = Preferences(site.store, "site", site.config.users)
    notes.edit("lee", "new", subject="lee", topic="contact", text="More details.", shared=True)
    _restart(site)
    assert _display(site) == [item]
    notes = Preferences(site.store, "site", site.config.users)
    notes.edit("pat", "new", subject="pat", topic="contact", text="Hold updates.", shared=True)
    _restart(site)

    assert not _display(site)


@pytest.mark.parametrize("change", ["recipient_role", "other_role", "removed", "revoked_note"])
def test_disclosed_contact_information_must_remain_current(site, change):
    """Either person's role can inform the message. Hold it if a supplied role changes,
    the other contact leaves or their previously disclosed note is withdrawn.
    """
    site.options["contacts"]["lee"] = ["update"]
    if change == "revoked_note":
        notes = Preferences(site.store, "site", site.config.users)
        note = notes.edit("lee", "style", subject="lee", topic="contact", text="Brief.", shared=True)
    _publish(site)
    site.answer = lambda data: dict(_EMPTY, deliveries=[_update(data)])
    assert _run(site)["inbox_rows"] == 1 and len(_display(site)) == 1
    if change == "removed":
        del site.config.users["lee"]
    elif change == "revoked_note":
        notes.edit("lee", "revoke", subject="lee", topic="contact", text=None, head=note)
    else:
        actor = "pat" if change == "recipient_role" else "lee"
        site.config.users[actor]["role"] = "Retired"
    _restart(site)

    assert not _display(site)


@pytest.mark.parametrize("incident", [False, True])
def test_request_offers_only_communication_the_group_can_receive(site, incident):
    """An ordinary update offers no escalation. A confirmed outage offers only the decision channel."""
    if incident:
        site.options.update(contacts={"pat": ["escalate"]}, technical_contacts={"archive": ["pat"]})
        _incident(site)
        offered, unavailable = "escalations", "deliveries"
    else:
        _publish(site)
        offered, unavailable = "deliveries", "escalations"

    _run(site)
    (_, request, call), = site.calls
    schema = request["response_schema"]
    channels = schema["oneOf"][0]["properties"]

    assert schema == call["schema"]
    assert channels[unavailable].get("maxItems") == 0
    assert "items" in channels[offered] and "maxItems" not in channels[offered]
    assert not _display(site)

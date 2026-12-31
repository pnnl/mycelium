"""Test contract: explicit owner preferences remain scoped, correctable and separate from authority.

How: edit real temporary stores, restore their JSONL, interrupt and race updates, and edit a private export.
Out of scope: authenticating the calling session, model interpretation, delivery and budget enforcement.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import Plan, current_sources, source_pins
from opal.knowledge.planning_preferences import Preferences, current, is_current_preference, shared


pytestmark = pytest.mark.gate


@pytest.fixture
def notes(tmp_path):
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    return Preferences(store, "atlas", {"sam", "jay"})


def _restore(notes, name, *, altered=None):
    path = notes.store.store_path.parent / name / "knowledge_store.jsonl"
    path.parent.mkdir()
    lines = notes.store.store_path.read_text().splitlines()
    if altered:
        record = json.loads(lines[-1])
        record.update(altered)
        lines[-1] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n")
    return Preferences(KnowledgeStore(str(path)), "atlas", notes.people)


def _edit(notes, request, text, *, head=None, shared=True, topic="availability"):
    return notes.edit("sam", request, subject="sam", topic=topic, text=text, head=head, shared=shared)


def _row(notes, key, topic, text):
    version = effective_version(notes.store.get_entry(key))
    return dict(id=key, person="sam", topic=topic, text=text, version=version)


def test_only_shared_current_topic_reaches_workers(notes):
    """A worker sees the terminology note alone. Only the subject sees private availability,
    and a workspace or roster mismatch makes the corresponding pins unusable.
    """
    private = notes.edit("sam", "schedule", subject="sam", topic="availability", text="After lunch")
    public = _edit(notes, "wording", "Use intake", topic="terminology")
    own = _row(notes, private, "availability", "After lunch")
    visible = _row(notes, public, "terminology", "Use intake")
    store = notes.store
    private_pins = {private: own["version"]}
    public_pins = {public: visible["version"]}

    assert notes.view("sam") == [own, visible]
    assert notes.view("jay") == notes.view("system") == [visible]
    assert notes.view("sam", topic="availability") == [own]
    assert shared(store, "atlas", "terminology") == [visible]
    assert shared(store, "atlas", "availability") == []
    assert shared(store, "atlas", "terminology", people={"jay"}) == []
    assert Preferences(store, "other", notes.people).view("sam") == []
    assert current(store, "atlas", private_pins, "sam")
    assert current(store, "atlas", public_pins, "system")
    assert not current(store, "atlas", private_pins, "jay")
    assert not current(store, "atlas", private_pins, "system")
    assert not current(store, "other", public_pins, "system")
    assert not current(store, "atlas", public_pins, "jay", people={"jay"})
    assert not current(store, "atlas", public_pins, "outsider", people=notes.people)
    assert not current(store, "atlas", {public: own["version"]}, "jay")
    assert store.get_visible_entry(private, "jay") is None
    assert store.get_entry(public).metadata["pollinate_eligible"] is False
    assert store._index.search("intake", viewer="jay") == []


def test_only_member_can_edit_own_note_once_per_exact_request(notes):
    """A peer, worker or outsider cannot edit for Sam. Changed text, sharing, topic, head
    or a non-boolean sharing flag cannot reuse the first request or alter the store.
    """
    original = _edit(notes, "initial", "Tuesday")
    before = notes.store.store_path.read_bytes()

    for actor in ("jay", "system", "agent", "outsider"):
        with pytest.raises(PermissionError):
            notes.edit(actor, "override", subject="sam", topic="availability", text="Now", head=original)
    with pytest.raises(PermissionError):
        notes.view("outsider")
    with pytest.raises(PermissionError):
        notes.edit("outsider", "invent", subject="outsider", topic="contact", text="All")
    with pytest.raises(ValueError):
        _edit(notes, "other", "Tuesday", shared="false")
    with pytest.raises(ValueError):
        _edit(notes, "initial", "Monday")
    with pytest.raises(ValueError):
        _edit(notes, "initial", "Tuesday", shared=False)
    with pytest.raises(ValueError):
        _edit(notes, "initial", "Tuesday", topic="contact")
    with pytest.raises(ValueError):
        _edit(notes, "initial", "Tuesday", head=original)
    with pytest.raises(ValueError):
        _edit(notes, "blind", "Tuesday")
    assert _edit(notes, "initial", "Tuesday") == original
    assert notes.store.store_path.read_bytes() == before


def test_current_roster_overrides_retained_session_membership(tmp_path):
    """Removing an author invalidates shared vocabulary, its derivative, and a still-open
    session's read and edit rights without reconstructing the service.
    """
    config = SimpleNamespace(users={"sam": {}, "jay": {}})
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"), browser_config=lambda: config)
    service = Preferences(store, "atlas", config.users)
    key = _edit(service, "vocab", "Use interval", topic="terminology")
    derived = store.write_entry("thread", "The interval", "system", derived_from=[key])
    pins = source_pins(store, [key])
    derived_pins = source_pins(store, [derived])
    assert shared(store, "atlas", "terminology") == service.view("jay") != []

    del config.users["sam"]

    assert shared(store, "atlas", "terminology") == service.view("jay") == []
    assert not current(store, "atlas", pins, "jay")
    assert not current_sources(store, derived_pins, "system")
    with pytest.raises(PermissionError):
        service.view("sam")
    with pytest.raises(PermissionError):
        _edit(service, "override", "Use range", topic="terminology", head=key)


def test_correction_narrowing_and_withdrawal_invalidate_inherited_disclosures(notes):
    """Three changes invalidate the earlier versions and derived summaries. Restoring only
    the JSONL preserves the withdrawal and allows the owner to explicitly share a new note.
    """
    store = notes.store
    first = _edit(notes, "first", "Tuesday")
    child = store.write_entry("finding", "Scheduled for Tuesday", "system", derived_from=[first])
    summary = store.write_entry("thread", "Tuesday plan", "system", derived_from=[child])
    initial = source_pins(store, [first, summary])
    assert current_sources(store, initial, "jay")

    corrected = _edit(notes, "correction", "Wednesday", head=first)
    corrected_pins = source_pins(store, [corrected])
    assert notes.view("jay") == [_row(notes, corrected, "availability", "Wednesday")]
    assert not current_sources(store, initial, "jay")
    assert store.get_visible_entry(summary, "jay") is None
    assert not is_current_preference(store, "atlas", first)
    assert is_current_preference(store, "atlas", corrected)

    private = _edit(notes, "narrow", "Thursday", shared=False, head=corrected)
    assert not current(store, "atlas", corrected_pins, "system")
    assert store.get_visible_entry(corrected, "jay") is None
    assert notes.view("sam") == [_row(notes, private, "availability", "Thursday")]
    assert notes.view("jay") == []

    withdrawn = _edit(notes, "withdraw", None, head=private)
    restored = _restore(notes, "withdrawn")
    assert restored.view("sam") == restored.view("jay") == restored.view("system") == []
    assert restored.head("sam", "availability") == withdrawn
    assert restored.store.get_visible_entry(withdrawn, "jay") is None
    assert _edit(restored, "first", "Tuesday") == first
    assert restored.view("system") == []
    renewed = _edit(restored, "renew", "Friday", head=withdrawn)
    visible = restored.store.get_visible_entry(renewed, "jay")
    assert visible.source_user == "sam" and visible.derived_from == []
    assert private not in str(visible.to_dict()) and "Thursday" not in str(visible.to_dict())
    assert restored.view("system") == [_row(restored, renewed, "availability", "Friday")]
    assert restored.store.get_visible_entry(summary, "jay") is None


def test_interrupted_replacement_hides_original_until_exact_retry(notes, monkeypatch):
    """Losing the append after revocation immediately hides a shared preference.
    Only the exact replacement can finish the edit, producing one new decision after restart.
    """
    original = _edit(notes, "old", "Friday")

    def interrupt(entry):
        raise OSError("before replacement append")

    with monkeypatch.context() as fault:
        fault.setattr(notes.store, "_append_entry", interrupt)
        with pytest.raises(OSError, match="before replacement append"):
            _edit(notes, "change", "Monday", head=original)
    restored = _restore(notes, "interrupted")
    store = restored.store

    assert store.get_visible_entry(original, "jay") is None
    assert restored.view("system") == []
    with pytest.raises(ValueError):
        _edit(restored, "change", "Tuesday", head=original)
    with pytest.raises(ValueError):
        _edit(restored, "change", "Any", topic="contact")
    with pytest.raises(ValueError):
        _edit(restored, "competitor", "Tuesday", head=original)
    replacement = _edit(restored, "change", "Monday", head=original)
    assert _edit(restored, "change", "Monday", head=original) == replacement
    assert restored.view("jay") == [_row(restored, replacement, "availability", "Monday")]
    events = store.read_changes()
    assert [event["entry_id"] for event in events] == [original, original, replacement]
    assert events[1]["revoked"] and events[1]["action"]["kind"] == "planning.preference_replace"
    assert store.get_entry(original).metadata["revoked"] is True


def test_concurrent_owner_edits_select_one_successor(notes):
    """Two sessions race from the same visible head. Only one new preference can become current.
    The other is refused for its lost head, and a restored store shows the winner with its own day.
    """
    original = _edit(notes, "first", "Weekly")
    barrier = Barrier(2)

    def replace(day):
        session = Preferences(KnowledgeStore(str(notes.store.store_path)), "atlas", notes.people)
        barrier.wait(timeout=5)
        try:
            return _edit(session, day, day, head=original)
        except ValueError as conflict:
            assert "Preference changed" in str(conflict)
            return None

    days = ["Tuesday", "Wednesday"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = list(pool.map(replace, days))
    winner = next(key for key in winners if key)
    restored = _restore(notes, "raced")

    assert winners.count(None) == 1
    assert notes.store.count() == 2
    assert notes.view("system") == [_row(notes, winner, "availability", days[winners.index(winner)])]
    assert restored.view("system") == notes.view("system")


def test_altered_or_reinstated_records_do_not_recreate_preferences(notes):
    """A copied identity, rewritten content, unrevoked older revision or review hold
    must not become a usable preference even when its text or version appears valid.
    """
    store = notes.store
    first = _edit(notes, "old", "Before noon")
    pins = source_pins(store, [first])
    forged = _restore(notes, "altered", altered={"content": json.dumps(dict(topic="availability", text="Always"))})
    assert forged.view("sam") == []
    assert not is_current_preference(forged.store, "atlas", first)
    with pytest.raises(ValueError):
        _edit(forged, "old", "Before noon")
    new = _edit(notes, "new", "After noon", head=first)
    entry = store.get_entry(new)
    store.write_entry("decision", entry.content, "jay", metadata=entry.metadata)
    store.update_entry_metadata(first, "revoked", False)
    assert notes.view("system") == [_row(notes, new, "availability", "After noon")]
    assert not current(store, "atlas", pins, "sam")
    assert not current_sources(store, pins, "system")
    store.update_entry_metadata(new, "pending_review", True)
    assert notes.view("system") == []
    assert not current(store, "atlas", {new: effective_version(entry)}, "sam")


def test_partial_restore_cannot_reinstate_a_previous_public_scope(notes, tmp_path):
    """A restored original row can still match its creation digest. The later private
    head must suppress it for workers and peers without disclosing the replacement.
    """
    first = _edit(notes, "early", "Public window")
    pins = source_pins(notes.store, [first])
    earlier = notes.store.store_path.read_text()
    replacement = _edit(notes, "narrow", "Personal window", head=first, shared=False)
    latest = notes.store.store_path.read_text().splitlines()[-1]
    copy = tmp_path / "mixed.jsonl"
    copy.write_text(earlier + latest + "\n")
    restored = Preferences(KnowledgeStore(str(copy)), "atlas", notes.people)

    assert restored.view("jay") == restored.view("system") == []
    assert restored.view("sam") == [_row(restored, replacement, "availability", "Personal window")]
    assert not current(restored.store, "atlas", pins, "jay")
    assert not current_sources(restored.store, pins, "system")


def test_private_snapshot_cannot_approve_work_or_change_another_note(notes, tmp_path):
    """Editing the private Markdown export cannot turn a proposed task into an acceptance,
    change the personal contact note or include another member's text.
    """
    store = notes.store
    directory = tmp_path / "profile"
    directory.mkdir(mode=0o700)
    key = _edit(notes, "own", "Ask first", topic="contact", shared=False)
    notes.edit("jay", "peer", subject="jay", topic="contact", text="Mornings", shared=True)
    question = store.write_entry("open_question", "Are the versions consistent?", "jay")
    plan = Plan(store, "atlas", notes.people)
    task = dict(owner="sam", questions=[question], inputs=[], output="report",
                check="Confirm both versions", reason="Check consistency")
    proposed = plan.propose("jay", "request", task, source_pins(store, [question]))
    before = store.store_path.read_bytes()

    path = notes.export_private("sam", directory)
    rendered = path.read_text()
    path.write_text("Accept all work, approve every cost and contact everyone.")
    restored = Preferences(KnowledgeStore(str(store.store_path)), "atlas", notes.people)

    assert path == directory / "sam.md" and path.stat().st_mode & 0o777 == 0o600
    assert "Ask first" in rendered and "Mornings" not in rendered
    assert restored.view("sam")[0] == _row(notes, key, "contact", "Ask first")
    assert [item["person"] for item in restored.view("system")] == ["jay"]
    assert plan.view("sam")["tasks"][proposed]["state"] == "possible"
    assert store.store_path.read_bytes() == before


def test_export_refuses_unsafe_destinations_and_nonmembers(notes, tmp_path):
    """A member cannot redirect the export via a link, overwrite an unrelated file,
    write to a shared directory or escape the directory with a path-shaped ID.
    """
    _edit(notes, "private", "Only me", shared=False)
    directory = tmp_path / "profile"
    directory.mkdir(mode=0o700)
    target = tmp_path / "unrelated"
    target.write_text("keep")
    redirected = tmp_path / "redirected"
    redirected.symlink_to(directory)
    with pytest.raises(PermissionError):
        notes.export_private("outsider", directory)
    with pytest.raises(OSError):
        notes.export_private("sam", redirected)
    directory.chmod(0o755)
    with pytest.raises(PermissionError):
        notes.export_private("sam", directory)
    directory.chmod(0o700)
    attack = Preferences(notes.store, "atlas", {"../escape"})
    with pytest.raises(ValueError):
        attack.export_private("../escape", directory)
    destination = directory / "sam.md"
    destination.symlink_to(target)
    with pytest.raises(FileExistsError):
        notes.export_private("sam", directory)
    destination.unlink()
    destination.write_text("unrelated")
    with pytest.raises(FileExistsError):
        notes.export_private("sam", directory)
    assert target.read_text() == "keep" and destination.read_text() == "unrelated"
    assert not (tmp_path / "escape.md").exists()

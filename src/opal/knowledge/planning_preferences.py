"""Keep a person's explicit planning preferences separate from authority.

Preferences.edit records an authenticated decision. view and export_private
project current notes, shared selects one topic for a worker, and current
rechecks pinned versions. No reader imports a profile or interprets free text
as a grant. Callers bind the store, roster and actor to the same workspace.
"""

from __future__ import annotations

import json
import os
from contextlib import ExitStack
from pathlib import Path

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.knowledge_store import Entry
from opal.knowledge.planning import PREFIX, canonical, digest, live_people
from opal.knowledge.planning_integrity import recorded_state


_PREFIX = PREFIX + "preference:"
_ORIGIN = "planning_preference"
_RESERVED = {"system", "agent", "remote_import"}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _scope(workspace_id):
    return _PREFIX + digest(workspace_id) + ":"


def _matches(store, row):
    expected = store.publication_entry_id(row["operation"], row["output"], source_user=row["user"])
    return row["type"] == "decision" and row["id"] == expected


def _head_id(store, workspace_id, actor, output):
    """Select the latest publication across scopes without reading any private wording."""
    store._index.ensure()
    rows = store._index.connection.execute("""
        SELECT id, type, user, operation, output FROM entries
        WHERE user=? AND operation GLOB ? AND output=? ORDER BY position DESC
    """, (actor, _scope(workspace_id) + "*", output))
    for row in rows:
        if _matches(store, row):
            return row["id"]
    return None


def _projection(store, workspace_id, record):
    """Only an untouched, locally authored publication can supply a preference."""
    entry = Entry.from_dict(record)
    meta = entry.metadata
    if (entry.source_hub != store.hub_id or entry.source_user in _RESERVED or entry.derived_from
            or entry.stale or meta.get("revoked") or meta.get("pending_review")
            or meta.get("workspace_id") != workspace_id or meta.get("origin") != _ORIGIN
            or meta.get("decision_state") != "estimate"):
        return None
    try:
        if not recorded_state(store, entry):
            return None
        note = json.loads(entry.content)
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(note, dict) or not _text(note.get("text")) or not _text(note.get("topic")):
        return None
    output = digest(note["topic"])
    if meta.get("publication_output") != output:
        return None
    if _head_id(store, workspace_id, entry.source_user, output) != entry.entry_id:
        return None
    return dict(id=entry.entry_id, person=entry.source_user, topic=note["topic"],
                text=note["text"], version=effective_version(entry))


def _visible(store, workspace_id, viewer, *, topic=None, people=None, key=None):
    where = ["operation GLOB ?", "active=1", "(scope='workspace' OR (scope='private' AND user=?))"]
    params = [_scope(workspace_id) + "*", viewer]
    if topic is not None:
        where.append("output=?")
        params.append(digest(topic))
    if key is not None:
        where.append("id=?")
        params.append(key)
    with store.locked():
        rows = store._index.rows(" AND ".join(where), tuple(params))
        eligible = []
        for row in rows:
            if people is not None and row["user"] not in people:
                continue
            if _matches(store, row) and store._index.lineage_access(row["id"], viewer, honor_revocation=True)[0]:
                eligible.append(row)
        notes = []
        for record in store._index.read(eligible):
            note = _projection(store, workspace_id, record)
            if note is not None:
                notes.append(note)
        return notes


def shared(store, workspace_id, topic, *, people=None):
    """Select explicitly shared notes on one topic, filtering departed authors when given a roster."""
    if not _text(workspace_id) or not _text(topic):
        return []
    with store.locked():
        try:
            people = live_people(store, people, workspace_id=workspace_id)
        except PermissionError:
            return []
        return _visible(store, workspace_id, "system", topic=topic, people=people)


def current(store, workspace_id, pins, viewer, *, people=None):
    """Check exact preference versions for a caller-authenticated viewer, without revealing hidden IDs."""
    if not _text(workspace_id) or not _text(viewer) or not isinstance(pins, dict):
        return False
    with store.locked():
        try:
            people = live_people(store, people, workspace_id=workspace_id)
        except PermissionError:
            return False
        if viewer != "system" and (viewer in _RESERVED or (people is not None and viewer not in people)):
            return False
        for key, version in pins.items():
            if not _text(key) or not _text(version):
                return False
            notes = _visible(store, workspace_id, viewer, people=people, key=key)
            if not notes or notes[0]["version"] != version:
                return False
    return True


def is_current_preference(store, workspace_id, entry_id):
    """Check a preference's integrity and supersession independently of viewer authorization."""
    with store.locked():
        rows = store._index.rows("id=? AND operation GLOB ? AND active=1",
                                 (entry_id, _scope(workspace_id) + "*"))
        if not rows or not _matches(store, rows[0]):
            return False
        try:
            people = live_people(store, workspace_id=workspace_id)
        except PermissionError:
            return False
        if people is not None and rows[0]["user"] not in people:
            return False
        record = store._index.read(rows)[0]
        return _projection(store, workspace_id, record) is not None


class Preferences:
    """Bind owner edits and projections to an authenticated workspace roster."""

    def __init__(self, store, workspace_id, people):
        if not _text(workspace_id):
            raise ValueError("Missing workspace")
        self.store = store
        self.workspace_id = workspace_id
        self.people = set(people) - _RESERVED

    def _member(self, actor):
        people = live_people(self.store, self.people, workspace_id=self.workspace_id)
        if not _text(actor) or actor not in people:
            raise PermissionError("Workspace member required")
        return people

    def head(self, actor, topic):
        """Recover the owner's latest edit ID, including a private withdrawal, for the next edit."""
        with self.store.locked():
            self._member(actor)
            return _head_id(self.store, self.workspace_id, actor, digest(topic))

    def edit(self, actor, request_id, *, subject, topic, text, head=None, shared=False):
        """Set or withdraw a personal note against the exact current head. Retry with the same request."""
        if actor != subject:
            raise PermissionError("Only the subject can edit a personal preference")
        if not _text(request_id) or not _text(topic) or (text is not None and not _text(text)):
            raise ValueError("Expected a request, topic and nonempty note or withdrawal")
        if type(shared) is not bool or (head is not None and not _text(head)):
            raise ValueError("Invalid scope or head")
        operation = _scope(self.workspace_id) + digest([actor, request_id])
        binding = digest([request_id, head, topic, text, shared])
        output = dict(output_id=digest(topic), entry_type="decision", content=canonical(dict(topic=topic, text=text)),
                      share_scope="workspace" if shared and text is not None else "private",
                      metadata=dict(origin=_ORIGIN, workspace_id=self.workspace_id, pollinate_eligible=False,
                                    decision_state="estimate", edit_digest=binding))
        with self.store.locked():
            self._member(actor)
            self.store.recover_pending_append()
            previous = self.store._index.rows("operation=?", (operation,))
            if previous:
                return self._replay(actor, operation, previous, output)
            if head != self.head(actor, topic) or (head is None and text is None):
                raise ValueError("Preference changed or unavailable")
            self._check_interrupted(actor, operation, binding)
            if head:
                self._retire(head, operation, binding)
            return self.store.publish(operation, [output], source_user=actor)[0]

    def _replay(self, actor, operation, rows, output):
        if (len(rows) != 1 or not _matches(self.store, rows[0])
                or rows[0]["user"] != actor or rows[0]["output"] != output["output_id"]):
            raise ValueError("Preference request changed")
        prior = self.store.get_entry(rows[0]["id"])
        if (prior.content != output["content"] or prior.share_scope != output["share_scope"]
                or prior.metadata.get("edit_digest") != output["metadata"]["edit_digest"]):
            raise ValueError("Preference publication changed")
        # publish verifies the complete original payload, even after a later withdrawal.
        return self.store.publish(operation, [output], source_user=actor)[0]

    def _check_interrupted(self, actor, operation, binding):
        """A crash after revocation must not free the request key for an edit to a different topic."""
        receipt = self.store._index.connection.execute("""
            SELECT c.event FROM entries e JOIN local_changes c ON c.entry_id=e.id
            WHERE e.user=? AND e.operation GLOB ? AND json_extract(c.event, '$.action.operation')=?
        """, (actor, _scope(self.workspace_id) + "*", operation)).fetchone()
        if receipt and json.loads(receipt[0])["action"].get("edit_digest") != binding:
            raise ValueError("Preference request changed")

    def _retire(self, head, operation, binding):
        """Revoke before append so interrupted corrections also hide every derived disclosure."""
        action = dict(kind="planning.preference_replace", operation=operation, edit_digest=binding)
        if self.store.get_entry(head).metadata.get("revoked"):
            row = self.store._index.connection.execute(
                "SELECT event FROM local_changes WHERE entry_id=? ORDER BY sequence DESC LIMIT 1", (head,)
            ).fetchone()
            if not row or json.loads(row[0]).get("action") != action:
                raise ValueError("Preference changed or unavailable")
            return
        self.store.update_entry_metadata_fields(head, {"revoked": True}, change_context=action)

    def view(self, viewer, *, topic=None):
        """Return current notes scoped to the viewer, with explicit workspace sharing for workers."""
        with self.store.locked():
            if viewer == "system":
                people = live_people(self.store, self.people, workspace_id=self.workspace_id)
            else:
                people = self._member(viewer)
            return _visible(self.store, self.workspace_id, viewer, topic=topic, people=people)

    def export_private(self, actor, directory):
        """Create a private snapshot in a caller-authorized directory. Existing files are never replaced."""
        directory = Path(directory).absolute()
        with self.store.locked():
            self._member(actor)
            if actor in {".", ".."} or Path(actor).name != actor or "\\" in actor:
                raise ValueError("Unsafe profile name")
            lines = ["# Mycelium preferences", ""]
            for note in self.view(actor):
                if note["person"] == actor:
                    lines.append("    " + canonical(dict(topic=note["topic"], text=note["text"])))
            return _write_snapshot(directory, actor + ".md", "\n".join(lines) + "\n")


def _write_snapshot(directory, name, body):
    """Descend by directory descriptors so links cannot redirect a private write."""
    if ".." in directory.parts:
        raise ValueError("Unsafe export directory")
    flags = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
    with ExitStack() as files:
        parent = os.open(directory.anchor, flags)
        files.callback(os.close, parent)
        for part in directory.parts[1:]:
            parent = os.open(part, flags, dir_fd=parent)
            files.callback(os.close, parent)
        info = os.fstat(parent)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError("Owner-only export directory required")
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(body)
        return directory / name

"""Select current, authorized prepared inbox messages.

current_inbox_item and current_items recheck visibility and supersession at
display. Historical step rows retain their original identity for saved demos.
New requests use planning_delivery for admission, replay and display.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from opal.networking.inbox import InboxItem, step_identity
from opal.networking.pollinate_delivery import material_version_for_thread

log = logging.getLogger(__name__)

STEP_UTILITY = 1.0
WITHHOLDING_CHANGE_TYPES = frozenset({"contradiction", "refinement", "resolution"})


@dataclass(frozen=True)
class _ThreadVersion:
    """The two fields of a thread version that material_version_for_thread reads."""

    thread_id: str
    material_version: str


def _step_row(store, step: dict, *, journal_entry_id: str, workspace_id: str) -> InboxItem:
    """The step's inbox row; `target_advanced` is a text field, so the objective IDs are joined with commas."""
    version = store.get_entry(step["thread_entry_id"])
    metadata = version.metadata
    if version.entry_type != "thread" or not isinstance(metadata.get("thread_state"), dict):
        raise ValueError(f"Step names {step['thread_entry_id']!r}, which is not a thread version.")
    if metadata["thread_id"] != step["thread_id"]:
        raise ValueError(f"Step for thread {step['thread_id']!r} names a version of thread {metadata['thread_id']!r}.")
    thread = _ThreadVersion(thread_id=metadata["thread_id"], material_version=metadata["material_version"])
    return InboxItem.create(
        workspace_id=workspace_id,
        recipient_user_id=step["actor"],
        thread_id=step["thread_id"],
        source_entry_id=step["thread_entry_id"],
        material_version=material_version_for_thread(thread),
        message=step["step"],
        reason=step["reason"],
        target_advanced=", ".join(metadata["objective_ids"]),
        evidence_entry_ids=tuple(step["record_ids"]),
        utility=STEP_UTILITY,
        identity=step_identity(journal_entry_id),
        authoring_id=journal_entry_id if store._index.has_federation_editions() else None,
    )


def current_inbox_item(store, inbox_store, user_id: str, *, workspace_id=None, config=None, now=None) -> InboxItem | None:
    """The first of the user's unread items, best first, that no later version of its thread has moved past.

    "Later" is the version's place in the store, which is the order `thread_versions` keeps, and only a
    shared, active version withholds: a stale, revoked or private one is no longer part of the thread. Each
    thread's versions are read once. An item that cannot be vouched for, because its `source_entry_id` is not
    a version of its thread or a later version has no `change_type`, is logged as an error and skipped, so one
    bad row never stops a pull.
    """
    with store.locked():
        from opal.distributed.federation_signal import prepare_signals
        peer = prepare_signals(store, inbox_store, workspace_id, user_id) if workspace_id else {}
        unread = inbox_store.unread(user_id, limit=None)
        return next(current_items(store, inbox_store, user_id, unread, peer_items=peer,
                                  workspace_id=workspace_id, config=config, now=now), None)


def current_items(store, inbox_store, user_id, items, *, peer_items=None, workspace_id=None, config=None, now=None):
    """Yield addressed rows that still apply, using the caller's locked store snapshot."""
    versions_by_thread: dict[str, list[_Version]] = {}
    for item in items:
        if item.recipient_user_id != user_id:
            continue
        if item.planned:
            from opal.networking.planning_delivery import current_item
            current = current_item(store, inbox_store, workspace_id, config, user_id, item, now=now)
            if current:
                yield current
            continue
        from opal.distributed.federation_signal import METHOD_QUESTION
        if item.reason == METHOD_QUESTION:
            if peer_items and item.delivery_id in peer_items:
                yield peer_items[item.delivery_id]
            continue
        if store._index.has_federation_editions():
            ids = (item.source_entry_id, *item.evidence_entry_ids, *item.alternative_entry_ids)
            if any(not store._index.federation_permits(key, user_id) for key in ids):
                continue
            if item.reason not in ("returned_result_basis_changed", "current_guidance", "guidance_withdrawn"):
                authoring = store.get_visible_entry(item.authoring_id, user_id) if item.authoring_id else None
                if authoring is None or authoring.metadata.get("federation_reader_version") != 1:
                    continue
        if item.reason == 'returned_result_basis_changed':
            from opal.knowledge.scientific_premises import premise_state
            entry = store.get_visible_entry(item.source_entry_id, user_id)
            if (entry and not entry.stale and entry.source_user == 'remote_import'
                    and entry.metadata.get('remote', {}).get('version') == item.material_version
                    and user_id in entry.metadata.get('delivery', {}).get('recipient_user_ids', ())
                    and premise_state(store).qualification(entry.entry_id, user_id)):
                yield item
            continue
        from opal.networking.guidance_delivery import ARRIVAL, WITHDRAWAL, current_guidance_item
        if item.reason in (ARRIVAL, WITHDRAWAL):
            current = current_guidance_item(store, inbox_store, user_id, item)
            if current is not None:
                yield current
            continue
        if item.thread_id not in versions_by_thread:
            versions_by_thread[item.thread_id] = _thread_versions(store, item.thread_id, user_id)
        if _withheld(item, versions_by_thread[item.thread_id]):
            continue
        if not _current_sources(store, user_id, (item.source_entry_id, *item.evidence_entry_ids),
                                item=item, workspace_id=workspace_id, config=config):
            continue
        if item.alternative_summary and not _current_sources(store, user_id, item.alternative_entry_ids):
            item = replace(item, alternative_summary="")
        yield item


def _current_sources(store, viewer, entry_ids, *, item=None, workspace_id=None, config=None):
    from opal.knowledge.planning_integrity import intact

    if not entry_ids:
        return False
    for entry_id in dict.fromkeys(entry_ids):
        source = store.get_visible_entry(entry_id, viewer)
        if (source is None or source.stale or not intact(store, source)
                or not store._index.context_lineage(entry_id, viewer, 'network', None)[0]):
            return False
        if source.entry_type == "thread" and source.metadata.get("discovery"):
            from opal.optimization.impact_discovery import discovery_for
            origin = source.metadata["discovery"].get("workspace_id")
            candidate = discovery_for(store, origin, viewer, entry_id)
            if not candidate:
                return False
            if item and item.source_entry_id == entry_id and candidate["operator_mode"] == "replay":
                from opal.optimization.impact_replay import archived_review_current
                if not archived_review_current(store, workspace_id, config, item, candidate):
                    return False
    return True


@dataclass(frozen=True)
class _Version:
    """What withholding reads of one thread version: its entry ID, change type, and whether it still counts."""

    entry_id: str
    change_type: str | None
    counts: bool
    material_version: str = ""
    supersedes: tuple[str, ...] | None = None


def _thread_versions(store, thread_id: str, viewer="system") -> list[_Version]:
    """Every version of the thread, oldest first; `counts` is false for a stale, revoked or private one."""
    with store.locked():
        from opal.knowledge.planning_integrity import intact
        rows = store._index.rows("id IN (SELECT entry_id FROM thread_versions WHERE thread_id=?)", (thread_id,))
        records = store._index.read(rows)
        versions = []
        for row, record in zip(rows, records):
            key = record["entry_id"]
            meta = record["metadata"]
            counts = (bool(row["active"]) and row["scope"] != "private"
                      and store._index.lineage_access(key, viewer, honor_revocation=True)[0])
            if counts and not intact(store, record):
                # A corrupted visible successor cannot establish which earlier guidance remains safe.
                versions.append(_Version(key, None, True))
                continue
            supersedes = meta.get("supersedes")
            versions.append(_Version(key, meta.get("change_type"), counts, meta.get("material_version", ""),
                                     None if supersedes is None else tuple(supersedes)))
        return versions


def _withheld(item: InboxItem, versions: list[_Version]) -> bool:
    entry_ids = [version.entry_id for version in versions]
    if item.source_entry_id not in entry_ids:
        log.error("Inbox item %s names %s, which is not a version of thread %s, so it is withheld.",
                  item.delivery_id, item.source_entry_id, item.thread_id)
        return True
    position = entry_ids.index(item.source_entry_id)
    if not versions[position].counts:
        return True
    earlier = versions[position].material_version
    later = [version for version in versions[position + 1:] if version.counts]
    if any(version.change_type is None for version in later):
        log.error("Inbox item %s names %s, and a later version of thread %s has no change_type, so it is withheld.",
                  item.delivery_id, item.source_entry_id, item.thread_id)
        return True
    for version in later:
        if version.supersedes is not None:
            if earlier in version.supersedes:
                return True
        elif version.change_type in WITHHOLDING_CHANGE_TYPES:
            return True
    return False

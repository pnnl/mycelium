"""Prepare and recheck scoped decision changes in each recipient's Signal inbox.

An arrival carries the exact current version. A withdrawal refers only to a
version the recipient actually saw. Signal and the unified session log own
deduplication and consumption just as they do for ordinary prepared items.
"""
from dataclasses import replace

from opal.distributed.current_guidance import current_guidance, guidance_text
from opal.networking.inbox import InboxItem


ARRIVAL = "current_guidance"
WITHDRAWAL = "guidance_withdrawn"


def _item(workspace, viewer, entry_id, version, reason, message):
    return InboxItem.create(
        workspace_id=workspace, recipient_user_id=viewer, thread_id="guidance/" + entry_id,
        source_entry_id=entry_id, material_version=version, message=message,
        reason=reason, target_advanced="", evidence_entry_ids=(entry_id,),
        identity="/".join((reason, entry_id, version)), utility=1.0,
    )


def _arrival(workspace, viewer, row):
    return _item(workspace, viewer, row["id"], row["version"], ARRIVAL, guidance_text([row]).strip())


def _withdrawal(workspace, viewer, previous):
    message = f"The decision you previously saw as ctx:{previous.source_entry_id} is no longer current."
    return _item(workspace, viewer, previous.source_entry_id, previous.material_version, WITHDRAWAL, message)


def _shown_arrivals(inbox, viewer):
    shown = inbox.surfaced_delivery_ids(viewer)
    latest = {}
    for row in inbox.prepared_items(viewer):
        if not row.planned and row.reason == ARRIVAL and row.delivery_id in shown:
            latest[row.source_entry_id] = row
    return latest.values()


def prepare_guidance_updates(store, inbox, workspace, viewer, snapshot=None):
    """Prepare a reminder once per eligible edition and a withdrawal once per consumed edition."""
    rows = [row for row in current_guidance(store, viewer, snapshot=snapshot) if "page" in row["origin"]]
    by_id = {row["id"]: row for row in rows}
    for row in rows:
        inbox.enqueue(_arrival(workspace, viewer, row))
    for previous in _shown_arrivals(inbox, viewer):
        if previous.source_entry_id not in by_id:
            inbox.enqueue(_withdrawal(workspace, viewer, previous))


def current_guidance_item(store, inbox, viewer, item):
    """Render a prepared arrival with the current review state, retaining its single receipt identity."""
    row = next((row for row in current_guidance(store, viewer) if row["id"] == item.source_entry_id), None)
    if item.reason == ARRIVAL:
        if row is None or row["version"] != item.material_version:
            return None
        return replace(item, message=guidance_text([row]).strip())
    if row is not None:
        return None
    for previous in _shown_arrivals(inbox, viewer):
        if previous.source_entry_id == item.source_entry_id and previous.material_version == item.material_version:
            return item
    return None

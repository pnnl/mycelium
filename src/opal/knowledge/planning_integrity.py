"""Verify committed planning batches before serving their thread or membership.

intact binds every output to its system manifest and immutable producer fields.
The worker may clear an inherited review hold through its recorded transition.
Legacy publications have independent compatibility checks. This integrity check
does not grant read access.
"""

import json

from opal.knowledge.planning import digest


_PREFIXES = ("pollinate-prepared:planning-v1:", "pollinate-authored-v4:planning-v1:")
_REVIEW_FIELDS = {"inherited_pending_ids", "pending_review", "review_reason", "reviewed_by",
                  "reviewed_at", "review_note"}


def producer_digest(entry):
    """Cover all producer fields except review status and the reviewer's acknowledgement."""
    data = entry.to_dict()
    if entry.entry_type == "thread":
        data["metadata"] = {k: v for k, v in entry.metadata.items() if k not in _REVIEW_FIELDS}
    return digest(data)


def intact(store, entry):
    """Verify a current Pollinate publication by ID, Entry or record under the workspace lock."""
    with store.locked():
        try:
            if isinstance(entry, str):
                key = entry
            elif isinstance(entry, dict):
                key = entry["entry_id"]
            else:
                key = entry.entry_id
            current = store.get_entry(key)
            meta = current.metadata
            operation = meta.get("publication_operation", "")
            if operation.startswith(_PREFIXES):
                manifest = current
            elif (current.entry_type == "thread" or operation.startswith("organization:")) and (
                    "pollinate_result_id" in meta or "planning_version" in meta):
                manifest = store.get_entry(meta["pollinate_result_id"])
            else:
                return True
            return _batch_matches(store, manifest, key)
        except (AttributeError, KeyError, ValueError, TypeError):
            return False


def _batch_matches(store, manifest, key):
    meta = manifest.metadata
    operation = meta["publication_operation"]
    if (manifest.source_user != "system" or manifest.entry_type != "relationship"
            or meta["origin"] != "pollinate_prepared" or meta["planning_version"] != 1
            or not operation.startswith(_PREFIXES) or meta["publication_output"] != "result"
            or store.publication_entry_id(operation, "result") != manifest.entry_id
            or not recorded_state(store, manifest)):
        return False
    outputs = meta["output_digests"]
    expected = [*meta["published_thread_ids"], meta["membership_entry_id"]]
    if set(outputs) != set(expected) or (key != manifest.entry_id and key not in outputs):
        return False
    for output_id in expected:
        output = store.get_entry(output_id)
        if (output.source_user != "system" or output.metadata["pollinate_result_id"] != manifest.entry_id
                or producer_digest(output) != outputs[output_id] or not recorded_state(store, output)):
            return False
    return True


def recorded_state(store, entry):
    """A recorded hold can be independent or inherited. Only the latter clears automatically."""
    rows = store._index.connection.execute(
        "SELECT event FROM local_changes WHERE entry_id=? ORDER BY sequence", (entry.entry_id,))
    events = [json.loads(row[0]) for row in rows]
    if not events or events[0]["effects"] != ["created"] or events[-1]["after_state"] != digest(entry.to_dict()):
        return False
    if len(events) == 1:
        return True
    if entry.entry_type != "thread":
        return False
    for previous, current in zip(events, events[1:]):
        if current["before_state"] != previous["after_state"]:
            return False
        if set(current["effects"]) - {"metadata", "review", "planning.inherited_release"}:
            return False
    meta = entry.metadata
    if meta.get("pending_review") is True:
        return bool(str(meta.get("review_reason") or "").strip())
    if meta.get("pending_review") is not False or events[-2]["review"] != "pending":
        return False
    if events[-1].get("action") == {"kind": "planning.inherited_release"}:
        return len(events) == 2 and meta.get("inherited_pending_ids") == []
    return bool(meta.get("reviewed_by") and meta.get("reviewed_at") and events[-1]["review"] == "approved")

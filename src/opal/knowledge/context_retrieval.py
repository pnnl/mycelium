"""Resolve Project Memory keys to authoritative entries and optional provenance.

The resolver normalizes one raw UUID or ``ctx:`` key and applies the knowledge
store's viewer visibility rules. The default reads only the authoritative root;
an explicit option adds bounded parent and child summaries. It performs no
graph recursion, notebook reads, LLM calls, or store mutations.

Use ``get_context`` with the workspace-bound store and current viewer identity.
"""

from __future__ import annotations

import re

from opal.knowledge.knowledge_store import Entry, KnowledgeStore
from opal.knowledge.project_memory import (
    CONTEXT_PREFIX,
    context_id_for_entry,
    summary_text,
)


MAX_NEIGHBORS = 20

_ENTRY_ID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


def get_context(
    store: KnowledgeStore,
    user_id: str,
    context_id: str,
    include_provenance: bool = False,
) -> dict:
    """Return a visible entry, adding bounded one-hop provenance on request."""
    entry_id = _normalize_context_id(context_id)
    if entry_id is None:
        return _invalid_context_id_response()

    with store.locked():
        root = store.get_visible_entry(entry_id, user_id)
        if root is None:
            return _not_found_response()
        if not include_provenance:
            return _context_response(root, include_provenance=False)
        visible_entries = store.read_entries(viewer=user_id)

    parents = _visible_parents(root, visible_entries)
    children = _visible_children(root, visible_entries)
    return _context_response(
        root,
        include_provenance=True,
        parents=parents,
        children=children,
    )


def _normalize_context_id(context_id: str) -> str | None:
    if not isinstance(context_id, str):
        return None
    entry_id = context_id
    if context_id.startswith(CONTEXT_PREFIX):
        entry_id = context_id[len(CONTEXT_PREFIX):]
    if not _ENTRY_ID_PATTERN.fullmatch(entry_id):
        return None
    return entry_id


def _visible_parents(root: Entry, visible_entries: list[Entry]) -> list[Entry]:
    visible_by_id = {entry.entry_id: entry for entry in visible_entries}
    parent_ids = set(root.derived_from)
    parents = [
        visible_by_id[entry_id]
        for entry_id in parent_ids
        if entry_id in visible_by_id
    ]
    return _ordered_entries(parents)


def _visible_children(root: Entry, visible_entries: list[Entry]) -> list[Entry]:
    children = [
        entry
        for entry in visible_entries
        if root.entry_id in entry.derived_from
    ]
    return _ordered_entries(children)


def _ordered_entries(entries: list[Entry]) -> list[Entry]:
    return sorted(entries, key=lambda entry: (entry.timestamp, entry.entry_id))


def _context_response(
    root: Entry,
    *,
    include_provenance: bool,
    parents: list[Entry] | None = None,
    children: list[Entry] | None = None,
) -> dict:
    parents = parents or []
    children = children or []
    returned_parents = parents[-MAX_NEIGHBORS:]
    returned_children = children[-MAX_NEIGHBORS:]
    parent_summaries = [_neighbor_summary(entry) for entry in returned_parents]
    child_summaries = [_neighbor_summary(entry) for entry in returned_children]
    available_details = []
    metadata = root.metadata if isinstance(root.metadata, dict) else {}
    if metadata.get("notebook_path"):
        available_details.append("investigation_notebook")

    response = {
        "context_id": context_id_for_entry(root.entry_id),
        "entry": root.to_dict(),
        "available_details": available_details,
    }
    if include_provenance:
        response["provenance"] = {
            "parents": parent_summaries,
            "children": child_summaries,
            "parents_total": len(parents),
            "children_total": len(children),
            "parents_truncated": len(parents) > MAX_NEIGHBORS,
            "children_truncated": len(children) > MAX_NEIGHBORS,
        }
    return response


def _neighbor_summary(entry: Entry) -> dict:
    return {
        "timestamp": entry.timestamp,
        "entry_type": entry.entry_type,
        "summary": summary_text(entry),
        "context_id": context_id_for_entry(entry.entry_id),
    }


def _not_found_response() -> dict:
    return {
        "error": {
            "code": "not_found",
            "message": "Context not found.",
        },
    }


def _invalid_context_id_response() -> dict:
    return {
        "error": {
            "code": "invalid_context_id",
            "message": "context_id must be a raw entry UUID or ctx:<entry UUID>.",
        },
    }

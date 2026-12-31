"""Build bounded routing views over the authoritative knowledge store.

Project Memory is a read-time projection, not a second persisted database.
Each call selects the current visible, non-stale substantive entries and emits
compact summaries keyed by ``ctx:<entry_id>``. A separately bounded thread
frontier exposes only the latest durable Pollinate version of each scientific
thread without displacing ordinary records. ``build_project_memory_view`` is
the public retrieval entry point; context keys resolve through the same
authoritative store rather than a sidecar.

Frontier eligibility follows the thread entry and its lineage, as for ordinary
records: a thread derived from evidence that is revoked or private to another
person is withheld. Other parent lifecycle state, such as pending review or
staleness, remains provenance for ``get_context`` and does not gate this
pull-based projection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

from opal.knowledge.knowledge_store import revised_text

if TYPE_CHECKING:
    from opal.knowledge.knowledge_store import Entry, KnowledgeStore


CONTEXT_PREFIX = "ctx:"
MAX_SUMMARY_CHARACTERS = 500
DEFAULT_PROJECT_MEMORY_LIMIT = 200
MAX_PROJECT_MEMORY_LIMIT = 500
MAX_THREAD_FRONTIER_ITEMS = 20
MAX_THREAD_TITLE_CHARACTERS = 200
MAX_THREAD_DETAIL_CHARACTERS = 500
MAX_THREAD_OBJECTIVES = 20
MAX_THREAD_IDENTIFIER_CHARACTERS = 200
ELIGIBLE_ENTRY_TYPES = {
    "hypothesis",
    "finding",
    "open_question",
    "interpretation",
    "observation",
    "recommendation",
    "experiment_proposal",
    "objective",
    "communication_strategy",
}


def context_id_for_entry(entry_id: str) -> str:
    """Return the canonical Project Memory key for an authoritative entry ID."""
    return f"{CONTEXT_PREFIX}{entry_id}"


def summary_text(entry: "Entry") -> str:
    """Return the first non-empty normalized summary candidate, capped at 500 characters.

    An author's revised wording comes first, because a stored summary was
    written from the original wording.
    """
    metadata = entry.metadata if isinstance(entry.metadata, dict) else {}
    candidates = (revised_text(entry.entry_type, metadata), metadata.get("tldr"),
                  metadata.get("summary_text"), entry.content)
    for candidate in candidates:
        normalized = _normalize_summary(candidate)
        if normalized:
            return normalized[:MAX_SUMMARY_CHARACTERS]
    return ""


def memory_record_for_entry(entry: "Entry") -> dict | None:
    """Return a current routing record, or ``None`` when the entry is excluded."""
    if not _is_eligible(entry):
        return None
    metadata = entry.metadata if isinstance(entry.metadata, dict) else {}
    from opal.distributed.relay_import import mirror_origin
    origin = mirror_origin(entry)
    return {
        "timestamp": entry.timestamp,
        "entry_type": entry.entry_type,
        "summary": summary_text(entry),
        **({"origin": origin} if origin else {}),
        "context_id": context_id_for_entry(entry.entry_id),
        "pending_review": metadata.get("pending_review") is True,
    }


def build_project_memory_view(
    store: "KnowledgeStore",
    viewer: str,
    *,
    limit: int = DEFAULT_PROJECT_MEMORY_LIMIT,
) -> dict:
    """Return a bounded current routing snapshot visible to ``viewer``."""
    bounded_limit = _bounded_limit(limit)
    entries = store.read_entries(viewer=viewer)
    records = _routing_records(entries)
    thread_frontier = _thread_frontier(entries)
    from opal.knowledge.scientific_premises import premise_state
    premises = premise_state(store)
    for row in [*records[:bounded_limit], *thread_frontier[:MAX_THREAD_FRONTIER_ITEMS]]:
        row.update(premises.qualification(row["context_id"].removeprefix(CONTEXT_PREFIX), viewer))
    view = {
        "records": records[:bounded_limit],
        "total_records": len(records),
        "returned_records": min(len(records), bounded_limit),
        "truncated": len(records) > bounded_limit,
        "thread_frontier": {
            "threads": thread_frontier[:MAX_THREAD_FRONTIER_ITEMS],
            "total_threads": len(thread_frontier),
            "returned_threads": min(
                len(thread_frontier),
                MAX_THREAD_FRONTIER_ITEMS,
            ),
            "truncated": len(thread_frontier) > MAX_THREAD_FRONTIER_ITEMS,
        },
    }
    from opal.distributed.current_guidance import current_guidance
    guidance = current_guidance(store, viewer, snapshot=entries)
    if store._index.has_federation_editions():
        from opal.distributed.federation_science import directions
        peer = directions(store, viewer, snapshot=entries)
        if peer:
            view['peer_directions'] = peer[:bounded_limit]
    if guidance:
        view["current_guidance"] = guidance[:bounded_limit]
        view["total_current_guidance"] = len(guidance)
    return view


def _routing_records(entries: Iterable["Entry"]) -> list[dict]:
    records = []
    for entry in entries:
        record = memory_record_for_entry(entry)
        if record is not None:
            records.append(record)
    records.sort(
        key=lambda record: (record["timestamp"], record["context_id"]),
        reverse=True,
    )
    return records


def _thread_frontier(entries: Iterable["Entry"]) -> list[dict]:
    latest_by_thread_id: dict[str, "Entry"] = {}
    for entry in entries:
        thread_id = _pollinate_thread_id(entry)
        if thread_id is None:
            continue
        previous = latest_by_thread_id.get(thread_id)
        if previous is None or _entry_position(entry) > _entry_position(previous):
            latest_by_thread_id[thread_id] = entry

    records = []
    for thread_id, entry in latest_by_thread_id.items():
        record = _thread_frontier_record(entry, thread_id)
        if record is not None:
            records.append(record)
    records.sort(
        key=lambda record: (record["timestamp"], record["context_id"]),
        reverse=True,
    )
    return records


def _pollinate_thread_id(entry: "Entry") -> str | None:
    if entry.entry_type != "thread":
        return None
    metadata = entry.metadata if isinstance(entry.metadata, dict) else {}
    if metadata.get("origin") != "pollinate_batch":
        return None
    thread_id = metadata.get("thread_id")
    if not _nonempty_string(thread_id):
        return None
    return thread_id.strip()


def _thread_frontier_record(entry: "Entry", thread_id: str) -> dict | None:
    if entry.stale or entry.share_scope == "private":
        return None
    metadata = entry.metadata
    if not isinstance(metadata, dict):
        return None
    title = metadata.get("title")
    material_version = metadata.get("material_version")
    if not _nonempty_string(title) or not _nonempty_string(material_version):
        return None
    if not _thread_summary(entry):
        return None
    if len(thread_id) > MAX_THREAD_IDENTIFIER_CHARACTERS:
        return None
    if len(material_version.strip()) > MAX_THREAD_IDENTIFIER_CHARACTERS:
        return None
    return {
        "timestamp": entry.timestamp,
        "thread_id": thread_id,
        "title": _bounded_metadata_text(
            metadata.get("title"),
            MAX_THREAD_TITLE_CHARACTERS,
        ),
        "summary": _thread_summary(entry),
        "objective_ids": _objective_ids(metadata.get("objective_ids")),
        "open_question": _bounded_metadata_text(
            metadata.get("open_question"),
            MAX_THREAD_DETAIL_CHARACTERS,
        ),
        "remaining_gap": _bounded_metadata_text(
            metadata.get("remaining_gap"),
            MAX_THREAD_DETAIL_CHARACTERS,
        ),
        "material_version": material_version.strip(),
        "context_id": context_id_for_entry(entry.entry_id),
    }


def _entry_position(entry: "Entry") -> tuple[str, str]:
    return entry.timestamp, entry.entry_id


def _objective_ids(value: object) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    identifiers = []
    for item in value:
        if not _nonempty_string(item):
            continue
        identifiers.append(
            _bounded_metadata_text(item, MAX_THREAD_IDENTIFIER_CHARACTERS)
        )
        if len(identifiers) == MAX_THREAD_OBJECTIVES:
            break
    return identifiers


def _bounded_metadata_text(value: object, limit: int) -> str:
    return _normalize_summary(value)[:limit]


def _thread_summary(entry: "Entry") -> str:
    return _normalize_summary(entry.content)[:MAX_SUMMARY_CHARACTERS]


def _nonempty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_eligible(entry: "Entry") -> bool:
    if entry.stale:
        return False
    if entry.entry_type not in ELIGIBLE_ENTRY_TYPES:
        return False
    if entry.share_scope == "private":
        return False
    metadata = entry.metadata if isinstance(entry.metadata, dict) else {}
    if "analysis_type" in metadata:
        return False
    if entry.entry_type == "open_question" and metadata.get("origin") == "pollinate":
        return False
    return True


def _bounded_limit(limit: int) -> int:
    try:
        requested = int(limit)
    except (TypeError, ValueError):
        requested = DEFAULT_PROJECT_MEMORY_LIMIT
    return max(1, min(requested, MAX_PROJECT_MEMORY_LIMIT))


def _normalize_summary(value: object) -> str:
    if not isinstance(value, str):
        return ""
    valid_unicode = value.encode("utf-8", errors="replace").decode("utf-8")
    return " ".join(valid_unicode.split())

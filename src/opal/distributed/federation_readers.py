"""Recheck the audience of retained model inputs before shared computation and replay.

Shared workers have public federation readership. A bounded, request-local set
records edition ancestors of the store rows read during prompt preparation.
Derived caches carry those rows as audience dependencies through subsequent reads.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import json
import re

from opal.distributed.federation_access import unverified_caller


_WORKER_SOURCES = ContextVar("federation_worker_sources", default=None)


def shared_work(fn):
    """Collect edition dependencies for a shared worker under public federation authority."""
    @wraps(fn)
    def run(*args, **kwargs):
        if _WORKER_SOURCES.get() is not None:
            return fn(*args, **kwargs)
        token = _WORKER_SOURCES.set({})
        try:
            with unverified_caller():
                return fn(*args, **kwargs)
        finally:
            _WORKER_SOURCES.reset(token)
    return run


@contextmanager
def publication_sources(owner, staged):
    """Share observed edition roots with a temporary publication index for its lifetime."""
    sources = _WORKER_SOURCES.get()
    if sources is None:
        yield
        return
    sources[staged] = sources.setdefault(owner, set())
    try:
        yield
    finally:
        del sources[staged]


def observe_worker_sources(index, records):
    sources = _WORKER_SOURCES.get()
    if sources is None or not records or not index.has_federation_editions():
        return
    ids = json.dumps([row["entry_id"] for row in records])
    lineage = index.connection.execute("""
        WITH RECURSIVE inputs(id) AS (
            SELECT value FROM json_each(?)
            UNION SELECT r.parent FROM refs r JOIN inputs i ON r.child=i.id
            UNION SELECT b.parent FROM browser_exposures b JOIN inputs i ON b.child=i.id LIMIT 5001
        )
        SELECT i.id, s.federation_edition FROM inputs i LEFT JOIN entry_state s ON i.id=s.entry_id
    """, (ids,)).fetchall()
    if len(lineage) > 5000:
        raise PermissionError("Shared input history exceeds its verified bound")
    roots = sources.setdefault(index, set())
    roots.update(row[0] for row in lineage if row[1] is not None)


def recheck_provider_inputs():
    """Guard each request of a shared multi-turn worker, including reused tool results."""
    from opal.workspace_writer import writer_for
    for index, roots in (_WORKER_SOURCES.get() or {}).items():
        with writer_for(index.source).lock:
            if len(roots) > 512 or any(not index.federation_permits(key, "") for key in roots):
                raise PermissionError("Shared input authority unavailable")


def shared_basis(store):
    """Recheck all observed edition inputs and return their audience dependencies."""
    if _WORKER_SOURCES.get() is None:
        return {}
    with store.locked():
        if not store._index.has_federation_editions():
            return {}
        recheck_provider_inputs()
        ids = sorted(_WORKER_SOURCES.get().get(store._index, ()))
        return dict(federation_reader_version=1, federation_input_ids=ids)


def shared_cache_allowed(store, entry):
    with store.locked():
        if not store._index.has_federation_editions():
            return True
        return (entry.metadata.get("federation_reader_version") == 1
                and store._index.federation_permits(entry.entry_id, ""))


def require_shared_cache(store, entry):
    if not shared_cache_allowed(store, entry):
        raise PermissionError("Prepared work requires verified shared inputs")


def _evidence_allowed(store, viewer, event):
    kind = event["event"]
    if kind == "turn" and event.get("role") == "user" and not event.get("release_exposure"):
        return True
    receipt = event.get("release_exposure")
    if not isinstance(receipt, dict) or receipt.get("unknown") is not False:
        return False
    if kind in ("turn", "tool_call"):
        field = "content" if kind == "turn" else "result"
        payload = event.get(field)
        if not isinstance(payload, str) or sha256(payload.encode()).hexdigest() != receipt.get("bytes_sha256"):
            return False
    elif kind == "context_packet":
        from opal.knowledge.browser_basis import canonical
        if sha256(canonical(event.get("packet"))).hexdigest() != receipt.get("bytes_sha256"):
            return False
    elif kind == "browser_exposure" and event.get("bytes_sha256") != receipt.get("bytes_sha256"):
        return False
    sources = receipt.get("sources")
    if not isinstance(sources, list) or not sources or len(sources) > 512:
        return False
    for row in sources:
        if not isinstance(row, dict) or row.get("kind", "record") != "record":
            return False
        key = row.get("id")
        if not isinstance(key, str) or store.get_visible_entry(key, viewer) is None:
            return False
    return True


_EXPOSURES = {"turn", "tool_call", "context_packet", "browser_exposure"}
_MAX_HISTORY_BYTES = 8 * 1024 * 1024


def review_history_allowed(store, journal):
    """Hold shared review if any saved turn, overlap or provider result could carry protected material."""
    with store.locked():
        if not store._index.has_federation_editions():
            return True
        if not journal.path.is_file() or journal.path.stat().st_size > _MAX_HISTORY_BYTES:
            return False
        with journal.guard.lock, journal.path.open("rb") as stream:
            for line in stream:
                event = json.loads(line)
                kind = event["event"]
                if kind in _EXPOSURES:
                    if not _evidence_allowed(store, "", event):
                        return False
                elif kind in ("review_requested", "review_completed"):
                    if event.get("recorded_interval") is not True:
                        return False
                elif kind == "review_prepared":
                    if event.get("federation_reader_version") != 1:
                        return False
                    for key in event.get("federation_input_ids", ()):
                        if store.get_visible_entry(key, "") is None:
                            return False
                elif kind not in ("session_start", "session_end", "session_idle", "delivery_pull",
                                  "review_provider_capture", "review_failed"):
                    return False
        return True


def member_session_history(ctx, viewer, session_id):
    """Render a member's own recorded dialogue up to the first exposure that cannot be authorized today."""
    from opal.workspace_writer import writer_for
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", viewer) or viewer in (".", ".."):
        raise KeyError("not_found")
    if not re.fullmatch(r"[0-9T_Z.-]{1,64}", session_id):
        raise KeyError("not_found")
    path = ctx.root / "sessions" / viewer / (session_id + ".jsonl")
    if not path.is_file() or path.resolve() != path.absolute():
        raise KeyError("not_found")
    result = dict(session_id=session_id, messages=[], history_withheld=False)
    with ctx.store.locked(), writer_for(path).lock, path.open("rb") as stream:
        if path.stat().st_size > _MAX_HISTORY_BYTES:
            return {**result, "history_withheld": True}
        header = json.loads(stream.readline())
        if (header.get("event"), header.get("user_id"), header.get("session_id")) != ("session_start", viewer, session_id):
            raise KeyError("not_found")
        for line in stream:
            event = json.loads(line)
            kind = event["event"]
            if kind not in _EXPOSURES:
                continue
            if not _evidence_allowed(ctx.store, viewer, event):
                result["history_withheld"] = True
                break
            if kind == "turn":
                result["messages"].append(dict(role=event["role"], content=event["content"]))
            elif kind == "tool_call":
                result["messages"].append(dict(role="tool", content=event["result"]))
    return result

"""Publish inferred questions through the worker's scientific-model writer.

The question, provisional thread links and final receipt use one versioned
operation. The worker calls publish_question inside its staged Knowledge Store
transaction so a planning journal and all its outputs become visible together.
"""

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.mycelium_model import (
    OPERATION_PREFIX, SYSTEM_WRITER, ModelError, _edge_payload, _node_payload,
)


def publish_question(store, *, workspace_id: str, request_id: str, text: str, settlement: str,
                     objectives: list[str], sources: dict[str, str], disclosure: list[str] | None = None) -> str:
    """Add a pending question to the worker's staged store and return its stable entry ID.

    The caller supplies cited versions separately from any access restrictions on the rendered context.
    """
    from opal.knowledge.planning import current_sources, digest

    if not all(_has_text(value) for value in (workspace_id, request_id, text, settlement)):
        raise ModelError("A question needs a workspace, request, wording and settlement condition.")
    if not isinstance(objectives, list) or not all(_has_text(key) for key in objectives):
        raise ModelError("Expected a list of objective IDs.")
    if not isinstance(sources, dict) or not sources or not all(_has_text(key) for key in sources):
        raise ModelError("Question source unavailable or changed.")
    operation = f"{OPERATION_PREFIX}question:v1:{digest([workspace_id, request_id])}"
    with store.locked():
        if not current_sources(store, sources, viewer=SYSTEM_WRITER):
            raise ModelError("Question source unavailable or changed.")
        threads = _source_threads(store, sources)
        question = _node_payload("question", "open_question", text, sorted(sources), pending_review=True)
        # Preserve the request bytes for the store's replay digest, including surrounding whitespace.
        question["content"] = text
        # Existing question readers and effective_version use success as the settlement condition.
        question["metadata"].update(format="mycelium.question.v1", settlement=settlement,
                                    success=settlement, objectives=objectives)
        if disclosure:
            question["metadata"]["planning_exposure_ids"] = list(disclosure)
        question_id = _publish(store, operation, question, sources)
        edges = _publish_links(store, operation, question_id, threads, sources)
        _publish_receipt(store, operation, question_id, edges)
        return question_id


def _has_text(value):
    return isinstance(value, str) and bool(value.strip())


def current_thread(store, key):
    """Resolve a published version to the exact record that currently heads its thread."""
    row = store._index.connection.execute("""
        SELECT t.entry_id FROM thread_versions v JOIN thread_latest t ON v.thread_id=t.thread_id
        WHERE v.entry_id=?
    """, (key,)).fetchone()
    return row[0] if row else None


def _source_threads(store, sources):
    """An older thread remains readable but cannot stand in for its latest synthesis."""
    threads = []
    for key in sorted(sources):
        entry = store.get_entry(key)
        if entry.entry_type != "thread":
            continue
        head = current_thread(store, key)
        if head not in sources:
            raise ModelError("Question source unavailable or changed.")
        if head == key:
            threads.append(key)
    return threads


def _publish_links(store, operation, question_id, threads, sources):
    question_version = effective_version(store.get_entry(question_id))
    edges = []
    for thread in threads:
        link = _edge_payload(f"addresses:{thread}", thread, question_id, "addresses",
                             "The proposal cites this thread as evidence for the question.",
                             [thread, question_id], pending_review=True)
        link["metadata"].update(format="mycelium.question-link.v1")
        pins = {thread: sources[thread], question_id: question_version}
        edges.append(_publish(store, operation, link, pins))
    return edges


def _publish_receipt(store, operation, question_id, edges):
    """Store the receipt with the staged rows, independent of reconciliation's sidecar lifecycle."""
    outputs = [question_id, *edges]
    receipt = _node_payload("receipt", "relationship", "Proposed question and thread links published.",
                            outputs, pending_review=True)
    receipt["metadata"].update(format="mycelium.question-receipt.v1", question_id=question_id,
                               edge_ids=edges, status="applied")
    pins = {key: effective_version(store.get_entry(key)) for key in outputs}
    _publish(store, operation, receipt, pins)


def _publish(store, operation, output, pins):
    output["metadata"].update(sources=pins, pollinate_eligible=False)
    return store.publish(operation, [output], source_user=SYSTEM_WRITER)[0]

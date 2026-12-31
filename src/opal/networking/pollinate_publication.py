"""Make the Pollinate answer durable before exposing a whole organization batch.

publish_batch runs inference outside the workspace lock. A private preparation
binds the validated answer to exact input bytes. Only the atomic store append of
versions, membership and the result manifest makes that answer actionable.
A retry after the append reads the manifest, even if its private copy is gone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

from opal.distributed.federation_readers import require_shared_cache, shared_basis
from opal.distributed.federation_registry import private_directory
from opal.distributed.federation_release_sources import bind_question_sources, synthesize_question
from opal.knowledge.browser_basis import atomic_write
from opal.knowledge.knowledge_index import _ACCESS_LINEAGE
from opal.knowledge.planning import canonical, current_sources, digest, source_pins
from opal.knowledge.planning_integrity import intact, producer_digest
from opal.knowledge.thread_memory import candidate_thread_states, citation_stand_ins, publish_memberships
from opal.networking.planning_context import supplement
from opal.networking.pollinate_batch import (
    BatchPollinateContext, BrowserChangeNeedsReview, PublicationBasis, publish_thread_updates,
)
from opal.networking.pollinate_batch_runtime import (
    _browser_batch_versions, _check_targets, _discovery_publication_basis, _result_from_payload,
)
from opal.networking.pollinate_synthesis import synthesize
from opal.optimization.impact_discovery import attested_completion, comparison_sources


@dataclass(frozen=True)
class _Selection:
    entries: list
    context: BatchPollinateContext
    basis: PublicationBasis
    stand_ins: dict
    versions: dict
    browser_versions: dict
    operation: str
    fingerprint: str
    source_bytes: str
    terminology: list


def publish_batch(*, store, root, workspace_id, project_description, objectives,
                  candidate_ids, scan_cursor, complete, claim):
    """Commit or resume one locked batch. The caller's claim must raise when ownership expires."""
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Duplicate Pollinate candidate")
    ids = tuple(candidate_ids)
    request = digest([workspace_id, project_description, [asdict(o) for o in objectives], ids, supplement()])
    with store.locked():
        store.recover_pending_append()
        claim()
        entries = [store.get_entry(key) for key in ids]
        if scan_cursor and any(entry.timestamp > scan_cursor for entry in entries):
            raise ValueError("Locked Pollinate candidates exceed their scan cursor")
        operation = _operation(workspace_id, entries)
        committed = store.get_publication(operation, "result")
        if committed:
            return _replay(store, root, committed, request)
        selected = _select(store, entries, workspace_id, project_description, objectives, operation, request)
        directory = private_directory(Path(root).resolve() / "pollinate-preparations")
        path = directory / (selected.fingerprint + ".json")
        from opal.networking.planning_context import track_preparation
        track_preparation(path)
        preparation = _read_preparation(path, selected)

    if preparation is None:
        preparation = _prepare(store, root, selected, complete, claim)

    with store.locked():
        _check_selection(store, selected, claim)
        persisted = _read_preparation(path, selected)
        if persisted is None:
            _save_preparation(path, preparation)
        elif digest(persisted) != digest(preparation):
            raise ValueError("Pollinate preparation identity was reused with changed payload")
        return _publish(store, root, selected, preparation, request, claim)


def _operation(workspace_id, entries):
    authored = any(entry.metadata.get("browser_contribution") for entry in entries)
    prefix = "pollinate-authored-v4:" if authored else "pollinate-prepared:"
    return prefix + "planning-v1:" + digest([workspace_id, sorted(entry.entry_id for entry in entries)])


def _select(store, entries, workspace_id, description, objectives, operation, request):
    from opal.knowledge.planning_preferences import shared

    ids = [entry.entry_id for entry in entries]
    source_pins(store, ids)
    browser = _browser_batch_versions(store, workspace_id, ids)
    targets = [entry.metadata["browser_contribution"]["target_id"] for entry in entries
               if entry.entry_id in browser and entry.metadata.get("browser_contribution")]
    extra = supplement()
    if extra:
        if not current_sources(store, {extra["id"]: extra["version"]}, "system", reviewed=True):
            raise ValueError("Pollinate continuation source changed")
        targets.insert(0, extra["id"])
    threads = candidate_thread_states(store, entries, priority_targets=targets)
    context = BatchPollinateContext(workspace_id, description, objectives, threads, ())
    previous = _latest_versions(store, threads)
    exposed = set(ids) | set(browser) | set(previous.values())
    for thread in threads:
        exposed.update(thread.material_evidence_ids)
        exposed.update(thread.observed_entry_ids)
    exposed.update(_signed_sources(store, previous))
    for comparison in comparison_sources(store, workspace_id, entries, ids).values():
        exposed.add(comparison["objective_ref"]["revision"])
    if extra:
        exposed.add(extra["id"])
    terms = shared(store, workspace_id, "terminology")
    term_ids = tuple(item["id"] for item in terms)
    exposed.update(term_ids)
    versions = _pins(store, exposed)
    stand_ins = citation_stand_ins(store, entries)
    basis = PublicationBasis(previous, tuple(sorted(exposed)), extra.get("id"),
                             store.publication_entry_id(operation, "result"), term_ids)
    source_bytes = _bytes(store, versions)
    fingerprint = digest([operation, request, asdict(context), asdict(basis), stand_ins, source_bytes])
    return _Selection(entries, context, basis, stand_ins, versions, browser, operation, fingerprint, source_bytes, terms)


def _latest_versions(store, threads):
    previous = {}
    for thread in threads:
        row = store._index.connection.execute(
            "SELECT entry_id,state FROM thread_latest WHERE thread_id=?", (thread.thread_id,)).fetchone()
        if not row or json.loads(row["state"])["version"] != thread.version:
            raise ValueError("Selected Pollinate thread changed")
        previous[thread.thread_id] = row["entry_id"]
    return previous


def _signed_sources(store, previous):
    """Include signed inputs outside the displayed membership window."""
    rows = store._index.connection.execute(
        "SELECT DISTINCT e.id FROM members m JOIN entries e ON e.id=m.entry_id "
        "WHERE m.thread_id IN (SELECT value FROM json_each(?)) AND e.operation LIKE 'browser-command:%' "
        "AND e.type='interpretation'", (canonical(list(previous)),))
    keys = set()
    for row in rows:
        record = store.get_visible_entry(row["id"], "system")
        if not record or record.stale or record.share_scope != "workspace":
            continue
        signed = record.metadata.get("browser_contribution")
        if signed:
            keys.update([record.entry_id, signed["target_id"]])
            keys.update(item["id"] for item in signed["evidence"])
    return keys


def _pins(store, roots, *, lineage=_ACCESS_LINEAGE):
    """Pin the caller's required ancestry even when a display window elides an older dependency."""
    ids = set(roots)
    for key in roots:
        rows = store._index.connection.execute(lineage + " SELECT DISTINCT id FROM lineage", (key, None))
        ids.update(row[0] for row in rows)
        if len(ids) >= 5000:
            raise ValueError("Pollinate dependencies exceed the shared lineage bound")
    if any(not intact(store, key) for key in ids):
        raise ValueError("Changed Pollinate publication in the selected evidence")
    return source_pins(store, sorted(ids))


def _bytes(store, versions):
    return digest([store.get_entry(key).to_dict() for key in sorted(versions)])


def _check_selection(store, selected, claim):
    from opal.knowledge.planning_preferences import shared

    claim()
    if shared(store, selected.context.workspace_id, "terminology") != selected.terminology:
        raise ValueError("Shared terminology changed during synthesis")
    if not current_sources(store, selected.versions, "system"):
        raise ValueError("Pollinate input unavailable or changed")
    if _bytes(store, selected.versions) != selected.source_bytes:
        raise ValueError("Pollinate input changed during synthesis")
    if _latest_versions(store, selected.context.existing_threads) != selected.basis.previous:
        raise ValueError("Selected Pollinate thread changed")
    if any(not intact(store, key) for key in selected.basis.previous.values()):
        raise ValueError("Selected Pollinate publication changed")
    if not _signed_sources(store, selected.basis.previous).issubset(selected.versions):
        raise BrowserChangeNeedsReview("The selected signed history changed.", [e.entry_id for e in selected.entries])
    shared_basis(store)


def _prepare(store, root, selected, complete, claim):
    if any(entry.metadata.get("discovery_topic") for entry in selected.entries):
        complete = attested_completion(complete)
    capture = {}
    questions = []

    def ask(prompt, schema):
        with store.locked():
            _check_selection(store, selected, claim)
        inputs = {entry.entry_id for entry in selected.entries}
        if selected.basis.supplement or set(selected.basis.exposures) != inputs:
            # The federation question proof can represent a fresh, unassisted batch only.
            return complete(prompt, schema, "thread_batch_synthesis")
        answer = synthesize_question(store, root, selected.context, selected.entries, selected.stand_ins,
                                     prompt, schema, complete, capture)
        if capture and isinstance(answer, dict):
            questions.extend(change.get("open_question", "") for change in answer.get("changes", ()))
        return answer

    result = synthesize(entries=selected.entries, context=selected.context, complete=ask, terminology=selected.terminology,
                        source_store=store, generation_authority=complete, citation_stand_ins=selected.stand_ins)
    if capture and questions != [change.open_question for change in result.material_updates]:
        capture.clear()
    return dict(fingerprint=selected.fingerprint, capture=capture, result=asdict(result))


def _read_preparation(path, selected):
    if path.is_symlink():
        raise ValueError("Invalid Pollinate preparation path")
    if not path.exists():
        return None
    saved = json.loads(path.read_bytes())
    answer = saved["answer"]
    if answer["fingerprint"] != selected.fingerprint or digest(answer) != saved["digest"]:
        raise ValueError("Pollinate preparation identity was reused with changed payload")
    return answer


def _save_preparation(path, answer):
    atomic_write(path, canonical(dict(answer=answer, digest=digest(answer))).encode())


def _publish(store, root, selected, preparation, request, claim):
    result = _result_from_payload(preparation["result"])
    ids = [entry.entry_id for entry in selected.entries]
    context = selected.context
    _check_targets(store, root, context.workspace_id, selected.entries, result)
    _check_parents(store, selected, result)
    with store.atomic_publication() as staged:
        thread_ids = publish_thread_updates(staged, result.material_updates, result.thread_states,
                                            result.objective_progress, planning=selected.basis)
        result = replace(result, published_entry_ids=thread_ids)
        membership = publish_memberships(staged, result, processed_entry_ids=ids, planning=selected.basis)
        output_digests = {key: producer_digest(staged.get_entry(key)) for key in (*thread_ids, membership)}
        metadata = dict(
            origin="pollinate_prepared", pollinate_eligible=False, planning_version=1,
            processed_entry_ids=ids, published_thread_ids=list(thread_ids), membership_entry_id=membership,
            request_digest=request, input_digest=selected.source_bytes, source_versions=selected.versions,
            output_digests=output_digests, supplement_id=selected.basis.supplement,
            browser_batch_versions=selected.browser_versions, federation_reader_version=1,
            federation_input_ids=list(selected.basis.exposures), **preparation["capture"],
        )
        body = dict(result=asdict(result), objectives=[asdict(item) for item in context.objectives])
        output = dict(output_id="result", entry_type="relationship", content=canonical(body), metadata=metadata,
                      derived_from=_discovery_publication_basis(store, context.workspace_id, result))
        key = staged.publish(selected.operation, [output], source_user="system")[0]
        _check_selection(store, selected, claim)
        _check_targets(store, root, context.workspace_id, selected.entries, result)
        claim()
    manifest = store.get_entry(key)
    _bind_questions(store, root, manifest, result)
    return manifest, result


def _check_parents(store, selected, result):
    prior = {thread.thread_id: thread.version for thread in selected.context.existing_threads}
    for update in result.material_updates:
        if prior.get(update.thread_id) != update.previous_version:
            raise ValueError("Pollinate publication parent changed")
        if update.previous_version is None:
            row = store._index.connection.execute("SELECT 1 FROM thread_latest WHERE thread_id=?",
                                                  (update.thread_id,)).fetchone()
            if row:
                raise ValueError("Pollinate thread identity was reused with changed payload")


def _bind_questions(store, root, manifest, result):
    if not manifest.metadata.get("question_capture"):
        return
    for update, key in zip(result.material_updates, result.published_entry_ids, strict=True):
        if update.open_question.strip():
            bind_question_sources(store, root, manifest, (update,), (key,))


def _replay(store, root, manifest, request):
    require_shared_cache(store, manifest)
    metadata = manifest.metadata
    versions = metadata["source_versions"]
    if (manifest.stale or manifest.metadata.get("revoked") or metadata["request_digest"] != request
            or not current_sources(store, versions, "system")
            or _bytes(store, versions) != metadata["input_digest"]):
        raise ValueError("Pollinate completion identity was reused with changed payload")
    result = _result_from_payload(json.loads(manifest.content)["result"])
    keys = [store.publication_entry_id("thread-version:" + u.material_version, "thread")
            for u in result.material_updates]
    if keys != metadata["published_thread_ids"] or tuple(keys) != result.published_entry_ids:
        raise ValueError("Pollinate thread manifest changed")
    if not intact(store, manifest):
        raise ValueError("Pollinate completion refers to a changed payload")
    _bind_questions(store, root, manifest, result)
    return manifest, result

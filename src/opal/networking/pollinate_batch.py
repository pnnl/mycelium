"""Convert a locked batch of contextual knowledge into material scientific thread updates.

The module treats entries as evidence rather than notifications. It first builds a
bounded textual evidence batch, then makes one structured semantic decision across
that batch and the existing thread frontier. Only accepted material deltas become
versioned ``thread`` entries; redundant or irrelevant evidence advances the external
scan cursor without becoming a thread or delivery candidate.

``run_batch_pollination`` is the semantic entry point. ``load_batch_state`` and
``save_batch_state`` own the rebuildable projection under ``pollinate/batch_state.json``.
The scheduler, call budget, recipient routing, and inbox remain outside this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from opal.knowledge.knowledge_store import revised_text
from opal.networking.pollinate_authored import attribute_changes as _attribute_browser_changes


ELIGIBLE_ENTRY_TYPES = {
    "finding",
    "hypothesis",
    "interpretation",
    "observation",
    "open_question",
    "recommendation",
}
ENTRY_ACTIONS = {
    "material_update",
    "attach_non_material",
    "ignore_irrelevant",
    "ignore_redundant",
}
PROGRESS_STATUSES = {"unstarted", "active", "blocked", "substantially_complete"}
CHANGE_TYPES = {
    "new_connection",
    "support",
    "contradiction",
    "refinement",
    "resolution",
    "priority_change",
}
MAX_EVIDENCE_ITEMS = 80
MAX_SUMMARY_CHARS = 1200
MAX_SHOWN_CITES = 4
MAX_THREAD_CHARS = 1200
MAX_PROMPT_BYTES = 256000


@dataclass(frozen=True)
class EvidenceItem:
    """One contextualized entry that is safe to present to thread synthesis."""

    entry_id: str
    entry_type: str
    source_user: str
    timestamp: str
    summary: str
    dataset_refs: tuple[str, ...] = ()
    entity_refs: tuple[str, ...] = ()
    pending_review: bool = False
    # Entry IDs this record was derived from; the prompt shows them as aliases. Never stored.
    cites: tuple[str, ...] = ()
    measurement_basis: dict | None = None


@dataclass(frozen=True)
class _BrowserEvidenceItem(EvidenceItem):
    change: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectObjective:
    """One stable project outcome used to steer materiality and prioritization."""

    objective_id: str
    outcome: str
    priority: str = "medium"
    success_criteria: tuple[str, ...] = ()


@dataclass(frozen=True)
class ObjectiveProgress:
    """Rebuildable account of what is established and still missing for an objective."""

    objective_id: str
    status: str
    summary: str
    unresolved_gaps: tuple[str, ...] = ()
    evidence_entry_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ThreadState:
    """Latest accepted semantic state of one durable scientific thread."""

    thread_id: str
    title: str
    synthesis: str
    open_question: str
    material_evidence_ids: tuple[str, ...]
    objective_ids: tuple[str, ...]
    version: str
    updated_at: str
    observed_entry_ids: tuple[str, ...] = ()
    remaining_gap: str = ""
    discovery_digest: str = ""


@dataclass(frozen=True)
class ThreadUpdate:
    """One material delta accepted from the current batch."""

    thread_id: str
    previous_version: str | None
    material_version: str
    title: str
    synthesis: str
    open_question: str
    change_type: str
    update_summary: str
    material_evidence_ids: tuple[str, ...]
    objective_ids: tuple[str, ...]
    novelty: float
    scientific_importance: float
    actionability: float
    priority: float
    remaining_gap: str
    created_at: str
    authored_sources: tuple[dict, ...] = ()
    decision_origin: str = ""
    decision_gap: str = ""
    discovery: dict | None = None
    supersedes: tuple[str, ...] | None = None


@dataclass(frozen=True)
class EntryDecision:
    """Auditable disposition of one evidence item in the locked batch."""

    entry_id: str
    action: str
    thread_id: str | None
    new_thread_key: str | None
    reason: str
    resolved_thread_id: str | None = None


@dataclass(frozen=True)
class BatchPollinateContext:
    """Static intent plus accumulated project state supplied to one semantic pass."""

    workspace_id: str
    project_description: str
    objectives: tuple[ProjectObjective, ...]
    existing_threads: tuple[ThreadState, ...]
    prior_progress: tuple[ObjectiveProgress, ...]


@dataclass(frozen=True)
class BatchPollinateResult:
    """Validated result of one coherent batch pass."""

    processed_entry_ids: tuple[str, ...]
    decisions: tuple[EntryDecision, ...]
    material_updates: tuple[ThreadUpdate, ...]
    thread_states: tuple[ThreadState, ...]
    objective_progress: tuple[ObjectiveProgress, ...]
    published_entry_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class PublicationBasis:
    """Bind each planning update to its previous entry and the complete model audience."""

    previous: dict[str, str]
    exposures: tuple[str, ...]
    supplement: str | None
    result_id: str
    terminology: tuple[str, ...] = ()


# A thread update names exactly one of thread_id and new_thread_key, and so does a
# material or attach decision; an ignore decision may name neither. Presence of an
# unused target is not required here: both keys are read with .get, so omitting one
# says what sending it as null says, while the invariants — exactly one target
# where one is owed, and a known thread id — are raised in _validate_decision and
# _validate_updates. Requiring the unused key discarded replies that were otherwise
# complete. _BATCH_PROMPT still asks for the null and is left alone, because
# rewording it would move the model's inputs and the recorded reference with them.
_BATCH_SCHEMA = {
    "type": "object",
    "required": ["entry_decisions", "thread_updates", "objective_progress"],
    "properties": {
        "entry_decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["entry_id", "action", "reason"],
                "properties": {
                    "entry_id": {"type": "string"},
                    "action": {"enum": sorted(ENTRY_ACTIONS)},
                    "thread_id": {"type": ["string", "null"]},
                    "new_thread_key": {"type": ["string", "null"]},
                    "reason": {"type": "string"},
                },
            },
        },
        "thread_updates": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "title", "synthesis",
                    "open_question", "change_type", "update_summary",
                    "material_evidence_ids", "objective_ids", "novelty",
                    "scientific_importance", "actionability", "remaining_gap",
                ],
                "properties": {
                    "decision_step": {"enum": ["verify_affected_cases", "separate_explanations", "review_changed_premise", "verify_measurement"]},
                    "thread_id": {"type": ["string", "null"]},
                    "new_thread_key": {"type": ["string", "null"]},
                    "title": {"type": "string"},
                    "synthesis": {"type": "string"},
                    "open_question": {"type": "string"},
                    "change_type": {"enum": sorted(CHANGE_TYPES)},
                    "update_summary": {"type": "string"},
                    "material_evidence_ids": {
                        "type": "array", "items": {"type": "string"},
                    },
                    "objective_ids": {
                        "type": "array", "items": {"type": "string"},
                    },
                    "novelty": {"type": "number"},
                    "scientific_importance": {"type": "number"},
                    "actionability": {"type": "number"},
                    "remaining_gap": {"type": "string"},
                },
            },
        },
        "objective_progress": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "objective_id", "status", "summary", "unresolved_gaps",
                    "evidence_entry_ids",
                ],
                "properties": {
                    "objective_id": {"type": "string"},
                    "status": {"enum": sorted(PROGRESS_STATUSES)},
                    "summary": {"type": "string"},
                    "unresolved_gaps": {
                        "type": "array", "items": {"type": "string"},
                    },
                    "evidence_entry_ids": {
                        "type": "array", "items": {"type": "string"},
                    },
                },
            },
        },
    },
}


_BATCH_PROMPT = """\
You are the batch thread-synthesis policy for a collaborative work system.
Entries are evidence, never notifications. Compare the complete new batch against
the existing durable threads and project progress, then identify only changes that
materially alter the team's understanding or next decision. Objectives are optional.
Completed threads may have an empty open_question and remaining_gap. Those two fields
describe what a thread still leaves open; they never justify creating a new thread.
The legacy scientific_importance field means general importance to the work, in any
domain.

PROJECT DESCRIPTION:
{project_description}

PROJECT OBJECTIVES:
{objectives}

PROGRESS SO FAR:
{progress}

EXISTING THREADS:
{threads}

NEW EVIDENCE BATCH:
{evidence}

Evidence identifiers are short aliases: new batch evidence uses E001-style aliases,
and prior evidence uses P001-style aliases. Copy those aliases exactly; never modify
or invent an alias. Prior aliases remain valid when preserving prior project state.

`cites` lists the earlier evidence a new record was derived from or corrects. When a
record cites evidence of an existing thread, compare it with that thread's synthesis
before choosing any other disposition; a correction or contradiction there is a
material update of that thread even when the wording differs.

Return one to three related entry_decisions per evidence item when workstreams overlap;
use just one ignore decision for irrelevant or redundant evidence. Use:
- material_update: the evidence changes a thread synthesis, uncertainty, priority,
  resolution, or useful next step;
- attach_non_material: related evidence worth retaining on a thread but not enough
  to generate a user-facing update;
- ignore_redundant: repeats what the project already knows;
- ignore_irrelevant: does not advance an objective or meaningful workstream.

Compare the claim and its measurement context with the existing synthesis before
calling it support. A copied or paraphrased claim with no new measurement,
independent validation, correction, or changed implication is ignore_redundant,
even when it has a new entry ID, timestamp, or author. Repetition alone cannot
increase confidence or establish a material update.
Records that share `dataset_refs`, or that cite the same earlier evidence, are one
line of support, not two. Do not describe them as independent confirmation. Keep
every limit a record states on what it shows, and do not turn an association into
a mechanism.

For an existing thread, use its exact thread_id and set new_thread_key=null.
For a new thread, set thread_id=null and use one concise stable new_thread_key in
kebab-case. Multiple entries creating the same thread must use the same key.
Match threads by the workstream or decision they advance, not by assay,
modality, or vocabulary alone. Prefer revising an existing thread when new evidence
changes its interpretation, priority, or next decision; its title may change. Create
a new thread only for a independent workstream that cannot be absorbed
without conflating distinct decisions.
Different explanations, objectives, or next actions about the same causal question
are facets of one thread. Do not publish both a new thread and a revised existing
thread for the same evidence and decision. Multiple memberships require genuinely
independent workstreams, not multiple phrasings of the same implication.

Emit one thread_update per materially changed thread. A material update may come
from one author or many; author count alone never establishes materiality. Cite only
new evidence responsible for the delta in material_evidence_ids. For each update,
material_evidence_ids must contain every and only alias whose entry_decision uses
material_update and targets that exact existing thread_id or new_thread_key. Evidence
assigned attach_non_material, ignore_redundant, or ignore_irrelevant must never appear
in material_evidence_ids. Preserve caveats and pending-review status in the synthesis.
Scores are calibrated numbers in [0,1].

Update project progress from the accepted material changes. Preserve earlier
established progress that the new batch does not overturn. Return one progress item
for every configured objective and no unknown objectives.

Use the following key names exactly. In particular, entry decisions use `action`
and `reason`, never `decision` or `rationale`. Every nullable field must still be
present with JSON null when unused.

Return exactly this JSON shape and no markdown:
{{
  "entry_decisions": [
    {{
      "entry_id": "exact new-evidence batch alias",
      "action": "material_update | attach_non_material | ignore_irrelevant | ignore_redundant",
      "thread_id": "exact existing thread id or null",
      "new_thread_key": "new kebab-case key or null",
      "reason": "why this disposition is correct"
    }}
  ],
  "thread_updates": [
    {{
      "thread_id": "exact existing thread id or null",
      "new_thread_key": "new kebab-case key or null",
      "title": "short title",
      "synthesis": "revised scientific synthesis with caveats",
      "open_question": "the unresolved question whose answer would most change what the team believes or does next; name the competing answers and the single observation that would separate them",
      "change_type": "new_connection | support | contradiction | refinement | resolution | priority_change",
      "update_summary": "concise conclusion-first material delta",
      "material_evidence_ids": ["new-evidence batch aliases responsible for this delta"],
      "objective_ids": ["exact configured objective ids"],
      "novelty": 0.0,
      "scientific_importance": 0.0,
      "actionability": 0.0,
      "remaining_gap": "what is missing to answer it, one sentence per missing thing: an analysis not yet run on data in the workspace, an input not yet available, or a measurement not yet made"
    }}
  ],
  "objective_progress": [
    {{
      "objective_id": "exact configured objective id",
      "status": "unstarted | active | blocked | substantially_complete",
      "summary": "what is established so far",
      "unresolved_gaps": ["one missing thing per item, of the same three kinds"],
      "evidence_entry_ids": ["new-evidence E aliases or prior-evidence P aliases supporting this progress"]
    }}
  ]
}}
"""


def build_evidence_batch(entries: list[Any]) -> tuple[EvidenceItem, ...]:
    """Return canonical contextual evidence while excluding opaque analysis captures."""
    items = []
    for entry in entries:
        item = _evidence_item(entry)
        if item is not None:
            items.append(item)
    items.sort(key=lambda item: (item.timestamp, item.entry_id))
    if len(items) > MAX_EVIDENCE_ITEMS:
        raise ValueError(
            f"Locked Pollinate batch has {len(items)} contextual entries; "
            f"the safe maximum is {MAX_EVIDENCE_ITEMS}. Split the task before synthesis."
        )
    return tuple(items)


def material_version(thread: ThreadState) -> str:
    """Hash accepted semantic state; observed non-material membership is excluded."""
    payload = {
        "thread_id": thread.thread_id,
        "title": thread.title,
        "synthesis": thread.synthesis,
        "open_question": thread.open_question,
        "remaining_gap": thread.remaining_gap,
        "material_evidence_ids": sorted(thread.material_evidence_ids),
        "objective_ids": sorted(thread.objective_ids),
    }
    if thread.discovery_digest:
        payload["discovery_digest"] = thread.discovery_digest
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]


def run_batch_pollination(
    *,
    entries: list[Any],
    context: BatchPollinateContext,
    complete: Callable[[str, dict], dict],
    store: Any | None = None,
    workspace_root: Path | str | None = None,
    citation_stand_ins: dict[str, tuple[str, ...]] | None = None,
    source_store: Any | None = None,
    generation_authority=None,
) -> BatchPollinateResult:
    """Make one semantic batch decision, validate it, then publish material deltas.

    citation_stand_ins maps a cited record in no thread to the thread members standing in for it, as
    thread_memory.citation_stand_ins finds them; a caller that selected threads from a store passes them.
    """
    evidence = build_evidence_batch(entries)
    if not evidence:
        return BatchPollinateResult(
            processed_entry_ids=(), decisions=(), material_updates=(),
            thread_states=context.existing_threads,
            objective_progress=context.prior_progress,
        )

    reader = source_store if source_store is not None else store
    unresolved = evidence
    evidence = _resolve_batch_evidence(unresolved, context, reader, entries)
    aliases_by_entry_id = _evidence_aliases(evidence, context)
    prompt = _render_batch_prompt(context, evidence, aliases_by_entry_id, citation_stand_ins or {})
    from opal.optimization.impact_discovery import comparison_sources, comparison_prompt, comparison_schema, generation_proof
    sources = comparison_sources(reader, context.workspace_id, entries, aliases_by_entry_id)
    prompt += comparison_prompt(sources, aliases_by_entry_id)
    if len(prompt.encode('utf-8')) > MAX_PROMPT_BYTES:
        raise ValueError('Pollinate prompt exceeds the bounded byte budget')
    response = complete(prompt, comparison_schema(_BATCH_SCHEMA, sources))
    proof = generation_proof(generation_authority, "thread_batch_synthesis", response) if sources else None
    if reader is not None:
        refreshed = _resolve_batch_evidence(unresolved, context, reader, entries)
        changed = [old.entry_id for old, new in zip(evidence, refreshed) if old != new]
        if changed:
            raise BrowserChangeNeedsReview("Scientific evidence changed during synthesis.", changed)
    history = _authored_history(context, reader)
    response = _attribute_browser_changes(response, evidence, aliases_by_entry_id, context.existing_threads,
                                         history=history, objectives=context.objectives,
                                         prior_progress=context.prior_progress)
    response = _restore_evidence_ids(response, aliases_by_entry_id)
    from opal.optimization.impact_discovery import checked_candidate
    by_alias = {alias: key for key, alias in aliases_by_entry_id.items()}
    for update in response["thread_updates"]:
        update["_checked_discovery"] = checked_candidate(update.get("discovery"), update["material_evidence_ids"],
                                                          sources, by_alias, update["objective_ids"], proof)
    result = _validate_batch_response(response, evidence, context)
    if store is not None or workspace_root is not None:
        if store is None or workspace_root is None:
            raise ValueError("Publishing a batch requires both store and workspace_root.")
        result = publish_batch_result(store, workspace_root, result)
    return result


def publish_batch_result(
    store: Any,
    workspace_root: Path | str,
    result: BatchPollinateResult,
) -> BatchPollinateResult:
    """Idempotently append material updates and checkpoint the derived batch state."""
    published_ids = publish_thread_updates(
        store,
        result.material_updates,
        result.thread_states,
        result.objective_progress,
    )
    published_result = BatchPollinateResult(
        processed_entry_ids=result.processed_entry_ids,
        decisions=result.decisions,
        material_updates=result.material_updates,
        thread_states=result.thread_states,
        objective_progress=result.objective_progress,
        published_entry_ids=published_ids,
    )
    from opal.knowledge.thread_memory import publish_memberships
    publish_memberships(store, published_result)
    save_batch_state(workspace_root, published_result)
    return published_result


def publish_thread_updates(
    store: Any,
    updates: tuple[ThreadUpdate, ...],
    thread_states: tuple[ThreadState, ...],
    objective_progress: tuple[ObjectiveProgress, ...],
    *, audience_basis: str | None = None, planning: PublicationBasis | None = None,
) -> tuple[str, ...]:
    """Append validated material deltas idempotently without advancing derived state."""
    return _publish_updates(store, updates, thread_states, objective_progress,
                            audience_basis=audience_basis, planning=planning)


def load_batch_state(
    workspace_root: Path | str,
    store: Any | None = None,
) -> dict[str, tuple[Any, ...]]:
    """Load the derived projection, rebuilding thread state from the store if needed."""
    if store is None:
        path = _batch_state_path(workspace_root)
        return _state_from_payload(json.loads(path.read_text())) if path.exists() else _empty_batch_state()

    rebuilt = _rebuild_batch_state(store)
    from opal.knowledge.thread_memory import indexed_thread_states
    return dict(threads=indexed_thread_states(store, cumulative=True),
                objective_progress=rebuilt['objective_progress'])


def save_batch_state(workspace_root: Path | str, result: BatchPollinateResult) -> None:
    """Atomically replace the derived batch projection after publication is complete."""
    path = _batch_state_path(workspace_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_version": 1,
        "threads": [asdict(thread) for thread in result.thread_states],
        "objective_progress": [asdict(item) for item in result.objective_progress],
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    descriptor, temporary = tempfile.mkstemp(prefix="batch_state_", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _evidence_item(entry: Any) -> EvidenceItem | None:
    if getattr(entry, "entry_type", None) not in ELIGIBLE_ENTRY_TYPES:
        return None
    if getattr(entry, "stale", False):
        return None
    if getattr(entry, "share_scope", "workspace") == "private":
        return None
    metadata = getattr(entry, "metadata", {}) or {}
    if metadata.get("revoked") or metadata.get("pollinate_eligible") is False or str(metadata.get("origin", "")).startswith("pollinate"):
        return None
    content = str(getattr(entry, "content", "") or "").strip()
    # A revision comes before a stored summary, which was written from the old wording.
    revision = revised_text(str(getattr(entry, "entry_type", "")), metadata)
    summary = str(revision or metadata.get("summary_text") or metadata.get("tldr") or content).strip()
    if entry.source_user == "remote_import" and isinstance(metadata.get("method"), dict):
        from opal.distributed.trial_selection import method_evidence
        summary = method_evidence(metadata, content)
        if not summary or len(summary) > MAX_SUMMARY_CHARS:
            # Do not let a truncated origin restriction authorize a thread association.
            return None
    if metadata.get("auto_captured") and not metadata.get("summary_text"):
        return None
    if not summary:
        return None
    item = EvidenceItem(
        entry_id=str(entry.entry_id),
        entry_type=str(entry.entry_type),
        source_user=str(getattr(entry, "source_user", "") or "system"),
        timestamp=str(getattr(entry, "timestamp", "") or ""),
        summary=_bounded_text(summary, MAX_SUMMARY_CHARS),
        dataset_refs=tuple(str(item)[:160] for item in (metadata.get("dataset_refs") or [])[:12]),
        entity_refs=tuple(str(item)[:80] for item in (metadata.get("entity_refs") or [])[:20]),
        pending_review=bool(metadata.get("pending_review")),
        cites=tuple(str(parent) for parent in (getattr(entry, "derived_from", None) or [])),
    )

    source = metadata.get("browser_contribution")
    if not isinstance(source, dict) or not str(metadata.get("publication_operation", "")).startswith("browser-command:"):
        return item
    change = dict(wording=content[:MAX_SUMMARY_CHARS], wording_complete=len(content) <= MAX_SUMMARY_CHARS,
                  previous_wording=_bounded_text(str(source.get("previous_text") or ""), MAX_SUMMARY_CHARS),
                  operation=metadata["publication_operation"], relation=metadata.get("relation") or source.get("action"),
                  rationale=source.get("reason"), target_id=source.get("target_id"),
                  target_version=source.get("target_token"), author=entry.source_user,
                  evidence_versions=source.get("evidence", []))
    return _BrowserEvidenceItem(**asdict(item), change=change)


class BrowserChangeNeedsReview(ValueError):
    """An unresolved authored change is held apart from unrelated work."""

    def __init__(self, reason, entry_ids):
        super().__init__(reason)
        self.entry_ids = tuple(sorted(set(entry_ids)))


def _authored_history(context, store, *, source_factory=None):
    """Rebuild current signed contributions from the last publication and their authoritative records."""
    if store is None or not hasattr(store, "get_publication"):
        return {}
    from opal.networking.pollinate_authored import _source
    from opal.knowledge.context_visibility import ContextEligibility
    eligibility = ContextEligibility(store, "system", "network", None, 512)
    history = {}
    for thread in context.existing_threads:
        with store.locked():
            rows = store._index.connection.execute(
                "SELECT m.entry_id,m.kind FROM members m JOIN entries e ON e.id=m.entry_id "
                "WHERE m.thread_id=? AND e.operation LIKE 'browser-command:%' "
                "AND e.type='interpretation' ORDER BY e.position LIMIT 81", (thread.thread_id,)).fetchall()
        if not rows:
            continue
        if len(rows) > MAX_EVIDENCE_ITEMS:
            raise BrowserChangeNeedsReview("Signed history exceeds the bounded review window.", [r[0] for r in rows])
        dispositions = {key:("material_update" if kind == "material" else "attach_non_material") for key, kind in rows}
        prior = store.get_publication("thread-version:" + thread.version, "thread")
        origin = prior.metadata.get("decision_origin", "") if prior else ""
        gap = prior.metadata.get("decision_gap", "") if prior else ""
        if not origin:
            for _ in range(12):
                if not prior or not prior.metadata.get("authored_sources"):
                    break
                previous = prior.metadata.get("previous_version")
                prior = store.get_publication("thread-version:" + str(previous), "thread")
            if prior and not prior.metadata.get("authored_sources"):
                origin = prior.metadata.get("synthesis", "")
                gap = prior.metadata.get("remaining_gap", "")
        entries = []
        for key in dispositions:
            record = eligibility.read(key)
            if record is not None and record.share_scope == "workspace" and not record.stale and eligibility.accepts(record):
                entries.append(record)
        if eligibility.exhausted:
            raise BrowserChangeNeedsReview("Signed history exceeds the bounded visibility check.", list(dispositions))
        items = _resolve_browser_changes(build_evidence_batch(entries), context, store, entries)
        current, basis = {}, {}
        for item in items:
            if not isinstance(item, _BrowserEvidenceItem) or item.change["status"] in {"unavailable", "superseded_revision"}:
                continue
            source = (source_factory or _source)(item, dispositions[item.entry_id])
            current[item.entry_id] = source
            basis.update({r["id"]:r for r in item.change.get("basis", ())})
        history[thread.thread_id] = dict(sources=current, basis=basis, origin=origin, gap=gap)
    return history


def _resolve_batch_evidence(evidence, context, store, entries):
    from opal.distributed.relay_evidence import shared_measurement_basis

    resolved = _resolve_browser_changes(evidence, context, store, entries)
    if store is None or not hasattr(store, "get_entry"):
        return resolved
    candidates = {row.entry_id for row in entries if row.source_user == "remote_import"
                  or any(row.metadata.get(key) for key in ("origin_method", "replacement_intent", "imported_execution_sha256"))}
    return tuple(replace(item, measurement_basis=shared_measurement_basis(store, store.get_entry(item.entry_id)))
                 if item.entry_id in candidates else item for item in resolved)


def _resolve_browser_changes(evidence, context, store, entries):
    """Compare a submitted change with the target the organizer can currently see."""
    if not any(isinstance(item, _BrowserEvidenceItem) for item in evidence):
        return evidence
    from opal.optimization.browser_record_reader import record_token, wording
    from opal.knowledge.context_visibility import ContextEligibility
    eligibility = ContextEligibility(store, "system", "network", None, 256) if store is not None else None
    locked = {entry.entry_id: entry for entry in entries}
    resolved = []
    for item in evidence:
        if not isinstance(item, _BrowserEvidenceItem):
            resolved.append(item)
            continue
        change = dict(item.change)
        target_id = change["target_id"]
        operation = change.pop("operation")
        if item.entry_id in locked:
            original = locked[item.entry_id]
            change["record_version"] = record_token(context.workspace_id, original)
            submitted = original.metadata["browser_contribution"]
            if submitted.get("actor") != item.source_user:
                raise BrowserChangeNeedsReview("Submitted actor and record author disagree.", [item.entry_id])
            if store is not None:
                receipt = store.get_publication(operation, "receipt", source_user=item.source_user)
                expected_id = target_id if submitted["action"] == "revise" else item.entry_id
                if (receipt is None or receipt.metadata.get("outcome") != "applied"
                        or receipt.metadata.get("target_id") != target_id
                        or receipt.metadata.get("actor") != item.source_user
                        or receipt.metadata.get("acknowledgement", {}).get("record_id") != expected_id):
                    raise BrowserChangeNeedsReview("The applied command does not authenticate this contribution.", [item.entry_id])
        change["target_threads"] = [thread.thread_id for thread in context.existing_threads
                                    if target_id in thread.material_evidence_ids or target_id in thread.observed_entry_ids]
        target = eligibility.read(target_id) if eligibility else locked.get(target_id)
        if (target is None or target.share_scope != "workspace" or target.stale
                or target.metadata.get("revoked") or (eligibility and not eligibility.accepts(target))):
            change["status"] = "unavailable"
        else:
            change["current_wording"] = _bounded_text(wording(target), MAX_SUMMARY_CHARS)
            if change["relation"] == "revise":
                current = target.metadata.get("browser_revision") == operation
                change["status"] = "current_revision" if current else "superseded_revision"
            elif record_token(context.workspace_id, target) == change["target_version"]:
                change["status"] = "current_target"
            else:
                change["status"] = "reassess_against_current_wording"
            change["current_version"] = record_token(context.workspace_id, target)
        basis = []
        for ref in change.get("evidence_versions", ()):
            record = eligibility.read(ref["id"]) if eligibility else locked.get(ref["id"])
            if record is None or record.share_scope != "workspace" or (eligibility and not eligibility.accepts(record)):
                continue
            if record_token(context.workspace_id, record) != ref.get("record_token"):
                continue
            source_text = wording(record)
            if record.entry_id == target_id or len(source_text) > MAX_SUMMARY_CHARS:
                continue
            condition_keys = ("condition", "conditions", "condition_id", "condition_refs", "experimental_condition")
            device_keys = ("device_id", "instrument_id", "sensor_id", "gauge_id", "probe_id")
            devices = {str(record.metadata[k]).strip().casefold() for k in device_keys if record.metadata.get(k)}
            basis.append(dict(id=record.entry_id, author=record.source_user, type=record.entry_type, version=ref["record_token"],
                              text=source_text, pending_review=bool(record.metadata.get("pending_review")),
                              condition_scoped=any(record.metadata.get(k) for k in condition_keys), device_ids=sorted(devices),
                              primary=not record.derived_from, independent=not record.derived_from and record.source_user != item.source_user))
        change["basis"] = basis
        resolved.append(replace(item, change=change))
    return tuple(resolved)


_BROWSER_POLICY = """
On every thread update choose a decision_step for that workstream. Use verify_affected_cases
when the decision concerns which units to inspect or release; separate_explanations when a
process change depends on distinguishing competing causes; verify_measurement for a
measurement reliability question; otherwise review_changed_premise. The publisher combines
this proposed next action with the specific decision and signed evidence. Use only the
four enum values in the schema.
Evaluate every thread in each change's target_threads. When independent decisions share a
premise that changed, update every affected owner, assigning one decision per owner.
Each browser disposition belongs on the changed claim's own thread, including attachments
and redundancies. Other workstreams with similar wording are separate. A redundant
decision requires the complete statement and all its supporting records already on
that thread. A fresh qualification or revision needs material_update on the owner.
Use a contradicted or unresolved challenge as attach_non_material on each owner; the
source-grounded challenge_assessment is supplied on the input. A corroborated challenge
may materially change a decision. Include the underlying batch measurements that
establish the change in the material evidence for each affected workstream.
Authored changes apply to the thread holding the target. Compare its published
synthesis with the change and cited measurements. The target's current wording
may already include its author's revision; this is the same edit, never independent
confirmation. An explicit threshold, measurement context or limitation absent from
that thread can be material even if another thread already mentions it. Keep other
threads unchanged unless their own scientific conclusion changes.
For a supported material change, assign material_update to the author's contribution
and to each batch measurement actually needed to establish the revised comparison.
Explain the change at the claim, including who contributed each material qualification.
Write the scientific synthesis and update_summary as self-contained scientific prose.
Keep aliases, names and claims about who said what out of prose. The publication
adds verified authors, exact quotations, relation labels and source links from
their records. Reference evidence aliases only in structured identifier fields.
When a cited measurement refutes a challenge, attach the challenge to its target
and describe who challenged what and why it fails beside the supported conclusion
when updating that thread. Never suggest an unseen version just because a version
token differs from an evidence alias. A version token identifies bytes, not evidence.
Reassess older qualifications against the current claim and available measurements.
Do not use unavailable targets or superseded revisions to establish a current claim.
A true duplicate already present with the same meaning, qualifications and support
on this thread can remain redundant. When target_threads is nonempty, a redundant
decision must identify the target where the full contribution is already represented. Matching another batch item or
another thread is insufficient. Unrelated edits need no material update.
"""


def _render_batch_prompt(
    context: BatchPollinateContext,
    evidence: tuple[EvidenceItem, ...],
    aliases_by_entry_id: dict[str, str],
    stand_ins: dict[str, tuple[str, ...]],
) -> str:
    prompt_evidence = [
        _prompt_evidence_item(item, aliases_by_entry_id, stand_ins)
        for item in evidence
    ]
    prompt_progress = [
        {
            **asdict(item),
            "evidence_entry_ids": _aliased_evidence_ids(
                item.evidence_entry_ids,
                aliases_by_entry_id,
            ),
        }
        for item in context.prior_progress
    ]
    instructions = _BATCH_PROMPT
    if any(isinstance(item, _BrowserEvidenceItem) for item in evidence):
        instructions = instructions.replace("Use the following key names", _BROWSER_POLICY + "\nUse the following key names")
    return instructions.format(
        project_description=_bounded_text(context.project_description, 4000),
        objectives=json.dumps([asdict(item) for item in context.objectives], indent=2),
        progress=json.dumps(prompt_progress, indent=2),
        threads=json.dumps([
            _thread_payload(item, aliases_by_entry_id)
            for item in context.existing_threads
        ], indent=2),
        evidence=json.dumps(prompt_evidence, indent=2),
    )


def _prompt_evidence_item(
    item: EvidenceItem,
    aliases_by_entry_id: dict[str, str],
    stand_ins: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    """An evidence item as the prompt shows it: aliased, with `cites` only when an alias is left to show."""
    payload = {key: value for key, value in asdict(item).items() if key != "cites"}
    if item.measurement_basis is None:
        payload.pop("measurement_basis", None)
    payload["entry_id"] = aliases_by_entry_id[item.entry_id]
    if isinstance(item, _BrowserEvidenceItem):
        change = dict(item.change)
        change.pop("operation", None)
        change["target_id"] = aliases_by_entry_id.get(change["target_id"])
        change["evidence_versions"] = [
            {"alias": aliases_by_entry_id.get(ref["id"]), "version": ref.get("record_token")}
            for ref in change["evidence_versions"]
        ]
        if change["relation"] == "challenges":
            from opal.networking.pollinate_authored import _stance
            change["challenge_assessment"] = _stance(item)[0]
        change["basis"] = [dict(alias=aliases_by_entry_id.get(r["id"]), text=r["text"], type=r["type"])
                           for r in change.get("basis", ())]
        payload["change"] = change
    cites = _cited_aliases(item.cites, aliases_by_entry_id, stand_ins)
    if cites:
        payload["cites"] = cites
    return payload


def _cited_aliases(
    cited_ids: tuple[str, ...],
    aliases_by_entry_id: dict[str, str],
    stand_ins: dict[str, tuple[str, ...]],
) -> list[str]:
    """Each cited ID as its alias; one with no alias as the aliases of its shown stand-ins; otherwise dropped.

    Direct aliases come before stand-ins, so a stand-in never crowds a direct citation out of the
    MAX_SHOWN_CITES shown. A raw entry ID never reaches the prompt.
    """
    direct = [aliases_by_entry_id[cited_id] for cited_id in cited_ids if cited_id in aliases_by_entry_id]
    standing_in = [aliases_by_entry_id[member]
                   for cited_id in cited_ids if cited_id not in aliases_by_entry_id
                   for member in stand_ins.get(cited_id, ()) if member in aliases_by_entry_id]
    return list(dict.fromkeys(direct + standing_in))[:MAX_SHOWN_CITES]


def _evidence_aliases(
    evidence: tuple[EvidenceItem, ...],
    context: BatchPollinateContext,
) -> dict[str, str]:
    aliases = {
        item.entry_id: f"E{index:03d}"
        for index, item in enumerate(evidence, start=1)
    }
    prior_ids = {
        entry_id
        for thread in context.existing_threads
        for entry_id in thread.material_evidence_ids + thread.observed_entry_ids
    }
    prior_ids.update(
        entry_id
        for progress in context.prior_progress
        for entry_id in progress.evidence_entry_ids
    )
    prior_ids.difference_update(aliases)
    aliases.update({
        entry_id: f"P{index:03d}"
        for index, entry_id in enumerate(sorted(prior_ids), start=1)
    })
    return aliases


def _aliased_evidence_ids(
    entry_ids: tuple[str, ...],
    aliases_by_entry_id: dict[str, str],
) -> list[str]:
    return [aliases_by_entry_id.get(entry_id, entry_id) for entry_id in entry_ids]


def _restore_evidence_ids(
    response: dict,
    aliases_by_entry_id: dict[str, str],
) -> dict:
    entry_id_by_alias = {
        alias: entry_id
        for entry_id, alias in aliases_by_entry_id.items()
    }
    restored = dict(response)
    restored["entry_decisions"] = [
        {
            **decision,
            "entry_id": _restore_evidence_id(decision.get("entry_id"), entry_id_by_alias),
        }
        for decision in response["entry_decisions"]
    ]
    restored["thread_updates"] = [
        {
            **update,
            "material_evidence_ids": _restore_evidence_id_list(
                update.get("material_evidence_ids", []),
                entry_id_by_alias,
            ),
        }
        for update in response["thread_updates"]
    ]
    restored["objective_progress"] = [
        {
            **progress,
            "evidence_entry_ids": _restore_evidence_id_list(
                progress.get("evidence_entry_ids", []),
                entry_id_by_alias,
            ),
        }
        for progress in response["objective_progress"]
    ]
    return restored


def _restore_evidence_id(value: Any, entry_id_by_alias: dict[str, str]) -> Any:
    return entry_id_by_alias.get(value, value)


def _restore_evidence_id_list(
    values: list[str],
    entry_id_by_alias: dict[str, str],
) -> list[str]:
    return [_restore_evidence_id(value, entry_id_by_alias) for value in values]


def _thread_payload(
    thread: ThreadState,
    aliases_by_entry_id: dict[str, str],
) -> dict[str, Any]:
    payload = asdict(thread)
    payload.pop("discovery_digest")
    payload["synthesis"] = _bounded_text(thread.synthesis, MAX_THREAD_CHARS)
    payload["open_question"] = _bounded_text(thread.open_question, 600)
    payload["material_evidence_ids"] = _aliased_evidence_ids(
        thread.material_evidence_ids,
        aliases_by_entry_id,
    )
    payload["observed_entry_ids"] = _aliased_evidence_ids(
        thread.observed_entry_ids[-40:],
        aliases_by_entry_id,
    )
    return payload


def _validate_batch_response(
    response: dict,
    evidence: tuple[EvidenceItem, ...],
    context: BatchPollinateContext,
) -> BatchPollinateResult:
    evidence_ids = {item.entry_id for item in evidence}
    existing_by_id = {thread.thread_id: thread for thread in context.existing_threads}
    objective_ids = {objective.objective_id for objective in context.objectives}
    decisions = _validate_decisions(response["entry_decisions"], evidence_ids, existing_by_id)
    updates, thread_states = _validate_updates(
        response["thread_updates"], decisions, evidence_ids,
        existing_by_id, objective_ids, context.workspace_id,
    )
    prior_evidence_ids = {
        entry_id
        for thread in context.existing_threads
        for entry_id in thread.material_evidence_ids + thread.observed_entry_ids
    }
    prior_evidence_ids.update(
        entry_id
        for progress in context.prior_progress
        for entry_id in progress.evidence_entry_ids
    )
    progress = _validate_progress(
        response["objective_progress"], objective_ids, evidence_ids | prior_evidence_ids,
    )
    return BatchPollinateResult(
        processed_entry_ids=tuple(item.entry_id for item in evidence),
        decisions=tuple(replace(decision, resolved_thread_id=(decision.thread_id or
                        _thread_id(context.workspace_id, decision.new_thread_key) if decision.new_thread_key
                        else decision.thread_id)) for decision in decisions),
        material_updates=updates,
        thread_states=thread_states,
        objective_progress=progress,
    )


def _validate_decisions(
    raw_decisions: list[dict],
    evidence_ids: set[str],
    existing_by_id: dict[str, ThreadState],
) -> tuple[EntryDecision, ...]:
    decisions_by_id = {}
    for raw in raw_decisions:
        decision = _validate_decision(raw, evidence_ids, existing_by_id)
        previous = decisions_by_id.setdefault(decision.entry_id, [])
        if decision in previous:
            continue
        if previous:
            related = {'material_update', 'attach_non_material', 'ignore_redundant'}
            conflicting = (decision.action not in related or any(item.action not in related for item in previous)
                           or not (decision.thread_id or decision.new_thread_key)
                           or any(not (item.thread_id or item.new_thread_key) for item in previous))
            same_target = any((item.thread_id, item.new_thread_key) == (decision.thread_id, decision.new_thread_key) for item in previous)
            if conflicting or same_target:
                raise ValueError(f'Entry decision is duplicated with conflicting content: {decision.entry_id}.')
        if len(previous) >= 3:
            raise ValueError('An entry may target at most three threads in one bounded batch')
        previous.append(decision)
    missing = evidence_ids - decisions_by_id.keys()
    if missing:
        raise ValueError(f'Entry decisions do not cover the batch; missing={sorted(missing)}.')
    return tuple(decision for entry_id in sorted(decisions_by_id) for decision in decisions_by_id[entry_id])


def _validate_decision(
    raw: dict,
    evidence_ids: set[str],
    existing_by_id: dict[str, ThreadState],
) -> EntryDecision:
    entry_id = raw["entry_id"]
    if entry_id not in evidence_ids:
        raise ValueError(f"Entry decision is unknown: {entry_id}.")
    action = raw["action"]
    thread_id = _none_if_blank(raw.get("thread_id"))
    new_key = _none_if_blank(raw.get("new_thread_key"))
    if action in {"material_update", "attach_non_material"}:
        if bool(thread_id) == bool(new_key):
            raise ValueError(f"Related decision for {entry_id} requires exactly one thread target.")
        if thread_id and thread_id not in existing_by_id:
            raise ValueError(f"Decision for {entry_id} names unknown thread {thread_id}.")
    elif action == "ignore_redundant":
        if new_key or (thread_id and thread_id not in existing_by_id):
            raise ValueError(
                f"Redundant decision for {entry_id} may cite only an existing thread."
            )
    elif thread_id or new_key:
        raise ValueError(f"Irrelevant decision for {entry_id} cannot name a thread.")
    reason = str(raw.get("reason") or "").strip()
    if not reason:
        raise ValueError(f"Decision for {entry_id} requires a reason.")
    return EntryDecision(entry_id, action, thread_id, new_key, reason)


def _validate_updates(
    raw_updates: list[dict],
    decisions: tuple[EntryDecision, ...],
    evidence_ids: set[str],
    existing_by_id: dict[str, ThreadState],
    objective_ids: set[str],
    workspace_id: str,
) -> tuple[tuple[ThreadUpdate, ...], tuple[ThreadState, ...]]:
    decision_targets = {
        (decision.thread_id, decision.new_thread_key, decision.entry_id)
        for decision in decisions
        if decision.action == "material_update"
    }
    states = dict(existing_by_id)
    updates = []
    seen_targets = set()
    now = datetime.now(timezone.utc).isoformat()
    for raw in raw_updates:
        existing_id = _none_if_blank(raw.get("thread_id"))
        new_key = _none_if_blank(raw.get("new_thread_key"))
        if bool(existing_id) == bool(new_key):
            raise ValueError("Thread update requires exactly one existing thread_id or new_thread_key.")
        if existing_id and existing_id not in existing_by_id:
            raise ValueError(f"Thread update names unknown thread {existing_id}.")
        thread_id = existing_id or _thread_id(workspace_id, str(new_key))
        target_key = (existing_id, new_key)
        if target_key in seen_targets:
            raise ValueError(f"Duplicate thread update target: {target_key}.")
        seen_targets.add(target_key)
        material_ids = tuple(dict.fromkeys(raw["material_evidence_ids"]))
        expected_material_ids = {
            entry_id
            for target_thread, target_new_key, entry_id in decision_targets
            if target_thread == existing_id and target_new_key == new_key
        }
        if not material_ids or set(material_ids) != expected_material_ids:
            raise ValueError(
                f"Material evidence for {thread_id} does not match entry decisions: "
                f"expected={sorted(expected_material_ids)} actual={sorted(material_ids)}."
            )
        if not set(material_ids) <= evidence_ids:
            raise ValueError(f"Thread update {thread_id} cites evidence outside the batch.")
        update_objectives = tuple(dict.fromkeys(raw["objective_ids"]))
        if not set(update_objectives) <= objective_ids:
            raise ValueError(f"Thread update {thread_id} has unknown objectives.")
        title = _required_text(raw, "title", 240)
        synthesis = _required_text(raw, "synthesis", 2000)
        open_question = _bounded_text(str(raw.get("open_question") or ""), 600)
        summary = _required_text(raw, "update_summary", 1000)
        remaining_gap = _bounded_text(str(raw.get("remaining_gap") or ""), 600)
        novelty = _bounded_score(raw["novelty"], "novelty")
        importance = _bounded_score(raw["scientific_importance"], "scientific_importance")
        actionability = _bounded_score(raw["actionability"], "actionability")
        previous = existing_by_id.get(thread_id)
        cumulative_material = tuple(dict.fromkeys(
            (previous.material_evidence_ids if previous else ()) + material_ids
        ))
        observed = _observed_ids_for_target(decisions, existing_id, new_key)
        cumulative_observed = tuple(dict.fromkeys(
            (previous.observed_entry_ids if previous else ()) + observed
        ))
        provisional = ThreadState(
            thread_id=thread_id,
            title=title,
            synthesis=synthesis,
            open_question=open_question,
            material_evidence_ids=cumulative_material,
            objective_ids=update_objectives,
            version="",
            updated_at=now,
            observed_entry_ids=cumulative_observed,
            remaining_gap=remaining_gap,
        )
        if raw.get("_checked_discovery"):
            encoded = json.dumps(raw["_checked_discovery"], sort_keys=True, separators=(",", ":")).encode()
            provisional = replace(provisional, discovery_digest=hashlib.sha256(encoded).hexdigest())
        version = material_version(provisional)
        state = ThreadState(**{**asdict(provisional), "version": version})
        if previous and version == previous.version:
            raise ValueError(f"Model emitted a material update with unchanged state for {thread_id}.")
        states[thread_id] = state
        priority = round(0.4 * importance + 0.35 * novelty + 0.25 * actionability, 6)
        updates.append(ThreadUpdate(
            thread_id=thread_id,
            authored_sources=tuple(raw.get("_authored_sources", ())),
            decision_origin=raw.get("_decision_origin", ""),
            decision_gap=raw.get("_decision_gap", ""),
            discovery=raw.get("_checked_discovery"),
            previous_version=previous.version if previous else None,
            material_version=version,
            title=title,
            synthesis=synthesis,
            open_question=open_question,
            change_type=raw["change_type"],
            update_summary=summary,
            material_evidence_ids=material_ids,
            objective_ids=update_objectives,
            novelty=novelty,
            scientific_importance=importance,
            actionability=actionability,
            priority=priority,
            remaining_gap=remaining_gap,
            created_at=now,
        ))
    material_targets = {(thread_id, new_key) for thread_id, new_key, _ in decision_targets}
    if seen_targets != material_targets:
        raise ValueError(
            f"Thread updates do not cover material decisions; missing={sorted(material_targets-seen_targets)}."
        )
    for decision in decisions:
        if decision.action != 'attach_non_material':
            continue
        target = decision.thread_id or _thread_id(workspace_id, str(decision.new_thread_key))
        if target not in states:
            raise ValueError('Attachment target must already exist or be created by a material update')
        previous = states[target]
        observed = tuple(dict.fromkeys((*previous.observed_entry_ids, decision.entry_id)))
        states[target] = replace(previous, observed_entry_ids=observed)
    ordered_updates = tuple(sorted(updates, key=lambda item: (-item.priority, item.thread_id)))
    ordered_states = tuple(sorted(states.values(), key=lambda item: item.thread_id))
    return ordered_updates, ordered_states


def _validate_progress(
    raw_progress: list[dict],
    objective_ids: set[str],
    allowed_evidence_ids: set[str],
) -> tuple[ObjectiveProgress, ...]:
    progress = []
    seen = set()
    for raw in raw_progress:
        objective_id = raw["objective_id"]
        if objective_id not in objective_ids or objective_id in seen:
            raise ValueError(f"Progress objective is unknown or duplicated: {objective_id}.")
        seen.add(objective_id)
        cited = tuple(dict.fromkeys(raw["evidence_entry_ids"]))
        unknown_evidence_ids = sorted(set(cited) - allowed_evidence_ids)
        if unknown_evidence_ids:
            preview = [
                _bounded_text(str(entry_id), 200)
                for entry_id in unknown_evidence_ids[:8]
            ]
            omitted = len(unknown_evidence_ids) - len(preview)
            omitted_note = f" (+{omitted} more)" if omitted else ""
            raise ValueError(
                f"Progress for {objective_id} cites unknown evidence: "
                f"{preview}{omitted_note}."
            )
        progress.append(ObjectiveProgress(
            objective_id=objective_id,
            status=raw["status"],
            summary=_required_text(raw, "summary", 1200),
            unresolved_gaps=tuple(_bounded_text(str(item), 500) for item in raw["unresolved_gaps"][:12]),
            evidence_entry_ids=cited,
        ))
    if seen != objective_ids:
        raise ValueError(f"Progress does not cover every objective; missing={sorted(objective_ids-seen)}.")
    return tuple(sorted(progress, key=lambda item: item.objective_id))


def _observed_ids_for_target(
    decisions: tuple[EntryDecision, ...],
    thread_id: str | None,
    new_key: str | None,
) -> tuple[str, ...]:
    return tuple(
        decision.entry_id
        for decision in decisions
        if decision.thread_id == thread_id
        and decision.new_thread_key == new_key
        and decision.action in {"material_update", "attach_non_material"}
    )


def _publish_updates(
    store: Any,
    updates: tuple[ThreadUpdate, ...],
    thread_states: tuple[ThreadState, ...],
    objective_progress: tuple[ObjectiveProgress, ...],
    *, audience_basis: str | None = None, planning: PublicationBasis | None = None,
) -> tuple[str, ...]:
    states_by_thread = {state.thread_id: state for state in thread_states}
    published = []
    for update in updates:
        operation = 'thread-version:' + update.material_version
        existing = store.get_publication(operation, 'thread')
        if existing is not None and planning is None:
            published.append(existing.entry_id)
            continue
        state = states_by_thread.get(update.thread_id)
        if state is None:
            raise ValueError(f"Missing durable state for updated thread {update.thread_id}.")
        authored_refs = [ref for source in update.authored_sources for ref in [source["id"], *source.get("basis_ids", ())]]
        refs = list(dict.fromkeys([*update.material_evidence_ids, *authored_refs]))
        if update.discovery:
            refs.append(update.discovery["objective_ref"]["revision"])
        if planning is None:
            previous = store.get_publication('thread-version:' + str(update.previous_version), 'thread')
            if previous is not None:
                refs.append(previous.entry_id)
        else:
            if update.previous_version:
                refs.append(planning.previous[update.thread_id])
            if planning.supplement:
                refs.append(planning.supplement)
            refs.extend(planning.terminology)
            refs = list(dict.fromkeys(refs))
        dependencies = list(dict.fromkeys([*refs, *planning.exposures])) if planning else refs
        pending = [key for key in dependencies if store.get_entry(key).metadata.get("pending_review")]
        output = dict(
            output_id='thread', entry_type="thread",
            content=update.update_summary,
            derived_from=refs,
            metadata={
                **({"federation_reader_version": 1, "federation_input_ids": [audience_basis]} if audience_basis else {}),
                "authored_sources": list(update.authored_sources),
                "decision_origin": update.decision_origin,
                "decision_gap": update.decision_gap,
                **({"discovery": update.discovery} if update.discovery else {}),
                "origin": "pollinate_batch",
                "schema_version": 2,
                "pending_review": bool(pending),
                "validation_status": "generated",
                "thread_id": update.thread_id,
                "previous_version": update.previous_version,
                "material_version": update.material_version,
                "title": update.title,
                "synthesis": update.synthesis,
                "open_question": update.open_question,
                "change_type": update.change_type,
                "objective_ids": list(update.objective_ids),
                "novelty": update.novelty,
                "scientific_importance": update.scientific_importance,
                "actionability": update.actionability,
                "priority": update.priority,
                "remaining_gap": update.remaining_gap,
                "thread_state": {**asdict(state),
                                 "material_evidence_ids": list(update.material_evidence_ids),
                                 "observed_entry_ids": list(update.material_evidence_ids)},
                "objective_progress": [asdict(item) for item in objective_progress],
            },
        )
        if planning:
            output["metadata"].update(
                planning_version=1, inherited_pending_ids=pending,
                federation_reader_version=1, federation_input_ids=list(planning.exposures),
                pollinate_result_id=planning.result_id,
            )
            if update.supersedes is not None:
                output["metadata"]["supersedes"] = list(update.supersedes)
        entry_id = store.publish(operation, [output], source_user='system')[0]
        published.append(entry_id)
    return tuple(published)


def _rebuild_batch_state(store: Any) -> dict[str, Any]:
    from opal.knowledge.thread_memory import _shared
    latest: dict[str, tuple[str, ThreadState]] = {}
    latest_progress: tuple[ObjectiveProgress, ...] = ()
    latest_progress_at = ""
    for entry in store.read_entries(entry_type="thread"):
        metadata = entry.metadata or {}
        if metadata.get("origin") != "pollinate_batch" or not _shared(store, entry.entry_id):
            continue
        raw_state = metadata.get("thread_state")
        if not isinstance(raw_state, dict):
            continue
        state = ThreadState(**_tuple_fields(raw_state, {
            "material_evidence_ids", "objective_ids", "observed_entry_ids",
        }))
        current = latest.get(state.thread_id)
        if current is None or entry.timestamp > current[0]:
            latest[state.thread_id] = (entry.timestamp, state)
        raw_progress = metadata.get("objective_progress")
        if isinstance(raw_progress, list) and entry.timestamp > latest_progress_at:
            latest_progress = tuple(ObjectiveProgress(**_tuple_fields(item, {
                "unresolved_gaps", "evidence_entry_ids",
            })) for item in raw_progress if all(store._index.federation_permits(key, "") and _shared(store, key)
                                                for key in item.get("evidence_entry_ids", ())))
            latest_progress_at = entry.timestamp
    threads = tuple(sorted(
        (timestamp_and_state[1] for timestamp_and_state in latest.values()),
        key=lambda state: state.thread_id,
    ))
    return {
        "threads": threads,
        "objective_progress": latest_progress,
        "saved_at": latest_progress_at,
    }


def _empty_batch_state() -> dict[str, tuple[Any, ...]]:
    return {"threads": (), "objective_progress": ()}


def _state_from_payload(payload: dict[str, Any]) -> dict[str, tuple[Any, ...]]:
    return {
        "threads": tuple(ThreadState(**_tuple_fields(item, {
            "material_evidence_ids", "objective_ids", "observed_entry_ids",
        })) for item in payload.get("threads", [])),
        "objective_progress": tuple(ObjectiveProgress(**_tuple_fields(item, {
            "unresolved_gaps", "evidence_entry_ids",
        })) for item in payload.get("objective_progress", [])),
    }


def _thread_id(workspace_id: str, new_thread_key: str) -> str:
    normalized = new_thread_key.strip()
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalized):
        raise ValueError(
            "new_thread_key must be a stable lowercase kebab-case identifier."
        )
    digest = hashlib.sha256(f"pollinate-batch-v1:{workspace_id}:{normalized}".encode()).hexdigest()[:16]
    return f"thread_{digest}"


def _required_text(raw: dict, key: str, limit: int) -> str:
    value = _bounded_text(str(raw.get(key) or ""), limit)
    if not value:
        raise ValueError(f"{key} must be non-empty.")
    return value


def _bounded_score(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not boolean.")
    score = float(value)
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"{name} must be in [0,1], got {score}.")
    return score


def _bounded_text(value: str, limit: int) -> str:
    return " ".join(value.split())[:limit]


def _none_if_blank(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _batch_state_path(workspace_root: Path | str) -> Path:
    return Path(workspace_root) / "pollinate" / "batch_state.json"


def _tuple_fields(payload: dict, names: set[str]) -> dict:
    converted = dict(payload)
    for name in names:
        converted[name] = tuple(converted.get(name, []))
    return converted


__all__ = [
    "BatchPollinateContext",
    "BatchPollinateResult",
    "EntryDecision",
    "EvidenceItem",
    "ObjectiveProgress",
    "ProjectObjective",
    "ThreadState",
    "ThreadUpdate",
    "build_evidence_batch",
    "load_batch_state",
    "material_version",
    "publish_batch_result",
    "publish_thread_updates",
    "run_batch_pollination",
    "save_batch_state",
]

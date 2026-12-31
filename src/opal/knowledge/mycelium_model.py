"""Build, seed and reconcile the project's scientific model graph.

The model is a graph kept in the Knowledge Store. Its nodes are `concept` entries,
existing `open_question` entries and Pollinate thread versions; its edges are
`relationship` entries whose metadata names `source_id`, `target_id` and a
`predicate`. Objectives are read from project configuration, never copied.

Only `reconcile` calls the LLM. Every other function reads, validates, persists or
renders records deterministically. Model rows are published as `system` under
operations starting `mycelium-model:`, which keeps them out of Pollinate's
candidate slice and full-text ranking. Receipts under
`{workspace}/mycelium_model/runs/` record consumed input, saved proposals, approval
holds, seed mappings and completed effects, so interrupted work resumes without a
second LLM call. Model execution in a workspace is serialized by `model_lock`.
The worker's planning_questions.publish_question writes its own receipt in the
same staged Knowledge Store transaction as its provisional question and links.

Entry points: build_model_view, apply_seed, reconcile, apply_changes,
render_model_markdown. approve_run and resume_saved_runs complete held and
interrupted work; mycelium_model_runtime selects input and drives the worker step.
qualification_index tells other readers which records later evidence challenges
or refines.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import tempfile
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

from opal.knowledge.knowledge_store import revised_text
from opal.knowledge.planning_integrity import intact


log = logging.getLogger(__name__)

ORIGIN = "mycelium_model"
OPERATION_PREFIX = "mycelium-model:"
SYSTEM_WRITER = "system"
PREDICATES = (
    "concerns", "subtopic_of", "addresses", "requires",
    "supports", "challenges", "refines", "related_to",
)
RESULT_PREDICATES = ("supports", "challenges", "refines")
# Index-derived keys: a model row carrying one would alter thread membership state.
RESERVED_METADATA_KEYS = ("membership_changes", "processed_entry_ids", "thread_state")
MAX_PUBLISH_OUTPUTS = 100
MAX_VIEW_SUMMARY_CHARS = 500
_REF_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_RUN_ID_PATTERN = re.compile(r"\d{8}T\d{12}Z-[0-9a-f]{8}")
_EDGE_DISPOSITIONS = ("transfer", "cease")


class ModelError(ValueError):
    """A seed, proposal or approval cannot be applied as written."""


class ModelBusy(RuntimeError):
    """Another caller holds this workspace's model lock."""


@dataclass(frozen=True)
class ModelView:
    """Viewer-scoped snapshot of the current scientific model."""

    viewer: str
    objectives: tuple[dict, ...]
    concepts: tuple[dict, ...]
    questions: tuple[dict, ...]
    threads: tuple[dict, ...]
    edges: tuple[dict, ...]
    records: dict[str, dict] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Reading the model
# ---------------------------------------------------------------------------


def build_model_view(store, project_config, user_id: str) -> ModelView:
    """Read the current model visible to one viewer; performs no writes."""
    objectives = tuple(project_config.project_objectives) if project_config is not None else ()
    with store.locked():
        concepts = _read_concepts(store, user_id)
        questions = _read_questions(store, user_id)
        threads = _read_latest_threads(store, user_id)
        edges = _read_edges(store, user_id, {thread["thread_id"]: thread for thread in threads})
        node_ids = ({item["entry_id"] for item in concepts} | {item["entry_id"] for item in questions}
                    | {thread["entry_id"] for thread in threads})
        records = _read_linked_records(store, user_id, edges, node_ids)
        from opal.knowledge.scientific_premises import premise_state
        premises = premise_state(store)
        for row in (*concepts, *questions, *threads, *records.values()):
            row.update(premises.qualification(row["entry_id"], user_id))
    return ModelView(user_id, objectives, concepts, questions, threads, edges, records)


def _accessible(store, entry_id: str, viewer: str) -> bool:
    """Whether the viewer may see an entry and its ancestry. The system viewer, used for reconciliation and
    application, sees shared sources only, so private rows never reach a prompt or a model row."""
    visible, private_source = store._index.lineage_access(entry_id, viewer, honor_revocation=True)
    return visible and not (viewer == SYSTEM_WRITER and private_source) and intact(store, entry_id)


def _visible_rows(store, where: str, params: tuple, viewer: str) -> list[dict]:
    rows = store._index.rows(where + " AND (scope!='private' OR user=?)", (*params, viewer))
    rows = [row for row in rows if _accessible(store, row["id"], viewer)]
    return store._index.read(rows)


def _read_concepts(store, viewer: str) -> tuple[dict, ...]:
    concepts = []
    for record in _visible_rows(store, "type='concept' AND active=1", (), viewer):
        name, definition = _split_concept_content(record["content"])
        concepts.append(dict(entry_id=record["entry_id"], name=name, definition=definition,
                             **_row_attribution(record)))
    return tuple(concepts)


def _read_questions(store, viewer: str) -> tuple[dict, ...]:
    return tuple(dict(entry_id=record["entry_id"], text=_current_wording(record).strip(), **_row_attribution(record))
                 for record in _visible_rows(store, "type='open_question' AND active=1", (), viewer))


def _current_wording(record: dict) -> str:
    """An index row's text in its author's latest wording: a merge's revision, else its content."""
    return revised_text(record["entry_type"], record.get("metadata")) or record["content"]


def _read_latest_threads(store, viewer: str) -> tuple[dict, ...]:
    store._index.ensure()
    rows = store._index.connection.execute(
        "SELECT t.thread_id, t.entry_id, t.position, t.state FROM thread_latest t "
        "JOIN entries e ON e.id=t.entry_id "
        "WHERE e.active=1 AND (e.scope!='private' OR e.user=?) ORDER BY t.position",
        (viewer,)).fetchall()
    threads = []
    for row in rows:
        if not _accessible(store, row["entry_id"], viewer):
            continue
        from opal.distributed.federation_readers import observe_worker_sources
        observe_worker_sources(store._index, [dict(entry_id=row["entry_id"])])
        state = json.loads(row["state"])
        threads.append(dict(
            thread_id=row["thread_id"], entry_id=row["entry_id"], position=row["position"],
            title=str(state.get("title", "")), open_question=str(state.get("open_question", "")),
            synthesis=str(state.get("synthesis", "")), remaining_gap=str(state.get("remaining_gap", "")),
            material_version=str(state.get("version", "")),
        ))
    return tuple(threads)


# Current edges written by a researcher or by the model. active=1 drops a stale or revoked
# row; the operation clause drops Pollinate's published bookkeeping relationships.
_EDGE_ROWS = ("type='relationship' AND active=1 "
              f"AND (operation IS NULL OR operation LIKE '{OPERATION_PREFIX}%')")

# The predicates by which later evidence qualifies a record a reader opens.
QUALIFYING_PREDICATES = ("challenges", "refines")


def _read_edges(store, viewer: str, latest_threads: dict[str, dict]) -> tuple[dict, ...]:
    """Read researcher and model edges; Pollinate's published bookkeeping rows are excluded."""
    edges = []
    for record in _visible_rows(store, _EDGE_ROWS, (), viewer):
        metadata = record.get("metadata") or {}
        if metadata.get("predicate") not in PREDICATES:
            continue
        endpoints = _visible_endpoints(store, viewer, metadata.get("source_id"), metadata.get("target_id"))
        if endpoints is None:
            continue
        source, target = endpoints
        edges.append(dict(
            entry_id=record["entry_id"], source_id=source.entry_id, target_id=target.entry_id,
            predicate=metadata["predicate"], rationale=record["content"].strip(),
            derived_from=list(record.get("derived_from") or []),
            source_thread_id=_thread_id_of(source), target_thread_id=_thread_id_of(target),
            needs_reassessment=_reassessment_reasons(store, record, source, target, latest_threads),
            **_row_attribution(record),
        ))
    return tuple(edges)


def qualification_index(store, viewer: str) -> dict[str, list[dict]]:
    """Map each record the viewer can see to the current links that challenge or refine it, newest first.

    A link counts only when the viewer can see the link, its source and its target, by the same rules as
    the model's own edges, and when neither the link nor its source is stale or revoked. A record with no
    such link has no key, so a source the viewer may not see is never named.
    """
    index: dict[str, list[dict]] = {}
    with store.locked():
        records = _visible_rows(store, _EDGE_ROWS, (), viewer)
        for record in reversed(records):
            metadata = record.get("metadata") or {}
            if metadata.get("predicate") not in QUALIFYING_PREDICATES:
                continue
            endpoints = _visible_endpoints(store, viewer, metadata.get("source_id"), metadata.get("target_id"))
            if endpoints is None:
                continue
            source, target = endpoints
            if source.stale or (source.metadata or {}).get("revoked"):
                continue
            index.setdefault(target.entry_id, []).append(dict(
                relationship_id=record["entry_id"], predicate=metadata["predicate"],
                source_id=source.entry_id, rationale=record["content"].strip(),
                pending_review=bool(metadata.get("pending_review")),
            ))
    return index


def _visible_endpoints(store, viewer: str, source_id: Any, target_id: Any):
    """Return both endpoint entries, or None when either is missing or hidden from the viewer."""
    endpoints = []
    for entry_id in (source_id, target_id):
        if not isinstance(entry_id, str) or not entry_id:
            return None
        entry = _model_record(store, entry_id, viewer)
        if entry is None:
            return None
        endpoints.append(entry)
    return tuple(endpoints)


def _model_record(store, entry_id: str, viewer: str):
    """A link or historical membership cannot turn a planning event into scientific evidence."""
    if not _accessible(store, entry_id, viewer):
        return None
    entry = store.get_visible_entry(entry_id, viewer)
    if entry is None or str((entry.metadata or {}).get("publication_operation")).startswith("mycelium-plan:"):
        return None
    return entry


def _reassessment_reasons(store, record: dict, source, target, latest_threads: dict[str, dict]) -> list[str]:
    reasons = []
    for role, endpoint in (("source", source), ("target", target)):
        if endpoint.stale or (endpoint.metadata or {}).get("revoked"):
            reasons.append(f"{role} record {endpoint.entry_id} is stale")
        thread_id = _thread_id_of(endpoint)
        latest = latest_threads.get(thread_id) if thread_id else None
        if thread_id and (latest is None or latest["entry_id"] != endpoint.entry_id):
            reasons.append(f"{role} cites an earlier version of thread {thread_id}; not validated against the latest")
    for parent_id in record.get("derived_from") or []:
        try:
            parent = store.get_entry(parent_id)
        except KeyError:
            reasons.append(f"provenance record {parent_id} is unavailable")
            continue
        if parent.stale:
            reasons.append(f"provenance record {parent_id} is stale")
    return reasons


def _read_linked_records(store, viewer: str, edges: tuple[dict, ...], node_ids: set[str]) -> dict[str, dict]:
    linked = []
    for edge in edges:
        linked.extend([edge["source_id"], edge["target_id"], *edge["derived_from"]])
    records = {}
    for entry_id in dict.fromkeys(linked):
        if entry_id in node_ids or entry_id in records:
            continue
        entry = _model_record(store, entry_id, viewer)
        if entry is not None:
            records[entry_id] = _record_summary(entry)
    return records


def _record_summary(entry) -> dict:
    metadata = entry.metadata or {}
    # A revision comes before a stored summary, which was written from the old wording.
    summary = str(revised_text(entry.entry_type, metadata) or metadata.get("summary_text")
                  or metadata.get("tldr") or entry.content).strip()
    return dict(entry_id=entry.entry_id, entry_type=entry.entry_type, source_user=entry.source_user,
                summary=summary[:MAX_VIEW_SUMMARY_CHARS], stale=bool(entry.stale),
                thread_id=_thread_id_of(entry))


def _row_attribution(record: dict) -> dict:
    metadata = record.get("metadata") or {}
    return dict(source_user=record["source_user"], origin=metadata.get("origin"),
                pending_review=bool(metadata.get("pending_review")))


def _thread_id_of(entry) -> str | None:
    if entry.entry_type != "thread":
        return None
    metadata = entry.metadata or {}
    state = metadata.get("thread_state") if isinstance(metadata.get("thread_state"), dict) else {}
    return metadata.get("thread_id") or state.get("thread_id")


def _split_concept_content(content: str) -> tuple[str, str]:
    lines = content.strip().splitlines()
    return (lines[0].strip() if lines else ""), "\n".join(lines[1:]).strip()


def _node_key(entry_id: str, thread_id: str | None) -> str:
    """Group thread versions under one node so an earlier version does not count as a new endpoint."""
    return f"thread:{thread_id}" if thread_id else entry_id


# ---------------------------------------------------------------------------
# Topic views and rendering
# ---------------------------------------------------------------------------


def topic_view(view: ModelView, entry_id: str) -> ModelView:
    """Restrict a view to one concept, question or thread and its direct connections."""
    focus = _focus_key(view, entry_id)
    edges = tuple(edge for edge in view.edges
                  if focus in (_node_key(edge["source_id"], edge["source_thread_id"]),
                               _node_key(edge["target_id"], edge["target_thread_id"])))
    keep = {focus}
    for edge in edges:
        keep.add(_node_key(edge["source_id"], edge["source_thread_id"]))
        keep.add(_node_key(edge["target_id"], edge["target_thread_id"]))
    linked = {edge_id for edge in edges for edge_id in (edge["source_id"], edge["target_id"], *edge["derived_from"])}
    return ModelView(
        viewer=view.viewer, objectives=view.objectives,
        concepts=tuple(item for item in view.concepts if item["entry_id"] in keep),
        questions=tuple(item for item in view.questions if item["entry_id"] in keep),
        threads=tuple(item for item in view.threads if f"thread:{item['thread_id']}" in keep),
        edges=edges,
        records={key: value for key, value in view.records.items() if key in linked},
    )


def _focus_key(view: ModelView, entry_id: str) -> str:
    for thread in view.threads:
        if entry_id in (thread["thread_id"], thread["entry_id"]):
            return f"thread:{thread['thread_id']}"
    for edge in view.edges:
        for endpoint, thread_id in ((edge["source_id"], edge["source_thread_id"]),
                                    (edge["target_id"], edge["target_thread_id"])):
            if entry_id == endpoint:
                return _node_key(endpoint, thread_id)
    if any(item["entry_id"] == entry_id for item in (*view.concepts, *view.questions)):
        return entry_id
    raise ModelError(f"Topic {entry_id!r} is not a visible concept, question or thread in the model.")


def model_view_json(view: ModelView) -> dict:
    """Return the view as plain JSON-ready data."""
    return asdict(view)


def render_model_markdown(model_view: ModelView) -> str:
    """Render a view deterministically; definitions and links point back to original records."""
    view = model_view
    labels = _node_labels(view)
    lines = ["# Scientific model", "", "## Objectives"]
    lines.extend(_objective_lines(view.objectives) or ["- None configured."])
    lines.extend(["", "## Concepts"])
    if not view.concepts:
        lines.append("- None yet.")
    for concept in view.concepts:
        lines.extend(["", f"### {concept['name']} (`ctx:{concept['entry_id']}`){_review_badge(concept)}"])
        if concept["definition"]:
            lines.append(concept["definition"])
        lines.extend(_edge_lines(view, concept["entry_id"], labels))
    lines.extend(["", "## Questions"])
    if not view.questions and not view.threads:
        lines.append("- None yet.")
    for question in view.questions:
        lines.extend(["", f"### {_first_line(question['text'])} (`ctx:{question['entry_id']}`){_review_badge(question)}"])
        lines.extend(_edge_lines(view, question["entry_id"], labels))
    for thread in view.threads:
        title = thread["open_question"] or thread["title"]
        lines.extend(["", f"### Thread: {title} (`ctx:{thread['entry_id']}`){_review_badge(thread)}"])
        if thread["synthesis"]:
            lines.append(thread["synthesis"])
        if thread["remaining_gap"]:
            lines.append(f"Remaining gap: {thread['remaining_gap']}")
        lines.extend(_edge_lines(view, f"thread:{thread['thread_id']}", labels))
    if view.records:
        lines.extend(["", "## Linked records"])
        for record in sorted(view.records.values(), key=lambda item: item["entry_id"]):
            stale = " (stale)" if record["stale"] else ""
            lines.append(f"- `ctx:{record['entry_id']}` {record['entry_type']} by {record['source_user']}{stale}{_review_badge(record)}: "
                         f"{_first_line(record['summary'])}")
    return "\n".join(lines) + "\n"


def _objective_lines(objectives: tuple[dict, ...]) -> list[str]:
    return [f"- **{item['id']}** ({item.get('priority', 'medium')}): {item['outcome']}" for item in objectives]


def _node_labels(view: ModelView) -> dict[str, str]:
    labels = {item["entry_id"]: item["name"] for item in view.concepts}
    labels.update({item["entry_id"]: _first_line(item["text"]) for item in view.questions})
    labels.update({f"thread:{item['thread_id']}": item["open_question"] or item["title"] for item in view.threads})
    labels.update({key: f"{item['entry_type']}: {_first_line(item['summary'])}" for key, item in view.records.items()})
    return labels


def _edge_lines(view: ModelView, node_key: str, labels: dict[str, str]) -> list[str]:
    lines = []
    for edge in view.edges:
        source_key = _node_key(edge["source_id"], edge["source_thread_id"])
        target_key = _node_key(edge["target_id"], edge["target_thread_id"])
        if node_key not in (source_key, target_key):
            continue
        if node_key == source_key:
            other_key, other_id, phrase = target_key, edge["target_id"], f"{edge['predicate']} →"
        else:
            other_key, other_id, phrase = source_key, edge["source_id"], f"← {edge['predicate']}"
        other = labels.get(other_key) or labels.get(other_id) or other_id
        line = f"- {phrase} {_first_line(other)} (`ctx:{other_id}`){_review_badge(edge)}: {_first_line(edge['rationale'])}"
        if edge["needs_reassessment"]:
            line += " — needs reassessment: " + "; ".join(edge["needs_reassessment"])
        lines.append(line)
    return lines


def _review_badge(item: dict) -> str:
    review = " [pending review]" if item.get("pending_review") else ""
    return review + (" [basis changed]" if item.get("basis_changed") else "")


def _first_line(text: str) -> str:
    stripped = str(text).strip()
    return stripped.splitlines()[0] if stripped else ""


# ---------------------------------------------------------------------------
# Receipts and the workspace model lock
# ---------------------------------------------------------------------------


class RunReceipt:
    """One run's durable record, replaced atomically at each lifecycle step."""

    def __init__(self, path: Path, data: dict):
        self.path = path
        self.data = data

    @classmethod
    def create(cls, workspace_root: Path, kind: str, status: str, **fields) -> "RunReceipt":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
        receipt = cls(runs_dir(workspace_root) / f"{run_id}.json",
                      dict(run_id=run_id, kind=kind, status=status, created_at=_now_iso(), **fields))
        receipt.save()
        return receipt

    @classmethod
    def load(cls, workspace_root: Path, run_id: str) -> "RunReceipt":
        if not _RUN_ID_PATTERN.fullmatch(run_id):
            raise ModelError(f"Invalid run id {run_id!r}")
        path = runs_dir(workspace_root) / f"{run_id}.json"
        if not path.exists():
            raise ModelError(f"No scientific-model run {run_id!r}")
        return cls(path, json.loads(path.read_text()))

    @property
    def run_id(self) -> str:
        return self.data["run_id"]

    @property
    def operation(self) -> str:
        return f"{OPERATION_PREFIX}run:{self.run_id}"

    def save(self) -> None:
        self.data["updated_at"] = _now_iso()
        write_json_atomic(self.path, self.data)


def runs_dir(workspace_root: Path) -> Path:
    return Path(workspace_root) / "mycelium_model" / "runs"


def load_receipts(workspace_root: Path) -> list[RunReceipt]:
    """Every receipt in run order (run IDs begin with a UTC timestamp)."""
    directory = runs_dir(workspace_root)
    if not directory.exists():
        return []
    paths = sorted(path for path in directory.glob("*.json") if _RUN_ID_PATTERN.fullmatch(path.stem))
    return [RunReceipt(path, json.loads(path.read_text())) for path in paths]


def workspace_root_of(store) -> Path:
    return Path(store.store_path).parent


_LOCKS_GUARD = threading.Lock()
_LOCKS: dict[str, threading.Lock] = {}


@contextmanager
def model_lock(workspace_root: Path) -> Iterator[None]:
    """Serialize model execution in a workspace across threads and processes without waiting.

    Raises ModelBusy instead of blocking, because the holder may be inside an LLM call.
    """
    path = Path(workspace_root) / "mycelium_model" / "model.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCKS_GUARD:
        thread_lock = _LOCKS.setdefault(str(path.resolve()), threading.Lock())
    if not thread_lock.acquire(blocking=False):
        raise ModelBusy("Scientific-model work is already running for this workspace.")
    try:
        with path.open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ModelBusy("Another process is running scientific-model work for this workspace.") from error
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
    finally:
        thread_lock.release()


def replacement_map(receipts: list[RunReceipt]) -> dict[str, str]:
    """Old-to-new entry IDs from every applied replacement, in run order."""
    replacements = {}
    for receipt in receipts:
        for item in receipt.data.get("replacements", []):
            replacements[item["old"]] = item["new"]
    return replacements


def current_entry(entry_id: str, replacements: dict[str, str]) -> str:
    seen = set()
    while entry_id in replacements and entry_id not in seen:
        seen.add(entry_id)
        entry_id = replacements[entry_id]
    return entry_id


def current_seed_mapping(receipts: list[RunReceipt]) -> dict[str, str]:
    """Each seed reference's current entry, following later replacements from any run."""
    mapping = {}
    for receipt in receipts:
        if receipt.data.get("kind") == "seed":
            mapping.update(receipt.data.get("seed_mapping", {}))
    replacements = replacement_map(receipts)
    return {ref: current_entry(entry_id, replacements) for ref, entry_id in mapping.items()}


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Seed validation and application
# ---------------------------------------------------------------------------

_SEED_KINDS = ("existing", "concept", "open_question", "relationship")
_SEED_FIELDS = {
    "existing": {"ref", "kind", "entry_id", "basis", "source_passages"},
    "concept": {"ref", "kind", "content", "basis", "source_passages", "derived_from"},
    "open_question": {"ref", "kind", "content", "basis", "source_passages", "derived_from"},
    "relationship": {"ref", "kind", "content", "basis", "source_passages", "derived_from",
                     "source", "target", "predicate", "result_status"},
}


def validate_seed(seed: Any) -> tuple[dict, ...]:
    """Check seed structure and references; return items with existing records first and edges last.

    Raises ModelError listing every problem. Whether the seed represents the study is
    the researcher's review, not this check.
    """
    if not isinstance(seed, dict) or set(seed) - {"items"} or not isinstance(seed.get("items"), list):
        raise ModelError('A seed is an object with exactly one key, "items", holding a list.')
    problems, refs = [], {}
    for index, item in enumerate(seed["items"]):
        problems.extend(_seed_item_problems(index, item, refs))
        if isinstance(item, dict) and isinstance(item.get("ref"), str):
            refs.setdefault(item["ref"], item.get("kind"))
    for index, item in enumerate(seed["items"]):
        if isinstance(item, dict):
            problems.extend(_seed_reference_problems(index, item, refs))
    if not seed["items"]:
        problems.append("The seed has no items.")
    if problems:
        raise ModelError("Invalid seed:\n- " + "\n- ".join(problems))
    order = {kind: position for position, kind in enumerate(_SEED_KINDS)}
    return tuple(sorted(seed["items"], key=lambda item: order[item["kind"]]))


def _seed_item_problems(index: int, item: Any, refs: dict) -> list[str]:
    where = f"item {index}"
    if not isinstance(item, dict):
        return [f"{where} is not an object."]
    kind = item.get("kind")
    if kind not in _SEED_KINDS:
        return [f"{where} has kind {kind!r}; expected one of {list(_SEED_KINDS)}."]
    problems = []
    ref = item.get("ref")
    if not isinstance(ref, str) or not _REF_PATTERN.fullmatch(ref):
        problems.append(f"{where} needs a lowercase kebab-case ref.")
    elif ref in refs:
        problems.append(f"{where} repeats ref {ref!r}.")
    unknown = set(item) - _SEED_FIELDS[kind]
    if unknown:
        problems.append(f"{where} ({kind}) has unsupported field(s) {sorted(unknown)}.")
    if item.get("basis") not in ("explicit", "inferred"):
        problems.append(f"{where} needs basis 'explicit' or 'inferred'.")
    passages = item.get("source_passages")
    if not isinstance(passages, list) or not passages or not all(isinstance(p, str) and p.strip() for p in passages):
        problems.append(f"{where} needs at least one non-empty source passage.")
    if kind == "existing":
        if not isinstance(item.get("entry_id"), str) or not item["entry_id"].strip():
            problems.append(f"{where} (existing) needs entry_id.")
        return problems
    content = item.get("content")
    if not isinstance(content, str) or not content.strip():
        problems.append(f"{where} needs content.")
    elif kind == "concept" and not _split_concept_content(content)[1]:
        problems.append(f"{where} (concept) needs a name line followed by a definition.")
    if kind == "relationship":
        if item.get("predicate") not in PREDICATES:
            problems.append(f"{where} has predicate {item.get('predicate')!r}; expected one of {list(PREDICATES)}.")
        status = item.get("result_status")
        if status is not None and (status not in ("protocol_reported", "verified")
                                   or item.get("predicate") not in RESULT_PREDICATES):
            problems.append(f"{where} result_status must be protocol_reported or verified, "
                            f"and only on {list(RESULT_PREDICATES)}.")
    return problems


def _seed_reference_problems(index: int, item: dict, refs: dict) -> list[str]:
    problems = []
    if item.get("kind") == "relationship":
        for role in ("source", "target"):
            if refs.get(item.get(role)) in (None, "relationship"):
                problems.append(f"item {index} {role} must reference a concept, question or existing item ref.")
        if item.get("source") == item.get("target"):
            problems.append(f"item {index} links an item to itself.")
    for parent in item.get("derived_from") or []:
        if refs.get(parent) != "existing":
            problems.append(f"item {index} derived_from {parent!r} must reference an existing item ref.")
    return problems


def render_seed_content(item: dict) -> str:
    """The stored content for a seed item: its text plus explicit basis and result status."""
    basis = ("Basis: stated explicitly in the protocol." if item["basis"] == "explicit"
             else "Basis: inferred from the protocol; not stated explicitly.")
    lines = [item["content"].strip(), "", basis]
    if item.get("result_status") == "protocol_reported":
        lines.append("Result status: reported by the protocol, not independently verified.")
    elif item.get("result_status") == "verified":
        lines.append("Result status: independently verified measurement.")
    return "\n".join(lines)


def apply_seed(store, user_id: str, seed: Any, dry_run: bool = True) -> dict:
    """Plan, and unless dry_run, apply a reviewed seed; reapplication reuses current records.

    Changed definitions and their affected edges are held for explicit approval.
    Applying claims the workspace writer lease, so it fails while a server owns the workspace.
    """
    items = validate_seed(seed)
    root = workspace_root_of(store)
    with model_lock(root):
        if not dry_run:
            store._writer.claim()
            resume_saved_runs(store, root)
        with store.locked():
            receipts = load_receipts(root)
            plan = _plan_seed(store, items, current_seed_mapping(receipts), _pending_seed_holds(receipts),
                              replacement_map(receipts))
            if dry_run:
                return _seed_summary("dry_run", None, plan)
            if not plan["additions"] and not plan["holds"]:
                return _seed_summary("unchanged", None, plan)
            receipt = RunReceipt.create(root, "seed", "proposed", applied_by=user_id, seed=seed)
            plan = _plan_seed(store, items, current_seed_mapping(receipts), _pending_seed_holds(receipts),
                              replacement_map(receipts), operation=receipt.operation)
            receipt.data.update(
                publications=plan["additions"], holds=plan["holds"], seed_mapping=plan["mapping"],
                reused=plan["reused"], approval=dict(status="pending" if plan["holds"] else "none"),
            )
            receipt.save()
            _publish_saved(store, receipt)
    return _seed_summary(receipt.data["status"], receipt.run_id, plan)


def _plan_seed(store, items: tuple[dict, ...], mapping: dict[str, str], pending_holds: set,
               replacements: dict[str, str], operation: str = f"{OPERATION_PREFIX}run:planned") -> dict:
    resolved, additions, reused, holds, held_refs, planned = {}, [], [], [], set(), set()
    for item in items:
        ref, kind = item["ref"], item["kind"]
        if kind == "existing":
            existing_id = current_entry(item["entry_id"], replacements)
            _require_shared_source(store, existing_id, f"seed item {ref}")
            resolved[ref] = existing_id
            reused.append(ref)
            continue
        content = render_seed_content(item)
        derived_from = [resolved[parent] for parent in item.get("derived_from") or []]
        current_id = mapping.get(ref)
        if kind == "relationship":
            source, target = resolved[item["source"]], resolved[item["target"]]
            for endpoint in (source, target):
                if endpoint not in planned and endpoint not in held_refs:
                    _require_shared_source(store, endpoint, f"seed relationship {ref}")
            payload = _edge_payload(f"seed:{ref}", source, target, item["predicate"], content, derived_from,
                                    pending_review=False)
            depends_on_held = source in held_refs or target in held_refs
            if current_id is None and not depends_on_held:
                planned.add(_append_planned(additions, resolved, ref, payload, operation))
            elif current_id is None:
                _hold_once(holds, pending_holds, dict(kind="add_edge", ref=ref, payload=payload))
            elif _current_matches(store, current_id, payload):
                resolved[ref] = current_id
                reused.append(ref)
            else:
                resolved[ref] = current_id
                _hold_once(holds, pending_holds, dict(kind="replace_edge", ref=ref, target_id=current_id,
                                                      payload=payload))
            continue
        payload = _node_payload(f"seed:{ref}", kind, content, derived_from, pending_review=False)
        if current_id is None:
            planned.add(_append_planned(additions, resolved, ref, payload, operation))
        elif _current_matches(store, current_id, payload):
            resolved[ref] = current_id
            reused.append(ref)
        else:
            resolved[ref] = current_id
            held_refs.add(current_id)
            _hold_once(holds, pending_holds, dict(
                kind="replace_node", ref=ref, target_id=current_id, payload=payload,
                edge_dispositions={edge_id: "transfer" for edge_id in _incident_edge_ids(store, current_id)},
            ))
    _cease_edges_replaced_by_the_seed(holds)
    return dict(additions=additions, reused=reused, holds=holds,
                mapping={ref: entry_id for ref, entry_id in resolved.items()})


def _cease_edges_replaced_by_the_seed(holds: list[dict]) -> None:
    """An incident edge the seed itself replaces must not also be transferred, or two current edges remain."""
    replaced_edges = {hold["target_id"] for hold in holds if hold["kind"] == "replace_edge"}
    for hold in holds:
        if hold["kind"] == "replace_node":
            for edge_id in hold["edge_dispositions"]:
                if edge_id in replaced_edges:
                    hold["edge_dispositions"][edge_id] = "cease"


def _append_planned(additions: list, resolved: dict, ref: str, payload: dict, operation: str) -> str:
    from opal.knowledge.knowledge_store import KnowledgeStore
    resolved[ref] = KnowledgeStore.publication_entry_id(operation, payload["output_id"], source_user=SYSTEM_WRITER)
    additions.append(payload)
    return resolved[ref]


def _hold_once(holds: list, pending_holds: set, hold: dict) -> None:
    """Skip a hold that an earlier seed run already holds with identical content and target."""
    if _hold_identity(hold) not in pending_holds:
        holds.append(hold)


def _hold_identity(hold: dict) -> str:
    payload = hold["payload"]
    return json.dumps([hold["kind"], hold.get("ref"), hold.get("target_id"), payload["content"],
                       payload["metadata"].get("predicate")], sort_keys=True)


def _pending_seed_holds(receipts: list[RunReceipt]) -> set:
    return {_hold_identity(hold) for receipt in receipts
            if receipt.data.get("kind") == "seed" and receipt.data.get("approval", {}).get("status") == "pending"
            for hold in receipt.data.get("holds", [])}


def _current_matches(store, entry_id: str, payload: dict) -> bool:
    entry = store.get_entry(entry_id)
    if entry.stale or entry.entry_type != payload["entry_type"] or entry.content != payload["content"]:
        return False
    metadata = entry.metadata or {}
    expected = payload["metadata"]
    return all(metadata.get(key) == expected.get(key) for key in ("source_id", "target_id", "predicate"))


def _seed_summary(status: str, run_id: str | None, plan: dict) -> dict:
    return dict(status=status, run_id=run_id, additions=[item["output_id"] for item in plan["additions"]],
                reused=plan["reused"], held=[dict(kind=hold["kind"], ref=hold.get("ref"),
                                                  target_id=hold.get("target_id")) for hold in plan["holds"]])


# ---------------------------------------------------------------------------
# Reconciliation (the only LLM call)
# ---------------------------------------------------------------------------

_RECONCILE_INSTRUCTIONS = """You maintain a project's scientific model: a graph of concepts, questions,
discovered threads and labeled relationships. Pollinate has published new versions of the
changed threads below. Decide which structural changes, if any, the model needs.

Relationship predicates (the source is the subject, the target is the object):
- concerns: a record or question is about a concept or question; this does not establish support.
- subtopic_of: the source topic/question is narrower than the target. Shared wording alone is insufficient.
- addresses: a proposal, task, question or thread contributes to answering the target question.
- requires: answering a question or completing work depends on the target evidence, resource or work.
- supports / challenges: a source bears for or against an identifiable claim under stated conditions.
- refines: a source qualifies a claim's scope or meaning.
- related_to: a useful association, explained without implying hierarchy or support.

Decisions. Compare meaning and experimental scope before names.
- An existing concept/question represents the meaning: reuse it and add only missing justified
  connections. Do not rename for style.
- Existing questions or threads ask equivalent questions: retain the original records and connect
  them to the same concept or to each other with related_to, stating that they are equivalent. Do not
  generate a third question. Equivalence alone does not imply addresses.
- The incoming question is genuinely narrower: link that question/thread as the child through
  subtopic_of. Do not create a concept for the condition, variable or measurement that makes it narrower;
  the subtopic_of link already expresses that scope.
- Work connects several concepts: add justified cross-links instead of forcing one parent.
- A useful referent or organizing topic is missing: add a concept with a definition and source basis,
  and link the thread to it. This applies when the thread is about a distinct phenomenon, mechanism or
  entity that no concept names and that no existing question already frames, even if the thread also
  bears on an existing concept (link both). New wording for something already named is insufficient.
- A definition needs correction: propose replacement content and explain the change. A materially
  different phenomenon gets a separate concept.
- Evidence qualifies or contradicts a claim: add the scoped relationship; preserve contrary evidence
  and unaffected support.
- An edge needs replacement or removal: identify the edge and reason. Thread age or absence from a
  run alone is insufficient.
- No justified structural change: return no operations.

Rules.
- Questions and links marked pending_review are provisional. Do not treat them as reviewed evidence.
- Thread membership means relevance, not support. Thread scores are operational state. Read the
  original source records before asserting supports, challenges or refines, and state the conditions.
- source_records are original records. role thread_material is a changed thread's material evidence;
  role claim_or_work is a current claim or proposed work that an edge may target; role linked is a record
  already connected in the model. Records marked stale or unavailable are qualifications, not current evidence.
  A record marked truncated shows only its opening; it may be the target of concerns or related_to, but do not
  assert supports, challenges or refines against it.
- Do not resolve questions, change objectives, execute tasks or rewrite questions. Linking a completed
  task does not assert that it answered a question.
- A thread endpoint must be the thread's latest entry_id shown below. Existing edges are listed per
  thread whichever version they cite; do not duplicate them.
- Use only entry IDs shown below, or the ref of a concept you add in this response.

Operations. Return {"operations": [...]}; fields an operation does not use may be null or omitted:
- add_concept: ref (lowercase kebab-case), content (first line the name, then the definition and its
  scope), provenance_ids, reason.
- rename_concept: target_id, content (replacement name and definition), edge_dispositions (one entry
  per current edge of that concept: transfer or cease), provenance_ids, reason.
- add_relationship: source, target (entry IDs or added refs), predicate, content (the qualified
  rationale), provenance_ids, reason.
- drop_relationship: target_id (the relationship entry_id), reason.
provenance_ids name the records the operation is based on.
"""

RECONCILE_SCHEMA = {
    "type": "object",
    "required": ["operations"],
    "properties": {"operations": {"type": "array", "items": {
        "type": "object",
        # Unused fields may be omitted; validate_operations enforces what each operation needs.
        "required": ["op", "reason"],
        "properties": {
            "op": {"enum": ["add_concept", "rename_concept", "add_relationship", "drop_relationship"]},
            "ref": {"type": ["string", "null"]},
            "target_id": {"type": ["string", "null"]},
            "content": {"type": ["string", "null"]},
            "source": {"type": ["string", "null"]},
            "target": {"type": ["string", "null"]},
            "predicate": {"type": ["string", "null"]},
            "edge_dispositions": {"type": ["array", "null"], "items": {
                "type": "object", "required": ["edge_id", "disposition"],
                "properties": {"edge_id": {"type": "string"}, "disposition": {"enum": list(_EDGE_DISPOSITIONS)}},
            }},
            "provenance_ids": {"type": "array", "items": {"type": "string"}},
            "reason": {"type": "string"},
        },
    }}},
}


def render_reconciliation_prompt(model_view: ModelView, pollinate_changes: list[dict],
                                 source_records: dict[str, dict]) -> str:
    """The complete reconciliation prompt; its byte length is what input bounds measure."""
    changed_keys = {f"thread:{change['thread_id']}" for change in pollinate_changes}
    context = dict(
        objectives=list(model_view.objectives),
        concepts=[dict(entry_id=item["entry_id"], name=item["name"], definition=item["definition"])
                  for item in model_view.concepts],
        questions=[_prompt_question(item) for item in model_view.questions],
        threads=[dict(thread_id=item["thread_id"], entry_id=item["entry_id"], title=item["title"],
                      question=item["open_question"]) for item in model_view.threads],
        edges=[_prompt_edge(edge) for edge in model_view.edges if _edge_is_relevant(edge, changed_keys)],
        changed_threads=pollinate_changes,
        source_records=[source_records[key] for key in sorted(source_records)],
    )
    return (_RECONCILE_INSTRUCTIONS
            + "\nRespond with one JSON object only, matching this JSON Schema exactly (the key is \"op\"):\n"
            + json.dumps(RECONCILE_SCHEMA, sort_keys=True)
            + "\n\nContext (JSON):\n" + json.dumps(context, indent=1, sort_keys=True)
            + "\n\nReturn the JSON object only, with no text before or after it; put your reasoning in each "
              "operation's reason.\n")


def _edge_is_relevant(edge: dict, changed_keys: set[str]) -> bool:
    keys = {_node_key(edge["source_id"], edge["source_thread_id"]),
            _node_key(edge["target_id"], edge["target_thread_id"])}
    touches_thread = edge["source_thread_id"] or edge["target_thread_id"]
    return bool(keys & changed_keys) or not touches_thread


def _prompt_question(item: dict) -> dict:
    question = dict(entry_id=item["entry_id"], text=item["text"])
    if item.get("pending_review"):
        question.update(pending_review=True, source_user=item["source_user"])
    return question


def _prompt_edge(edge: dict) -> dict:
    result = dict(entry_id=edge["entry_id"], source_id=edge["source_id"], target_id=edge["target_id"],
                  source_thread_id=edge["source_thread_id"], target_thread_id=edge["target_thread_id"],
                  predicate=edge["predicate"], rationale=edge["rationale"],
                  needs_reassessment=edge["needs_reassessment"])
    if edge.get("pending_review"):
        result.update(pending_review=True, source_user=edge["source_user"])
    return result


def reconcile(model_view: ModelView, pollinate_changes: list[dict], source_records: dict[str, dict],
              *, complete: Callable[[str, dict], dict] | None = None) -> dict:
    """Make one structured LLM decision over changed threads and validate it against the view.

    Returns {"operations": [...], "skipped": [...]}; no changes means no call. Raises
    ModelError for an invalid proposal. `complete` defaults to the production model call.
    """
    if not pollinate_changes:
        return dict(operations=[], skipped=[])
    if complete is None:
        from opal.core_utils import complete_structured

        def complete(prompt: str, schema: dict) -> dict:
            return complete_structured(prompt, schema=schema, reasoning_effort="high")
    prompt = render_reconciliation_prompt(model_view, pollinate_changes, source_records)
    response = complete(prompt, RECONCILE_SCHEMA)
    return validate_operations(response.get("operations", []), model_view, pollinate_changes, source_records)


def validate_operations(raw_operations: list[dict], model_view: ModelView, pollinate_changes: list[dict],
                        source_records: dict[str, dict]) -> dict:
    """Check references and allowed operations; scientific judgment stays with the model and reviewers."""
    known = _known_nodes(model_view, source_records)
    edges = {edge["entry_id"]: edge for edge in model_view.edges}
    concept_ids = {item["entry_id"] for item in model_view.concepts}
    provenance_allowed = set(known) | {change["entry_id"] for change in pollinate_changes}
    added_refs = {op.get("ref") for op in raw_operations if op.get("op") == "add_concept"}
    problems, operations, skipped = [], [], []
    existing_identities = {
        _edge_identity(edge["predicate"], _node_key(edge["source_id"], edge["source_thread_id"]),
                       _node_key(edge["target_id"], edge["target_thread_id"])): edge["entry_id"]
        for edge in model_view.edges}
    # An edge proposed for removal may be replaced by the same connection (an approved add/drop pair),
    # for example to revalidate it against a thread's latest version.
    proposed_drops = {raw.get("target_id") for raw in raw_operations if raw.get("op") == "drop_relationship"}
    replaced_by_identity = {identity: edge_id for identity, edge_id in existing_identities.items()
                            if edge_id in proposed_drops}
    seen_edges = set(existing_identities) - set(replaced_by_identity)
    seen_refs, renamed, dropped = set(), set(), set()
    for index, raw in enumerate(raw_operations):
        where = f"operation {index} ({raw.get('op')})"
        reason = str(raw.get("reason") or "").strip()
        if not reason:
            problems.append(f"{where} has no reason.")
        provenance = list(dict.fromkeys(raw.get("provenance_ids") or []))
        unknown_provenance = [item for item in provenance if item not in provenance_allowed]
        if unknown_provenance:
            problems.append(f"{where} cites unknown provenance {unknown_provenance}.")
        op = raw.get("op")
        if op == "add_concept":
            ref, content = raw.get("ref"), str(raw.get("content") or "")
            if not isinstance(ref, str) or not _REF_PATTERN.fullmatch(ref) or ref in seen_refs:
                problems.append(f"{where} needs a unique kebab-case ref.")
            elif not _split_concept_content(content)[1]:
                problems.append(f"{where} content needs a name line followed by a definition.")
            elif not provenance:
                problems.append(f"{where} needs provenance.")
            else:
                seen_refs.add(ref)
                operations.append(dict(op=op, ref=ref, content=content.strip(), provenance_ids=provenance,
                                       reason=reason))
        elif op == "add_relationship":
            source, target = raw.get("source"), raw.get("target")
            predicate, content = raw.get("predicate"), str(raw.get("content") or "").strip()
            endpoint_problem = _endpoint_problem(source, known, added_refs) or _endpoint_problem(target, known, added_refs)
            if endpoint_problem:
                problems.append(f"{where} {endpoint_problem}")
            elif source == target or known.get(source, source) == known.get(target, target):
                problems.append(f"{where} links a node to itself.")
            elif predicate not in PREDICATES:
                problems.append(f"{where} has predicate {predicate!r}.")
            elif not content or not provenance:
                problems.append(f"{where} needs a qualified rationale and provenance.")
            else:
                identity = _edge_identity(predicate, known.get(source, f"ref:{source}"), known.get(target, f"ref:{target}"))
                if identity in seen_edges:
                    skipped.append(dict(operation=index, reason="duplicates an existing connection"))
                    continue
                seen_edges.add(identity)
                operations.append(dict(op=op, source=source if source in known else f"ref:{source}",
                                       target=target if target in known else f"ref:{target}",
                                       predicate=predicate, content=content, provenance_ids=provenance, reason=reason,
                                       replaces_edge=replaced_by_identity.get(identity)))
        elif op == "rename_concept":
            target_id, content = raw.get("target_id"), str(raw.get("content") or "").strip()
            incident = {edge_id for edge_id, edge in edges.items() if target_id in (edge["source_id"], edge["target_id"])}
            dispositions = {item["edge_id"]: item["disposition"] for item in raw.get("edge_dispositions") or []}
            if target_id not in concept_ids or target_id in renamed:
                problems.append(f"{where} must target a current concept once.")
            elif not _split_concept_content(content)[1] or not provenance:
                problems.append(f"{where} needs a name line, a definition and provenance.")
            elif set(dispositions) != incident or set(dispositions.values()) - set(_EDGE_DISPOSITIONS):
                problems.append(f"{where} must give transfer or cease for exactly its current edges {sorted(incident)}.")
            else:
                renamed.add(target_id)
                operations.append(dict(op=op, target_id=target_id, content=content, edge_dispositions=dispositions,
                                       provenance_ids=provenance, reason=reason))
        elif op == "drop_relationship":
            target_id = raw.get("target_id")
            if target_id not in edges or target_id in dropped:
                problems.append(f"{where} must target a current relationship once.")
            else:
                dropped.add(target_id)
                operations.append(dict(op=op, target_id=target_id, provenance_ids=provenance, reason=reason))
        else:
            problems.append(f"{where} is not an allowed operation.")
    if problems:
        raise ModelError("Invalid reconciliation proposal:\n- " + "\n- ".join(problems))
    return dict(operations=operations, skipped=skipped)


def _known_nodes(model_view: ModelView, source_records: dict[str, dict]) -> dict[str, str]:
    """Map each addressable entry ID to its node key; threads are addressable only by their latest version."""
    known = {item["entry_id"]: item["entry_id"] for item in (*model_view.concepts, *model_view.questions)}
    known.update({thread["entry_id"]: f"thread:{thread['thread_id']}" for thread in model_view.threads})
    for entry_id, record in source_records.items():
        if record.get("entry_type") != "thread":
            known.setdefault(entry_id, entry_id)
    return known


def _endpoint_problem(value: Any, known: dict[str, str], added_refs: set) -> str | None:
    if value in known or value in added_refs:
        return None
    return f"references {value!r}, which is neither a shown entry (latest thread versions only) nor an added ref."


def _edge_identity(predicate: str, source_key: str, target_key: str) -> str:
    return json.dumps([predicate, source_key, target_key])


# ---------------------------------------------------------------------------
# Applying proposals
# ---------------------------------------------------------------------------


def apply_changes(store, user_id: str, changes: dict, run_receipt: RunReceipt) -> RunReceipt:
    """Recheck currency under the store lock, save publication payloads, then publish additions.

    Renames, drops and operations depending on them are held for explicit approval.
    Stale input marks the run stale_input instead of applying old decisions.
    """
    operations = changes["operations"]
    with store.locked():
        stale = _stale_input_reasons(store, run_receipt, operations)
        if stale:
            run_receipt.data.update(status="stale_input", error="; ".join(stale), applied_by=user_id)
            run_receipt.save()
            return run_receipt
        additions, holds = _additions_and_holds(store, run_receipt.operation, operations)
        run_receipt.data.update(
            status="proposed", applied_by=user_id, proposal=operations, skipped=changes.get("skipped", []),
            publications=additions, holds=holds, approval=dict(status="pending" if holds else "none"),
        )
        run_receipt.save()
        _publish_saved(store, run_receipt)
    return run_receipt


def _stale_input_reasons(store, receipt: RunReceipt, operations: list[dict]) -> list[str]:
    reasons = []
    store._index.ensure()
    for thread_id, consumed in (receipt.data.get("consumed") or {}).items():
        if consumed.get("outcome") != "processed":
            continue
        row = store._index.connection.execute(
            "SELECT t.entry_id FROM thread_latest t JOIN entries e ON e.id=t.entry_id "
            "WHERE t.thread_id=? AND e.active=1", (thread_id,)).fetchone()
        if row is None or row["entry_id"] != consumed["entry_id"]:
            reasons.append(f"thread {thread_id} changed after its input was read")
    for operation in operations:
        for key in ("target_id", "source", "target"):
            value = operation.get(key)
            if isinstance(value, str) and not value.startswith("ref:") and not _is_current(store, value):
                reasons.append(f"{value} is no longer current")
        for provenance_id in operation.get("provenance_ids", []):
            if not _accessible(store, provenance_id, SYSTEM_WRITER):
                reasons.append(f"provenance {provenance_id} is no longer accessible")
    return reasons


def _is_current(store, entry_id: str) -> bool:
    try:
        entry = store.get_entry(entry_id)
    except KeyError:
        return False
    return not entry.stale and _accessible(store, entry_id, SYSTEM_WRITER)


def _additions_and_holds(store, operation: str, operations: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split a proposal into immediate provisional additions and approval holds with resolved payloads."""
    from opal.knowledge.knowledge_store import KnowledgeStore
    renamed = {op["target_id"] for op in operations if op["op"] == "rename_concept"}
    concept_ids = {}
    additions, holds = [], []
    for op in operations:
        if op["op"] == "add_concept":
            payload = _node_payload(f"concept:{op['ref']}", "concept", op["content"], op["provenance_ids"],
                                    pending_review=True)
            concept_ids[f"ref:{op['ref']}"] = KnowledgeStore.publication_entry_id(
                operation, payload["output_id"], source_user=SYSTEM_WRITER)
            additions.append(payload)
    for index, op in enumerate(operations):
        if op["op"] == "add_relationship":
            source, target = concept_ids.get(op["source"], op["source"]), concept_ids.get(op["target"], op["target"])
            for endpoint in (source, target):
                if endpoint not in concept_ids.values():
                    _require_shared_source(store, endpoint, f"relationship operation {index}")
            payload = _edge_payload(f"edge:{index}", source, target, op["predicate"], op["content"],
                                    op["provenance_ids"], pending_review=True)
            if source in renamed or target in renamed or op.get("replaces_edge"):
                holds.append(dict(kind="add_edge", payload=payload, replaces=op.get("replaces_edge")))
            else:
                additions.append(payload)
        elif op["op"] == "rename_concept":
            payload = _node_payload(f"rename:{op['target_id']}", "concept", op["content"], op["provenance_ids"],
                                    pending_review=False)
            holds.append(dict(kind="replace_node", target_id=op["target_id"], payload=payload,
                              edge_dispositions=op["edge_dispositions"], reason=op["reason"]))
        elif op["op"] == "drop_relationship":
            holds.append(dict(kind="drop_edge", target_id=op["target_id"], reason=op["reason"]))
    return additions, holds


def _node_payload(output_id: str, entry_type: str, content: str, derived_from: list[str], *,
                  pending_review: bool) -> dict:
    metadata = dict(origin=ORIGIN)
    if pending_review:
        metadata["pending_review"] = True
    return dict(output_id=output_id, entry_type=entry_type, content=content.strip(),
                derived_from=list(dict.fromkeys(derived_from)), metadata=metadata)


def _edge_payload(output_id: str, source_id: str, target_id: str, predicate: str, content: str,
                  derived_from: list[str], *, pending_review: bool) -> dict:
    payload = _node_payload(output_id, "relationship", content, derived_from, pending_review=pending_review)
    payload["metadata"].update(source_id=source_id, target_id=target_id, predicate=predicate)
    return payload


def _require_shared_source(store, entry_id: str, where: str) -> None:
    """Model rows link only active, shared records whose whole ancestry is visible to the system writer."""
    if not _is_current(store, entry_id):
        raise ModelError(f"{where} references {entry_id}, which is missing, private, stale or has hidden ancestry.")


def _incident_edge_ids(store, entry_id: str) -> list[str]:
    edges = _read_edges(store, SYSTEM_WRITER, {})
    return sorted(edge["entry_id"] for edge in edges if entry_id in (edge["source_id"], edge["target_id"]))


def _publish_saved(store, receipt: RunReceipt) -> None:
    """Publish the receipt's saved payloads (replay-safe), then record the applied outcome."""
    basis = _receipt_audience(store, receipt)
    payloads = receipt.data.get("publications", [])
    applied = []
    for start in range(0, len(payloads), MAX_PUBLISH_OUTPUTS):
        chunk = [_publication_output(item, basis) for item in payloads[start:start + MAX_PUBLISH_OUTPUTS]]
        applied.extend(store.publish(receipt.operation, chunk, source_user=SYSTEM_WRITER))
    receipt.data["applied_entry_ids"] = applied
    receipt.data["status"] = "awaiting_approval" if receipt.data.get("holds") else "applied"
    receipt.save()


def _receipt_audience(store, receipt):
    if receipt.data.get("kind") != "reconcile" or not store._index.has_federation_editions():
        return {}
    ids = receipt.data.get("federation_input_ids")
    if receipt.data.get("federation_reader_version") != 1 or not isinstance(ids, list):
        raise ModelError("Saved reconciliation has no verified input history")
    if any(not store._index.federation_permits(key, "") for key in ids):
        raise ModelError("Saved reconciliation inputs are no longer available")
    return dict(federation_reader_version=1, federation_input_ids=ids)


def _publication_output(payload: dict, basis: dict) -> dict:
    if set(payload["metadata"]) & set(RESERVED_METADATA_KEYS):
        raise ModelError("Model rows may not carry index-reserved metadata keys.")
    return dict(output_id=payload["output_id"], entry_type=payload["entry_type"], content=payload["content"],
                derived_from=payload["derived_from"], metadata={**payload["metadata"], **basis})


# ---------------------------------------------------------------------------
# Approval and recovery
# ---------------------------------------------------------------------------


def approve_run(store, workspace_root: Path, run_id: str, user_id: str) -> RunReceipt:
    """Apply a run's held replacements and drops after rechecking currency and access.

    The caller holds the model lock and the writer lease. A changed target marks the
    approval stale_input; the held proposal is not applied.
    """
    receipt = RunReceipt.load(workspace_root, run_id)
    approval = receipt.data.get("approval", {})
    if approval.get("status") == "approving":
        with store.locked():
            _finish_approval(store, receipt)
        return receipt
    if approval.get("status") == "approved":
        return receipt
    if approval.get("status") != "pending" or receipt.data.get("status") != "awaiting_approval":
        raise ModelError(f"Run {run_id} has nothing awaiting approval.")
    with store.locked():
        stale = _held_target_problems(store, receipt.data["holds"])
        if stale:
            receipt.data["approval"] = dict(status="stale_input", by=user_id, at=_now_iso(), error="; ".join(stale))
            receipt.save()
            return receipt
        publications, effects, replacements, mapping = _approval_effects(store, receipt)
        receipt.data["approval"] = dict(status="approving", by=user_id, at=_now_iso(), publications=publications,
                                        stale_effects=effects, replacements=replacements, seed_mapping=mapping,
                                        effects_done=[])
        receipt.save()
        _finish_approval(store, receipt)
    return receipt


def _held_target_problems(store, holds: list[dict]) -> list[str]:
    problems = []
    for hold in holds:
        target_id = hold.get("target_id")
        if target_id and not _is_current(store, target_id):
            problems.append(f"{target_id} is no longer current")
        if hold["kind"] == "replace_node":
            current = set(_incident_edge_ids(store, target_id))
            if current != set(hold["edge_dispositions"]):
                problems.append(f"the edges of {target_id} changed since the proposal")
    return problems


def _approval_effects(store, receipt: RunReceipt):
    """Resolve held work into exact publications and staleness effects before any mutation."""
    from opal.knowledge.knowledge_store import KnowledgeStore
    holds = receipt.data["holds"]
    new_id = {}
    publications, effects, replacements, mapping = [], [], [], {}
    for hold in holds:
        if hold["kind"] == "replace_node":
            payload = dict(hold["payload"], output_id="approved:" + hold["payload"]["output_id"])
            new_id[hold["target_id"]] = KnowledgeStore.publication_entry_id(
                receipt.operation, payload["output_id"], source_user=SYSTEM_WRITER)
            publications.append(payload)
            replacements.append(dict(old=hold["target_id"], new=new_id[hold["target_id"]]))
            effects.append(dict(entry_id=hold["target_id"], reason=f"replaced by scientific-model run {receipt.run_id}"))
            if hold.get("ref"):
                mapping[hold["ref"]] = new_id[hold["target_id"]]
    for edge_id, disposition in _edge_dispositions(holds).items():
        edge = store.get_entry(edge_id)
        metadata = edge.metadata or {}
        effects.append(dict(entry_id=edge_id, reason=f"endpoint replaced by scientific-model run {receipt.run_id}"))
        if disposition != "transfer":
            continue
        payload = _edge_payload(f"approved:transfer:{edge_id}", new_id.get(metadata["source_id"], metadata["source_id"]),
                                new_id.get(metadata["target_id"], metadata["target_id"]), metadata["predicate"],
                                edge.content, list(edge.derived_from),
                                pending_review=bool(metadata.get("pending_review")))
        publications.append(payload)
        replacements.append(dict(old=edge_id, new=KnowledgeStore.publication_entry_id(
            receipt.operation, payload["output_id"], source_user=SYSTEM_WRITER)))
    for hold in holds:
        if hold["kind"] in ("add_edge", "replace_edge"):
            metadata = hold["payload"]["metadata"]
            payload = _edge_payload("approved:" + hold["payload"]["output_id"],
                                    new_id.get(metadata["source_id"], metadata["source_id"]),
                                    new_id.get(metadata["target_id"], metadata["target_id"]), metadata["predicate"],
                                    hold["payload"]["content"], hold["payload"]["derived_from"],
                                    pending_review=bool(metadata.get("pending_review")))
            entry_id = KnowledgeStore.publication_entry_id(receipt.operation, payload["output_id"],
                                                           source_user=SYSTEM_WRITER)
            publications.append(payload)
            if hold.get("replaces"):
                replacements.append(dict(old=hold["replaces"], new=entry_id))
            if hold["kind"] == "replace_edge":
                replacements.append(dict(old=hold["target_id"], new=entry_id))
                effects.append(dict(entry_id=hold["target_id"], reason=f"replaced by scientific-model run {receipt.run_id}"))
            if hold.get("ref"):
                mapping[hold["ref"]] = entry_id
        elif hold["kind"] == "drop_edge":
            effects.append(dict(entry_id=hold["target_id"],
                                reason=f"dropped by scientific-model run {receipt.run_id}: {hold['reason']}"))
    return publications, effects, replacements, mapping


def _edge_dispositions(holds: list[dict]) -> dict[str, str]:
    """One disposition per incident edge; cease wins when two replaced endpoints disagree."""
    dispositions = {}
    for hold in holds:
        for edge_id, disposition in (hold.get("edge_dispositions") or {}).items():
            if dispositions.get(edge_id) != "cease":
                dispositions[edge_id] = disposition
    return dispositions


def _finish_approval(store, receipt: RunReceipt) -> None:
    """Publish saved approval outputs and apply staleness effects once, recording each completed step."""
    approval = receipt.data["approval"]
    basis = _receipt_audience(store, receipt)
    outputs = [_publication_output(item, basis) for item in approval["publications"]]
    for start in range(0, len(outputs), MAX_PUBLISH_OUTPUTS):
        store.publish(receipt.operation, outputs[start:start + MAX_PUBLISH_OUTPUTS], source_user=SYSTEM_WRITER)
    for effect in approval["stale_effects"]:
        if effect["entry_id"] in approval["effects_done"]:
            continue
        if not store.get_entry(effect["entry_id"]).stale:
            store.flag_stale(effect["entry_id"], effect["reason"], receipt.run_id)
        approval["effects_done"].append(effect["entry_id"])
        receipt.save()
    receipt.data["replacements"] = approval["replacements"]
    if receipt.data.get("kind") == "seed":
        receipt.data["seed_mapping"] = {**receipt.data.get("seed_mapping", {}), **approval["seed_mapping"]}
    approval["status"] = "approved"
    receipt.data["status"] = "applied"
    receipt.save()


def resume_saved_runs(store, workspace_root: Path) -> list[str]:
    """Finish interrupted runs from their receipts without another LLM call.

    The caller holds the model lock; this claims the writer lease. A run interrupted
    before its proposal was saved is marked failed and waits for explicit retry.
    """
    store._writer.claim()
    resumed = []
    for receipt in load_receipts(workspace_root):
        try:
            if _resume_one(store, receipt):
                resumed.append(receipt.run_id)
        except Exception:
            log.exception("Could not resume scientific-model run %s; other runs continue", receipt.run_id)
    return resumed


def _resume_one(store, receipt: RunReceipt) -> bool:
    """Finish one interrupted run; returns False when the run needs nothing."""
    status = receipt.data.get("status")
    if status == "started":
        receipt.data.update(status="failed", error="interrupted before a proposal was saved; retry explicitly")
        receipt.save()
    elif status == "proposed":
        with store.locked():
            _publish_saved(store, receipt)
    elif receipt.data.get("approval", {}).get("status") == "approving":
        with store.locked():
            _finish_approval(store, receipt)
    else:
        return False
    return True

"""Publish workspace objectives and resolve the revisions governing a decision.

Reviewed configuration supplies complete workspace-scoped declarations. Each change
appends a system publication binding the exact wording to its source and predecessor.
Read current_objectives for the active choices or objective_revision for a citation
recorded at decision time. Callers authenticate workspace membership before a read.
"""

from opal.knowledge.browser_basis import canonical, sha256
from opal.knowledge.knowledge_store import Entry, KnowledgeStore
from opal.project_config import ProjectConfig


_PRIORITY = {"high": 0, "medium": 1, "low": 2}
_ORIGIN = "workspace_objective"


def _is_revision(entry, workspace_id):
    if not entry or entry.source_user != "system" or entry.entry_type != "relationship":
        return False
    meta = entry.metadata
    operation = meta.get("publication_operation", "")
    return (meta.get("origin") == _ORIGIN and meta.get("workspace_id") == workspace_id
            and operation.startswith("workspace-objective:")
            and meta.get("publication_output") == "revision"
            and entry.entry_id == KnowledgeStore.publication_entry_id(operation, "revision"))


def _latest(store, workspace_id, viewer=None):
    latest = {}
    for entry in store.read_entries(user="system", entry_type="relationship", viewer=viewer):
        if not _is_revision(entry, workspace_id):
            continue
        if viewer is not None and not _visible(store, entry, viewer):
            continue
        latest[entry.metadata["objective_id"]] = entry
    return latest


def _visible(store, entry, viewer):
    return (entry.share_scope == "workspace" and not entry.stale
            and store._index.context_lineage(entry.entry_id, viewer, "team", None)[0])


def _fact(entry):
    m = entry.metadata
    return dict(id=m["objective_id"], revision=entry.entry_id, outcome=entry.content,
                priority=m["priority"], success_criteria=m["success_criteria"],
                source=m["source"], origin=m["source_kind"], scope=entry.share_scope,
                status=m["objective_status"], effective_at=entry.timestamp)


def current_objectives(store: KnowledgeStore, workspace_id: str, viewer: str) -> list[dict]:
    """Return visible active revisions in priority and stable-ID order without writing."""
    with store.locked():
        facts = [_fact(row) for row in _latest(store, workspace_id, viewer).values()
                 if row.metadata["objective_status"] == "active"]
    return sorted(facts, key=lambda fact: (_PRIORITY.get(fact["priority"], 3), fact["id"]))


def objective_revision(store: KnowledgeStore, workspace_id: str, viewer: str, revision: str) -> dict | None:
    """Resolve a visible exact revision, including the original basis of a retired objective."""
    with store.locked():
        row = store.get_visible_entry(revision, viewer)
        if _is_revision(row, workspace_id) and _visible(store, row, viewer):
            return _fact(row)
    return None


def decision_objective(store: KnowledgeStore, workspace_id: str, viewer: str, decision: Entry) -> dict | None:
    """Return the active objective explicitly associated with the visible decision."""
    if decision is None or decision.entry_type != "decision":
        return None
    linked = decision.metadata.get("objective_id")
    if not linked:
        return None
    return next((o for o in current_objectives(store, workspace_id, viewer) if o["id"] == linked), None)


def _publish(store, workspace_id, spec, status, source_kind, previous):
    source = f"distros/{workspace_id}/project.yaml#project.objectives"
    payload = dict(objective_id=spec["id"], priority=spec["priority"], success_criteria=spec["success_criteria"],
                   source=source, source_kind=source_kind, objective_status=status, workspace_id=workspace_id)
    content_digest = sha256(canonical([payload, spec["outcome"]]))
    if previous and previous.metadata["content_digest"] == content_digest:
        return
    predecessor = previous.entry_id if previous else None
    operation = "workspace-objective:" + sha256(canonical([workspace_id, spec["id"], content_digest, predecessor]))
    metadata = dict(payload, origin=_ORIGIN, pollinate_eligible=False,
                    content_digest=content_digest, previous_revision=predecessor)
    # A revised declaration has independent authority from the reviewed configuration.
    # Retirement carries forward its previous wording and inherits access to that basis.
    basis = [predecessor] if status == "retired" else []
    output = dict(output_id="revision", entry_type="relationship", content=spec["outcome"],
                  derived_from=basis, metadata=metadata, share_scope="workspace")
    store.publish(operation, [output], source_user="system")


def publish_configured_objectives(store: KnowledgeStore, workspace_id: str, config: ProjectConfig,
                                  *, origin="project_configuration") -> None:
    """Apply an explicitly complete objective list from this workspace's reviewed configuration.

    An empty list retires all active objectives. Missing or malformed declarations
    fail before any revision is published. Re-importing identical content is a no-op.
    """
    project = config.raw.get("project")
    if not isinstance(project, dict) or project.get("workspace_id") != workspace_id:
        raise ValueError("Objective import requires a matching workspace_id.")
    if "objectives" not in project:
        raise ValueError("Objective import requires an explicit project.objectives list.")
    specs = {row["id"]: row for row in config.project_objectives}
    with store.locked():
        store.recover_pending_append()
        latest = _latest(store, workspace_id)
        for key, spec in specs.items():
            _publish(store, workspace_id, spec, "active", origin, latest.get(key))
        for key, old in latest.items():
            if key not in specs and old.metadata["objective_status"] == "active":
                _publish(store, workspace_id, _fact(old), "retired", origin, old)

"""Preserve the scientific decision fields a scoped reader may need to restore.

An owner command records the preceding display state and the fields it wrote.
A reader can then reconstruct the latest permitted version if a later response
loses its evidentiary basis. Start with preserve_decision_basis before publication.
"""
from opal.optimization.browser_record_reader import DECISION_FIELDS


DECISION_SNAPSHOT_FIELDS = frozenset((*DECISION_FIELDS, "pending_review", "browser_revision",
                                      "browser_updated_at", "selected_option", "local_scientific_revision",
                                      "replaces_record_sha256"))


def preserve_decision_basis(entry, changes, source, *, workspace_id):
    """Bind the preceding decision display state and this writer's explicit changes to the history row."""
    source["_decision_workspace"] = workspace_id
    source["_decision_before"] = {k: entry.metadata[k] for k in DECISION_SNAPSHOT_FIELDS if k in entry.metadata}
    source["_decision_update"] = {k: v for k, v in changes.items() if k in DECISION_SNAPSHOT_FIELDS}

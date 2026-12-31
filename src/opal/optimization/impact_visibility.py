"""Resolve the independently visible version of a decision for an authorized reader.

Each decision write captures the fields it replaces and its authored changes.
An inaccessible citation hides that response and its dependent wording. Rebuild
from the preceding edition before serializing the entry for the viewer.
"""
from copy import copy

from opal.knowledge.authoritative_changes import effective_version
from opal.optimization.browser_record_reader import DECISION_FIELDS, record_token, wording
from opal.optimization.impact_decision_history import DECISION_SNAPSHOT_FIELDS as _FIELDS


def basis_visible(store, viewer, row):
    refs = [*row.get("evidence", ()), *row.get("required_basis", ())]
    return all(isinstance(ref, dict) and isinstance(ref.get("id"), str)
               and store._index.context_lineage(ref["id"], viewer, "team", None)[0] for ref in refs)


def _public_row(row):
    return {k: v for k, v in row.items() if k not in {"_decision_before", "_decision_update", "_decision_workspace"}}


def project_decision(store, viewer, entry):
    """Return a viewer-specific detached value. Persist only authoritative entries."""
    if entry.entry_type != "decision" or not entry.metadata.get("browser_history"):
        return entry
    history = entry.metadata["browser_history"]
    permitted = [basis_visible(store, viewer, row) for row in history]
    projected = copy(entry)
    projected.metadata = dict(entry.metadata)
    if all(permitted):
        projected.metadata["browser_history"] = [_public_row(row) for row in history]
        return projected

    first = permitted.index(False)
    before = history[first].get("_decision_before")
    if before is None:
        # Legacy writes did not retain the entire original display state.
        before = {"decision_state": "active", "decision_version": 1}
        previous = history[first].get("previous_decision") or {}
        before.update({k: v for k, v in previous.items() if k in _FIELDS})
    state = dict(before)
    visible = [_public_row(row) for row in history[:first]]
    for row, allowed in zip(history[first + 1:], permitted[first + 1:]):
        action = row["action"]
        if not allowed or action not in {"decision.revise", "decision.respond", "decision.resolve"}:
            continue
        changes = row.get("_decision_update", {})
        if not changes or (action != "decision.resolve" and not changes.get("effective_text")):
            continue
        # Rebase the independently supported action on the last visible edition.
        # The raw operation's previous wording, target token and version are private.
        prior = copy(entry)
        prior.metadata = {**{k: v for k, v in entry.metadata.items() if k not in _FIELDS}, **state}
        prior.metadata["browser_history"] = list(visible)
        prior_text = wording(prior)
        version = state.get("decision_version", 1) + 1
        public = _public_row(row)
        if action == "decision.respond":
            # A keep repeats the previous wording. It cannot independently release
            # a version that the viewer lost. A change supplies its own wording.
            if row["disposition"] == "keep" and changes["effective_text"] != prior_text:
                continue
            if row["disposition"] == "change" and changes["effective_text"].split() == prior_text.split():
                continue
            public.update(prior_version=version - 1, decision_version=version)
        public["previous_text"] = prior_text
        pending = bool(state.get("pending_review"))
        public["previous_decision"] = {**{k: state[k] for k in DECISION_FIELDS if k in state},
                                       "state": state.get("decision_state"), "pending_review": pending}
        public["previous_pending_review"] = pending
        workspace = row.get("_decision_workspace")
        public["target_token"] = record_token(workspace, prior) if workspace else history[first].get("target_token")
        state.update({k: v for k, v in changes.items() if k not in {"local_scientific_revision", "replaces_version",
                                                                      "replaces_record_sha256"}})
        state["decision_version"] = version
        visible.append(public)
        if action == "decision.respond":
            revised = copy(prior)
            revised.metadata = {**prior.metadata, **state, "browser_history": visible}
            marker = effective_version(revised)
            if marker != effective_version(prior):
                state["local_scientific_revision"] = marker
    for key in _FIELDS:
        projected.metadata.pop(key, None)
    projected.metadata.update(state)
    if visible:
        projected.metadata["browser_history"] = visible
    else:
        projected.metadata.pop("browser_history", None)
    return projected

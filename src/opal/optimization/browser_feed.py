"""Project current addressed updates and owner-confirmed effects on other people's decisions.

Following reuses Signal's session-start rules over each viewer's complete prepared inbox.
Impact reads versioned owner responses from visible decisions and attributes an effect only
to an author of explicitly cited evidence. Start with feed_page and response_row.
"""

import json

from opal.optimization.browser_record_reader import agent_generated, digest, record_token
from opal.networking.inbox import InboxStore
from opal.networking.signal_stage import current_items


def response_row(snapshot, decision, history):
    """Project one historical owner response with its original and currently available evidence versions."""
    evidence = []
    for ref in history["evidence"]:
        source = snapshot.records.get(ref["id"])
        if source is None:
            return None
        current = record_token(snapshot.workspace_id, source, pending_review=snapshot.pending_review(source))
        superseded = (source.entry_type == "thread"
                      and snapshot.threads.get(source.metadata.get("thread_id")) != source.entry_id)
        evidence.append(dict(id=source.entry_id, record_token=ref["record_token"],
                             needs_reassessment=source.stale or superseded or current != ref["record_token"]))
    row = dict(kind="decision_response", id=history["operation"], record_id=decision.entry_id,
               owner=decision.source_user, disposition=history["disposition"],
               before=history["previous_text"], after=history["resulting_text"], rationale=history["reason"],
               prior_version=history["prior_version"], decision_version=history["decision_version"],
               evidence=evidence, updated_at=history["timestamp"],
               pending_review=snapshot.pending_review(decision))
    for key in ("delivery_id", "step_id"):
        if snapshot.viewer == decision.source_user and history.get(key):
            row[key] = history[key]
    return row


def _impact(snapshot):
    for decision in snapshot.records.values():
        if decision.entry_type != "decision" or decision.source_user == snapshot.viewer or decision.stale:
            continue
        for history in decision.metadata.get("browser_history", ()):
            if history.get("action") != "decision.respond" or history.get("actor") != decision.source_user:
                continue
            row = response_row(snapshot, decision, history)
            if row:
                sources = (snapshot.records[ref["id"]] for ref in row["evidence"])
                if any(source.source_user == snapshot.viewer and source.source_user != "remote_import"
                       and not agent_generated(source) for source in sources):
                    yield row


def _delivery(snapshot, item):
    # Task invitations can name a revision with no thread. The recipient
    # still gets an exact link and its supporting records.
    records = snapshot.all if item.planned else snapshot.records
    source = records.get(item.source_entry_id)
    if source is None or source.stale:
        return None
    basis_ids = item.evidence_entry_ids
    row = dict(kind="delivery", id=item.delivery_id, record_id=source.entry_id,
               text=item.message, reason=item.reason, thread_id=item.thread_id, decision_id=None,
               updated_at=item.prepared_at, pending_review=snapshot.pending_review(source))
    if item.planned:
        row["purpose"] = item.purpose
    refs = []
    for entry_id in basis_ids:
        entry = records.get(entry_id)
        if entry is None or entry.stale:
            return None
        refs.append(dict(id=entry_id, record_token=record_token(snapshot.workspace_id, entry,
                                                               pending_review=snapshot.pending_review(entry))))
    return dict(row, evidence=refs)


def _following(snapshot):

    inbox = InboxStore(snapshot.ctx.root)
    prepared = inbox.prepared_items(snapshot.viewer)
    for item in current_items(snapshot.ctx.store, inbox, snapshot.viewer, prepared,
                              workspace_id=snapshot.workspace_id, config=snapshot.ctx.project_config):
        row = _delivery(snapshot, item)
        if row:
            yield row


def _summary(rows):
    changed, kept = set(), set()
    for row in rows:
        if row["kind"] == "decision_response":
            bucket = changed if row["disposition"] == "change" else kept
            bucket.add(row["record_id"])
    return dict(changed=len(changed), kept=len(kept))


def _bounded_row(row):
    if len(json.dumps(row, ensure_ascii=True).encode()) <= 12000:
        return row
    return {key: row[key] for key in ("kind", "id", "record_id", "updated_at")} | {"incomplete": True}


def feed_page(snapshot, view, cursor, paginate):
    """Return four bounded rows at a time and distinct decision counts over the entire visible result."""
    if view not in {"following", "impact"}:
        raise ValueError("Invalid Feed view")
    impact_counts = None
    project = getattr(snapshot.ctx.project_config, "raw", {}).get("project", {})
    objective_mode = project.get("workspace_id") == snapshot.workspace_id and "objectives" in project
    if view == "impact" and (snapshot.science or objective_mode):
        from opal.optimization.impact_projection import counts, credited_rows
        rows = []
        for row in credited_rows(snapshot):
            version = snapshot.records[row["discovery_ref"]["id"]]
            material = version.metadata["discovery"]
            contributors = {snapshot.records[material[role]["id"]].source_user for role in ("expectation", "finding")
                            if material[role]["id"] in snapshot.records}
            if snapshot.viewer == row["owner"] or snapshot.viewer in contributors:
                rows.append(row)
        impact_counts = counts(rows, "visible_decisions_reviewed_in_feed")
    else:
        rows = list(_following(snapshot) if view == "following" else _impact(snapshot))
    rows.sort(key=lambda row: (row["updated_at"], row["id"]), reverse=True)
    # Bind a continuation to the ordered visible result. A changed feed must restart at the first page.
    scope = ("feed", view, digest([row["id"] for row in rows]))
    selected, coverage = paginate(cursor, scope, len(rows), 4)
    items = [_bounded_row(row) for row in rows[selected]]
    coverage["omitted"] |= any(item.get("incomplete", False) for item in items)
    return dict(items=items, coverage=coverage, counts=impact_counts if impact_counts is not None else _summary(rows))

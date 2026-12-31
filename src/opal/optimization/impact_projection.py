"""Join visible scientific discoveries, decisions and owner responses for the workspace main view.

Resolve the selected decision and its objective in one locked snapshot. Verify
the originating thread before counting each credited response. Timing joins
only the signed-in recipient's presentation history. Start with main_view.
"""
from datetime import datetime

from opal.optimization.browser_feed import response_row
from opal.optimization.browser_reader import _Snapshot
from opal.optimization.browser_record_reader import record_token
from opal.optimization.impact_responses import planning_response, review_step
from opal.networking.inbox import step_delivery_id
from opal.knowledge.workspace_objectives import current_objectives, decision_objective, objective_revision


def _objectives(snapshot):
    rows = current_objectives(snapshot.ctx.store, snapshot.workspace_id, snapshot.viewer)
    for row in rows:
        revision = snapshot.all[row["revision"]]
        row["ref"] = {"id": revision.entry_id, "record_token": record_token(snapshot.workspace_id, revision)}
    return rows


def _decisions(snapshot):
    return [entry for entry in snapshot.records.values() if entry.entry_type == "decision" and not entry.stale]


def _discovery(snapshot, version, *, current):
    from opal.optimization.impact_discovery import discovery_for
    return discovery_for(snapshot.ctx.store, snapshot.workspace_id, snapshot.viewer, version, current=current)


def _candidate(snapshot, objective, selected):
    candidates = []
    for entry in reversed(list(snapshot.records.values())):
        if entry.entry_type != "thread" or not entry.metadata.get("discovery"):
            continue
        candidate = _discovery(snapshot, entry.entry_id, current=False)
        if not candidate or not objective or candidate["objective_ref"]["id"] != objective["id"]:
            continue
        pair = [candidate[role]["id"] for role in ("expectation", "finding")]
        if candidate["objective_ref"]["revision"] != objective["revision"]:
            candidate = dict(candidate, needs_reassessment=True)
        score = (selected in [entry.entry_id, *pair], not candidate["needs_reassessment"], entry.timestamp, entry.entry_id)
        candidates.append((score, candidate))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _step(snapshot, decision, discovery):
    if not discovery or discovery["needs_reassessment"] or not decision:
        return None
    ref = {"id": discovery["revision"], "record_token": discovery["record_token"]}
    for journal in reversed(list(snapshot.all.values())):
        if journal.metadata.get("origin") not in ("germinate_decision", "planning_decision"):
            continue
        step = review_step(snapshot.ctx, snapshot.viewer, journal, decision, ref, discovery, proposals=True)
        if step:
            fields = ("operator_mode", "decision_id", "actor", "step", "reason", "status", "task_id", "revision")
            return dict(journal_id=journal.entry_id, discovery_version=discovery["revision"],
                        **{key: step[key] for key in fields if key in step})
    return None


def _delivery(snapshot, step):
    if not step or step["actor"] != snapshot.viewer:
        return None
    from opal.networking.inbox import InboxStore
    from opal.networking.signal_stage import current_items
    inbox = InboxStore(snapshot.ctx.root)
    wanted = step_delivery_id(workspace_id=snapshot.workspace_id, recipient_user_id=snapshot.viewer,
                              journal_entry_id=step["journal_id"])
    if step.get("status") == "proposed":
        from opal.networking.planning_delivery import committed_intent

        def matches(row):
            if row.purpose != "review" or row.source_entry_id != step["discovery_version"]:
                return False
            intent = committed_intent(snapshot.ctx.store, snapshot.workspace_id, row)
            if not intent:
                return False
            payload = intent["payload"]
            fields = ("journal_id", "task_id", "revision", "decision_id")
            return all(payload.get(key) == step[key] for key in fields)
    else:
        def matches(row):
            return row.delivery_id == wanted
    matching = (r for r in inbox.prepared_items(snapshot.viewer) if matches(r))
    item = next(current_items(snapshot.ctx.store, inbox, snapshot.viewer, matching,
                              workspace_id=snapshot.workspace_id, config=snapshot.ctx.project_config), None)
    return dict(id=item.delivery_id, prepared_at=item.prepared_at, source_id=item.source_entry_id,
                text=item.message, reason=item.reason) if item else None


def credited_rows(snapshot):
    """Resolve attributable, version-bound owner actions before grouping them into counts."""
    for decision in _decisions(snapshot):
        for history in decision.metadata.get("browser_history", ()):
            ref = history.get("discovery_ref")
            if (not ref or history.get("actor") != decision.source_user or history.get("action") != "decision.respond"
                    or history.get("disposition") not in {"keep", "change"}
                    or (history.get("eligibility") or {}).get("kind") not in {"step", "estimate"}):
                continue
            operation = history.get("operation")
            if not operation:
                continue
            receipt = snapshot.ctx.store.get_publication(operation, "receipt", source_user=decision.source_user)
            if (not receipt or receipt.metadata.get("action") != "decision.respond"
                    or receipt.metadata.get("outcome") != "applied" or receipt.metadata.get("actor") != decision.source_user
                    or receipt.metadata.get("target_id") != decision.entry_id):
                continue
            candidate = _discovery(snapshot, ref["id"], current=False)
            if (not candidate or history.get("operator_mode") != candidate["operator_mode"]
                    or history.get("discovery_id") != candidate["id"]):
                continue
            eligibility = history["eligibility"]
            if eligibility["kind"] == "step":
                journal = snapshot.all.get(eligibility.get("id"))
                if not journal or record_token(snapshot.workspace_id, journal) != eligibility.get("record_token"):
                    continue
                if journal.metadata.get("origin") == "planning_decision":
                    if not planning_response(snapshot.ctx, snapshot.viewer, decision, history, receipt, journal):
                        continue
                elif not review_step(snapshot.ctx, snapshot.viewer, journal, decision, ref, candidate):
                    continue
            row = response_row(snapshot, decision, history)
            if row:
                original = objective_revision(snapshot.ctx.store, snapshot.workspace_id, snapshot.viewer,
                                              history["objective_revision"])
                yield dict(row, objective=original, eligibility=history["eligibility"], discovery_id=candidate["id"], discovery_ref=ref, objective_id=candidate["objective_ref"]["id"],
                           objective_revision=history.get("objective_revision"), operator_mode=candidate["operator_mode"],
                           needs_reassessment=candidate["needs_reassessment"] or candidate["record_token"] != ref["record_token"]
                           or any(r["needs_reassessment"] for r in row["evidence"]))


def counts(rows, scope):
    latest = {}
    latest_by_discovery = {}
    for row in sorted(rows, key=lambda r: (r["decision_version"], r["id"])):
        latest[row["record_id"]] = row
        latest_by_discovery[(row["record_id"], row["discovery_id"])] = row
    flagged = {r["record_id"] for r in latest_by_discovery.values() if r["needs_reassessment"]}
    return dict(scope=scope, unit="decisions", measurement_state="observed", reviewed=len(latest),
                kept=sum(r["disposition"] == "keep" for r in latest.values()),
                changed=sum(r["disposition"] == "change" for r in latest.values()),
                needs_reassessment=len(flagged),
                basis=[dict(decision_id=key, response_id=latest[key]["id"], discovery_ref=latest[key]["discovery_ref"])
                       for key in sorted(latest)])


def _latency(snapshot, decision):
    if not decision or decision.source_user != snapshot.viewer:
        return None
    from opal.optimization.impact_presentation import presentation_for_response
    durations = {}
    for row in decision.metadata.get("browser_history", ()):
        if row.get("action") != "decision.respond" or row.get("actor") != snapshot.viewer:
            continue
        receipt = presentation_for_response(snapshot.ctx, snapshot.viewer, decision, row)
        if receipt:
            elapsed = datetime.fromisoformat(row["timestamp"]) - datetime.fromisoformat(receipt["presented_at"])
            if elapsed.total_seconds() >= 0:
                key = receipt["delivery_id"]
                durations[key] = min(elapsed.total_seconds()/60, durations.get(key, float("inf")))
    return dict(sample_count=len(durations), minutes=list(durations.values()), unit="minutes")


def _trust(discovery, economics):
    if economics:
        trust = dict(economics["trust"])
        if discovery and discovery["needs_reassessment"]:
            trust.update(headline="Basis changed", needs_reassessment=True)
        elif discovery and any(discovery[role]["pending_review"] for role in ("expectation", "finding")):
            trust["pending_review"] = True
            if not trust["needs_reassessment"]:
                trust["headline"] = "Pending review"
        return trust
    if not discovery:
        return dict(headline="Unverified", limitation=None)
    pending = any(discovery[role]["pending_review"] for role in ("expectation", "finding"))
    headline = "Basis changed" if discovery["needs_reassessment"] else "Pending review" if pending else "Linked provenance"
    return dict(headline=headline, limitation=discovery.get("limitation"), needs_reassessment=discovery["needs_reassessment"],
                pending_review=pending)


def main_view(ctx, viewer, *, decision_id=None, record_id=None):
    """Resolve a signed-in member's selected records without generating or acknowledging work."""
    from opal.optimization.impact_economics import economics_for
    if viewer == "system" or viewer not in ctx.project_config.users:
        raise KeyError("not_found")
    with ctx.store.locked():
        s = _Snapshot(ctx, viewer)
        selected = s.records.get(record_id)
        if record_id and selected is None:
            raise KeyError("not_found")
        decisions = _decisions(s)
        decision = s.records.get(decision_id) if decision_id else next(iter(decisions), None)
        if selected and selected.entry_type == "decision" and not decision_id:
            decision = selected
        if decision_id and (not decision or decision.entry_type != "decision"):
            raise KeyError("not_found")
        objectives = _objectives(s)
        governing = decision_objective(ctx.store, ctx.workspace_id, viewer, decision)
        objective = next((o for o in objectives if governing and o["id"] == governing["id"]), None)
        discovery = _candidate(s, objective, record_id)
        if not selected and s.science:
            from opal.optimization.science_demo_source import EVIDENCE_IDS
            selected = s.records.get(EVIDENCE_IDS["lipid_comparison"])
        if not selected and discovery:
            selected = s.records.get(discovery["finding"]["id"])
        step = _step(s, decision, discovery)
        economics = economics_for(ctx, viewer, decision)
        rows = list(credited_rows(s))
        objective_rows = [r for r in rows if objective and r["objective_id"] == objective["id"]]
        discovery_rows = [r for r in objective_rows if discovery and r["discovery_id"] == discovery["id"]]
        responses = [r for r in rows if decision and r["record_id"] == decision.entry_id]
        return dict(objective=objective, objectives=objectives, decision=s.item(decision.entry_id, detail=True) if decision else None,
                    selected_record=s.item(selected.entry_id, detail=True) if selected else None, discovery=discovery,
                    step=step, delivery=_delivery(s, step), economics=economics, trust=_trust(discovery, economics),
                    responses=responses, impact=counts(discovery_rows, "visible_decisions_reviewed_against_discovery"),
                    objective_impact=counts(objective_rows, "visible_decisions_reviewed_against_objective"),
                    latency=_latency(s, decision), evidence=[discovery[key] for key in ("expectation", "finding")] if discovery else [])

"""Read the same current plan for the map and prepared chat.

projection resolves the live roster and source versions inside one store lock.
It returns whole, independently readable decisions. There are no delivery,
receipt, consent or scheduling effects.
"""

from __future__ import annotations

from datetime import datetime
import json

from opal.knowledge.knowledge_store import revised_text
from opal.knowledge.planning import Plan, _FINAL, _required_evidence, as_of, current_sources, live_people, planning_time
from opal.knowledge.planning_forecast import ForecastBook, local_basis
from opal.knowledge.planning_integrity import recorded_state
from opal.knowledge.scientific_premises import premise_state
from opal.networking.planning_delivery import current_config
from opal.networking.planning_journal import JOURNAL, active_wait, read_decision
from opal.networking.planning_runtime import settings


# Reserve the rest of the overview's 64 KiB for navigation and visible record details.
_MAX_BYTES = 32768
_EVIDENCE = {"finding", "observation", "interpretation", "hypothesis", "recommendation", "thread", "dataset"}


def projection(ctx, viewer):
    """Read the authorized plan at the bound time. An unconfigured or empty view contributes no field."""
    store = ctx.store
    with store.locked(), planning_time(as_of()):
        config = current_config(store, ctx.project_config)
        if not config or not settings(config, store):
            return {}
        workspace = ctx.workspace_id
        if store.workspace_id and store.workspace_id != workspace:
            return {}
        if config.raw.get("project", {}).get("workspace_id", workspace) != workspace:
            return {}
        users = getattr(config, "users", {})
        if not isinstance(users, dict) or viewer not in live_people(store, users):
            return {}
        reader = _Reader(store, workspace, viewer, config)
        return _bounded(reader.comparisons(), reader.rows())


def _bounded(comparisons, rows):
    result = dict(rows=[], comparisons=[], omitted=False)
    for name, items in (("comparisons", comparisons), ("rows", rows)):
        for item in items:
            result[name].append(item)
            if len(json.dumps(result)) > _MAX_BYTES:
                result[name].pop()
                result["omitted"] = True
    return result if any(result.values()) else {}


class _Reader:
    def __init__(self, store, workspace, viewer, config):
        self.store, self.workspace, self.viewer = store, workspace, viewer
        self.users = config.users
        self.goals = {o["id"]: o["outcome"] for o in getattr(config, "project_objectives", [])}
        self.view = Plan(store, workspace, self.users).view(viewer)
        self.premises = premise_state(store)
        self.changes = {}
        self.journals = self._journals()

    def _journals(self):
        from opal.networking.planning_changes import owner_proposal_key

        latest, waits = {}, {}
        rows = self.store._index.rows("operation LIKE ? AND output='decision'", (JOURNAL + "%",), newest=True)
        for row in rows:
            journal = row["id"]
            meta = self.store.get_entry(journal).metadata
            if meta.get("resolved") or meta.get("superseded_by"):
                continue
            group = read_decision(self.store, self.workspace, self.viewer, journal, completed=True)
            if not group or not self._current(group["sources"]):
                continue
            # Additions are published first, in proposal order, before any existing targets.
            additions = {"questions": iter(group["questions"]), "tasks": iter(group["tasks"])}
            for proposal in group["proposals"]:
                action = proposal["action"]
                key = proposal["ref"]
                if action == "add":
                    kind = "tasks" if "instruction" in proposal else "questions"
                    key = next(additions[kind])
                    latest.setdefault(key, (journal, group, proposal))
                elif action == "wait" and active_wait(proposal, group, self.view):
                    waits.setdefault(key, (journal, group, proposal))
                elif action in {"edit", "answer", "withdraw", "challenge", "cancel"}:
                    target = self.view["tasks"].get(key) or self.view["questions"].get(key)
                    if target and target["head"] == proposal.get("head"):
                        changes = self.changes.setdefault(key, {})
                        changes.setdefault(owner_proposal_key(proposal), (journal, group, proposal))
            for step in group["steps"]:
                if step["purpose"] == "job":
                    latest.setdefault(step["task_id"], (journal, group, None))
        return {**latest, **waits}

    def _current(self, pins):
        if not current_sources(self.store, pins, self.viewer) or not local_basis(self.store, self.workspace, pins):
            return False
        for key in pins:
            entry = self.store.get_entry(key)
            if entry.entry_type == "task" and not recorded_state(self.store, entry):
                return False
            if self.premises.visible_causes(key, self.viewer):
                return False
        return True

    def comparisons(self):
        book = ForecastBook(self.store, self.workspace, self.users)
        for item in book.view(self.viewer, as_of().isoformat()):
            if item["status"] == "current" and self._current(item["pins"]):
                yield {key: item[key] for key in ("id", "owner", "scope", "at", "valid_until", "pins",
                                                 "assessment", "assumptions")}

    def rows(self):
        questions = {}
        for key, question in self.view["questions"].items():
            pins = {key: question["version"], **question["sources"]}
            if "decision" in question:
                if not recorded_state(self.store, self.store.get_entry(question["head"])):
                    continue
                pins.update(question["decision"]["sources"])
            if self._current(pins):
                questions[key] = question
        tasks = {}
        for key, task in self.view["tasks"].items():
            if task["state"] == "completed" and task["held"]:
                continue
            if not questions.keys() >= set(task["questions"]):
                continue
            if not all(recorded_state(self.store, self.store.get_entry(event["id"])) for event in task["history"]):
                continue
            if all(self._current(pins) for pins in _required_evidence(task)):
                tasks[key] = task
        covered = set()
        for key, task in reversed(tasks.items()):
            related = [questions[k] for k in task["questions"]]
            covered.update(task["questions"])
            # Sharing a question does not make two independent contributions substitutes.
            alternatives = [" or ".join(group) for group in task["inputs"] if len(group) > 1]
            yield self._row(task, related, alternatives)
        for key, question in reversed(questions.items()):
            if key not in covered:
                yield self._row(None, [question], [])

    def _pending(self, key):
        _, lineage = self.store._index.context_lineage(key, self.viewer, "network", None, include_decision_basis=True)
        return bool(lineage["pending_review"])

    def _evidence(self, pins):
        for key, version in pins.items():
            entry = self.store.get_entry(key)
            if entry.entry_type not in _EVIDENCE:
                continue
            meta = entry.metadata
            text = revised_text(entry.entry_type, meta) or meta.get("effective_text") or entry.content
            limits = []
            for name in ("qualification", "limitations", "limits", "condition", "conditions", "qualified", "basis_changed"):
                if value := meta.get(name):
                    limits.append(value if isinstance(value, str) else f"{name} {json.dumps(value, ensure_ascii=False)}")
            yield dict(id=key, version=version, author=entry.source_user, text=text, at=entry.timestamp,
                       pending_review=self._pending(key), qualification=" · ".join(limits) or None,
                       **_credit(entry))

    def _objectives(self, questions):
        keys = set()
        for question in questions:
            goals = question["objectives"]
            if question["author"] != "system":
                goals = self.store.get_entry(question["id"]).metadata.get("objectives", [])
            if isinstance(goals, list):
                keys.update(key for key in goals if isinstance(key, str))
        return [dict(id=key, outcome=text) for key, text in self.goals.items() if key in keys]

    def _decision(self, item, pins):
        journal, group, proposal = self.journals.get(item["id"], (None, None, None))
        waiting = proposal and proposal["action"] == "wait"
        if not group or (not waiting and item.get("revision", item["id"]) not in group["sources"]):
            return None, None
        if proposal:
            pins.update(_cited(group, proposal))
        return journal, proposal

    def _proposals(self, row):
        changes = []
        for journal, group, proposal in self.changes.get(row["id"], {}).values():
            patch = proposal.get("instruction")
            if not patch:
                patch = {k: proposal[k] for k in ("text", "settlement", "objectives") if k in proposal}
            pins = _cited(group, proposal)
            changes.append(dict(action=proposal["action"], journal_id=journal, changes=patch,
                                reason=proposal["reason"], evidence=list(self._evidence(pins)),
                                pending_review=any(self._pending(key) for key in pins)))
        if changes:
            row["proposed_changes"] = changes

    def _status(self, item, proposal, pins):
        if "decision" in item:
            reason = item["decision"]["reason"]
            if proposal and proposal["action"] == "wait":
                return reason, proposal.get("wake"), [proposal["reason"]]
            return reason, None, []
        if item["state"] in _FINAL:
            latest = item["history"][-1]
            if self._current(latest["sources"]):
                pins.update(latest["sources"])
                if latest["reason"]:
                    return latest["reason"], None, []
            if item["state"] == "completed":
                return f"Output approved by {latest['actor']}.", None, []
            return "The supporting evidence changed.", None, []
        reason = (proposal or {}).get("reason") or item.get("reason") or item.get("settlement")
        waiting = proposal if proposal and proposal["action"] == "wait" else {}
        wake = waiting.get("wake")
        blockers = [" or ".join(group) for group in item.get("missing", [])]
        if item.get("held"):
            blockers.append("Review required")
        if item.get("wait"):
            wait = next(event for event in reversed(item["history"]) if event["action"] == "wait")
            if self._current(wait["sources"]):
                pins.update(wait["sources"])
                reason, wake = wait["reason"], wait["wake"]
        if wake or waiting.get("wait_until"):
            blockers.append(reason)
        if item.get("owner") == "agent" and item.get("reviewer") not in self.users:
            blockers.append("Reviewer needed")
            wake = wake or "The beneficiary names a reviewer."
        elif item["state"] == "submitted":
            blockers.append("Awaiting review")
            wake = wake or "The reviewer checks the submitted output."
        if item["state"] == "submitted":
            if self._current(item["submission"]):
                pins.update(item["submission"])
            else:
                blockers.append("Submission needs rechecking")
        if item.get("deadline"):
            try:
                if datetime.fromisoformat(item["deadline"]) <= as_of():
                    blockers.append("Deadline reached")
            except (TypeError, ValueError):
                blockers.append("Deadline needs confirmation")
        return reason, wake, blockers

    def _row(self, task, questions, alternatives):
        item = task or questions[0]
        pins = {}
        summaries = []
        for question in questions:
            pins.update(question["sources"])
            pins.update(question.get("decision", {}).get("sources", {}))
            summary = {k: question[k] for k in ("id", "text", "settlement", "state")}
            summary["pending_review"] = self._pending(question["id"])
            if task:
                if "decision" in question:
                    summary["decision_reason"] = question["decision"]["reason"]
                basis = {}
                journal, proposal = self._decision(question, basis)
                if proposal and proposal["action"] == "wait":
                    summary.update(journal_id=journal, reason=proposal["reason"], wake=proposal.get("wake"),
                                   wait_until=proposal.get("wait_until"), evidence=list(self._evidence(basis)))
                self._proposals(summary)
            summaries.append(summary)
        if task:
            for basis in _required_evidence(task):
                pins.update(basis)
        journal, proposal = self._decision(item, pins)
        reason, wake, blockers = self._status(item, proposal, pins)
        evidence = sorted(self._evidence(pins), key=lambda source: source["at"], reverse=True)
        pending = any(row["pending_review"] for row in summaries + evidence)
        owner = item.get("owner")
        profile = self.users.get(owner)
        role = profile.get("role") if isinstance(profile, dict) else None
        row = dict(id=item["id"], head=item["head"], state=item["state"], objectives=self._objectives(questions),
                   questions=summaries, task=item.get("output"), check=item.get("check"), owner=owner,
                   role=role if isinstance(role, str) else None, reason=reason, blockers=blockers, wake=wake,
                   pending_review=pending, evidence=evidence, journal_id=journal, alternatives=alternatives)
        self._proposals(row)
        if proposal and proposal.get("wait_until") and proposal["action"] == "wait":
            row["wait_until"] = proposal["wait_until"]
        for name in ("started_at", "last_activity", "deadline", "beneficiary", "requester", "reviewer"):
            if item.get(name):
                row[name] = item[name]
        return row


def _cited(group, proposal):
    keys = list(proposal["sources"])
    if "thread_entry_id" in proposal:
        keys.append(proposal["thread_entry_id"])
    return {key: group["sources"][key] for key in keys}


def _credit(entry):
    from opal.optimization.browser_record_reader import agent_generated

    meta = entry.metadata
    if entry.source_user == "remote_import":
        from opal.distributed.relay_import import mirror_origin
        origin = mirror_origin(entry)
        return dict(producer="remote", remote_author=origin["author"]) if origin else dict(producer="remote")
    if meta.get("federation_private_reply"):
        return dict(producer="remote", remote_author=meta["author"], requested_by=entry.source_user)
    if not agent_generated(entry):
        return {}
    result = dict(producer="agent")
    requester = meta.get("requested_by") or meta.get("requester")
    if not requester and entry.source_user not in {"system", "agent"} and meta.get("system_generated"):
        requester = entry.source_user
    beneficiary = meta.get("beneficiary") or meta.get("derived_from_user")
    if isinstance(requester, str) and requester:
        result["requested_by"] = requester
    if isinstance(beneficiary, str) and beneficiary:
        result["beneficiary"] = beneficiary
    return result


def unavailable_records(ctx, viewer):
    """Exclude obsolete planning terms and their derivatives before browser counts or pagination."""
    from opal.knowledge.planning import PREFIX, _current_decisions
    from opal.knowledge.planning_history import _item, _measure

    store, workspace = ctx.store, ctx.workspace_id
    try:
        roster = live_people(store, workspace_id=workspace)
    except PermissionError:
        raise KeyError("not_found") from None
    if roster is not None and viewer not in roster:
        raise KeyError("not_found")
    rows = store._index.rows(
        "operation GLOB ? AND (type IN ('decision', 'task') OR operation GLOB ?)",
        (PREFIX + "*", PREFIX + "assessment:*"))
    if not rows:
        return set()
    denied = set()
    forecasts = None
    now = as_of()
    for row in rows:
        key, operation = row["id"], row["operation"]
        if store.get_entry(key).metadata.get("workspace_id", workspace) != workspace:
            denied.add(key)
        elif not _current_decisions(store, key):
            denied.add(key)
        elif operation.startswith(PREFIX + "forecast:"):
            if forecasts is None:
                users = roster if roster is not None else getattr(ctx.project_config, "users", {})
                book = ForecastBook(store, workspace, users)
                forecasts = {item["id"] for item in book.view(viewer, now) if item["status"] == "current"}
            if key not in forecasts:
                denied.add(key)
        elif operation.startswith(PREFIX + "observation:"):
            item = _item(store, workspace, key, viewer)
            if not item or not _measure(item, now):
                denied.add(key)
    if not denied:
        return set()
    descendants = store._index.connection.execute("""
        WITH RECURSIVE excluded(id) AS (
            SELECT value FROM json_each(?)
            UNION SELECT r.child FROM refs r JOIN excluded x ON r.parent=x.id
            UNION SELECT e.child FROM browser_exposures e JOIN excluded x ON e.parent=x.id
            UNION SELECT b.child FROM decision_bases b JOIN excluded x ON b.parent=x.id
        ) SELECT id FROM excluded
    """, (json.dumps(sorted(denied)),))
    return {row["id"] for row in descendants}

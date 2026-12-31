"""Keep task instructions and owner decisions independent of worker attempts.

Plan publishes immutable events through the workspace store, comparing the
observed head under its writer lock. Plan.view derives the current state from
the authorized history. Callers supply the authenticated local actor and the
server roster. Model proposals may not invoke owner or reviewer transitions.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.knowledge_store import Entry, current_plan, revised_text


PREFIX = "mycelium-plan:"
_AT = ContextVar("planning_time", default=None)


@contextmanager
def planning_time(now):
    """Use a worker or replay clock for nested projections within this read."""
    token = _AT.set(now)
    try:
        yield
    finally:
        _AT.reset(token)


def as_of():
    """Use the bound time, or current UTC for an independent reader."""
    value = _AT.get()
    if callable(value):
        value = value()
    if isinstance(value, str):
        return datetime.fromisoformat(value)
    return value or datetime.now(timezone.utc)


_FINAL = {"completed", "cancelled", "ignored", "failed"}
_TRANSITIONS = {
    "accept": ({"possible"}, "accepted"),
    "start": ({"accepted", "rejected"}, "started"),
    "submit": ({"started"}, "submitted"),
    "approve": ({"submitted"}, "completed"),
    "reject": ({"submitted"}, "rejected"),
    "ignore": ({"possible"}, "ignored"),
    "cancel": ({"possible", "accepted", "started", "submitted", "rejected"}, "cancelled"),
    "fail": ({"started", "submitted"}, "failed"),
}


def canonical(value):
    """Serialize the exact, JSON-compatible instruction without non-finite numbers."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    """Identify a logical request independently of JSON object key order."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def live_people(store, people=None, *, workspace_id=None):
    """Resolve roster and workspace together under the caller's store lock.

    An unbound store uses the caller's roster. Every declared tenant must agree.
    """
    if workspace_id is not None and store.workspace_id is not None and store.workspace_id != workspace_id:
        raise PermissionError("Store belongs to another workspace")
    if store._browser_config is not None:
        config = store.current_browser_config()
        users = getattr(config, "users", None)
        if workspace_id is not None:
            raw = getattr(config, "raw", {})
            project = raw.get("project", {}) if isinstance(raw, dict) else None
            if (not isinstance(project, dict) or project.get("workspace_id", workspace_id) != workspace_id
                    or not isinstance(users, dict)):
                raise PermissionError("Current workspace policy unavailable")
        if not isinstance(users, dict):
            return set()
        people = set(users) if people is None else set(users).intersection(people)
    return None if people is None else set(people) - {"system", "agent", "remote_import"}


def planning_version(entry):
    """Pin disclosure qualifications separately from the scientific statement and its review lifecycle."""
    version = effective_version(entry)
    fields = ("qualification", "qualified", "basis_changed")
    caveats = {name: entry.metadata[name] for name in fields if name in entry.metadata}
    return "plan1:" + digest([version, caveats]) if caveats else version


def source_pins(store, ids, viewer="system"):
    """Pin current visible evidence, including the effective wording of revised questions."""
    pins = {}
    with store.locked():
        for key in ids:
            source = store.get_visible_entry(key, viewer)
            if not source or not _usable(store, key, viewer):
                raise ValueError("Evidence unavailable")
            pins[key] = planning_version(source)
    return pins


def _usable(store, key, viewer, *, reviewed=False):
    if viewer == "system" and store._index.lineage_access(
        key, viewer, honor_revocation=True, include_decision_basis=True
    )[1]:
        return False
    allowed, lineage = store._index.context_lineage(key, viewer, "network", None, include_decision_basis=True)
    if not allowed or (reviewed and lineage["pending_review"]):
        return False
    return store._index.active_lineage(key) and _current_decisions(store, key)


def _current_decisions(store, key):
    """Reject damaged events and corrected decisions anywhere in a proposed instruction's history."""
    from opal.knowledge.knowledge_index import _ACCESS_LINEAGE
    from opal.knowledge.planning_integrity import recorded_state

    rows = store._index.connection.execute(_ACCESS_LINEAGE + """
        SELECT e.id, e.type, e.operation FROM lineage l JOIN entries e ON e.id=l.id
        WHERE (e.type='decision' AND e.operation LIKE 'mycelium-plan:%')
           OR (e.type='task' AND (e.operation LIKE 'mycelium-plan:%' OR e.output='event'))
           OR e.operation LIKE 'mycelium-plan:assessment:%'
    """, (key, None))
    for row in rows:
        entry = store.get_entry(row["id"])
        if row["type"] == "task":
            if not recorded_state(store, entry):
                return False
            continue
        workspace = entry.metadata.get("workspace_id")
        if row["operation"].startswith(PREFIX + "assessment:"):
            from opal.knowledge.planning_forecast import current_assessment
            if not current_assessment(store, workspace, row["id"], as_of()):
                return False
        if row["operation"].startswith(PREFIX + "preference:"):
            from opal.knowledge.planning_preferences import is_current_preference
            if not is_current_preference(store, workspace, row["id"]):
                return False
        if row["operation"].startswith(PREFIX + "observation:"):
            from opal.knowledge.planning_history import is_current_observation
            if not is_current_observation(store, workspace, row["id"]):
                return False
        if row["operation"].startswith(PREFIX + "forecast:"):
            from opal.knowledge.planning_forecast import is_current_forecast
            if not is_current_forecast(store, workspace, row["id"]):
                return False
    return True


def current_sources(store, pins, viewer, *, reviewed=False):
    """Verify version, permission and any review requirement immediately before use."""
    from opal.knowledge.scientific_premises import premise_state

    with store.locked():
        for key, version in pins.items():
            if not _usable(store, key, viewer, reviewed=reviewed):
                return False
            if planning_version(store.get_entry(key)) != version:
                return False
            if reviewed and premise_state(store).visible_causes(key, viewer):
                return False
        return True


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _instruction(task, people, questions):
    if not isinstance(task, dict) or task.get("owner") not in people | {"agent"}:
        raise PermissionError("Task owner is unavailable")
    if task.get("reviewer") is not None and task["reviewer"] not in people:
        raise PermissionError("Unknown reviewer")
    if task.get("reviewer") == task["owner"]:
        raise PermissionError("Independent review required")
    allowed = {"owner", "reviewer", "questions", "inputs", "output", "check", "reason",
               "origin", "requester", "beneficiary", "capability", "deadline", "description"}
    if set(task) - allowed:
        raise ValueError("Unexpected instruction fields")
    if task["owner"] == "agent":
        if task.get("beneficiary") not in people or task.get("origin") not in {"explicit", "inferred"}:
            raise PermissionError("Agent instructions require a beneficiary and origin")
        if task["origin"] == "explicit" and task.get("requester") not in people:
            raise PermissionError("An explicit request must identify a real requester")
        if task["origin"] == "inferred" and "requester" in task:
            raise PermissionError("An inferred request cannot claim a requester")
    elif {"beneficiary", "requester", "origin", "capability"} & task.keys():
        raise ValueError("An agent instruction requires an agent owner")
    if not all(_text(task.get(k)) for k in ("output", "check", "reason")):
        raise ValueError("Task requires output, acceptance test and reason")
    if not isinstance(task.get("inputs"), list):
        raise ValueError("Required inputs must be a list")
    for alternatives in task["inputs"]:
        if not isinstance(alternatives, list) or not alternatives or not all(map(_text, alternatives)):
            raise ValueError("Every requirement needs at least one named alternative")
    ids = task.get("questions")
    if not isinstance(ids, list) or not ids or not all(key in questions for key in ids):
        raise ValueError("Task requires visible questions")


class Plan:
    """Bind worker and authenticated human transitions to one workspace and current roster."""

    def __init__(self, store, workspace_id, people, *, disclosure=None):
        if not _text(workspace_id):
            raise ValueError("Missing workspace")
        self.store = store
        self.workspace_id = workspace_id
        self.people = set(people) - {"system", "agent"}
        self._disclosure = list(disclosure or ())

    def _actor(self, actor):
        people = live_people(self.store, self.people, workspace_id=self.workspace_id)
        if actor not in people and actor != "system":
            raise PermissionError("Actor is outside the workspace")
        return people

    def _request(self, actor, request_id, payload):
        self._actor(actor)
        # Claim the writer before reading either the idempotency key or the head.
        self.store.recover_pending_append()
        if not _text(request_id):
            raise ValueError("Missing request identity")
        operation = PREFIX + digest([self.workspace_id, actor, request_id])
        previous = self.store.get_publication(operation, "event", source_user=actor)
        if previous and (not self._trusted(previous.to_dict()) or previous.content != canonical(payload)
                         or previous.metadata.get("planning_exposure_ids", []) != self._disclosure):
            raise ValueError("Changed payload under an existing request")
        return operation, previous

    def _write(self, actor, operation, payload, parents):
        source_ids = list(dict.fromkeys([*parents, *sorted(payload["sources"])]))
        output = dict(output_id="event", entry_type="task", content=canonical(payload),
                      derived_from=source_ids, metadata=dict(origin="mycelium_plan", plan_version=1,
                                                            workspace_id=self.workspace_id))
        if self._disclosure:
            output["metadata"]["planning_exposure_ids"] = self._disclosure
        if payload["action"] == "start":
            output["metadata"]["prerequisite_approvals"] = parents[1:]
        return self.store.publish(operation, [output], source_user=actor)[0]

    def _check_basis(self, actor, sources, *, reviewed=False):
        if not isinstance(sources, dict) or not current_sources(self.store, sources, actor, reviewed=reviewed):
            raise ValueError("Changed or unavailable evidence")
        if not current_sources(self.store, sources, "system", reviewed=reviewed):
            raise PermissionError("A shared plan requires shared evidence")

    def propose(self, actor, request_id, task, sources):
        """Propose one instruction. Naming a person does not create a commitment."""
        return self._instruct(actor, request_id, task, sources, None, None)

    def revise(self, actor, request_id, task_id, head, task, sources):
        """Replace instructions with owner authority or let an agent's beneficiary add a missing reviewer.
        Each new revision requires fresh acceptance.
        """
        return self._instruct(actor, request_id, task, sources, task_id, head)

    def _instruct(self, actor, request_id, task, sources, task_id, head):
        with self.store.locked():
            payload = dict(action="revise" if task_id else "propose", task_id=task_id,
                           head=head, task=task, sources=sources)
            operation, previous = self._request(actor, request_id, payload)
            if previous:
                return previous.entry_id
            self._check_basis(actor, sources)
            view = self.view(actor)
            _instruction(task, self._actor(actor), view["questions"])
            if not set(task["questions"]).issubset(sources):
                raise ValueError("Every question needs a source version")
            current = _current(view, task_id, head) if task_id else None
            if not current or not _adds_reviewer(current, actor, task, sources):
                if task.get("origin") == "explicit" and actor != task.get("requester"):
                    raise PermissionError("Only the requester can originate explicit work")
                if current and (current["owner"] != actor or actor == "system"):
                    raise PermissionError("Only the owner can change an instruction")
            return self._write(actor, operation, payload, [_commitment_head(current)] if task_id else [])

    def event(self, actor, request_id, task_id, head, action, *, reason="", sources=None, wake=None):
        """Append one idempotent event against the exact head the actor observed."""
        with self.store.locked():
            payload = dict(action=action, task_id=task_id, head=head, reason=reason,
                           sources={} if sources is None else sources, wake=wake)
            operation, previous = self._request(actor, request_id, payload)
            if previous:
                return previous.entry_id
            task = _current(self.view(actor), task_id, head)
            _authorize_event(task, actor, payload)
            self._check_basis(actor, payload["sources"], reviewed=action in {"start", "approve"})
            # A time-limited wait is an overlay. Its expiry must not withdraw
            # an independent acceptance, submission or later owner decision.
            parents = [_commitment_head(task)]
            if action in {"start", "approve"}:
                if task["missing"] or task["held"]:
                    raise ValueError("Required input or review is outstanding")
                parents.extend(task["satisfied_by"])
            if action == "approve":
                report = task["submission"]
                self._check_basis(actor, report, reviewed=True)
                parents.extend(report)
            return self._write(actor, operation, payload, parents)

    def resolve(self, actor, request_id, question_id, head, action, *, reason, sources):
        """Record an attributed answer, withdrawal or challenge without editing authored text."""
        with self.store.locked():
            payload = dict(action=action, question_id=question_id, head=head, reason=reason, sources=sources)
            operation, previous = self._request(actor, request_id, payload)
            if previous:
                return previous.entry_id
            question = self.view(actor)["questions"].get(question_id)
            if not question or question["head"] != head:
                raise ValueError("Question changed or unavailable")
            if actor == "system" or (action != "challenge" and question["author"] != actor):
                raise PermissionError("Question owner decision required")
            if action not in {"answer", "withdraw", "challenge"} or not _text(reason):
                raise ValueError("Expected a reasoned question decision")
            if action != "withdraw" and not sources:
                raise ValueError("No supporting evidence")
            if question_id not in sources:
                raise ValueError("Question version required")
            if action != "withdraw" and len(sources) < 2:
                raise ValueError("A question cannot establish its own answer")
            self._check_basis(actor, sources, reviewed=action == "answer")
            return self._write(actor, operation, payload, [head])

    def view(self, viewer):
        """Rebuild only the questions and task histories available to this identity."""
        with self.store.locked():
            self._actor(viewer)
            questions = _questions(self.store, viewer)
            tasks = {}
            approvals = []
            events, damaged_heads = self._events()
            for record in events:
                event = json.loads(record["content"])
                visible = _usable(self.store, record["entry_id"], viewer)
                if "question_id" in event:
                    if visible and current_sources(self.store, event["sources"], viewer,
                                                   reviewed=event["action"] == "answer"):
                        _fold_decision(questions, event, record)
                else:
                    if event["action"] == "wait":
                        visible = visible and current_sources(self.store, event["sources"], viewer)
                    _fold_task(tasks, event, record, visible)
                    if visible and event["action"] == "approve":
                        approvals.append((event["task_id"], record["entry_id"]))
            for key, task in list(tasks.items()):
                # A reviewer edit or contact receipt can advance the head without
                # resolving a missing hold on an earlier instruction.
                damaged = any(event["id"] in damaged_heads for event in task["history"])
                if damaged or not set(task["questions"]).issubset(questions):
                    del tasks[key]
                    continue
                task["held"] = task.get("held", False) or any(
                    not current_sources(self.store, pins, viewer, reviewed=True)
                    for pins in _required_evidence(task))
                if task["wait"]:
                    wait = next(e for e in reversed(task["history"]) if e["action"] == "wait")
                    if not current_sources(self.store, wait["sources"], viewer, reviewed=True):
                        task["held"] = True
            _readiness(tasks, approvals)
            return dict(questions=questions, tasks=tasks)

    def _events(self):
        """A damaged wait or cancellation cannot silently restore the preceding commitment."""
        from opal.knowledge.planning_integrity import recorded_state

        events = []
        damaged_heads = set()
        rows = self.store._index.rows("""
            (type='task' AND (operation LIKE 'mycelium-plan:%' OR output='event'))
            OR id IN (SELECT entry_id FROM local_changes WHERE json_extract(event,'$.entry_type')='task')
        """)
        for record in self.store._index.read(rows):
            entry = Entry.from_dict(record)
            if not recorded_state(self.store, entry):
                # Check the creation receipt before trusting any producer or workspace labels.
                prior = self.store._index.connection.execute("""
                    SELECT json_extract(event, '$.cited_versions[0][0]') FROM local_changes
                    WHERE entry_id=? ORDER BY sequence LIMIT 1
                """, (entry.entry_id,)).fetchone()
                if prior and prior[0]:
                    damaged_heads.add(prior[0])
                else:
                    damaged_heads.update(entry.derived_from[:1])
            elif self._published(record):
                events.append(record)
        return events, damaged_heads

    def _trusted(self, record):
        from opal.knowledge.planning_integrity import recorded_state

        return self._published(record) and recorded_state(self.store, Entry.from_dict(record))

    def _published(self, record):
        metadata = record["metadata"]
        operation = metadata.get("publication_operation")
        if not isinstance(operation, str) or not operation.startswith(PREFIX):
            return False
        expected = self.store.publication_entry_id(operation, "event", source_user=record["source_user"])
        return (record["entry_type"] == "task" and record["entry_id"] == expected
                and metadata.get("origin") == "mycelium_plan"
                and metadata.get("plan_version") == 1 and metadata.get("workspace_id") == self.workspace_id
                and metadata.get("publication_output") == "event")


def _adds_reviewer(current, actor, task, sources):
    if (current["owner"] != "agent" or current["beneficiary"] != actor or current["state"] != "possible"
            or current.get("reviewer") is not None or not task.get("reviewer") or current["sources"] != sources):
        return False
    original = next(row["task"] for row in current["history"] if row["id"] == current["revision"])
    return task == dict(original, reviewer=task["reviewer"])


def _current(view, task_id, head):
    task = view["tasks"].get(task_id)
    if not task or task["head"] != head:
        raise ValueError("Task changed or unavailable")
    return task


def _commitment_head(task):
    return next(row["id"] for row in reversed(task["history"]) if row["action"] != "wait")


def _authorize_event(task, actor, event):
    action = event["action"]
    if action in ("invite", "read", "wait"):
        if task["state"] in _FINAL:
            raise ValueError("Task has ended")
        if action == "read" and actor != task["owner"]:
            raise PermissionError("Only the recipient can acknowledge a read")
        if action in {"invite", "wait"} and actor not in {"system", task["owner"], task["history"][0]["actor"]}:
            raise PermissionError("Not a participant in this task")
        if action == "wait" and (not _text(event["reason"]) or not _text(event["wake"])):
            raise ValueError("Waiting requires a reason and a release condition")
        return
    if action not in _TRANSITIONS:
        raise ValueError("Unknown task transition")
    responsible = task.get("reviewer") if action in {"approve", "reject"} else task["owner"]
    if actor != responsible or actor == "system":
        raise PermissionError("Task owner or designated reviewer required")
    if task["state"] not in _TRANSITIONS[action][0]:
        raise ValueError("Invalid task transition")
    if action == "submit" and (not isinstance(event["sources"], dict) or len(event["sources"]) != 1):
        raise ValueError("Submit one exact output")
    if action in {"fail", "ignore", "cancel", "reject"} and not _text(event["reason"]):
        raise ValueError("A reason is required")


def _questions(store, viewer):
    result = {}
    for question in store.read_entries(entry_type="open_question", viewer=viewer):
        if question.stale or not _usable(store, question.entry_id, viewer):
            continue
        meta = question.metadata
        key = question.entry_id
        operation = meta.get("publication_operation", "")
        published = (question.source_user == "system" and isinstance(operation, str)
                     and operation.startswith("mycelium-model:question:v1:")
                     and key == store.publication_entry_id(operation, "question")
                     and isinstance(meta.get("sources"), dict)
                     and set(meta["sources"]) == set(question.derived_from))
        result[key] = dict(id=key, head=key, version=planning_version(question), author=question.source_user,
                           text=revised_text("open_question", meta) or question.content,
                           settlement=current_plan("open_question", meta),
                           objectives=meta.get("objectives", []) if published else [],
                           sources=meta["sources"] if published else {},
                           pending_review=bool(meta.get("pending_review")),
                           state="answered" if meta.get("resolved") or meta.get("resolved_by_session_id") else "open")
    return result


def _fold_decision(questions, event, record):
    key = event["question_id"]
    if key in questions:
        state = {"withdraw": "withdrawn", "answer": "answered", "challenge": "open"}
        questions[key].update(head=record["entry_id"], state=state[event["action"]], decision=event,
                              decided_by=record["source_user"])


def _fold_task(tasks, event, record, visible):
    action = event["action"]
    key = event["task_id"] or record["entry_id"]
    if not visible:
        if action == "wait":
            # The reason is no longer readable. Losing its basis does not
            # discharge a hold or restore an earlier release condition.
            if key in tasks:
                tasks[key].update(wait=None, held=True)
            return
        tasks.pop(key, None)
        return
    if action in {"propose", "revise"}:
        old = tasks.get(key, {})
        continuing = old and _adds_reviewer(old, record["source_user"], event["task"], event["sources"])
        wait = old["wait"] if continuing else None
        held = old.get("held", False) if continuing else False
        tasks[key] = dict(event["task"], id=key, revision=record["entry_id"], state="possible",
                          sources=event["sources"], history=old.get("history", []),
                          started_at=None, completed_at=None, wait=wait, held=held, last_activity=None,
                          prerequisites=[])
    if key not in tasks:
        return
    task = tasks[key]
    now = record["timestamp"]
    task["head"] = record["entry_id"]
    task["history"].append(dict(id=task["head"], actor=record["source_user"], at=now, **event))
    if action == "wait":
        task["wait"] = dict(reason=event["reason"], wake=event["wake"])
        task["held"] = False
    if action in _TRANSITIONS:
        task.update(state=_TRANSITIONS[action][1], last_activity=now, wait=None, held=False)
    if action == "start":
        if not task["started_at"]:
            task["started_at"] = now
        # The first parent is the preceding event. A new substitute cannot
        # retroactively validate work performed with an obsolete prerequisite.
        task["prerequisites"] = record["metadata"]["prerequisite_approvals"]
        task["start_sources"] = event["sources"]
    if action == "submit":
        task["submission"] = event["sources"]
    if action == "approve":
        task["completed_at"] = now
        task["approval_sources"] = event["sources"]


def _required_evidence(task):
    yield task["sources"]
    if task["state"] in {"started", "submitted", "completed"}:
        yield task["start_sources"]
    if task["state"] == "completed":
        yield task["submission"]
        yield task["approval_sources"]


def _readiness(tasks, approvals):
    """Replay completed prerequisites in approval order, then assess possible alternatives."""
    valid = set()
    accepted = {}
    for key, approval in approvals:
        task = tasks.get(key)
        if not task or task["head"] != approval or task["held"]:
            continue
        if valid.issuperset(task["prerequisites"]):
            valid.add(approval)
            accepted.setdefault(task["output"], approval)
    for task in tasks.values():
        if not valid.issuperset(task["prerequisites"]):
            task["held"] = True
        task["missing"] = []
        task["satisfied_by"] = []
        for alternatives in task["inputs"]:
            check = next((accepted[key] for key in alternatives if key in accepted), None)
            if check:
                task["satisfied_by"].append(check)
            else:
                task["missing"].append(alternatives)

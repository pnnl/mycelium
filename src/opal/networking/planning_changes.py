"""Validate Germinate proposals without granting consent or carrying requests.

validate_envelope checks the response before preparation. apply_groups resolves
local references and stages each connected change in the worker's transaction.
Only new possibilities, inferred questions and waits may change the live plan.
The caller must journal the returned groups before committing that transaction.
"""

from collections import defaultdict
from datetime import datetime

from opal.knowledge.planning import Plan, _FINAL, _instruction, current_sources, digest, source_pins
from opal.knowledge.planning_integrity import intact
from opal.knowledge.planning_questions import current_thread, publish_question


_COMMON = {"ref", "head", "action", "reason", "sources", "wake", "wait_until"}
_QUESTION = {"text", "settlement", "objectives"}
_TASK = {"instruction", "recipient", "subject", "thread_entry_id", "imported_trial", "decision_ref"}
_INSTRUCTION = {"owner", "reviewer", "questions", "inputs", "output", "check",
                "description", "deadline", "beneficiary", "capability"}
_CONTACT = {"invite", "review", "escalate"}
_OWNER_DECISIONS = {"edit", "answer", "withdraw", "challenge", "cancel"}
_ACTIONS = {
    "questions": {"add", "edit", "answer", "withdraw", "challenge", "wait"},
    "tasks": {"add", "edit", "wait", "cancel"} | _CONTACT,
}


class _Hold(Exception):
    """Only fixed, non-sensitive explanations may go into a hold receipt."""


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _ids(values):
    return isinstance(values, list) and all(map(_text, values))


def validate_envelope(answer):
    """Reject malformed or mixed responses as a unit before saving any prepared answer."""
    if (not isinstance(answer, dict) or set(answer) != {"questions", "tasks", "queue"}
            or not all(isinstance(items, list) for items in answer.values())
            or not all(isinstance(row, dict) for kind in _ACTIONS for row in answer[kind])
            or not _ids(answer["queue"]) or len(set(answer["queue"])) != len(answer["queue"])):
        raise ValueError("Invalid Germinate response envelope")


def apply_groups(ctx, staged, request_id, snapshot, answer, proof):
    """Stage valid components independently, returning journal rows in first-appearance order."""
    validate_envelope(answer)
    outstanding = _outstanding(staged, ctx.workspace_id, request_id) if any(answer.values()) else set()
    results = []
    for rows in _components(answer, snapshot["view"]):
        try:
            with staged.atomic_publication() as store:
                change = _Change(ctx, store, request_id, snapshot, proof)
                group = change.apply(rows, outstanding)
        except _Hold as held:
            group = dict(status="held", reason=str(held), sources={}, questions=[], tasks=[],
                         steps=[], proposals=[])
        results.append(group)
    return results


def _step_key(step):
    return tuple(step.get(k) for k in ("task_id", "revision", "purpose", "actor", "subject"))


def owner_proposal_key(row):
    """Identify the requested edit on an exact head. For other decisions retain their grounds."""
    if row["action"] == "edit" and (row.get("instruction") or row.keys() & _QUESTION):
        return digest({k: v for k, v in row.items() if k not in {"reason", "sources"}})
    return digest(row)


def _outstanding(store, workspace_id, request_id):
    """Rebuild unresolved decisions under the writer lock, independent of the fitted prompt."""
    from opal.networking.planning_journal import JOURNAL, read_decision

    requests = set()
    rows = store._index.rows(
        "type='relationship' AND user='system' AND output='decision' AND active=1 "
        "AND scope!='private' AND operation LIKE ?", (JOURNAL + "%",))
    for row in rows:
        meta = store.get_entry(row["id"]).metadata
        if meta.get("request_id") == request_id or meta.get("resolved") or meta.get("superseded_by"):
            continue
        group = read_decision(store, workspace_id, "system", row["id"])
        if not group:
            continue
        requests.update(_step_key(step) for step in group["steps"])
        for proposal in group["proposals"]:
            if proposal["action"] in _OWNER_DECISIONS:
                requests.add(owner_proposal_key(proposal))
    return requests


def _strings(items):
    # Even a malformed row may link to other changes which must be held with it.
    return [v for v in items if _text(v)] if isinstance(items, list) else []


def _components(answer, view):
    """Link writes to their readers and proposed outputs to their consumers.

    Reading the same unchanged source, sharing an owner or offering independent
    alternatives for one result does not make two writes mutually dependent.
    """
    rows = [(kind, row) for kind in _ACTIONS for row in answer[kind]]
    rows.extend(("queue", {"ref": ref}) for ref in answer["queue"])
    writers = defaultdict(list)
    readers = defaultdict(list)
    for index, (kind, row) in enumerate(rows):
        ref = row.get("ref")
        if _text(ref):
            writers["ref", ref].append(index)
            old = view["questions" if kind == "questions" else "tasks"].get(ref)
            if old:
                writers["ref", old["head"]].append(index)
        for key in _strings(row.get("sources")):
            readers["ref", key].append(index)
        if kind == "questions":
            continue
        previous = view["tasks"].get(ref, {}) if _text(ref) else {}
        for task in (previous, row.get("instruction")):
            if not isinstance(task, dict):
                continue
            if _text(task.get("output")):
                writers["output", task["output"]].append(index)
            for key in _strings(task.get("questions")):
                readers["ref", key].append(index)
            if isinstance(task.get("inputs"), list):
                for alternatives in task["inputs"]:
                    for key in _strings(alternatives):
                        readers["output", key].append(index)

    edges = defaultdict(set)
    for key, indices in writers.items():
        first = indices[0]
        if key[0] == "output" and not readers[key]:
            continue
        for index in [*indices[1:], *readers[key]]:
            edges[first].add(index)
            edges[index].add(first)
    seen = set()
    for index in range(len(rows)):
        if index in seen:
            continue
        pending = [index]
        component = set()
        while pending:
            item = pending.pop()
            if item not in component:
                component.add(item)
                pending.extend(edges[item] - component)
        seen.update(component)
        yield [rows[i] for i in sorted(component)]


def _instant(value):
    if _text(value):
        try:
            when = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if when.tzinfo:
                return when
        except ValueError:
            pass
    raise _Hold("Expected a date and time with a timezone")


def _wait(row, snapshot):
    """Keep a named event and at most one future instant, even if both time fields were supplied."""
    normalized = dict(row)
    if "wake" in row:
        value = row["wake"].strip()
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass  # A named release condition has no timer of its own.
        else:
            if "wait_until" in row and _instant(value) != _instant(row["wait_until"]):
                raise _Hold("Conflicting dates for one wait")
            normalized.update(wake=value, wait_until=value)
    if "wait_until" in normalized and _instant(normalized["wait_until"]) <= _instant(snapshot.get("commit_time")):
        raise _Hold("Wait is already due")
    return normalized


def _with_waits(rows):
    for kind, row in rows:
        if kind == "tasks" and row.get("action") == "invite" and "instruction" in row and "head" not in row:
            # An invitation for a new local task is shorthand for two proposals.
            # The normal add check rejects shadowing an existing instruction.
            task = {k: v for k, v in row.items() if k not in {"recipient", "subject"}}
            yield kind, dict(task, action="add")
            row = {k: v for k, v in row.items() if k != "instruction"}
        yield kind, row
        if row.get("action") == "add" and {"wake", "wait_until"} & row.keys():
            wait = {k: v for k, v in row.items() if k in _COMMON}
            yield kind, dict(wait, action="wait")


def _check_row(kind, row):
    fields = _COMMON | (_QUESTION if kind == "questions" else _TASK)
    action = row.get("action")
    if not _text(action) or action not in _ACTIONS[kind] or row.keys() - fields:
        raise _Hold("Unsupported proposal or authority field")
    if not _text(row.get("ref")) or not _text(row.get("reason")):
        raise _Hold("Missing proposal reference or reason")
    if not row.get("sources") or not _ids(row["sources"]):
        raise _Hold("Missing supporting citations")
    if action == "wait" and not (row.get("wake") or row.get("wait_until")):
        raise _Hold("Waiting requires a release condition")
    if action not in {"wait", "add"} and {"wake", "wait_until"} & row.keys():
        raise _Hold("Release conditions require a wait or new proposal")
    if "wait_until" in row:
        _instant(row["wait_until"])
    strings = {"head", "text", "settlement", "wake", "recipient", "subject", "thread_entry_id"}
    if any(not _text(row[key]) for key in strings & row.keys()):
        raise _Hold("Invalid proposal text or reference")
    if action == "add" and "head" in row:
        raise _Hold("New proposals cannot replace existing records")
    if action not in _CONTACT and {"recipient", "subject"} & row.keys():
        raise _Hold("Contact requires an explicit purpose")
    if "instruction" in row and action not in {"add", "edit"}:
        raise _Hold("An instruction change requires a separate proposal")
    if action in {"wait", "cancel"} and {"decision_ref", "imported_trial"} & row.keys():
        raise _Hold("Selection requires a specific work or review proposal")


def _check_writes(rows, snapshot):
    writes = set()
    for kind, row in rows:
        if kind == "queue":
            continue
        _check_row(kind, row)
        ref = row["ref"]
        if row["action"] == "add" and ref in snapshot["pins"]:
            raise _Hold("New handle shadows a supplied identity")
        if row["action"] in {"add", "wait"}:
            write = ref, row["action"]
            if write in writes:
                raise _Hold("Conflicting changes to one target")
            writes.add(write)


def _instruction_key(instruction):
    # A changed explanation alone cannot create a second copy of the same open work.
    return digest({k: v for k, v in instruction.items() if k in _INSTRUCTION})


class _Change:
    def __init__(self, ctx, store, request, snapshot, proof):
        self.ctx = ctx
        self.store = store
        self.request = request
        self.snapshot = snapshot
        self.proof = proof
        self.disclosure = snapshot.get("disclosure") or sorted(snapshot["pins"])
        self.plan = Plan(store, ctx.workspace_id, snapshot["people"], disclosure=self.disclosure)
        self.before = self.plan.view("system")
        self.handles = {}
        self.created = {}
        self.sources = {}
        self.questions = []
        self.tasks = []
        self.steps = []
        self.job_rows = {}

    def apply(self, rows, outstanding):
        self.outstanding = outstanding.copy()
        self._pins(self.snapshot.get("personal_sources", {}))
        rows = list(_with_waits(rows))
        _check_writes(rows, self.snapshot)
        for kind, row in rows:
            if kind == "questions" and row["action"] == "add":
                self._question(row)
        for kind, row in rows:
            if kind == "tasks" and row["action"] == "add":
                self._add_task(row)
        proposals = []
        for kind, row in rows:
            if kind == "queue":
                self._queue(row["ref"])
                continue
            proposal = self._proposal(kind, row)
            if proposal:
                proposals.append(proposal)
        if not proposals and not self.steps:
            raise _Hold("Request already outstanding")
        return self._group(proposals)

    def _proposal(self, kind, row):
        action = row["action"]
        if action == "add":
            return row
        owner_edit = None
        if action in _OWNER_DECISIONS:
            if row["ref"] in self.handles:
                raise _Hold("Owner decision requires an existing head")
            # Local names are valid for this answer only. Compare and journal
            # the exact question IDs without expanding a sparse owner edit.
            patch = row.get("instruction")
            if action == "edit" and isinstance(patch, dict) and _ids(patch.get("questions")):
                questions = [self.handles.get(ref, ref) for ref in patch["questions"]]
                owner_edit = dict(row, instruction=dict(patch, questions=questions))
            key = owner_proposal_key(owner_edit or row)
            if key in self.outstanding:
                return None
            self.outstanding.add(key)
        if action == "wait":
            row = _wait(row, self.snapshot)
        if kind == "questions":
            self._question(row)
        elif not self._task_change(row):
            return None
        if action == "wait" and row["ref"] in self.handles:
            key = self.handles[row["ref"]]
            return dict(row, ref=key, head=key)
        return owner_edit or row

    def _group(self, proposals):
        reasons = list(dict.fromkeys(row["reason"] for row in proposals))
        if not reasons:
            reasons = [self.before["tasks"][key]["reason"] for key in self.tasks]
        if not current_sources(self.store, self.sources, "system", reviewed=True):
            reasons.insert(0, "Provisional pending review.")
        waiting = bool(proposals) and all(row["action"] == "wait" for row in proposals)
        group = dict(status="waiting" if waiting else "proposed", reason=" ".join(reasons),
                     sources=self.sources, questions=self.questions, tasks=self.tasks,
                     proposals=proposals, steps=self.steps)
        dates = [row["wait_until"] for row in proposals if row["action"] == "wait" and "wait_until" in row]
        if dates:
            group["wait_until"] = min(dates, key=_instant)
        return group

    def _pins(self, keys, *, comparison=False):
        known = self.snapshot["pins"]
        pins = {}
        for key in keys:
            version = self.created.get(key) or known.get(key)
            if not version:
                raise _Hold("Citation or target unavailable")
            pins[key] = version
        if not current_sources(self.store, pins, "system"):
            raise _Hold("Citation changed or unavailable")
        for key in pins:
            if not intact(self.store, key) or not self.store._index.federation_permits(key, ""):
                raise _Hold("Citation unavailable")
            if self.store.get_entry(key).entry_type == "thread":
                head = current_thread(self.store, key)
                if head != key and not (comparison and head in pins):
                    raise _Hold("Superseded thread version")
        self.sources.update(pins)
        return pins

    def _cited(self, row):
        from opal.knowledge.planning_forecast import bind_assessment, bind_report

        if not set(row["sources"]).issubset(self.snapshot["pins"]):
            raise _Hold("Citation unavailable")
        keys = list(row["sources"])
        keys.extend(self.snapshot.get("personal_sources", {}))
        if "thread_entry_id" in row:
            keys.append(row["thread_entry_id"])
        comparison = row["action"] not in _CONTACT and "thread_entry_id" not in row
        pins = self._pins(keys, comparison=comparison)
        for key in row["sources"]:
            try:
                basis = bind_report(self.store, self.ctx.workspace_id, key, pins[key], self.snapshot.get("commit_time"))
            except ValueError:
                raise _Hold("Supplier report no longer current") from None
            if basis:
                self._record(basis)
                pins[basis] = self.created[basis]
        for item in self.snapshot.get("data", {}).get("comparisons", ()):
            if item["id"] not in row["sources"]:
                continue
            try:
                basis = bind_assessment(self.store, self.ctx.workspace_id, item, self.snapshot["commit_time"])
            except ValueError:
                raise _Hold("Estimate no longer supports this change") from None
            self._record(basis)
            pins[basis] = self.created[basis]
            pins.update(item["pins"])
            self.sources.update(item["pins"])
        if "thread_entry_id" in row and self.store.get_entry(row["thread_entry_id"]).entry_type != "thread":
            raise _Hold("Invalid thread reference")
        return pins

    def _record(self, key):
        self.created.update(source_pins(self.store, [key]))
        self.sources[key] = self.created[key]

    def _target(self, kind, ref, row=None):
        key = self.handles.get(ref, ref)
        if ref in self.handles:
            item = self.plan.view("system")[kind].get(key)
            if not item or (row and "head" in row):
                raise _Hold("Invalid local reference")
        else:
            item = self.before[kind].get(key)
            shown = self.snapshot["view"][kind].get(key)
            if not item or item != shown or (row and row.get("head") != item["head"]):
                raise _Hold("Target changed or unavailable")
        # A locally proposed wait observes the initial head. Replaying the same
        # wait rechecks its publication key and payload through Plan.event.
        local_wait = ref in self.handles and row and row["action"] == "wait"
        keys = [key] if local_wait else [key, item["head"]]
        if kind == "tasks":
            keys.append(item["revision"])
            self._check_inputs(item)
        self._pins(keys)
        return item

    def _check_inputs(self, task):
        """Bind the approvals that made work possible, without freezing a future choice of alternative."""
        if not task["inputs"]:
            return
        approved = {}
        for supplier in self.snapshot["view"]["tasks"].values():
            if supplier["state"] == "completed" and not supplier["held"]:
                approved[supplier["head"]] = supplier
        available = {supplier["output"] for supplier in approved.values()}
        if any(available.intersection(options) for options in task["missing"]):
            raise _Hold("A required input changed during planning")
        for key in task["satisfied_by"]:
            if key not in approved:
                raise _Hold("New input requires reconsideration")
            supplier = approved[key]
            self._pins([key, *supplier["submission"], *supplier["approval_sources"]])

    def _question(self, row):
        sources = self._cited(row)
        if "objectives" in row:
            ids = row["objectives"]
            if not _ids(ids) or not set(ids).issubset(self.snapshot["objectives"]):
                raise _Hold("Unknown project objective")
        if row["action"] == "add":
            if not _QUESTION.issubset(row):
                raise _Hold("Missing question, settlement condition or objective links")
            try:
                key = publish_question(self.store, workspace_id=self.ctx.workspace_id,
                                       request_id=digest([self.request, row["ref"]]), text=row["text"],
                                       settlement=row["settlement"], objectives=row["objectives"],
                                       sources=sources, disclosure=self.disclosure)
            except ValueError:
                raise _Hold("Question could not be published on that basis") from None
            self.handles[row["ref"]] = key
            self._record(key)
        else:
            key = self._target("questions", row["ref"], row)["id"]
        if key not in self.questions:
            self.questions.append(key)

    def _instruction(self, row, previous=None):
        fields = row.get("instruction")
        if not isinstance(fields, dict) or not fields or fields.keys() - _INSTRUCTION:
            raise _Hold("Missing instruction or unauthorized instruction field")
        task = {k: v for k, v in (previous or {}).items() if k in _INSTRUCTION}
        if task.get("owner") == "agent" and fields.get("owner", "agent") != "agent":
            task.pop("capability", None)
            task.pop("beneficiary", None)
        task.update(fields, reason=row["reason"])
        if task.get("owner") == "agent":
            task["origin"] = "inferred"
        if "deadline" in task:
            _instant(task["deadline"])
        if "capability" in task and task["capability"] not in self.snapshot.get("capabilities", []):
            raise _Hold("Requested capability unavailable")
        if "description" in task and not _text(task["description"]):
            raise _Hold("Missing task description")
        if not _ids(task.get("questions")):
            raise _Hold("Invalid question references")
        questions = [self._target("questions", ref) for ref in task["questions"]]
        task["questions"] = [question["id"] for question in questions]
        try:
            _instruction(task, self.plan.people, set(task["questions"]))
        except (TypeError, PermissionError):
            raise _Hold("Ineligible owner, reviewer or beneficiary") from None
        except ValueError:
            raise _Hold("Invalid task instruction") from None
        return task, [question["head"] for question in questions]

    def _add_task(self, row):
        sources = self._cited(row)
        task, heads = self._instruction(row)
        sources.update(self._pins([*task["questions"], *heads]))
        try:
            key = self.plan.propose("system", digest([self.request, row["ref"]]), task, sources)
        except (PermissionError, ValueError):
            raise _Hold("Task conflicts with its proposal or sources") from None
        tasks = self.plan.view("system")["tasks"]
        signature = _instruction_key(task)
        for other, current in tasks.items():
            if other != key and current["state"] not in _FINAL and signature == _instruction_key(current):
                raise _Hold("Duplicate open instruction")
        self.handles[row["ref"]] = key
        self.tasks.append(key)
        self._record(key)
        self._check_inputs(tasks[key])
        extra = self._capability(row, tasks[key])
        self.job_rows[key] = (row, extra)

    def _task_change(self, row):
        sources = self._cited(row)
        task = self._target("tasks", row["ref"], row)
        key = task["id"]
        if key not in self.tasks:
            self.tasks.append(key)
        action = row["action"]
        if action == "edit":
            instruction, _ = self._instruction(row, task)
            self._capability(row, dict(task, **instruction))
        elif action == "wait":
            wake = row.get("wake") or row["wait_until"]
            head = self.handles.get(row["ref"], task["head"])
            request = digest([self.request, "wait", row["ref"]])
            try:
                event = self.plan.event("system", request, key, head, "wait", reason=row["reason"],
                                        wake=wake, sources=sources)
            except (ValueError, PermissionError):
                raise _Hold("Task is no longer available for a wait") from None
            self._record(event)
            # Waiting schedules reconsideration without changing the instruction.
            # Keep a linked queue request as a proposal subject to this wait.
            return True
        elif action in _CONTACT:
            extra = self._capability(row, task)
            actor, subject = self._contact(row, task, extra)
            return self._step(row, task, actor, action, extra, subject)
        self.job_rows[key] = None
        return True

    def _contact(self, row, task, extra):
        if task["state"] in _FINAL:
            raise _Hold("Task has ended")
        subject = row.get("subject")
        actor = row.get("recipient")
        if row["action"] == "invite":
            if task["state"] != "possible":
                raise _Hold("Task already has a commitment")
            for event in reversed(task["history"]):
                if event["id"] == task["revision"]:
                    break
                if event["action"] == "invite":
                    raise _Hold("Invitation already outstanding")
            actor = actor or task["owner"]
            if actor != task["owner"] or subject not in (None, task["id"], task["revision"], row["ref"]):
                raise _Hold("Invitation does not match the task owner or revision")
            subject = task["revision"]
        elif row["action"] == "review":
            if subject and subject == extra.get("decision_id"):
                # capability_step has already verified the exact decision owner.
                actor = actor or task["owner"]
            else:
                actor, subject = self._reviewer(row, task, actor, subject)
        else:
            contacts = self.snapshot.get("technical_contacts", {}).get(subject, [])
            if not actor and len(contacts) == 1:
                actor = contacts[0]
            if actor not in contacts:
                raise _Hold("No authorized technical contact for that responsibility")
        if actor not in self.plan.people:
            raise _Hold("Contact outside the workspace")
        pins = self._pins(row["sources"])
        if not current_sources(self.store, pins, actor):
            raise _Hold("Contact cannot access the evidence")
        if row["action"] == "review":
            pins.pop(subject)
        if not current_sources(self.store, pins, actor, reviewed=True):
            raise _Hold("Pending evidence requires a scoped review request")
        return actor, subject

    def _reviewer(self, row, task, actor, subject):
        if not subject and len(row["sources"]) == 1:
            subject = row["sources"][0]
        reviewers = self.snapshot.get("reviewers", {}).get(subject, [])
        submission = task.get("submission", {})
        if task["state"] == "submitted" and subject in submission:
            reviewers = [task.get("reviewer")]
        if not actor and len(reviewers) == 1:
            actor = reviewers[0]
        if subject not in row["sources"] or actor not in reviewers:
            raise _Hold("Review requires an authorized reviewer and exact subject")
        return actor, subject

    def _queue(self, ref):
        task = self._target("tasks", ref)
        key = task["id"]
        if task["owner"] != "agent" or task["beneficiary"] not in self.plan.people or task["state"] in _FINAL:
            raise _Hold("Background work requires a current agent task and beneficiary")
        if key in self.job_rows:
            if self.job_rows[key] is None:
                raise _Hold("Queue request conflicts with a change to this instruction")
            row, extra = self.job_rows[key]
        else:
            if key not in self.tasks:
                self.tasks.append(key)
            row = dict(ref=key, action="queue", sources=list(task["sources"]), reason=task["reason"])
            extra = self._capability(row, task)
        self._step(row, task, "agent", "job", extra)

    def _capability(self, row, task):
        from opal.networking.germinate_planner import capability_step

        try:
            extra = capability_step(self.ctx, self.snapshot, row, task, self.proof)
        except (PermissionError, ValueError, KeyError, TypeError):
            raise _Hold("Capability requires verified selection and supporting evidence") from None
        for field in ("discovery_ref", "decision_ref", "estimate_ref"):
            if extra.get(field):
                self._pins([extra[field]["id"]])
        if extra.get("decision_id"):
            self._pins([extra["decision_id"]])
        if extra.get("imported_trial"):
            self._pins([extra["imported_trial"]["mirror"]])
        return extra

    def _step(self, row, task, actor, purpose, extra, subject=None):
        key = task["id"]
        if self._pins(task["sources"]) != task["sources"]:
            raise _Hold("Instruction evidence changed")
        details = task.get("description") or task["output"]
        text = details if purpose in {"job", "invite"} else row["reason"]
        step = dict(task_id=key, revision=task["revision"], actor=actor, purpose=purpose,
                    record_ids=list(row["sources"]), step=text, **extra)
        if actor == "agent":
            step["beneficiary"] = task["beneficiary"]
            if task.get("capability"):
                step["capability"] = task["capability"]
        if subject:
            step["subject"] = subject
        if thread := row.get("thread_entry_id"):
            entry = self.store.get_entry(thread)
            if not entry.metadata.get("thread_id"):
                raise _Hold("Invalid thread reference")
            step.update(thread_entry_id=thread, thread_id=entry.metadata["thread_id"])
        if _step_key(step) in self.outstanding:
            return False
        for previous in self.steps:
            if previous == step:
                return False
            if _step_key(previous) == _step_key(step):
                raise _Hold("Conflicting requests for the same task and recipient")
        self.steps.append(step)
        return True

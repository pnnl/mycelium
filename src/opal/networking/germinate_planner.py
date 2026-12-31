"""Ask Germinate for a sparse proposal over a shared, versioned workspace plan.

build_snapshot selects evidence under the workspace lock. propose calls the
worker's completion once, outside the lock. capability_step binds restricted
proposals to the options shown and rechecks them before journal publication.
"""

from dataclasses import asdict
from datetime import datetime

from opal.capability_registry import background_capabilities
from opal.distributed.current_guidance import current_guidance
from opal.distributed.federation_readers import shared_basis, shared_work
from opal.distributed.federation_science import adopted_objectives, directions
from opal.knowledge.knowledge_store import current_plan, revised_text
from opal.knowledge.planning import Plan, canonical, current_sources, planning_time, source_pins
from opal.knowledge.planning_integrity import intact
from opal.knowledge.planning_material import material_memberships
from opal.knowledge.scientific_premises import premise_state
from opal.networking.planning_context import CONTINUATION_SCHEMA, Deferred, defer_if_requested, supplement
from opal.networking.pollinate_batch_runtime import _normalize_objectives
from opal.optimization import impact_discovery


_PROMPT = (
    "What question most deserves attention now, and what would settle it? Propose only justified "
    "changes to the plan. Give each task one owner, its inputs, expected output and a check for "
    "success. Consider waiting and alternatives. Cite the evidence and explain what could change "
    "your choice. Preserve valid commitments."
)
_STAGE = "germinate_decision"
_MAX_DATASETS = 24
_MAX_BYTES = 96 * 1024
_TEXT = {"type": "string"}
_IDS = {"type": "array", "items": _TEXT}
_CHANGE = {
    "ref": {**_TEXT, "description": "Existing ID or local handle declared by add, reusable for wait"},
    "head": {**_TEXT, "description": "Current head ID for every existing target"},
    "sources": {**_IDS, "description": "Supporting record IDs in versions. Cite current threads for actions."},
    "reason": _TEXT,
    "wake": {**_TEXT, "description": "add or wait only. Release condition or future ISO date-time with time zone"},
    "wait_until": {**_TEXT, "format": "date-time",
                   "description": "add or wait only. One future time with time zone per wait"},
}


def _object(fields, *required, **annotations):
    return dict(type="object", additionalProperties=False, required=list(required), properties=fields, **annotations)


def _schema(snapshot):
    required = ("ref", "action", "sources", "reason")
    question = _object({
        **_CHANGE, "action": {"enum": ["add", "edit", "answer", "withdraw", "challenge", "wait"]},
        "text": _TEXT, "settlement": _TEXT, "objectives": _IDS,
    }, *required, description="Add includes text, settlement and objective IDs. Edits include only changed fields.")
    instruction = _object({
        "owner": {**_TEXT, "description": "Person ID or agent"},
        "reviewer": {**_TEXT, "description": "Person ID required before an agent job can start"},
        "questions": {**_IDS, "description": "Question IDs or new handles"},
        "inputs": {"type": "array", "items": _IDS,
                   "description": "One array of exact, complete output names (including punctuation) per requirement. "
                                  "Use [] if none. Cite records in sources."},
        "output": _TEXT, "check": _TEXT, "description": _TEXT,
        "deadline": {**_TEXT, "format": "date-time", "description": "Include a time zone"},
        "beneficiary": {**_TEXT, "description": "Required person ID for agent work"},
        "capability": {"enum": snapshot["capabilities"]},
    }, description="New work needs owner, questions, inputs, output and check. Edits include only changed fields.")
    fields = {
        **_CHANGE, "action": {"enum": ["add", "edit", "wait", "cancel", "invite", "review", "escalate"]},
        "instruction": instruction, "recipient": _TEXT, "thread_entry_id": _TEXT,
        "subject": {**_TEXT, "description": "Exact record for review or configured responsibility for escalation"},
    }
    if snapshot["trials"]:
        keys = ("method", "input", "comparison")
        fields["imported_trial"] = _object(dict.fromkeys(keys, _TEXT), *keys,
                                           description="Select one cited method and a file offered for it on this thread_entry_id")
    if snapshot["discoveries"]:
        fields["decision_ref"] = _object(dict(id=_TEXT, estimate_id=_TEXT), "id",
                                         description="Shown decision and optional estimate for this discovery review")
    normal = _object({
        "questions": {"type": "array", "items": question},
        "tasks": {"type": "array", "items": _object(fields, *required)},
        "queue": {**_IDS, "uniqueItems": True, "description": "New agent handles or current agent task IDs without simultaneous edits"},
    }, "questions", "tasks", "queue")
    return {"title": "Mycelium Germinate v5", "type": "object", "oneOf": [normal, CONTINUATION_SCHEMA]}


def _prompt(snapshot, schema):
    message = dict(response_format="json", response_schema=schema, data=snapshot["data"])
    return _PROMPT + "\n" + canonical(message)


def propose(snapshot, complete):
    """Make one bounded request. Keep deferral distinct from a decision with no changes."""
    from opal.networking.planning_changes import validate_envelope

    schema = _schema(snapshot)
    prompt = _prompt(snapshot, schema)
    if len(prompt.encode()) > _MAX_BYTES:
        raise Deferred("plan", "Germinate context exceeds the byte budget", "Smaller input or more context capacity")
    if snapshot["discoveries"]:
        complete = impact_discovery.attested_completion(complete)
    answer = complete(prompt, schema, _STAGE)
    defer_if_requested(answer)
    validate_envelope(answer)
    proof = impact_discovery.generation_proof(complete, _STAGE, answer) if snapshot["discoveries"] else None
    return answer, proof


def _roster(config):
    profiles = getattr(config, "pollinate_user_profiles", None) or getattr(config, "users", {})
    users = getattr(config, "users", profiles)
    datasets = getattr(config, "datasets", {})
    shared = {name for name, row in datasets.items() if row.get("share_scope", "workspace") == "workspace"}
    roster = {}
    for user in sorted(set(profiles).intersection(users) - {"system", "agent"}):
        profile = profiles[user]
        fields = ("role", "expertise", "interests", "research_background", "current_goals", "owns_objectives")
        roster[user] = {name: profile[name] for name in fields if profile.get(name)}
        if known := shared.intersection(profile.get("datasets", ())):
            roster[user]["datasets"] = sorted(known)
    return roster


def _assignments(assignments, people, *, shown=None):
    if not isinstance(assignments, dict):
        raise ValueError("Expected a mapping from subject to people")
    result = {}
    for key, users in assignments.items():
        if shown is not None and key not in shown:
            continue
        if not isinstance(users, list) or not all(isinstance(user, str) for user in users):
            raise ValueError("Expected a list of assigned people")
        eligible = sorted(set(users).intersection(people))
        if eligible:
            result[key] = eligible
    return result


def _objectives(store, config):
    configured = adopted_objectives(store, getattr(config, "project_objectives", ()))
    return [dict(id=obj.objective_id, outcome=obj.outcome, priority=obj.priority,
                 success_criteria=list(obj.success_criteria)) for obj in _normalize_objectives(configured)]


def _triggers(wakes):
    for wake in wakes:
        trigger = dict(kind=wake.kind, sources=list(wake.sources), held=[k for k in wake.held if k in wake.sources])
        if "new_entry_ids" in wake.details:
            trigger["new_entry_ids"] = [k for k in wake.details["new_entry_ids"] if k in wake.sources]
        for name in ("reason", "due_at"):
            if name in wake.details:
                trigger[name] = wake.details[name]
        yield trigger


def _references(store, view, prior):
    """Keep each target together with its history, evidence and outstanding proposals."""
    refs = {}
    for key, question in view["questions"].items():
        refs[key] = {key, question["head"], *question["sources"], *store.get_entry(key).derived_from}
        refs[key].update(question.get("decision", {}).get("sources", {}))
    for key, task in view["tasks"].items():
        refs[key] = {*task["questions"], *task["satisfied_by"], *task["prerequisites"]}
        for event in task["history"]:
            refs[key].add(event["id"])
            refs[key].update(event["sources"])
    for rows in prior.values():
        for item in rows:
            key = item.get("ref") or item["task_id"]
            refs[key].add(item["id"])
            refs[key].update(item.get("sources", ()))
    return refs


def _plan_data(view):
    """Show each instruction once, preserving the provenance of earlier revisions."""
    tasks = {}
    for key, task in view["tasks"].items():
        history = []
        for event in task["history"]:
            fields = ("id", "actor", "at", "action", "reason", "wake")
            if event["id"] != task["revision"]:
                fields += ("task", "sources")
            history.append({field: event[field] for field in fields if event.get(field)})
        tasks[key] = dict(task, history=history)
    questions = {key: dict(question) for key, question in view["questions"].items()}
    return dict(questions=questions, tasks=tasks)


def _prior_decisions(ctx, view):
    """Distinguish earlier requests from commitments, acknowledgements and actual starts."""
    from opal.knowledge.planning import _FINAL
    from opal.networking.planning_changes import owner_proposal_key
    from opal.networking.planning_journal import JOURNAL, active_wait, read_decision

    waits, requests, proposals = {}, [], {}
    rows = ctx.store._index.rows(
        "type='relationship' AND user='system' AND output='decision' AND active=1 "
        "AND scope!='private' AND operation LIKE ?", (JOURNAL + "%",))
    for row in rows:
        meta = ctx.store.get_entry(row["id"]).metadata
        if meta.get("resolved") or meta.get("superseded_by"):
            continue
        group = read_decision(ctx.store, ctx.workspace_id, "system", row["id"])
        if not group:
            continue
        for step in group["steps"]:
            task = view["tasks"].get(step["task_id"])
            if not task or task["state"] in _FINAL or task["revision"] != step["revision"]:
                continue
            fields = ("task_id", "revision", "purpose", "actor", "beneficiary", "subject")
            request = {field: step[field] for field in fields if field in step}
            requests.append(dict(id=row["id"], at=row["timestamp"], **request))
        for proposal in group["proposals"]:
            if proposal["action"] == "wait" and active_wait(proposal, group, view):
                waits[proposal["ref"]] = dict(
                    id=row["id"], at=row["timestamp"], ref=proposal["ref"],
                    reason=proposal.get("reason", group["reason"]), sources=list(group["sources"]),
                    wait_until=proposal.get("wait_until"), wake=proposal.get("wake"))
            if proposal["action"] not in {"edit", "answer", "withdraw", "challenge", "cancel"}:
                continue
            key = proposal["ref"]
            target = view["questions"].get(key) or view["tasks"].get(key)
            if target and target["head"] == proposal.get("head"):
                proposals[owner_proposal_key(proposal)] = dict(id=row["id"], at=row["timestamp"], **proposal)
    return dict(waits=list(waits.values()), prior_requests=requests, prior_proposals=list(proposals.values()))


def _shared(store, key):
    visible, private = store._index.lineage_access(key, "system", honor_revocation=True, include_decision_basis=True)
    return visible and not private and store._index.active_lineage(key) and intact(store, key)


def _shared_notes(store, person):
    """A withdrawn note or parent must never displace a visible preference in the bounded view."""
    from opal.knowledge.knowledge_store import MAX_NOTES
    from opal.knowledge.tag_taxonomy import TAG_ENTRY_TYPE

    rows = store._index.rows("user=? AND type=? AND active=1 AND scope!='private'",
                             (person, TAG_ENTRY_TYPE["note"]), newest=True)
    shown = 0
    for row in rows:
        if not _shared(store, row["id"]):
            continue
        meta = store.get_entry(row["id"]).metadata
        if meta.get("tag") == "note" and meta.get("capture") == "explicit":
            yield row["id"]
            shown += 1
            if shown == MAX_NOTES:
                break


def _supplement(store):
    extra = supplement()
    if extra and (not current_sources(store, {extra["id"]: extra["version"]}, "system", reviewed=True)
                  or not intact(store, extra["id"])):
        raise ValueError("Germinate continuation source unavailable")
    return extra


@shared_work
def build_snapshot(ctx, config, wakes, now: str, *, owner_data=None):
    """Bind the exact shared plan, triggers and evidence to the worker's current configuration."""
    from opal.networking.planning_inputs import evidence_ids, shared_inputs

    store = ctx.store
    with store.locked(), planning_time(now):
        wakes = tuple(wakes)
        people = _roster(config)
        objectives = _objectives(store, config)
        capabilities = sorted(background_capabilities(getattr(config, "specialist_capability_packs", None)))
        keys = set()
        for wake in wakes:
            if not current_sources(store, wake.sources, "system"):
                raise ValueError("Germinate trigger unavailable or changed")
            keys.update(wake.sources)
        data = dict(now=now, project=getattr(config, "project_description", ""), objectives=objectives,
                    people=people, agent_capabilities=capabilities, triggers=list(_triggers(wakes)),
                    evidence_scope="Partial shared context")
        if extra := _supplement(store):
            data["supplement"] = extra
            keys.add(extra["id"])
        if owner_data is None:
            owner_data = shared_inputs(ctx, people, now, keys)
        data.update(owner_data)
        keys.update(evidence_ids(owner_data))
        request = _Request(ctx, getattr(config, "raw", {}).get("planning", {}), data, keys)
        snapshot = request.fit()
        snapshot["personal_sources"] = {item["id"]: item["version"] for item in data.get("preferences", ())}
        shared_basis(store)
        return snapshot


class _Request:
    """Keep the prompt and its authorization surface identical when the full plan cannot fit."""

    def __init__(self, ctx, policies, data, keys):
        self.ctx = ctx
        self.policies = policies
        self.data = data
        self.keys = keys
        self.view = Plan(ctx.store, ctx.workspace_id, data["people"]).view("system")
        self.prior = _prior_decisions(ctx, self.view)
        self.refs = _references(ctx.store, self.view, self.prior)

    def _assemble(self, shown, ambient):
        view = {kind: {k: v for k, v in rows.items() if k in shown} for kind, rows in self.view.items()}
        data = dict(self.data, plan=_plan_data(view), waits=[])
        if len(shown) < len(self.refs) or not ambient:
            omitted = [key for key in self.view["questions"] if key not in shown]
            data["omitted_context"] = dict(question_ids=omitted[:16], tasks=bool(self.view["tasks"].keys() - shown),
                                            surrounding_records=not ambient)
        for name, rows in self.prior.items():
            retained = [row for row in rows if (row.get("ref") or row["task_id"]) in shown]
            if retained:
                data[name] = retained
        keys = self.keys.copy()
        for key in shown:
            keys.update(self.refs[key])
        selected = _Evidence(self.ctx, data)
        selected.include_plan(keys, view)
        selected.include_context(ambient)
        people = data["people"]
        reviewers = _assignments(self.policies.get("reviewers", {}), people, shown=selected.pins)
        contacts = _assignments(self.policies.get("technical_contacts", {}), people)
        data.update(versions=selected.pins, reviewers=reviewers, technical_contacts=contacts)
        return dict(now=data["now"], people=list(people), objectives=[row["id"] for row in data["objectives"]],
                    view=view, capabilities=data["agent_capabilities"], data=data, pins=selected.pins,
                    reviewers=reviewers, technical_contacts=contacts,
                    trials=selected.trials, discoveries=selected.discoveries)

    def fit(self):
        """Prioritize the trigger and its dependencies, then active work, then unrelated history."""
        from opal.knowledge.planning import _FINAL

        try:
            full = self._assemble(set(self.refs), True)
            if _remaining(full) >= 0:
                return full
        except Deferred:
            # An incomplete optional source must not block an independent decision.
            pass
        self.targets = {q["head"]: key for key, q in self.view["questions"].items()}
        self.targets.update({key: key for key in self.refs})
        for key, task in self.view["tasks"].items():
            for event in task["history"]:
                self.targets[event["id"]] = key
        affected = [key for key, refs in self.refs.items() if self.keys.intersection(refs)]
        self.shown = self._dependencies(affected)
        self.ambient = False
        self.snapshot = self._assemble(self.shown, False)
        self.remaining = _remaining(self.snapshot)
        if self.remaining < 0:
            return self.snapshot  # propose defers before making any call.
        active = [key for key, task in self.view["tasks"].items() if task["state"] not in _FINAL]
        active.extend(key for key, q in self.view["questions"].items() if q["state"] == "open")
        self._offer(active)
        self._try(self.shown, True)
        self._offer([key for key in reversed(self.refs) if key not in self.shown])
        return self.snapshot

    def _dependencies(self, keys):
        result = set()
        todo = list(keys)
        while todo:
            key = todo.pop()
            if key not in result:
                result.add(key)
                todo.extend(self.targets[k] for k in self.refs[key] if k in self.targets)
        return result

    def _try(self, shown, ambient):
        try:
            candidate = self._assemble(shown, ambient)
        except Deferred:
            return False
        remaining = _remaining(candidate)
        if remaining < 0:
            return False
        self.remaining = remaining
        self.snapshot, self.shown, self.ambient = candidate, shown, ambient
        return True

    def _offer(self, keys):
        """Split only oversized bundles, so a large optional item cannot displace smaller ones."""
        # Even removing the omission notice cannot make more room than this.
        notice = self.snapshot["data"].get("omitted_context", {})
        space = self.remaining + len(canonical({"omitted_context": notice}).encode())
        questions = self.view["questions"]
        keys = [k for k in keys if k not in questions or len(questions[k]["text"].encode()) <= space]
        if not keys:
            return
        shown = self.shown | self._dependencies(keys)
        if shown == self.shown or self._try(shown, self.ambient) or len(keys) == 1:
            return
        middle = len(keys) // 2
        self._offer(keys[:middle])
        self._offer(keys[middle:])


def _remaining(snapshot):
    return _MAX_BYTES - len(_prompt(snapshot, _schema(snapshot)).encode())


class _Evidence:
    """Track only shown versions. Never make an unshown lookup eligible as a citation."""

    def __init__(self, ctx, data):
        self.ctx = ctx
        self.store = ctx.store
        self.data = data
        self.records = data["records"] = {}
        self.pins = {}
        self.trials = {}
        self.discoveries = {}
        self.guidance = [g for g in current_guidance(ctx.store, None, team=True) if _shared(ctx.store, g["id"])]
        self.decisions = {g["id"] for g in self.guidance}
        self.threads = {}
        self.represented = set()

    def include_plan(self, keys, view):
        from opal.networking.planning_inputs import represented

        self.represented.update(represented(self.data))
        for task in view["tasks"].values():
            self.represented.update(event["id"] for event in task["history"])
        self.represented.update(q["head"] for q in view["questions"].values() if q["head"] != q["id"])
        for name in ("prior_requests", "prior_proposals", "waits"):
            self.represented.update(row["id"] for row in self.data.get(name, ()))
        for key in sorted(keys):
            self._include(key)

    def include_context(self, ambient):
        if ambient:
            self._surroundings()
        self._affected_threads()
        if ambient:
            self._earlier_evidence()
        self._offer_trials()
        self._investigations()
        guidance = self.guidance
        if not ambient and not self.trials and not self.discoveries:
            guidance = [item for item in guidance if item["id"] in self.pins]
        if guidance:
            self.data["guidance"] = guidance
            for item in guidance:
                self._include(item["id"])
        if ambient:
            self._datasets()

    def _surroundings(self):
        now = self.data["now"]
        peers = directions(self.store, now=datetime.fromisoformat(now.replace("Z", "+00:00")))
        if peers:
            self.data["peer_directions"] = [row for row in peers if _shared(self.store, row["id"])]
            for item in self.data["peer_directions"]:
                self._include(item["id"])
        for person in self.data["people"]:
            for key in _shared_notes(self.store, person):
                self._include(key)

    def _include(self, key):
        if key in self.pins:
            return
        if not _shared(self.store, key):
            raise Deferred("plan", "Required evidence unavailable", "Authorized current evidence")
        self.pins.update(source_pins(self.store, [key]))
        # The plan and the validated journal projection supply these records.
        if key in self.represented:
            return
        entry = self.store.get_entry(key)
        meta = entry.metadata
        if entry.entry_type == "decision" and key not in self.decisions:
            if meta.get("origin") in {"planning_forecast", "planning_observation", "planning_preference"}:
                raise Deferred("plan", "Owner input no longer available", "Current authorized estimate or note")
            raise Deferred("plan", "Decision unavailable to the team", "Shared current guidance")
        item = _record(self.store, entry)
        self.records[key] = item
        question = self.data["plan"]["questions"].get(key)
        if question:
            question["pending_review"] = item["pending_review"]
        if question or key in self.decisions:
            item.pop("text", None)
            item.pop("check", None)
        if entry.entry_type == "thread" and meta.get("thread_state"):
            self._thread(entry, item)

    def _thread(self, entry, item):
        key = entry.entry_id
        meta = entry.metadata
        state = meta["thread_state"]
        for field in ("thread_id", "title", "synthesis", "open_question", "remaining_gap", "objective_ids"):
            if state.get(field):
                item[field] = state[field]
        item["current"] = _latest(self.store, key)
        if not item["current"]:
            return
        self.threads[item["thread_id"]] = key
        material = state.get("material_evidence_ids", ())
        item["material"] = [ref for ref in material if _shared(self.store, ref)]
        for ref in item["material"]:
            self._include(ref)
        for signed in meta.get("authored_sources", ()):
            if signed["id"] in entry.derived_from:
                self._include(signed["id"])
                for ref in signed.get("basis_ids", ()):
                    if ref in entry.derived_from:
                        self._include(ref)
        if meta.get("discovery"):
            self._discovery(key, item)

    def _discovery(self, key, item):
        workspace = self.ctx.workspace_id
        candidate = impact_discovery.discovery_for(self.store, workspace, "system", key)
        if not candidate:
            raise Deferred("plan", "Discovery requires reassessment", "Updated evidence")
        for role in ("expectation", "finding"):
            self._include(candidate[role]["id"])
        self._include(candidate["objective_ref"]["revision"])
        fields = ("topic", "expectation", "finding", "explanation", "limitation", "objective_ref")
        item["candidate_discovery"] = {field: candidate[field] for field in fields}
        targets = impact_discovery.decision_targets(self.store, workspace, key, self.data["people"])
        eligible = []
        for target in targets:
            if target["id"] not in self.decisions:
                continue
            if target.get("estimate_ref"):
                estimate = target["estimate_ref"]["id"]
                if not _shared(self.store, estimate):
                    continue
                self.pins.update(source_pins(self.store, [estimate]))
            eligible.append(target)
        item["reviewable_decisions"] = self.discoveries[key] = eligible

    def _affected_threads(self):
        """Keep current versions linked to the trigger, its evidence and the plan, regardless of rank."""
        rows = self.store._index.connection.execute("""
            SELECT DISTINCT t.entry_id, origin.id, m.entry_id, m.kind FROM thread_latest t
            JOIN members m ON t.thread_id=m.thread_id JOIN entries origin ON origin.position=m.position
            WHERE m.entry_id IN (SELECT value FROM json_each(?)) ORDER BY t.entry_id, m.entry_id
        """, (canonical(list(self.pins)),))
        for key, origin, ref, kind in rows:
            if _shared(self.store, key) and _shared(self.store, origin):
                self._include(key)
                # A new version stores only its own additions. Preserve the membership
                # of an older, explicitly selected source without promoting context.
                material = self.records[key]["material"]
                if kind == "material" and ref not in material:
                    material.append(ref)

    def _earlier_evidence(self):
        """The current publication stores a delta. Carry forward visible material with its original authority."""
        for thread, key in list(self.threads.items()):
            material = self.records[key]["material"]
            for ref, origin in material_memberships(self.store, thread):
                if ref in material or not _shared(self.store, origin) or not _shared(self.store, ref):
                    continue
                self._include(ref)
                material.append(ref)

    def _offer_trials(self):
        """Resolve trial options after the current and earlier material have been assembled."""
        for key in self.threads.values():
            item = self.records[key]
            choices = _trial_choices(self.ctx, item, self.records)
            if choices:
                self.trials[key] = choices
                item["trial_inputs"] = {ref: [grant["id"] for grant in choice["trial_inputs"]]
                                        for ref, choice in choices.items()}

    def _investigations(self):
        from opal.networking.session_direction import in_flight_investigations

        if not self.threads:
            return
        current = in_flight_investigations(self.store, set(self.threads), viewer=None)
        for topic, jobs in current.items():
            for job in jobs:
                if _shared(self.store, job.entry_id):
                    self.pins.update(source_pins(self.store, [job.entry_id]))
                    row = self.records[self.threads[topic]]
                    row.setdefault("in_flight", []).append(asdict(job))

    def _datasets(self):
        # A referenced dataset is already present even if it predates the discovery window.
        rows = self.store._index.rows("type='dataset' AND active=1 AND scope!='private'", newest=True)
        added = 0
        for row in rows:
            if row["id"] in self.pins or not _shared(self.store, row["id"]):
                continue
            if added >= _MAX_DATASETS:
                self.data["dataset_window_incomplete"] = True
                break
            self._include(row["id"])
            added += 1


def _record(store, entry):
    from opal.distributed.relay_evidence import shared_measurement_basis
    from opal.distributed.trial_selection import method_evidence

    key = entry.entry_id
    meta = entry.metadata
    allowed, lineage = store._index.context_lineage(key, "system", "network", None, include_decision_basis=True)
    if not allowed:
        raise ValueError("Germinate evidence unavailable")
    text = revised_text(entry.entry_type, meta) or meta.get("effective_text") or entry.content
    item = dict(type=entry.entry_type, author=entry.source_user, at=entry.timestamp,
                pending_review=lineage["pending_review"], text=text)
    if entry.derived_from:
        item.update(cites=entry.derived_from, contributors=lineage["source_authors"])
    if check := current_plan(entry.entry_type, meta):
        item["check"] = check
    for field in ("limits", "limitations", "condition", "conditions", "qualification", "basis_changed",
                  "qualified", "system_generated", "reviewed_by", "tag"):
        if field in meta:
            item[field] = meta[field]
    if meta.get("capture") == "explicit":
        item["capture"] = "explicit"
    if premise_state(store).qualification(key, "system"):
        item["basis_changed"] = True
    signed = meta.get("browser_contribution")
    if isinstance(signed, dict) and signed.get("target_id") in entry.derived_from:
        item["relation"] = signed.get("relation")
        item["target_id"] = signed["target_id"]
    if entry.source_user == "remote_import" or any(meta.get(field) for field in (
            "origin_method", "replacement_intent", "imported_execution_sha256")):
        item["measurement_basis"] = shared_measurement_basis(store, entry)
    if entry.source_user == "remote_import" and isinstance(meta.get("method"), dict):
        selection = method_evidence(meta, entry.content)
        if not selection:
            raise Deferred("plan", "Incomplete imported method evidence", "Complete method edition")
        item.update(imported_method=True, text=selection)
    return item


def _latest(store, key):
    return bool(store._index.connection.execute(
        "SELECT 1 FROM thread_latest WHERE entry_id=?", (key,)).fetchone())


def _trial_choices(ctx, thread, records):
    """Offer only complete imported evidence with verified local inputs."""
    from opal.distributed.trial_selection import trial_choices

    if not (thread.get("open_question") or thread.get("remaining_gap")):
        return {}
    methods = []
    for key in thread["material"]:
        record = records[key]
        if record.get("imported_method") and not record["pending_review"]:
            methods.append(key)
    return trial_choices(ctx, methods) if methods else {}


def _trial(ctx, snapshot, row, task, cited):
    from opal.distributed.trial_selection import _check_open_thread, current_trial, validate_trial

    key = row.get("thread_entry_id")
    choices = snapshot["trials"].get(key)
    if not choices or task["owner"] != "agent" or row["action"] not in {"add", "edit", "queue"}:
        raise ValueError("Trial requires an offered agent method")
    records = snapshot["data"]["records"]
    item = records[key]
    question = item.get("open_question") or item.get("remaining_gap")
    selection = validate_trial(row.get("imported_trial"), choices, cited, question, snapshot["data"].get("guidance", ()))
    current_trial(ctx, selection, task["beneficiary"], proposal=True)
    _check_open_thread(ctx.store, dict(thread_id=item["thread_id"], thread_entry_id=key, imported_trial=selection))
    refreshed = _trial_choices(ctx, item, records).get(selection["mirror"])
    if not refreshed or selection["dataset"] not in refreshed["trial_inputs"]:
        raise ValueError("Selected file unavailable or changed")
    return selection


def _decision_review(snapshot, row, actor):
    ref = row["decision_ref"]
    targets = snapshot["discoveries"].get(row.get("thread_entry_id"), ())
    if (not isinstance(ref, dict) or set(ref) - {"id", "estimate_id"} or row["action"] != "review"
            or row.get("subject") != ref.get("id") or ref.get("id") not in row["sources"]):
        raise ValueError("Expected an exact decision review")
    target = next((d for d in targets if d["id"] == ref["id"] and d["owner"] == actor), None)
    if not target:
        raise ValueError("Review requires a shown decision and its owner")
    bound = dict(decision_id=target["id"], decision_ref=dict(id=target["id"], record_token=target["record_token"]))
    if "estimate_id" in ref:
        estimate = target.get("estimate_ref")
        if not estimate or estimate["id"] != ref["estimate_id"]:
            raise ValueError("Unrecognized decision estimate")
        bound["estimate_ref"] = estimate
    return bound


def capability_step(ctx, snapshot, row, task, proof):
    """Bind only a verified discovery or an explicit imported trial. Never execute it here."""
    actor = row.get("recipient") or task["owner"]
    if actor == "agent" and "capability" in task and task["capability"] not in snapshot["capabilities"]:
        raise ValueError("Investigator capability unavailable")
    records = snapshot.get("data", {}).get("records", {})
    cited = set(row["sources"])
    basis = cited.union(task.get("sources", {}))
    cites_method = any(records.get(key, {}).get("imported_method") for key in basis)
    key = row.get("thread_entry_id")
    discoveries = snapshot.get("discoveries", {})
    extra = {}
    if "imported_trial" in row or (actor == "agent" and cites_method):
        extra["imported_trial"] = _trial(ctx, snapshot, row, task, cited)
    referenced = discoveries.keys() & basis
    if "decision_ref" in row or key in discoveries or referenced:
        if key not in discoveries or referenced - {key}:
            raise ValueError("Discovery requires an exact thread reference")
        if "decision_ref" in row:
            extra.update(_decision_review(snapshot, row, actor))
        step = dict(thread_entry_id=key, actor=actor, record_ids=list(cited), **extra)
        candidate = impact_discovery.discovery_for(ctx.store, ctx.workspace_id, actor, key)
        if not candidate or not proof:
            raise ValueError("A discovery step requires current evidence and a verified generation.")
        impact_discovery.check_journal_step(ctx.store, ctx.workspace_id, step)
        extra.update(proof, discovery_ref={"id": key, "record_token": candidate["record_token"]})
    return extra

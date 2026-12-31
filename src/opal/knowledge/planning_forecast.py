"""Compare an authenticated owner's alternatives against current workspace evidence.

ForecastBook.record appends the original assumptions for one owner and scope.
view recalculates eligibility, time left and explicitly requested observations
without authorizing any work. The worker uses expirations for reconsideration.
"""

from datetime import datetime
import json

from opal.knowledge.knowledge_index import _ACCESS_LINEAGE
from opal.knowledge.planning import (
    PREFIX, Plan, canonical, current_sources, digest, live_people, planning_time, planning_version, source_pins,
)
from opal.knowledge.planning_timing import assess
from opal.knowledge.planning_integrity import intact, recorded_state


_FORECAST = PREFIX + "forecast:"
_ASSESSMENT = PREFIX + "assessment:"


def _when(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("A forecast needs a date with a time zone")
    return value


def _latest(store):
    """Select heads before visibility checks so withdrawal cannot resurrect an older forecast."""
    rows = store._index.connection.execute("""
        SELECT id, user FROM entries WHERE type='decision' AND output='forecast'
            AND operation LIKE 'mycelium-plan:forecast:%' ORDER BY position DESC
    """)
    seen = set()
    people = live_people(store)
    for row in rows:
        if row["user"] in {"system", "agent", "remote_import"} or (people is not None and row["user"] not in people):
            continue
        entry = store.get_entry(row["id"])
        try:
            data = json.loads(entry.content)
            subject = (data["workspace_id"], row["user"], data["scope"])
            if subject in seen:
                continue
            seen.add(subject)
            operation = _FORECAST + digest([data["workspace_id"], row["user"], data["request"]])
            if (entry.metadata.get("publication_operation") != operation
                    or entry.metadata.get("origin") != "planning_forecast"
                    or entry.entry_id != store.publication_entry_id(operation, "forecast", source_user=row["user"])
                    or entry.derived_from != sorted(data["sources"]) or entry.stale
                    or entry.metadata.get("revoked") or entry.share_scope == "private"):
                continue
            if recorded_state(store, entry):
                yield entry, data
        except (ValueError, KeyError, TypeError):
            continue


def expirations(store, now):
    """Expose the next change in feasibility, including missed boundaries after downtime."""
    by_workspace = {}
    for entry, row in _latest(store):
        if row["decision"] is None:
            continue
        if now >= _when(row["expires"]):
            yield entry.entry_id, "forecast", row["expires"]
            continue
        workspace = row["workspace_id"]
        if workspace not in by_workspace:
            people = live_people(store)
            if people is None:
                people = {r[0] for r in store._index.connection.execute(
                    "SELECT DISTINCT user FROM entries WHERE type='decision' AND operation LIKE 'mycelium-plan:%'")}
            book = ForecastBook(store, workspace, people)
            by_workspace[workspace] = {item["id"]: item for item in book.view("system", now)}
        current = by_workspace[workspace].get(entry.entry_id)
        if current:
            crossed = [t for t in current["assessment"]["transitions"] if _when(t) <= now]
            if crossed:
                yield entry.entry_id, "feasibility", crossed[-1]


def local_basis(store, workspace, pins, previous=None):
    """Require the full ancestry to stay in scope and independent of any record being replaced."""
    for key in pins:
        rows = store._index.connection.execute(_ACCESS_LINEAGE + " SELECT id FROM lineage", (key, None))
        for row in rows:
            if row["id"] == previous or not intact(store, row["id"]):
                return False
            entry = store.get_entry(row["id"])
            if entry.metadata.get("workspace_id", workspace) != workspace:
                return False
    return True


def is_current_forecast(store, workspace_id, entry_id):
    """Check whether an estimate or withdrawal is still the latest owner publication."""
    return any(row["workspace_id"] == workspace_id and entry.entry_id == entry_id for entry, row in _latest(store))


class ForecastBook:
    """Bind estimates to the server roster and authenticated owner in a single workspace."""

    def __init__(self, store, workspace_id, people):
        self.store = store
        self.workspace_id = workspace_id
        self.people = set(people) - {"system", "agent", "remote_import"}
        self.plan = Plan(store, workspace_id, people)

    def _check_options(self, actor, row, now, people):
        tasks = self.plan.view(actor)["tasks"]
        decision = row["decision"]
        assess(row, now, tasks, {"items": []})
        for supplier in decision.get("availability_from", {}).values():
            if supplier not in people:
                raise ValueError("Unknown supplier")
        for option in decision["options"]:
            if not {"task_id", "revision"}.intersection(option):
                continue
            task = tasks.get(option.get("task_id"))
            if (not task or task["revision"] != option.get("revision")
                    or task["revision"] not in row["sources"]):
                raise ValueError("Expected a visible task with its exact version pinned")

    def record(self, actor, request_id, *, scope, at, sources, decision, head=None, expires=None):
        """Append, replace or withdraw the actor's comparison. Supply the current head for any change."""
        if actor not in self.people or (decision is not None and decision.get("owner") != actor):
            raise PermissionError("Only the decision owner may change a forecast")
        if not all(isinstance(key, str) and key.strip() for key in (scope, request_id)):
            raise ValueError("Missing decision scope or request")
        now = _when(at)
        if decision is not None:
            horizon = _when(decision["horizon"])
            until = horizon if expires is None else _when(expires)
            if not now < until <= horizon or not sources:
                raise ValueError("Expected a supported forecast within the decision horizon")
            expires = until.isoformat()
        row = dict(workspace_id=self.workspace_id, request=request_id, scope=scope, at=now.isoformat(),
                   expires=expires, sources=sources, decision=decision, head=head)
        operation = _FORECAST + digest([self.workspace_id, actor, request_id])
        with self.store.locked(), planning_time(now):
            people = live_people(self.store, self.people, workspace_id=self.workspace_id)
            if actor not in people:
                raise PermissionError("Decision owner no longer available")
            self.store.recover_pending_append()
            prior = self.store.get_publication(operation, "forecast", source_user=actor)
            if prior:
                if prior.content != canonical(row):
                    raise ValueError("Forecast request reused with different assumptions")
                return prior.entry_id
            latest = next((e for e, r in _latest(self.store) if e.source_user == actor and r["scope"] == scope
                           and r["workspace_id"] == self.workspace_id), None)
            if (latest.entry_id if latest else None) != head or (decision is None and not latest):
                raise ValueError("Forecast head changed")
            if latest and _when(json.loads(latest.content)["at"]) > now:
                raise ValueError("Cannot replace a later forecast")
            self.plan._check_basis(actor, sources, reviewed=True)
            if not local_basis(self.store, self.workspace_id, sources, head):
                raise ValueError("A forecast needs independent evidence in this workspace")
            if decision is not None:
                self._check_options(actor, row, now, people)
            meta = dict(origin="planning_forecast", workspace_id=self.workspace_id, decision_state="estimate",
                        pollinate_eligible=False)
            output = dict(output_id="forecast", entry_type="decision", content=canonical(row),
                          derived_from=sorted(sources), metadata=meta)
            return self.store.publish(operation, [output], source_user=actor)[0]

    def view(self, viewer, now):
        """Return only current, supported estimates with the latest evidence for this viewer."""
        from opal.knowledge.planning_history import PlanHistory

        clock = _when(now)
        with self.store.locked(), planning_time(clock):
            people = self.plan._actor(viewer)
            history = PlanHistory(self.store, self.workspace_id, people)
            self.store._index.ensure()
            tasks = None
            results = []
            for entry, row in _latest(self.store):
                if row["workspace_id"] != self.workspace_id or entry.source_user not in people:
                    continue
                pins = {entry.entry_id: planning_version(entry), **row["sources"]}
                if not all(current_sources(self.store, pins, who, reviewed=True) for who in ("system", viewer)):
                    continue
                if not local_basis(self.store, self.workspace_id, pins) or clock < _when(row["at"]):
                    continue
                item = dict(id=entry.entry_id, owner=entry.source_user, scope=row["scope"], at=row["at"],
                            expires=row["expires"], pins=pins)
                if row["decision"] is None or clock >= _when(row["expires"]):
                    item["status"] = "withdrawn" if row["decision"] is None else "expired"
                else:
                    if tasks is None:
                        visible = self.plan.view(viewer)["tasks"]
                        tasks = {key: task for key, task in visible.items()
                                 if task.get("beneficiary", task["owner"]) in people}
                    cohort = history.cohort(viewer, row["scope"], clock)
                    for observation in cohort["items"]:
                        pins.update(observation["pins"])
                    assessment = assess(row, clock, tasks, cohort)
                    changes = [t for t in assessment["transitions"] if _when(t) > clock]
                    heads = {}
                    for option in row["decision"]["options"]:
                        key = option.get("task_id")
                        if key in tasks:
                            heads[key] = tasks[key]["head"]
                    pins.update(source_pins(self.store, heads.values(), viewer))
                    item.update(status="current", assumptions=row["decision"], history=cohort, heads=heads,
                                assessment=assessment, valid_until=min([row["expires"], *changes], key=_when))
                results.append(item)
            return results


def bind_assessment(store, workspace, item, now):
    """Pin the exact supporting sample and validity window without repeating private input text."""
    from opal.knowledge.planning_history import active_ids

    if item["status"] != "current" or _when(now) >= _when(item["valid_until"]):
        raise ValueError("Expired or withdrawn comparison")
    sample = sorted(active_ids(store, workspace, item["scope"], now))
    if sample != sorted(observation["id"] for observation in item["history"]["items"]):
        raise ValueError("Observation sample changed")
    pins = item["pins"]
    if not current_sources(store, pins, "system", reviewed=True):
        raise ValueError("Comparison evidence changed")
    row = dict(workspace=workspace, forecast=item["id"], scope=item["scope"], until=item["valid_until"],
               sample=sample, heads=item["heads"], pins=pins)
    return _publish_basis(store, workspace, row)


def bind_report(store, workspace, key, version, now):
    """Check direct supplier citations separately from historical forecast-error evidence."""
    from opal.knowledge.planning_history import active_ids

    entry = store.get_entry(key)
    if entry.metadata.get("origin") != "planning_observation":
        return None
    report = json.loads(entry.content)
    if key not in active_ids(store, workspace, report["scope"], now):
        raise ValueError("This observation is no longer active")
    if report["kind"] not in {"availability", "estimate"} or not report["end"]:
        return None
    return _publish_basis(store, workspace, dict(workspace=workspace, until=report["end"],
                                                  report=key, pins={key: version}))


def _publish_basis(store, workspace, row):
    output = dict(output_id="basis", entry_type="relationship", content=canonical(row), derived_from=sorted(row["pins"]),
                  metadata=dict(workspace_id=workspace, origin="planning_assessment", pollinate_eligible=False))
    return store.publish(_ASSESSMENT + digest(row), [output], source_user="system")[0]


def current_assessment(store, workspace, entry_id, now):
    """Require the same usable time window, evidence, task heads and comparable observations at consumption."""
    from opal.knowledge.planning_history import active_ids

    entry = store.get_entry(entry_id)
    if not recorded_state(store, entry):
        return False
    row = json.loads(entry.content)
    if (row["workspace"] != workspace or entry_id != store.publication_entry_id(_ASSESSMENT + digest(row), "basis")
            or now >= _when(row["until"])):
        return False
    for key, version in row["pins"].items():
        if planning_version(store.get_entry(key)) != version:
            return False
    if "report" in row:
        return True
    if row["heads"]:
        heads = {}
        members = live_people(store)
        rows = store._index.rows("type='task' AND output='event' AND operation LIKE 'mycelium-plan:%'", ())
        plan = Plan(store, workspace, ())
        for record in store._index.read(rows):
            if plan._trusted(record):
                event = json.loads(record["content"])
                key = event.get("task_id") or record["entry_id"]
                if (members is not None and key in row["heads"] and event.get("task")
                        and event["task"].get("beneficiary", event["task"]["owner"]) not in members):
                    return False
                if (event["action"] == "wait" and event["head"] == row["heads"].get(key)
                        and entry_id in event["sources"]):
                    continue
                heads[key] = record["entry_id"]
        if not all(heads.get(key) == previous for key, previous in row["heads"].items()):
            return False
    return sorted(active_ids(store, workspace, row["scope"], now)) == row["sample"]

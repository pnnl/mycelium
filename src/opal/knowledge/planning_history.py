"""Keep actual call usage private and share only sourced planning observations.

record_usage saves a collector's counters for one worker request. compute_bill
prices them against an explicit schedule. PlanHistory.observe records an
authenticated report and cohort selects comparable evidence at read time.
Corrections retire a previous report without rewriting it or inheriting its text.
"""

import json
import math
from datetime import datetime, timezone
from decimal import Decimal, DecimalException

from opal.knowledge.knowledge_index import _ACCESS_LINEAGE
from opal.knowledge.planning import PREFIX, canonical, current_sources, digest, live_people, planning_version
from opal.knowledge.planning_integrity import intact, recorded_state


_OBSERVATION = PREFIX + "observation:"
_RETIREMENT = PREFIX + "retired-observation:"
_FORECASTS = {"availability", "estimate"}
_FINISHED = {"completed", "failed"}
_COUNTERS = {
    "input_tokens": "input",
    "output_tokens": "output",
    "cache_read_input_tokens": "cache_read",
    "cache_creation_input_tokens": "cache_write",
}


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _time(value):
    instant = datetime.fromisoformat(value) if isinstance(value, str) else value
    if not isinstance(instant, datetime) or instant.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required")
    return instant.astimezone(timezone.utc)


def _counters(call):
    if not isinstance(call, dict) or not _text(call.get("model")):
        raise ValueError("Missing metered model")
    result = {"model": call["model"]}
    for field in _COUNTERS:
        value = call.get(field)
        if type(value) is not int or value < 0:
            raise ValueError("Invalid token count")
        result[field] = value
    return result


def compute_bill(calls, rates):
    """Price metered tokens in USD at per-model rates per million, or return None when unknown."""
    total = Decimal(0)
    try:
        for call in calls:
            counts = _counters(call)
            for field, price in _COUNTERS.items():
                if not counts[field]:
                    continue
                rate = Decimal(str(rates[counts["model"]][price]))
                if not rate.is_finite() or rate < 0:
                    return None
                total += counts[field] * rate
        billed = float(total / 1_000_000)
        return billed if math.isfinite(billed) else None
    except (DecimalException, KeyError, TypeError, ValueError, OverflowError):
        return None


def _usage(call, workspace_id, stage, request_id):
    result = _counters(call)
    for field, expected in (("workspace_id", workspace_id), ("stage", stage), ("request_id", request_id)):
        if field in call and call[field] != expected:
            raise ValueError("Usage belongs to a different request")
    duration = call.get("duration_ms")
    if duration is not None and (type(duration) is not int or duration < 0):
        raise ValueError("Invalid call duration")
    result["duration_ms"] = duration
    return result


def record_usage(store, workspace_id, request_id, stage, at, calls):
    """Save one trusted worker's collect_llm_usage results, excluding prompts, credentials and prices."""
    if not calls:
        return None
    if not all(map(_text, [workspace_id, request_id, stage])):
        raise ValueError("Missing request attribution")
    metered = [_usage(call, workspace_id, stage, request_id) for call in calls]
    operation = PREFIX + "usage:" + digest([workspace_id, stage, request_id])
    metadata = dict(origin="planning_usage", workspace_id=workspace_id, stage=stage,
                    request_id=request_id, decision_state="estimate", pollinate_eligible=False)
    content = canonical(dict(at=_time(at).isoformat(), calls=metered))
    output = dict(output_id="usage", entry_type="decision", content=content,
                  share_scope="private", metadata=metadata)
    with store.locked():
        live_people(store, workspace_id=workspace_id)
        store.recover_pending_append()
        previous = store.get_publication(operation, "usage")
        if previous and not recorded_state(store, previous):
            raise ValueError("Changed usage receipt")
        return store.publish(operation, [output], source_user="system")[0]


def _cohort_prefix(workspace_id, scope):
    return _OBSERVATION + digest([workspace_id, scope]) + ":"


def _operation_prefix(workspace_id, data, meta):
    prefix = _cohort_prefix(workspace_id, data["scope"])
    predecessor = meta.get("retirement", "new")
    timer = "expires" if data["kind"] in _FORECASTS and data["end"] else "report"
    return f"{prefix}{predecessor}:{timer}:"


def _observation(store, workspace_id, entry):
    """Check producer and original bytes before trusting the scope or reported quantities."""
    try:
        meta = entry.metadata
        operation = meta["publication_operation"]
        if (entry.entry_type != "decision" or entry.share_scope != "workspace"
                or entry.source_user in {"system", "agent", "remote_import"}
                or meta["workspace_id"] != workspace_id or meta["origin"] != "planning_observation"
                or meta["decision_state"] != "estimate" or meta["publication_output"] != "observation"
                or store.publication_entry_id(operation, "observation", source_user=entry.source_user) != entry.entry_id
                or not recorded_state(store, entry)):
            return None
        data = _report(**json.loads(entry.content))
        if (not operation.startswith(_operation_prefix(workspace_id, data, meta))
                or sorted(data["sources"]) != entry.derived_from):
            return None
        if "retirement" in meta:
            marker = store.get_publication(meta["retirement"], "retired")
            if (not marker or not recorded_state(store, marker)
                    or marker.content != digest(entry.to_dict())):
                return None
        return data
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        return None


def _retirement(workspace_id, entry_id):
    return _RETIREMENT + digest([workspace_id, entry_id])


def _current(store, workspace_id, entry):
    """Either half of a correction prevents a damaged restore from reviving its predecessor."""
    try:
        people = live_people(store, workspace_id=workspace_id)
    except PermissionError:
        return None
    if people is not None and entry.source_user not in people:
        return None
    data = _observation(store, workspace_id, entry)
    if not data:
        return None
    if people is not None and data["realized"]:
        forecast = store._index.rows("id=?", (data["realized"],))
        if not forecast or forecast[0]["user"] not in people:
            return None
    retired = _retirement(workspace_id, entry.entry_id)
    if store.get_publication(retired, "retired"):
        return None
    successor = _cohort_prefix(workspace_id, data["scope"]) + retired + ":*"
    for row in store._index.rows("operation GLOB ?", (successor,)):
        expected = store.publication_entry_id(row["operation"], "observation", source_user=entry.source_user)
        if row["id"] == expected:
            return None
    return data


def is_current_observation(store, workspace_id, entry_id):
    """Check authors, integrity and supersession. Callers still need access, evidence and time checks."""
    with store.locked():
        try:
            entry = store.get_entry(entry_id)
        except KeyError:
            return False
        return _current(store, workspace_id, entry) is not None


def _shared(store, workspace_id, pins, viewer):
    for reader in {viewer, "system"}:
        if not current_sources(store, pins, reader, reviewed=True):
            return False
    from opal.knowledge.planning_forecast import local_basis
    if not local_basis(store, workspace_id, pins):
        return False
    for key in pins:
        if not store._index.federation_permits(key, "") or not intact(store, key):
            return False
        if store.get_entry(key).metadata.get("workspace_id", workspace_id) != workspace_id:
            return False
    return True


def _item(store, workspace_id, entry_id, viewer):
    entry = store.get_visible_entry(entry_id, viewer)
    if not entry:
        return None
    data = _current(store, workspace_id, entry)
    if not data:
        return None
    pins = data.pop("sources")
    pins[entry_id] = planning_version(entry)
    if not _shared(store, workspace_id, pins, viewer):
        return None
    return dict(data, id=entry_id, actor=entry.source_user, observed_at=entry.timestamp, pins=pins)


def observation_scope(store, workspace_id, entry_id):
    """Resolve a shared observation for worker reconsideration even at or after expiry."""
    with store.locked():
        item = _item(store, workspace_id, entry_id, "system")
        return item["scope"] if item else None


def expirations(store):
    """Yield supplier activation and optional expiry timers under the worker's workspace read lock."""
    rows = store._index.rows("operation GLOB ? AND active=1 AND scope='workspace'",
                             (_OBSERVATION + "*",))
    for row in rows:
        workspace = store.get_entry(row["id"]).metadata.get("workspace_id")
        item = _item(store, workspace, row["id"], "system")
        if not item or item["kind"] not in _FORECASTS:
            continue
        yield item["id"], "availability", item["start"]
        if item["end"]:
            yield item["id"], "observation", item["end"]


def _shared_basis(store, workspace_id, key, sources):
    """Avoid evaluating a dependent decision's own cohort while checking its structural basis."""
    from opal.knowledge.scientific_premises import premise_state
    from opal.knowledge.planning_forecast import local_basis

    index = store._index
    if not local_basis(store, workspace_id, sources):
        return False
    visible, private = index.lineage_access(key, "system", honor_revocation=True, include_decision_basis=True)
    if not visible or private or not index.active_lineage(key) or not index.federation_permits(key, ""):
        return False
    allowed, lineage = index.context_lineage(key, "system", "network", None, include_decision_basis=True)
    if not allowed or lineage["pending_review"] or premise_state(store).visible_causes(key, "system"):
        return False
    for source_id, version in sources.items():
        source = store.get_entry(source_id)
        if source.metadata.get("workspace_id", workspace_id) != workspace_id:
            return False
        if planning_version(source) != version or not intact(store, source_id):
            return False
    rows = index.connection.execute(_ACCESS_LINEAGE + """
        SELECT e.id FROM lineage l JOIN entries e ON e.id=l.id
        WHERE e.id!=? AND e.operation GLOB ?
    """, (key, None, key, _OBSERVATION + "*"))
    return all(is_current_observation(store, workspace_id, row["id"]) for row in rows)


def active_ids(store, workspace_id, scope, now):
    """Identify structurally current shared samples for invalidation, without authorizing a decision."""
    clock = _time(now)
    prefix = _cohort_prefix(workspace_id, scope)
    result = set()
    with store.locked():
        rows = store._index.rows("operation GLOB ? AND active=1 AND scope='workspace'", (prefix + "*",))
        for row in rows:
            key = row["id"]
            data = _current(store, workspace_id, store.get_entry(key))
            if data and _measure(data, clock) and _shared_basis(store, workspace_id, key, data["sources"]):
                result.add(key)
    return result


def _report(kind, scope, start, end, sources, amount, unit, realized):
    if kind not in _FORECASTS | _FINISHED | {"open"} or not _text(scope):
        raise ValueError("Unknown time semantics or missing comparison scope")
    start = _time(start)
    end = _time(end) if end is not None else None
    if (kind in _FINISHED and end is None) or (kind == "open" and end is not None):
        raise ValueError("Only a finished interval has an observed completion time")
    if end is not None and (end < start or (kind in _FORECASTS and end == start)):
        raise ValueError("Invalid time range")
    if amount is not None and (type(amount) not in (int, float) or not math.isfinite(amount) or not _text(unit)):
        raise ValueError("A finite quantity requires a unit")
    if unit is not None and not _text(unit):
        raise ValueError("Invalid unit")
    if not isinstance(sources, dict) or not sources or not all(map(_text, sources)):
        raise ValueError("Shared evidence is required")
    if realized is not None and (kind not in _FINISHED or realized not in sources):
        raise ValueError("An observed result must pin its forecast")
    return dict(kind=kind, scope=scope, start=start.isoformat(), end=end.isoformat() if end else None,
                sources=dict(sources), amount=amount, unit=unit, realized=realized)


def _measure(item, now):
    start = _time(item["start"])
    end = _time(item["end"]) if item["end"] else None
    if start > now or (item["kind"] in _FINISHED and end > now):
        return None
    if item["kind"] in _FORECASTS:
        if end and now >= end:
            return None
        return dict(item, hours=None)
    elapsed = (end or now) - start
    return dict(item, hours=elapsed.total_seconds() / 3600)


def _error(forecast, actual):
    """Only compare an explicitly paired outcome in the forecast's own units."""
    if forecast["amount"] is None or forecast["start"] > actual["end"]:
        return None
    if forecast["end"] and forecast["end"] <= actual["start"]:
        return None
    unit = forecast["unit"]
    if unit == "elapsed_hours":
        measured = actual["hours"]
    elif unit == actual["unit"] and actual["amount"] is not None:
        measured = actual["amount"]
    else:
        return None
    difference = Decimal(str(measured)) - Decimal(str(forecast["amount"]))
    return dict(forecast=forecast["id"], actor=forecast["actor"], observed=actual["id"],
                unit=unit, expected=forecast["amount"], actual=measured, error=float(difference))


class PlanHistory:
    """Bind human reports and read access to the authenticated workspace roster."""

    def __init__(self, store, workspace_id, people):
        if not _text(workspace_id):
            raise ValueError("Missing workspace")
        self.store = store
        self.workspace_id = workspace_id
        self.people = {person for person in people if _text(person)} - {"system", "agent", "remote_import"}

    def observe(self, actor, request_id, *, kind, scope, start, end=None, sources,
                amount=None, unit=None, corrects=None, realized=None):
        """Report one interval or estimate. End is exclusive expiry for availability and estimates.
        Supply a pinned estimate as realized to compare its prediction with an actual result.
        """
        if not _text(request_id) or (corrects is not None and not _text(corrects)):
            raise ValueError("Missing request or correction identity")
        data = _report(kind, scope, start, end, sources, amount, unit, realized)
        token = digest([self.workspace_id, actor, request_id])
        meta = dict(origin="planning_observation", workspace_id=self.workspace_id,
                    decision_state="estimate", pollinate_eligible=False)
        if corrects:
            meta["retirement"] = _retirement(self.workspace_id, corrects)
        operation = _operation_prefix(self.workspace_id, data, meta) + token
        output = dict(output_id="observation", entry_type="decision", content=canonical(data),
                      derived_from=sorted(data["sources"]), metadata=meta)
        with self.store.locked():
            people = live_people(self.store, self.people, workspace_id=self.workspace_id)
            if actor not in people:
                raise PermissionError("Authenticated workspace member required")
            self.store.recover_pending_append()
            self._check_evidence(actor, data, people)
            prior = self.store._index.rows("operation GLOB ?", (_OBSERVATION + "*:" + token,))
            if prior:
                entry = self.store.get_entry(prior[0]["id"])
                if (len(prior) != 1 or entry.source_user != actor or entry.content != output["content"]
                        or entry.metadata.get("retirement") != meta.get("retirement")
                        or not _observation(self.store, self.workspace_id, entry)):
                    raise ValueError("Changed observation under the same request")
                return entry.entry_id
            if corrects:
                return self._correct(actor, operation, output, corrects, data)
            return self.store.publish(operation, [output], source_user=actor)[0]

    def _check_evidence(self, actor, data, people):
        if not _shared(self.store, self.workspace_id, data["sources"], actor):
            raise ValueError("Changed or unavailable evidence")
        if data["realized"]:
            forecast = _item(self.store, self.workspace_id, data["realized"], actor)
            if (not forecast or forecast["actor"] not in people
                    or forecast["kind"] != "estimate" or forecast["scope"] != data["scope"]):
                raise ValueError("A comparable supplier estimate is required")

    def _correct(self, actor, operation, output, corrects, data):
        previous = _item(self.store, self.workspace_id, corrects, actor)
        if not previous or previous["actor"] != actor or previous["scope"] != data["scope"]:
            raise ValueError("Current report by this author required")
        for key in data["sources"]:
            query = _ACCESS_LINEAGE + "SELECT 1 FROM lineage WHERE id=?"
            if self.store._index.connection.execute(query, (key, None, corrects)).fetchone():
                raise ValueError("A correction cannot depend on the report it retires")
        with self.store.atomic_publication() as staged:
            key = staged.publish(operation, [output], source_user=actor)[0]
            marker = dict(output_id="retired", entry_type="decision", share_scope="private",
                          content=digest(staged.get_entry(key).to_dict()),
                          metadata=dict(origin="planning_retirement", workspace_id=self.workspace_id))
            staged.publish(output["metadata"]["retirement"], [marker], source_user="system")
        return key

    def cohort(self, viewer, scope, now):
        """Return current comparable evidence. Open hours are lower bounds and n counts all items."""
        if not _text(scope):
            raise ValueError("Missing comparison scope")
        now = _time(now)
        items, errors = [], []
        with self.store.locked():
            people = live_people(self.store, self.people, workspace_id=self.workspace_id)
            if viewer != "system" and viewer not in people:
                raise PermissionError("Workspace access required")
            for item in self._reports(viewer, scope, now, people):
                if item["realized"]:
                    forecast = _item(self.store, self.workspace_id, item["realized"], viewer)
                    if not forecast or forecast["actor"] not in people:
                        continue
                    error = _error(forecast, item)
                    if error:
                        errors.append(error)
                items.append(item)
        span = [item["start"] for item in items]
        for item in items:
            if item["kind"] not in _FORECASTS:
                span.append(item["end"] or now.isoformat())
        return dict(scope=scope, items=items, n=len(items), span=[min(span), max(span)] if span else None,
                    open=sum(item["kind"] == "open" for item in items), errors=errors)

    def _reports(self, viewer, scope, now, people):
        prefix = _cohort_prefix(self.workspace_id, scope)
        rows = self.store._index.rows("operation GLOB ? AND active=1 AND scope='workspace'", (prefix + "*",))
        for row in rows:
            if row["user"] not in people:
                continue
            report = _item(self.store, self.workspace_id, row["id"], viewer)
            if not report:
                continue
            item = _measure(report, now)
            if item:
                yield item

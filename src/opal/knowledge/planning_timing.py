"""Reassess an owner's forecast and identify when each option stops fitting.

assess works on a copy using current task revisions and an authorized observation
cohort. Deadlines include equality. The worker also needs past crossings so a
restart can discover missed changes before the forecast expires.
"""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from math import floor

from opal.knowledge import planning_costs


_TICK = timedelta(microseconds=1)
_TICKS_PER_HOUR = timedelta(hours=1) // _TICK


def assess(row, now, tasks, history):
    """Compare a live forecast and report every deadline crossing during its lifetime.
    Supply tasks and observations for the same viewer and instant.
    """
    decision = deepcopy(row["decision"])
    if not isinstance(decision, dict) or not isinstance(decision.get("options"), list):
        raise ValueError("Expected alternatives for this decision")
    _capacity(decision, history)
    terms = planning_costs._terms(decision)
    start = _instant(row["at"])
    elapsed = (_instant(now) - start) // _TICK
    lifetime = (_instant(row["expires"]) - start) // _TICK
    deadline = terms.get("deadline_hours")
    if deadline is not None:
        # Check the exact limit here. A rounded remaining hour count is only for display.
        decision.pop("deadline_hours")
        deadline *= _TICKS_PER_HOUR

    transitions = set()
    decision["options"] = planning_costs._unique(decision["options"])
    for option in decision["options"]:
        blocked = option.setdefault("blocked", [])
        if not isinstance(blocked, list):
            raise ValueError("Expected eligibility reasons")
        task_deadline = _tasks(option, tasks, blocked)
        _durations(option, history)
        limit = deadline
        if task_deadline is not None:
            task_limit = (task_deadline - start) // _TICK
            limit = task_limit if limit is None else min(limit, task_limit)
        if limit is not None:
            crossing = _crossing(option, terms, limit, elapsed)
            if crossing is not None and 0 < crossing < lifetime:
                transitions.add((start + crossing * _TICK).isoformat())

    result = planning_costs.compare(decision)
    if deadline is not None:
        result["deadline_hours"] = float(max(0, deadline - elapsed) / _TICKS_PER_HOUR)
    result["transitions"] = sorted(transitions)
    return result


def _instant(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("A forecast needs a date with a time zone")
    return value.astimezone(timezone.utc)


def _crossing(option, terms, limit, elapsed):
    """Use the unrounded worst case from the calculator before converting to JSON."""
    bounds = planning_costs._option(option, terms)["range_hours"]
    if bounds is None:
        option["blocked"].append("Cannot guarantee the deadline without an elapsed time estimate")
        return None
    crossing = floor(limit - bounds[1] * _TICKS_PER_HOUR) + 1
    if elapsed >= crossing:
        option["blocked"].append("Cannot guarantee the deadline")
    return crossing


def _tasks(option, tasks, blocked):
    task_id = option.pop("task_id", None)
    revision = option.pop("revision", None)
    if task_id is None and revision is None:
        return None
    task = tasks.get(task_id)
    if not task or task["revision"] != revision:
        blocked.append("Instruction unavailable or replaced")
        return None
    if task["state"] != "accepted" or task["held"] or task["missing"] or task["wait"]:
        blocked.append("Requires current acceptance, evidence and available inputs")
    if task.get("deadline") is None:
        return None
    try:
        return _instant(task["deadline"])
    except ValueError:
        blocked.append("Unconfirmed task deadline")
        return None


def _durations(option, history):
    """Only use a sample mean if the owner expressly selected that estimator and scope."""
    option["intervals"] = planning_costs._unique(option.get("intervals", []))
    for interval in option["intervals"]:
        estimator = interval.pop("estimate_from", None)
        if estimator is None:
            continue
        if estimator != "completed_mean":
            raise ValueError("Unknown duration estimate")
        times = [Fraction(str(item["hours"])) for item in history["items"] if item["kind"] == "completed"]
        if times:
            interval["hours"] = sum(times) / len(times)


def _capacity(decision, history):
    """Use the named supplier's one current report. Ambiguous reports cannot increase capacity."""
    suppliers = decision.pop("availability_from", {})
    if not isinstance(suppliers, dict):
        raise ValueError("Expected named suppliers by resource")
    for unit, person in suppliers.items():
        reports = [item["amount"] for item in history["items"] if item["kind"] == "availability"
                   and item["actor"] == person and item["unit"] == unit]
        balance = reports[0] if len(reports) == 1 else None
        decision.setdefault("available", {})[unit] = balance if balance is not None and balance >= 0 else None

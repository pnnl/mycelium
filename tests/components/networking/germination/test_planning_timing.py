"""Test contract: forecast holds change at exact last permissible start times.

How: move an aware clock across decision and task deadlines, vary only completed
durations, and check the entire timer list before and after each transition.
Out of scope: observation authorization, durable timer replay and dispatch.
"""

from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from opal.knowledge.planning_timing import assess

pytestmark = pytest.mark.gate

_AT = datetime(2027, 1, 2, 6, tzinfo=timezone.utc)
_TICK = timedelta(microseconds=1)
_HOUR = timedelta(hours=1)


def _option(key, hours, **fields):
    return dict(id=key, intervals=[dict(id=key, hours=hours)], **fields)


def _row(*options, **terms):
    horizon = (_AT + 8 * _HOUR).isoformat()
    decision = dict(owner="mira", success="A reviewed report.", horizon=horizon,
                    objective="min_elapsed", risk="mean", options=list(options), **terms)
    return dict(at=_AT.isoformat(), expires=horizon, decision=decision)


def test_decimal_hours_fit_exactly_until_the_next_clock_tick():
    """A twelve-minute job can still meet an eighteen-minute deadline after six minutes.
    The first impossible instant is one microsecond after the inclusive boundary.
    """
    row = _row(_option("review", 0.2), deadline_hours=0.3)
    boundary = _AT + timedelta(minutes=6)

    on_time = assess(row, boundary, {}, {"items": []})
    late = assess(row, boundary + _TICK, {}, {"items": []})

    assert on_time["preferred"] == ["review"] and on_time["deadline_hours"] == 0.2
    assert late["preferred"] == []
    assert on_time["transitions"] == late["transitions"] == [(boundary + _TICK).isoformat()]


def test_completed_sample_preserves_a_decimal_tie():
    """Six and twelve completed minutes average nine minutes, tying 0.15 hour.
    An open observation, a failed attempt and an interval without the estimator stay separate.
    """
    option = _option("sample", 3)
    option["intervals"][0]["estimate_from"] = "completed_mean"
    row = _row(option, _option("fixed", 0.15))
    original = deepcopy(row)
    history = dict(items=[dict(kind="completed", hours=0.1), dict(kind="completed", hours=0.2),
                          dict(kind="open", hours=4), dict(kind="failed", hours=1)])

    result = assess(row, _AT, {}, history)

    assert result["preferred"] == ["fixed", "sample"]
    assert [option["expected_hours"] for option in result["options"]] == [0.15, 0.15]
    assert row == original


def test_repeating_sample_mean_keeps_the_exact_last_start():
    """Completed hours of one, one and three average 5/3, so a two-hour deadline leaves exactly
    twenty minutes to start. The option stays eligible at that instant and is first held one
    microsecond later, while the reported mean is the nearest JSON float to 5/3.
    """
    option = _option("sample", 3)
    option["intervals"][0]["estimate_from"] = "completed_mean"
    row = _row(option, deadline_hours=2)
    history = dict(items=[dict(kind="completed", hours=hours) for hours in (1, 1, 3)])
    boundary = _AT + timedelta(minutes=20)

    on_time = assess(row, boundary, {}, history)
    late = assess(row, boundary + _TICK, {}, history)

    assert on_time["preferred"] == ["sample"] and late["preferred"] == []
    assert on_time["transitions"] == late["transitions"] == [(boundary + _TICK).isoformat()]
    assert on_time["options"][0]["expected_hours"] == 5 / 3


def test_replay_finds_both_last_starts_for_a_risky_wait_and_direct_route():
    """A five-hour fallback path fits only at issuance, despite a 2.6-hour mean.
    Four hours directly fit for one more hour. Both crossings must survive a delayed read.
    """
    wait = _option("wait", 1, outcomes=[
        dict(event="reply", probability=0.6), dict(event="fallback", probability=0.4, extra_hours=4),
    ])
    row = _row(wait, _option("direct", 4), deadline_hours=5)
    expected = [(_AT + _TICK).isoformat(), (_AT + _HOUR + _TICK).isoformat()]
    clocks = [_AT, _AT + _TICK, _AT + _HOUR, _AT + _HOUR + _TICK]

    reports = [assess(row, clock, {}, {"items": []}) for clock in clocks]

    assert [report["preferred"] for report in reports] == [["wait"], ["direct"], ["direct"], []]
    assert [report["transitions"] for report in reports] == [expected] * len(clocks)


@pytest.mark.parametrize("duration", [0, 0.5])
def test_task_deadline_only_holds_its_own_exact_revision(duration):
    """An accepted task due in one hour beats two hours directly until its own cutoff.
    A half-hour task loses its last start before expiry and an immediate one at the next tick.
    """
    deadline = _AT + _HOUR
    offset = timezone(timedelta(hours=-7))
    task = dict(revision="r", state="accepted", held=False, missing=[], wait=None,
                deadline=deadline.astimezone(offset).isoformat())
    row = _row(_option("quick", duration, task_id="task", revision="r"), _option("direct", 2))
    boundary = deadline - timedelta(hours=duration)

    before = assess(row, boundary, {"task": task}, {"items": []})
    after = assess(row, boundary + _TICK, {"task": task}, {"items": []})
    replaced = assess(row, _AT, {"task": dict(task, revision="new")}, {"items": []})

    assert before["preferred"] == ["quick"] and after["preferred"] == ["direct"]
    assert after["options"][0]["blocked"] and not after["options"][1]["blocked"]
    assert before["transitions"] == after["transitions"] == [(boundary + _TICK).isoformat()]
    assert replaced["preferred"] == ["direct"] and replaced["transitions"] == []


def test_lifetime_excludes_past_and_expiry_and_merges_coincident_crossings():
    """At a four-hour limit two three-hour paths share one cutoff.
    Five hours never fit and a two-hour path first fails at the forecast's exclusive expiry.
    """
    row = _row(_option("a", 3), _option("b", 3), _option("past", 5), _option("expiry", 2),
               deadline_hours=4)
    row["expires"] = (_AT + 2 * _HOUR + _TICK).isoformat()

    result = assess(row, _AT, {}, {"items": []})

    assert result["transitions"] == [(_AT + _HOUR + _TICK).isoformat()]


@pytest.mark.parametrize("task_hours, owner_hours", [(2, 3), (3, 2)])
def test_repeated_option_uses_only_the_binding_deadline(task_hours, owner_hours):
    """A repeated one-hour observation and option give one cutoff under two- and three-hour limits.
    Whichever limit binds, waiting over an hour makes the option infeasible.
    """
    task = dict(revision="r", state="accepted", held=False, missing=[], wait=None,
                deadline=(_AT + task_hours * _HOUR).isoformat())
    option = _option("job", 2, task_id="task", revision="r")
    option["intervals"][0]["estimate_from"] = "completed_mean"
    option["intervals"].append(deepcopy(option["intervals"][0]))
    row = _row(option, deepcopy(option), deadline_hours=owner_hours)
    history = dict(items=[dict(kind="completed", hours=1)])

    result = assess(row, _AT + _HOUR + _TICK, {"task": task}, history)

    assert result["transitions"] == [(_AT + _HOUR + _TICK).isoformat()]
    assert len(result["options"]) == 1 and result["preferred"] == []

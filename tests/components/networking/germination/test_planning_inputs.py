"""Test contract: Germinate sees only applicable estimates and availability.

How: capture worker requests across independent scopes, changed observations and
preference corrections, then re-read the proposed questions and tasks.
Out of scope: provider judgment, dispatch and pricing policy.
"""

from copy import deepcopy
from datetime import timedelta
import json

import pytest

from opal.knowledge.planning import Plan, source_pins
from opal.knowledge.planning_history import PlanHistory
from opal.knowledge.planning_preferences import Preferences
from opal.networking.germinate_planner import build_snapshot, propose
from opal.networking.planning_context import Claim, Deferred
from opal.networking.planning_inputs import inputs_identity, shared_inputs
from opal.networking.planning_wake import Wake
from tests.components.networking.germination.test_planning_forecast import (
    _bind, _capture, _options, _save, _source,
)
from tests.components.networking.germination.test_planning_journal import (
    _EMPTY, _journals, _pending, _proposal, _read, _record, _wait_target, site,
)


pytestmark = pytest.mark.gate


def _request(site, key):
    wake = Wake("trigger", "change", source_pins(site.store, [key]), (), {})
    snapshot = build_snapshot(site, site.config, [wake], site.time.isoformat())
    sent = []

    def complete(prompt, schema, stage):
        data = json.loads(prompt.split("\n", 1)[1])["data"]
        assert data["versions"] == snapshot["pins"]
        sent.append(data)
        return _EMPTY

    propose(snapshot, complete)
    return sent[0]


def test_separate_forecast_wakes_share_one_basis_without_starving_unrelated_evidence(site, monkeypatch):
    """Each 20 kB success definition fits with its assessment. Three together exceed 96 KiB.
    Even with a common source there must be three distinct requests and one independent observation.
    Each request carries its own complete definition and the assessment: 2.6 expected hours of waiting beat four.
    """
    pins = _source(site)
    keys = []
    decisions = []
    for scope in ("format", "review", "release"):
        decision = dict(_options(site), success=scope + " " + "x" * 20_000)
        keys.append(_save(site, pins, scope=scope, request_id=scope, decision=decision))
        decisions.append(decision)
    observation = _record(site)
    requests = _capture(monkeypatch)

    outcomes = [site.drain()["germinate"]["status"] for _ in range(5)]

    assert outcomes == ["no_change"] * 4 + ["idle"]
    assert not _pending(site) and len(requests) == 4
    for key, decision, data in zip(keys, decisions, requests):
        item, = data["comparisons"]
        assert item["id"] == key and item["status"] == "current" and "assessment" in item
        assert item["assumptions"] == decision and item["assessment"]["success"] == decision["success"]
        assert item["assessment"]["preferred"] == ["wait"]
        assert [option["expected_hours"] for option in item["assessment"]["options"]] == [2.6, 4]
        assert set(keys).intersection(data["versions"]) == {key}
        assert data["other_comparisons_omitted"]
    assert requests[-1]["records"][observation]["text"] == "A shared check lacks a record."
    assert "comparisons" not in requests[-1] and set(keys).isdisjoint(requests[-1]["versions"])


@pytest.mark.parametrize("trigger", ["source", "citation", "task", "report", "expiry", "supplement"])
def test_comparison_follows_the_affected_scope_or_evidence(site, trigger):
    """Only the triggered estimate follows a source, citation, task transition, observation or
    continuation. The observation's expiry removes its old quantity without losing the decision.
    """
    pins = _source(site)
    source, = pins
    decision = _options(site)
    key = source
    if trigger == "task":
        plan, _, task = _wait_target(site)
        pins.update(source_pins(site.store, [task]))
        decision["options"][0].update(task_id=task, revision=task)
        key = plan.event("pat", "accept", task, task, "accept")
    if trigger == "citation":
        key = site.store.write_entry("finding", "Signed reference", "lee", derived_from=[source])
    current = _save(site, pins, request_id="current", decision=decision)
    other = _save(site, _source(site), request_id="elsewhere", scope="format")
    if trigger in {"report", "expiry"}:
        key = _bind(site, PlanHistory).observe(
            "lee", "temporary", scope="release", kind="availability", sources=_source(site),
            start=site.time, end=site.time + timedelta(hours=1), amount=12, unit="reports")
        if trigger == "expiry":
            site.time += timedelta(hours=1)
    if trigger == "supplement":
        key = site.store.write_entry("finding", "No standalone estimate", "lee")
        claim = Claim(site, "germinate", key, lambda: site.time, seconds=30, enabled=lambda: True)
        assert claim.acquire()
        claim.finish(deferred=Deferred(key, "Need source", source))
        assert claim.acquire()
        with claim.context():
            data = _request(site, key)
        claim.finish()
    else:
        data = _request(site, key)

    item, = data["comparisons"]
    assert item["id"] == current and current in data["versions"] and other not in json.dumps(data)
    assert data["records"][source]["text"] == "The owner supplied a time window."
    if trigger == "expiry":
        assert not item["history"]["items"] and "reports" not in json.dumps(data)
    if trigger == "report":
        assert item["history"]["items"][0]["id"] == key
    if trigger == "supplement":
        assert data["supplement"]["id"] == source


def test_open_wait_ages_without_reusing_a_reversed_choice(site):
    """Another minute of an open wait alone keeps one preparation. Changed evidence, a new hold
    or a reversed preference must produce a different preparation even under the same forecast ID.
    """
    pins = _source(site)
    forecast = _save(site, pins, request_id="choice")
    _bind(site, PlanHistory).observe("lee", "waiting", scope="release", kind="open", sources=pins,
                                     start=site.time - timedelta(hours=1))
    before = shared_inputs(site, site.config.users, site.time, [forecast])
    site.time += timedelta(minutes=1)
    later = shared_inputs(site, site.config.users, site.time, [forecast])
    changes = [deepcopy(later) for _ in range(3)]
    changes[0]["comparisons"][0]["pins"].update(new_source="version")
    changes[1]["comparisons"][0]["assessment"]["options"][0]["blocked"] = ["Held"]
    changes[2]["comparisons"][0]["assessment"]["preferred"] = ["direct"]

    assert before != later and inputs_identity(before) == inputs_identity(later)
    assert all(inputs_identity(changed) != inputs_identity(before) for changed in changes)


def _with_two_tasks(source):
    answer = _proposal(source)
    for output in ("review log", "release record"):
        task = dict(owner="pat", questions=["shared"], inputs=[], output=output, check="Verify signature")
        answer["tasks"].append(dict(ref=output, action="add", instruction=task, sources=[source],
                                    reason="Audit the missing record"))
    return answer


@pytest.mark.parametrize("topic", ["contact", "terminology"])
def test_unrelated_preference_correction_preserves_the_question_and_both_tasks(site, monkeypatch, topic):
    """Editing Lee's contact or terminology does not invalidate work proposed from Pat's observation."""
    notes = _bind(site, Preferences)
    prior = notes.edit("lee", "before", subject="lee", topic=topic, text="Unrelated wording", shared=True)
    key = _record(site)
    requests = _capture(monkeypatch, lambda data: _with_two_tasks(key) if key in data["versions"] else _EMPTY)
    while _pending(site) and len(requests) < 2:
        assert site.drain()["germinate"]["status"] in {"no_change", "proposed"}
    journal, = _journals(site)
    proposed = _read(site, journal.entry_id)
    question, = proposed["questions"]
    tasks = set(proposed["tasks"])
    notes.edit("lee", "after", subject="lee", topic=topic, text="Revised wording", shared=True, head=prior)

    view = _bind(site, Plan).view("system")

    assert set(view["questions"]) == {question} and set(view["tasks"]) == tasks and len(tasks) == 2
    assert _read(site, journal.entry_id) == proposed
    assert prior not in proposed["sources"] and "Unrelated wording" not in json.dumps(requests)


def test_only_relevant_availability_is_exposed(site):
    """A system-authored task shows its owner's availability and excludes an unrelated person's note."""
    notes = _bind(site, Preferences)
    pat = notes.edit("pat", "pat-time", subject="pat", topic="availability", text="Morning only", shared=True)
    lee = notes.edit("lee", "lee-time", subject="lee", topic="availability", text="Afternoon only", shared=True)
    _, _, task = _wait_target(site)

    data = _request(site, task)

    note, = data["preferences"]
    assert note["id"] == pat and note["text"] == "Morning only" and pat in data["versions"]
    assert lee not in json.dumps(data) and "Afternoon only" not in json.dumps(data)


@pytest.mark.parametrize("comparison", [False, True])
def test_expired_prediction_is_retained_only_in_its_realized_error(site, comparison):
    """A one-hour estimate expires before the two-hour outcome. Both a standalone observation
    and an active comparison can report the one-hour error without presenting expired advice.
    """
    history = _bind(site, PlanHistory)
    pins = _source(site)
    if comparison:
        _save(site, pins, request_id="comparison")
    estimate = history.observe("lee", "prediction", scope="release", kind="estimate", sources=pins,
                               start=site.time, end=site.time + timedelta(hours=1), amount=1, unit="elapsed_hours")
    paired = source_pins(site.store, [estimate])
    actual = history.observe("lee", "actual", scope="release", kind="completed", realized=estimate,
                             sources=paired, start=site.time, end=site.time + timedelta(hours=2))
    site.time += timedelta(hours=3)

    data = _request(site, actual)

    cohort = data["comparisons"][0]["history"] if comparison else data["observations"][0]
    assert [row["id"] for row in cohort["items"]] == [actual]
    error, = cohort["errors"]
    assert (error["forecast"], error["observed"], error["error"]) == (estimate, actual, 1)
    assert data["versions"][estimate] == paired[estimate] and estimate not in data["records"]

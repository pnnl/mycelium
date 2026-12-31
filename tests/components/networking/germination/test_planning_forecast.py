"""Test contract: owner forecasts and measured effort support proposals without conveying authority.

How: vary availability, time and evidence in an isolated worker with a fixed clock and captured requests.
Out of scope: provider pricing, live model judgment and external delivery.
"""

from datetime import timedelta
import json

import pytest

from opal import core_utils
from opal.knowledge.planning import planning_time, source_pins
from opal.knowledge.planning_forecast import ForecastBook
from opal.knowledge.planning_history import PlanHistory
from opal.knowledge.planning_preferences import Preferences
from opal.networking import pollinate
from tests.components.networking.germination.test_planning_journal import (
    _EMPTY, _journals, _pending, _proposal, _read, _wait_target, site,
)
from tests.components.networking.pollination.test_planning_worker import _quiet
from tests.components.networking.pollination.test_pollinate_publication import _restart


pytestmark = pytest.mark.gate


def _bind(site, service=ForecastBook):
    return service(site.store, site.workspace_id, site.config.users)


def _source(site):
    key = site.store.write_entry("observation", "The owner supplied a time window.", "pat")
    return source_pins(site.store, [key])


def _options(site, hours=1):
    wait = dict(id="wait", intervals=[dict(id="reply", hours=hours, estimate_from="completed_mean")],
                outcomes=[dict(event="timely", probability=.6), dict(event="late", probability=.4, extra_hours=4)])
    direct = dict(id="direct", intervals=[dict(id="direct", hours=4)])
    return dict(owner="pat", success="Confirm the same release.", horizon=(site.time + timedelta(days=1)).isoformat(),
                objective="min_elapsed", risk="mean", options=[wait, direct])


def _save(site, pins, **changes):
    fields = dict(scope="release", at=site.time, sources=pins, decision=_options(site))
    fields.update(changes)
    return _bind(site).record("pat", **fields)


def _current(site):
    row, = _bind(site).view("lee", site.time)
    return row


def _capture(monkeypatch, answer=None):
    requests = []

    def complete(prompt, **kwargs):
        data = json.loads(prompt[prompt.index("{"):])["data"]
        requests.append(data)
        return answer(data) if answer else _EMPTY

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    return requests


def test_original_estimate_and_exact_owner_head_survive_replacement(site):
    """A one-hour window beats four hours. Replacing it with three hours reverses the choice only for this owner."""
    pins = _source(site)
    first = _save(site, pins, request_id="first")
    assert _save(site, pins, request_id="first") == first
    assert _current(site)["assessment"]["preferred"] == ["wait"]
    with pytest.raises(PermissionError):
        _bind(site).record("lee", "wrong", at=site.time, scope="release", sources=pins, decision=_options(site))
    with pytest.raises(ValueError, match="reused"):
        _save(site, pins, request_id="first", decision=_options(site, 3))
    with pytest.raises(ValueError, match="head"):
        _save(site, pins, request_id="next", decision=_options(site, 3))
    second = _save(site, pins, request_id="next", head=first, decision=_options(site, 3))
    site.store = _restart(site.store)
    current = _current(site)
    assert current["id"] == second and current["assessment"]["preferred"] == ["direct"]
    assert json.loads(site.store.get_entry(first).content)["decision"] == _options(site)
    assert [list(wake.sources) for wake in _pending(site)] == [[second]]


def test_observations_reprice_only_the_completed_sample_and_keep_the_failed_attempt(site, monkeypatch):
    """An open lower bound and a short failure cannot shorten a three-hour success. Its correction to one hour can."""
    pins = _source(site)
    _save(site, pins, request_id="first")
    history = _bind(site, PlanHistory)
    ids = []
    for kind, hours in (("open", 7), ("failed", .1), ("completed", 3)):
        end = None if kind == "open" else site.time
        ids.append(history.observe("lee", kind, scope="release", kind=kind, sources=pins,
                                   start=site.time - timedelta(hours=hours), end=end))
    requests = _capture(monkeypatch)
    result = site.drain()
    assert result["germinate"]["status"] == "no_change"
    first, = requests[0]["comparisons"]
    assert first["assessment"]["options"][0]["expected_hours"] == 4.6
    assert first["history"]["n"] == 3 and first["history"]["open"] == 1
    assert first["assumptions"] == _options(site) and set(ids) <= set(first["pins"])
    revised = history.observe("lee", "correct", scope="release", kind="completed", corrects=ids[-1],
                              sources=pins, start=site.time - timedelta(hours=1), end=site.time)
    site.drain()
    last, = requests[-1]["comparisons"]
    assert last["assessment"]["options"][0]["expected_hours"] == 2.6
    assert revised in last["pins"] and ids[-1] not in last["pins"]


def test_eligibility_precedes_comparison_and_rechecks_the_task_revision(site):
    """The faster alternative needs the owner's acceptance. Replacing its instructions removes that acceptance."""
    plan, _, task = _wait_target(site)
    pins = _source(site)
    decision = _options(site)
    decision["options"][0].update(task_id=task, revision=task)
    pins.update(source_pins(site.store, [task]))
    _save(site, pins, request_id="choices", decision=decision)
    before = _current(site)
    accepted = plan.event("pat", "accept", task, task, "accept")
    during = _current(site)
    initial = plan.view("pat")["tasks"][task]["history"][0]["task"]
    basis = source_pins(site.store, initial["questions"])
    plan.revise("pat", "edit", task, accepted, dict(initial, check="Additional signoff"), basis)
    after = _current(site)
    assert [item["assessment"]["preferred"] for item in (before, during, after)] == [
        ["direct"], ["wait"], ["direct"]]
    assert not _journals(site) and not site.store.read_entries(entry_type="background_task")


def test_deadline_and_expiry_do_not_reuse_an_answer_past_its_horizon(site, monkeypatch):
    """An answer arriving at expiry cannot publish. Reconsider once with the expired status and no numeric advice."""
    pins = _source(site)
    key = _save(site, pins, request_id="until", expires=site.time + timedelta(seconds=10))

    def late(data):
        if "assessment" in data["comparisons"][0]:
            site.time += timedelta(seconds=10)
            return _proposal(key)
        return _EMPTY

    requests = _capture(monkeypatch, late)
    first = site.drain()
    assert first["germinate"]["status"] == "failed" and not _journals(site)
    assert [wake.kind for wake in _pending(site)] == ["due", "change"]
    outcomes = [site.drain()["germinate"]["status"] for _ in range(3)]
    assert outcomes == ["no_change", "idle", "idle"]
    assert len(requests) == 2 and all(r["comparisons"][0]["status"] == "expired" for r in requests[1:])
    assert all("assessment" not in r["comparisons"][0] for r in requests[1:]) and not _journals(site)


def test_expired_supplier_record_is_a_wake_without_disclosing_an_obsolete_estimate(site, monkeypatch):
    """An availability estimate remains evidence only for its stated hour. Expiry must wake a quiet worker once."""
    pins = _source(site)
    _bind(site, PlanHistory).observe("lee", "capacity", scope="review", kind="availability", sources=pins,
                                     amount=7, unit="slots", start=site.time, end=site.time + timedelta(hours=1))
    requests = _capture(monkeypatch)
    first = site.drain()
    site.time += timedelta(hours=1)
    second = site.drain()
    idle = site.drain()
    assert [r["germinate"]["status"] for r in (first, second, idle)] == ["no_change", "no_change", "idle"]
    assert requests[0]["observations"][0]["items"][0]["amount"] == 7
    assert "slots" not in json.dumps(requests[1]) and requests[1]["triggers"][0]["kind"] == "due"


def test_revoked_basis_hides_estimate_on_fresh_and_rebuilt_reads(site):
    """Revocation suppresses the latest estimate and its wake even after a disposable index rebuild."""
    pins = _source(site)
    _save(site, pins, request_id="first")
    assert _current(site)["status"] == "current"
    site.store.update_entry_metadata(next(iter(pins)), "revoked", True)
    assert not _bind(site).view("lee", site.time)
    site.store = _restart(site.store)
    assert not _bind(site).view("system", site.time) and not _pending(site)


def test_worker_binds_shared_preferences_without_private_text_or_contact_authority(site, monkeypatch):
    """Only shared vocabulary enters synthesis. A withdrawn availability note invalidates a derived proposal."""
    control = _bind(site, Preferences)
    control.edit("pat", "private", subject="pat", topic="contact", text="Private time slot")
    control.edit("lee", "vocabulary", subject="lee", topic="terminology", text="Public term")
    note = control.edit("pat", "time", subject="pat", topic="availability", text="Thursday only", shared=True)
    control.edit("lee", "terms", subject="lee", topic="terminology", text="Shared convention", shared=True,
                 head=control.head("lee", "terminology"))
    key = site.queue("Unmatched evidence.")
    requests = _capture(monkeypatch, lambda data: _quiet(key) if "inputs" in data else _proposal(note))
    site.drain()
    journal, = _journals(site)
    assert _read(site, journal.entry_id) and not _read(site, journal.entry_id)["steps"]
    assert requests[0]["shared_terminology"][0]["text"] == "Shared convention"
    assert "Thursday only" not in json.dumps(requests[0]) and "Thursday only" in json.dumps(requests[1])
    assert all(text not in json.dumps(requests) for text in ("Private time slot", "Public term"))
    control.edit("pat", "withdraw", subject="pat", topic="availability", text=None, head=note)
    assert _read(site, journal.entry_id) is None


def test_metered_invalid_answer_and_success_record_actual_counters_once_each(site, monkeypatch):
    """A malformed reply costs one call. Correcting it costs one more. An idle tick must not add a third receipt.
    Each receipt holds only its own call: the model, the duration and all four token counts, zero when unreported.
    """
    _save(site, _source(site), request_id="estimate")
    attempts = []
    usage = [dict(input_tokens=7, output_tokens=2),
             dict(input_tokens=11, output_tokens=3, cache_read_input_tokens=40, cache_creation_input_tokens=5)]
    invalid = dict(usage[0], cache_read_input_tokens=0, cache_creation_input_tokens=0, model="first", duration_ms=17)
    success = dict(usage[1], model="second", duration_ms=23)
    monkeypatch.setattr(core_utils, "_append_usage_ledger", lambda *a, **kw: None)
    monkeypatch.setattr(core_utils, "_record_token_usage", lambda *a: None)

    def measured(*args, **kwargs):
        call = invalid if not attempts else success
        core_utils._record_call_usage(usage[len(attempts)], "high", "llm_call",
                                      model=call["model"], duration_ms=call["duration_ms"])
        attempts.append(True)
        return {} if len(attempts) == 1 else _EMPTY

    monkeypatch.setattr(pollinate, "complete_structured", measured)
    statuses = [site.drain()["germinate"]["status"] for _ in range(3)]
    receipts = [e for e in site.store.read_entries() if e.metadata.get("origin") == "planning_usage"]
    assert statuses == ["failed", "no_change", "idle"] and len(attempts) == len(receipts) == 2
    assert all(e.share_scope == "private" and e.metadata["stage"] == "germinate" for e in receipts)
    assert [json.loads(e.content)["calls"] for e in receipts] == [[invalid], [success]]


@pytest.mark.parametrize("reference", ["nonexistent", "unpinned", "superseded", "withdrawn"])
def test_owner_must_pin_and_be_allowed_to_see_any_referenced_task(site, reference):
    """An option linking nonexistent or invisible work cannot put that identifier in a shared view. Neither can a
    visible task without its pinned version, nor a pinned version which the task's owner has since replaced.
    """
    plan, question, task = _wait_target(site)
    pins = _source(site)
    link = dict(task_id=task, revision=task)
    if reference == "nonexistent":
        link = dict(task_id="inaccessible", revision="not-authorized")
    elif reference == "superseded":
        original = plan.view("pat")["tasks"][task]["history"][0]["task"]
        plan.revise("pat", "edit", task, task, dict(original, check="Additional signoff"),
                    source_pins(site.store, [question]))
        pins.update(source_pins(site.store, [task]))
    elif reference == "withdrawn":
        site.store.update_entry_metadata(question, "revoked", True)
    decision = _options(site)
    decision["options"][0].update(link)
    with pytest.raises(ValueError, match="task"):
        _save(site, pins, request_id="invalid", decision=decision)
    assert not _bind(site).view("lee", site.time)


def test_declared_supplier_use_requires_an_available_current_observation(site):
    """Two necessary slots disappear at expiry. A competing option needs none and must become preferable."""
    pins = _source(site)
    decision = _options(site)
    decision["options"][0].update(requires={"slots": 2})
    decision["availability_from"] = {"slots": "lee"}
    _save(site, pins, request_id="supply", decision=decision)
    empty = _current(site)["assessment"]
    _bind(site, PlanHistory).observe("lee", "supply", kind="availability", scope="release",
                                     sources=pins, start=site.time, amount=2, unit="slots",
                                     end=site.time + timedelta(hours=1))
    available = _current(site)["assessment"]
    site.time += timedelta(hours=1)
    expired = _current(site)["assessment"]
    assert [row["preferred"] for row in (empty, available, expired)] == [["direct"], ["wait"], ["direct"]]
    assert available["available"] == {"slots": 2} and expired["available"] == {"slots": None}


def test_owner_withdrawal_does_not_resurrect_a_superseded_forecast(site):
    """When a forecast is withdrawn, neither a deadline nor an old forecast may be selected after rebuilding."""
    pins = _source(site)
    first = _save(site, pins, request_id="first", expires=site.time + timedelta(minutes=1))
    second = _save(site, pins, request_id="replacement", head=first, decision=_options(site, 3))
    last = _save(site, {}, request_id="withdraw", head=second, decision=None)
    site.store = _restart(site.store)
    site.time += timedelta(days=2)
    item = _current(site)
    assert item["status"] == "withdrawn" and "assessment" not in item
    assert [wake.details["entry_id"] for wake in _pending(site)] == [last]


def test_past_deadline_excludes_even_an_immediate_alternative(site):
    """A zero-hour action fits exactly on the deadline but misses it one second later."""
    decision = _options(site)
    decision["deadline_hours"] = 1
    decision["options"][1]["intervals"][0]["hours"] = 0
    _save(site, _source(site), request_id="hard", decision=decision)
    site.time += timedelta(hours=1)
    on_time = _current(site)["assessment"]
    site.time += timedelta(seconds=1)
    late = _current(site)["assessment"]
    assert on_time["preferred"] == ["direct"] and not late["preferred"]


def test_retained_forecast_service_cannot_publish_or_read_after_departure(site):
    """Deleting a member removes their decision from shared inputs and revokes even previously bound handles."""
    site.store._browser_config = lambda: site.config
    book = _bind(site)
    pins = _source(site)
    request = dict(scope="release", at=site.time, decision=_options(site), sources=pins)
    book.record("pat", "latest", **request)
    del site.config.users["pat"]
    with pytest.raises(PermissionError):
        book.view("pat", site.time)
    with pytest.raises(PermissionError):
        book.record("pat", "latest", **request)
    assert not book.view("system", site.time) and not _pending(site)


@pytest.mark.parametrize("source", ["foreign", "superseded", "descendant"])
def test_invalid_forecast_dependencies_leave_the_previous_head_visible(site, source):
    """Foreign evidence or reliance on the head being retired would invalidate the replacement immediately."""
    pins = _source(site)
    first = _save(site, pins, request_id="first")
    if source == "foreign":
        key = site.store.write_entry("finding", "Other workspace", "lee", metadata=dict(workspace_id="other"))
    elif source == "superseded":
        key = first
    else:
        key = site.store.write_entry("observation", "Relied upon it", "lee", derived_from=[first])
    basis = source_pins(site.store, [key])
    with pytest.raises(ValueError):
        _save(site, basis, request_id="second", head=first)
    assert _current(site)["id"] == first


@pytest.mark.parametrize("change", ["expire", "correct", "additional"])
def test_cited_estimate_follows_actual_sample_and_expiry_on_rebuild(site, monkeypatch, change):
    """A prediction cites its visible sample even if the model names only the owner forecast. Revisions retire the advice."""
    site.time = site.time.replace(year=2030)
    pins = _source(site)
    key = _save(site, pins, request_id="estimate", expires=site.time + timedelta(hours=1))
    history = _bind(site, PlanHistory)
    sample = history.observe("lee", "duration", scope="release", kind="completed", sources=pins,
                             start=site.time - timedelta(hours=1), end=site.time)
    _capture(monkeypatch, lambda data: _proposal(key))
    site.drain()
    journal, = _journals(site)
    with planning_time(site.time):
        group = _read(site, journal.entry_id)
    assert group and sample in group["sources"]
    if change == "expire":
        site.time += timedelta(hours=1)
    else:
        history.observe("lee", "second", scope="release", kind="completed", sources=pins,
                        corrects=sample if change == "correct" else None,
                        start=site.time - timedelta(hours=8), end=site.time)
    site.store = _restart(site.store)
    with planning_time(site.time):
        assert _read(site, journal.entry_id) is None
        assert not _bind(site).plan.view("lee")["questions"]
        assert site.store.get_entry(journal.entry_id).entry_id == journal.entry_id


@pytest.mark.parametrize("boundary", ["deadline", "start"])
def test_worker_reconsiders_at_each_eligibility_boundary_once(site, monkeypatch, boundary):
    """One second after a fallback no longer fits, or at a supplier start, reconsider the now-feasible alternatives."""
    pins = _source(site)
    decision = _options(site)
    if boundary == "deadline":
        decision["deadline_hours"] = 5
        advance = timedelta(seconds=1)
        before, after = "wait", "direct"
    else:
        decision.update(availability_from={"slots": "lee"})
        decision["options"][0].update(requires={"slots": 1})
        advance = timedelta(hours=1)
        _bind(site, PlanHistory).observe("lee", "capacity", scope="release", kind="availability", sources=pins,
                                        amount=1, unit="slots", start=site.time + advance,
                                        end=site.time + timedelta(hours=4))
        before, after = "direct", "wait"
    _save(site, pins, decision=decision, request_id="choices")
    requests = _capture(monkeypatch)
    for _ in range(3):
        site.drain()
    assert requests[-1]["comparisons"][0]["assessment"]["preferred"] == [before]
    site.time += advance
    triggered = site.drain()
    idle = site.drain()
    assert triggered["germinate"]["status"] == "no_change" and idle["germinate"]["status"] == "idle"
    assert requests[-1]["comparisons"][0]["assessment"]["preferred"] == [after]


@pytest.mark.parametrize("linked", [False, True])
def test_forecast_wait_temporarily_suspends_but_does_not_destroy_the_commitment(site, monkeypatch, linked):
    """A wait may cite a forecast of its own task. The underlying acceptance survives the wait's expiry."""
    plan, _, task = _wait_target(site)
    head = plan.event("pat", "agreement", task, task, "accept")
    decision = _options(site)
    pins = _source(site)
    if linked:
        decision["options"][1].update(task_id=task, revision=task)
        pins.update(source_pins(site.store, [task]))
    forecast = _save(site, pins, request_id="cost", decision=decision, expires=site.time + timedelta(hours=1))
    wait = dict(action="wait", ref=task, head=head, reason="Wait for reply", wake="reply", sources=[forecast])
    _capture(monkeypatch, lambda data: dict(_EMPTY, tasks=[wait]) if data.get("comparisons") else _EMPTY)
    with planning_time(lambda: site.time):
        statuses = [site.drain()["germinate"]["status"] for _ in range(2)]
        assert "waiting" in statuses and plan.view("lee")["tasks"][task]["wait"]
        site.time += timedelta(hours=1)
        current = plan.view("lee")["tasks"][task]
        assert current["state"] == "accepted" and not current["wait"]


def test_observation_rejects_a_local_child_of_foreign_evidence(site):
    """A locally authored wrapper cannot confer this workspace's authority on a record from another one.
    The same report over a wrapper of local evidence is accepted, so only the foreign ancestor is at fault.
    """
    local = site.store.write_entry("observation", "Here", "lee")
    foreign = site.store.write_entry("observation", "Elsewhere", "lee", metadata=dict(workspace_id="other"))
    accepted = source_pins(site.store, [site.store.write_entry("observation", "Wrapped", "lee", derived_from=[local])])
    refused = source_pins(site.store, [site.store.write_entry("observation", "Wrapped", "lee", derived_from=[foreign])])
    history = _bind(site, PlanHistory)
    report = dict(kind="open", scope="review", start=site.time)
    with pytest.raises(ValueError, match="evidence"):
        history.observe("lee", "foreign", sources=refused, **report)
    key = history.observe("lee", "local", sources=accepted, **report)
    assert [item["id"] for item in history.cohort("lee", "review", site.time)["items"]] == [key]


def test_departed_task_owner_cannot_be_the_preferred_option(site):
    """An owner may retain their forecast when the person who accepted a linked task has since left."""
    site.store._browser_config = lambda: site.config
    plan, _, task = _wait_target(site)
    plan.event("pat", "commitment", task, task, "accept")
    decision = _options(site)
    decision["owner"] = "lee"
    decision["options"][0].update(task_id=task, revision=task)
    book = _bind(site)
    book.record("lee", "compare", scope="release", at=site.time, decision=decision,
                sources=source_pins(site.store, [task]))
    assert _current(site)["assessment"]["preferred"] == ["wait"]
    del site.config.users["pat"]
    for reader in (book, _bind(site)):
        current, = reader.view("lee", site.time)
        assert current["assessment"]["preferred"] == ["direct"]


def test_direct_supplier_advice_ends_at_expiry_and_cannot_be_renewed(site, monkeypatch):
    """A proposal citing only availability expires with that exact report. Its expiry supports no further grant."""
    key = _bind(site, PlanHistory).observe("lee", "capacity", scope="review", kind="availability",
                                           amount=1, unit="slot", start=site.time, sources=_source(site),
                                           end=site.time + timedelta(hours=1))
    _capture(monkeypatch, lambda data: _proposal(key))
    site.drain()
    first, = _journals(site)
    with planning_time(site.time):
        assert _read(site, first.entry_id)
    site.time += timedelta(hours=1)
    outcome = site.drain()
    with planning_time(site.time):
        assert not _read(site, first.entry_id) and not _bind(site).plan.view("lee")["questions"]
        assert outcome["germinate"]["status"] == "held"

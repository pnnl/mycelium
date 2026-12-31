"""Test contract: Mycelium meters calls privately and rechecks shared timing evidence.

How: collect synthetic counters at the production usage sink and reconstruct
attributed reports, corrections and estimates from isolated Knowledge Stores.
Out of scope: live provider billing, model judgment, owner approval and delivery.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from opal import core_utils
from opal.knowledge.authoritative_changes import effective_version
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import current_sources, source_pins
from opal.knowledge.planning_history import (
    PlanHistory, active_ids, compute_bill, expirations, is_current_observation, observation_scope, record_usage,
)
from opal.networking.planning_wake import pending
from opal.networking.pollinate_batch import _evidence_item


pytestmark = pytest.mark.gate

_WORKSPACE = "comparison"
_SCOPE = "external review, same queue"
_TEAM = {"ravi", "mira", "ana"}
_START = "2026-06-15T09:00:00+00:00"
_NOON = "2026-06-15T12:00:00+00:00"
_EMPTY = dict(scope=_SCOPE, n=0, span=None, items=[], open=0, errors=[])


@pytest.fixture
def store(tmp_path):
    return KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))


@pytest.fixture
def basis(store):
    key = store.write_entry("observation", "Recorded review queue and response times.", "ravi")
    return source_pins(store, [key])


def _history(store):
    return PlanHistory(store, _WORKSPACE, _TEAM)


def _rebuild(store, change=None):
    """Force reconstruction from JSONL alone, optionally applying one offline change."""
    path = store.store_path.parent / "restored" / "knowledge_store.jsonl"
    path.parent.mkdir()
    rows = [json.loads(line) for line in store.store_path.read_text().splitlines()]
    if change:
        change(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return KnowledgeStore(str(path))


def _capture(monkeypatch):
    monkeypatch.setattr(core_utils, "_append_usage_ledger", lambda *args, **kwargs: None)
    monkeypatch.setattr(core_utils, "_record_token_usage", lambda usage: None)
    cached = dict(input_tokens=200, output_tokens=50, cache_read_input_tokens=1000,
                  cache_creation_input_tokens=100)
    with core_utils.llm_usage_context(workspace_id=_WORKSPACE), core_utils.collect_llm_usage() as calls:
        core_utils._record_call_usage(cached, "high", "worker", model="compact", duration_ms=71)
        with core_utils.collect_llm_usage():
            core_utils._record_call_usage(cached, "high", "other", model="unrelated", duration_ms=90)
        core_utils._record_call_usage(dict(input_tokens=50, output_tokens=15), "high", "worker",
                                      model="full", duration_ms=103)
    return calls


def _save(store, calls):
    return record_usage(store, _WORKSPACE, "attempt-1", "germinate", _START, calls)


def test_worker_usage_is_private_attributed_and_idempotent(store, monkeypatch):
    """Two measured calls surround another collector. Only their exact counters and
    durations survive restore. Empty and replayed attempts add no rows or worker input.
    """
    calls = _capture(monkeypatch)
    calls[0].update(prompt="sensitive input", price=0, credential="sensitive label", share_scope="workspace")
    empty = _save(store, [])
    key = _save(store, calls)
    copy = _rebuild(store)
    replay = _save(copy, calls)
    entry = copy.get_entry(key)
    metadata = entry.metadata
    data = json.loads(entry.content)

    assert empty is None and key == replay and copy.count() == 1
    assert entry.source_user == "system" and entry.share_scope == "private"
    assert copy.get_visible_entry(key, "ravi") is None
    assert metadata["origin"] == "planning_usage" and metadata["workspace_id"] == _WORKSPACE
    assert metadata["stage"] == "germinate" and metadata["request_id"] == "attempt-1"
    assert data == dict(at=_START, calls=[
        dict(model="compact", duration_ms=71, input_tokens=200, output_tokens=50,
             cache_read_input_tokens=1000, cache_creation_input_tokens=100),
        dict(model="full", duration_ms=103, input_tokens=50, output_tokens=15,
             cache_read_input_tokens=0, cache_creation_input_tokens=0),
    ])
    assert "sensitive" not in copy.store_path.read_text() and "unrelated" not in entry.content
    assert _history(copy).cohort("system", _SCOPE, _NOON) == _EMPTY
    assert not pending(copy, "germinate", _NOON)


def test_token_prices_apply_once_per_category_and_measured_call(monkeypatch):
    """At synthetic USD rates per million, the calls contribute 1,525 and 900
    millionths. Missing cache prices matter only for models with cache activity.
    """
    calls = _capture(monkeypatch)
    rates = dict(compact=dict(input=2.5, output=8, cache_read=0.2, cache_write=4.25),
                 full=dict(input=12, output=20))
    bill = compute_bill(calls, rates)
    repeat = compute_bill(calls + calls, rates)
    del rates["compact"]["cache_write"]
    missing = compute_bill(calls, rates)
    rates["compact"]["cache_write"] = "NaN"
    invalid = compute_bill(calls, rates)

    assert (bill, repeat, missing, invalid) == (0.002425, 0.00485, None, None)


def test_usage_conflicts_and_broken_receipts_do_not_replay(store, monkeypatch):
    """Mixing tenants, updating measured counters and relabeling a saved stage
    must each fail without a second receipt.
    """
    calls = _capture(monkeypatch)
    with pytest.raises(ValueError, match="different request"):
        _save(store, [dict(calls[0], workspace_id="elsewhere")])
    key = _save(store, calls)
    with pytest.raises(ValueError, match="changed payload"):
        _save(store, [dict(calls[0], output_tokens=1)])
    store.update_entry_metadata(key, "stage", "signal")
    with pytest.raises(ValueError, match="Changed usage receipt"):
        _save(store, calls)

    assert store.count() == 1


def _report(store, request, basis, **changes):
    fields = dict(scope=_SCOPE, kind="open", start=_START, sources=basis)
    fields.update(changes)
    actor = fields.pop("actor", "mira")
    return _history(store).observe(actor, request, **fields)


def test_open_failed_and_completed_times_remain_distinct_after_restart(store, basis):
    """At noon the completed response took 45 minutes, the failed attempt 30,
    and the remaining wait has lasted at least 105. A separate queue is excluded.
    """
    completed = _report(store, "reply", basis, kind="completed", start="2026-06-15T07:30:00-02:00",
                        end="2026-06-15T10:15:00Z")
    failed = _report(store, "failure", basis, kind="failed", end="2026-06-15T09:30:00Z")
    waiting = _report(store, "waiting", basis, start="2026-06-15T10:15:00Z")
    _report(store, "other", basis, scope="different queue")
    copy = _rebuild(store)
    history = _history(copy)
    earlier = history.cohort("ravi", _SCOPE, "2026-06-15T11:30:00Z")
    cohort = history.cohort("system", _SCOPE, _NOON)
    measured = [(row["id"], row["kind"], row["hours"]) for row in cohort["items"]]
    first = cohort["items"][0]
    entry = copy.get_entry(completed)
    wakes = [wake.details["entry_id"] for wake in pending(copy, "germinate", _NOON) if wake.kind == "change"]

    assert earlier["items"][-1]["hours"] == 1.25
    assert measured == [(completed, "completed", 0.75), (failed, "failed", 0.5), (waiting, "open", 1.75)]
    assert cohort["n"] == 3 and cohort["span"] == [_START, _NOON] and cohort["open"] == 1
    assert first["pins"] == {**basis, completed: effective_version(entry)}
    assert first["actor"] == "mira" and first["observed_at"] == entry.timestamp
    assert entry.metadata["decision_state"] == "estimate"
    assert completed in wakes and _evidence_item(entry) is None


def test_expiry_and_realized_error_preserve_the_original_supplier_estimate(store, basis):
    """An explicit 1.75-hour forecast expires while a reply takes 2.5 hours.
    After expiration the +0.75 hour error remains attributable and the old wait closes.
    """
    estimate = _report(store, "estimate", basis, actor="ana", kind="estimate", unit="elapsed_hours",
                       amount=1.75, end="2026-06-15T10:30:00Z")
    original = store.get_entry(estimate).to_dict()
    available = _report(store, "availability", basis, actor="ana", kind="availability",
                        amount=1, unit="slot", end=_NOON)
    start = "2026-06-15T10:00:00Z"
    waiting = _report(store, "waiting", basis, start=start)
    before = _history(store).cohort("mira", _SCOPE, start)
    expired = _history(store).cohort("mira", _SCOPE, _NOON)
    sources = {**basis, **source_pins(store, [estimate])}
    reply = _report(store, "reply", sources, kind="completed", start=start,
                    end="2026-06-15T12:30:00Z", corrects=waiting, realized=estimate)
    copy = _rebuild(store)
    result = _history(copy).cohort("ravi", _SCOPE, "2026-06-15T13:00:00Z")
    with copy.locked():
        timers = list(expirations(copy))

    assert [item["hours"] for item in before["items"]] == [None, None, 0]
    assert [item["id"] for item in expired["items"]] == [waiting]
    assert (available, "observation", _NOON) in timers
    assert observation_scope(copy, _WORKSPACE, estimate) == _SCOPE
    assert result["open"] == 0 and [item["id"] for item in result["items"]] == [reply]
    assert result["errors"] == [dict(forecast=estimate, actor="ana", observed=reply, unit="elapsed_hours",
                                     expected=1.75, actual=2.5, error=0.75)]
    assert copy.get_entry(estimate).to_dict() == original
    assert copy.get_visible_entry(waiting, "mira").source_user == "mira"


def test_unmatched_units_and_unfinished_results_do_not_create_forecast_errors(store, basis):
    """An explicit forecast of two effort hours cannot price elapsed waiting or
    a quantity reported in USD. Only the paired three-hour effort yields an error.
    """
    estimate = _report(store, "effort", basis, kind="estimate", amount=2, unit="effort hours")
    sources = {**basis, **source_pins(store, [estimate])}
    _report(store, "open", basis)
    _report(store, "bill", sources, kind="completed", amount=5, unit="USD", end=_NOON,
            realized=estimate)
    _report(store, "unpaired", basis, kind="failed", amount=1, unit="effort hours", end=_NOON)
    observed = _report(store, "measured", sources, kind="completed", amount=3, unit="effort hours",
                       end=_NOON, realized=estimate)
    before = _history(store).cohort("ravi", _SCOPE, "2026-06-15T11:59:59Z")
    at_completion = _history(store).cohort("ravi", _SCOPE, _NOON)

    assert before["n"] == 2 and before["errors"] == []
    assert at_completion["errors"] == [dict(forecast=estimate, actor="mira", observed=observed,
                                            unit="effort hours", expected=2, actual=3, error=1)]


def test_realized_errors_respect_the_forecast_window_and_recorded_interval(store, basis):
    """A forecast starting after the attempt ended gives no error. For a
    comparable forecast of one hour, three measured hours give a two-hour error.
    """
    future = _report(store, "future", basis, kind="estimate", amount=1, unit="elapsed_hours",
                     start="2026-06-16T09:00:00Z")
    current = _report(store, "active", basis, kind="estimate", amount=1, unit="elapsed_hours")
    for estimate in (future, current):
        sources = {**basis, **source_pins(store, [estimate])}
        _report(store, "observed-" + estimate, sources, kind="completed", end=_NOON, realized=estimate,
                amount=7, unit="elapsed_hours")

    cohort = _history(store).cohort("mira", _SCOPE, _NOON)
    errors = [(row["forecast"], row["actual"], row["error"]) for row in cohort["errors"]]

    assert errors == [(current, 3, 2)]


def test_interruption_between_replacement_and_retirement_is_retryable(store, basis, monkeypatch):
    """Interrupt publication after staging a reply. Readers must still see the
    original wait, then exactly one completion after retrying the same request.
    """
    opened = _report(store, "start", basis)
    before = store.store_path.read_bytes()
    publish = KnowledgeStore.publish

    def stop_before_retirement(self, operation, outputs, **kwargs):
        if outputs[0]["output_id"] == "retired":
            raise OSError("interrupted")
        return publish(self, operation, outputs, **kwargs)

    reply = dict(kind="completed", end=_NOON, corrects=opened)
    with monkeypatch.context() as fault:
        fault.setattr(KnowledgeStore, "publish", stop_before_retirement)
        with pytest.raises(OSError, match="interrupted"):
            _report(store, "reply", basis, **reply)
    after = store.store_path.read_bytes()
    copy = _rebuild(store)
    waiting = _history(copy).cohort("mira", _SCOPE, _NOON)
    assert before == after and waiting["open"] == 1

    key = _report(copy, "reply", basis, **reply)
    final = _history(copy).cohort("mira", _SCOPE, _NOON)

    assert final["n"] == 1 and final["items"][0]["id"] == key


def test_correction_requires_current_author_and_independent_evidence(store, basis):
    """Only the reporter may revise an estimate. Changing its request, scope or
    indirectly relying on the superseded report must fail. Exact replay is harmless.
    """
    first = _report(store, "estimate", basis, kind="estimate", amount=3, unit="slots")
    derivative = store.write_entry("finding", "Projection from the initial report.", "ravi", [first])
    downstream = source_pins(store, [derivative])
    revised = dict(kind="estimate", amount=2, unit="slots", corrects=first)
    with pytest.raises(ValueError, match="author"):
        _report(store, "revision", basis, actor="ana", **revised)
    with pytest.raises(ValueError, match="depend"):
        _report(store, "revision", downstream, **revised)
    final = _report(store, "revision", basis, **revised)
    copy = _rebuild(store)
    replay = _report(copy, "revision", basis, **revised)
    with pytest.raises(ValueError, match="same request"):
        _report(copy, "revision", basis, scope="another", **revised)
    with pytest.raises(ValueError, match="same request"):
        _report(copy, "revision", basis, **dict(revised, amount=9))
    current = _history(copy).cohort("ravi", _SCOPE, _NOON)

    assert final == replay and current["n"] == 1 and current["items"][0]["amount"] == 2
    assert not current_sources(copy, downstream, "ravi")
    assert not is_current_observation(copy, _WORKSPACE, first)
    assert is_current_observation(copy, _WORKSPACE, final)
    assert not is_current_observation(copy, "unrelated", final)


def test_competing_corrections_publish_one_successor(store, basis):
    """Two sessions close the same open interval differently. A single result
    must win, and revoking that result cannot restore the superseded open wait.
    Each correction succeeds alone on a separate queue. The loser is refused because its target is no longer current.
    """
    for kind in ("completed", "failed"):
        separate = _report(store, kind + "-opened", basis, scope=kind)
        assert _report(store, kind + "-alone", basis, scope=kind, kind=kind, corrects=separate, end=_NOON)
    opened = _report(store, "opened", basis)
    ready = Barrier(2)

    def compete(kind):
        session = KnowledgeStore(str(store.store_path))
        ready.wait(timeout=5)
        try:
            return _report(session, kind, basis, kind=kind, corrects=opened, end=_NOON)
        except ValueError as conflict:
            assert "Current report" in str(conflict)
            return None

    with ThreadPoolExecutor(max_workers=2) as sessions:
        winners = [key for key in sessions.map(compete, ["completed", "failed"]) if key]
    copy = _rebuild(store)
    after = _history(copy).cohort("ravi", _SCOPE, _NOON)
    copy.update_entry_metadata(winners[0], "revoked", True)
    revoked = _history(copy).cohort("ravi", _SCOPE, _NOON)

    assert len(winners) == 1 and [item["id"] for item in after["items"]] == winners
    assert revoked == _EMPTY


def test_no_report_can_broaden_private_or_unreviewed_evidence(store):
    """An author's own private evidence and an outstanding review both block
    publication. Neither a reserved identity nor an outsider can report as a member.
    """
    key = store.write_entry("finding", "A private observation.", "mira", share_scope="private")
    private = source_pins(store, [key], "mira")
    key = store.write_entry("finding", "Needs review.", "mira", metadata={"pending_review": True})
    pending_review = source_pins(store, [key])
    with pytest.raises(ValueError, match="evidence"):
        _report(store, "private", private)
    with pytest.raises(ValueError, match="evidence"):
        _report(store, "pending", pending_review)
    with pytest.raises(PermissionError):
        _report(store, "outside", pending_review, actor="outside")
    with pytest.raises(PermissionError):
        _report(store, "reserved", pending_review, actor="system")
    with pytest.raises(PermissionError):
        _history(store).cohort("outside", _SCOPE, _NOON)

    assert store.count() == 2


@pytest.fixture
def live_store(tmp_path):
    users = {person: {} for person in _TEAM}
    config = SimpleNamespace(users=users)
    store = KnowledgeStore(str(tmp_path / "live.jsonl"), browser_config=lambda: config)
    return store, users


def test_retained_service_rechecks_actor_and_viewer_at_replay(live_store):
    """Dropping a member immediately blocks a retained service's reads, new
    reports and retries under the old member's exact request key.
    """
    store, users = live_store
    history = _history(store)
    source = store.write_entry("observation", "Opening reported.", "ravi")
    fields = dict(scope=_SCOPE, kind="open", start=_START, sources=source_pins(store, [source]))
    key = history.observe("mira", "report", **fields)
    before = history.cohort("mira", _SCOPE, _NOON)
    del users["mira"]
    with pytest.raises(PermissionError):
        history.cohort("mira", _SCOPE, _NOON)
    with pytest.raises(PermissionError):
        history.observe("mira", "new", **fields)
    with pytest.raises(PermissionError):
        history.observe("mira", "report", **fields)

    assert before["items"][0]["id"] == key and store.count() == 2


def test_departed_supplier_removes_paired_history_and_worker_hints(live_store):
    """After the supplier leaves, a linked outcome by a remaining member cannot
    disclose the supplier's report through a cohort, wake, condition or retry.
    """
    store, users = live_store
    history = _history(store)
    source = store.write_entry("observation", "Response time was measured.", "ravi")
    basis = source_pins(store, [source])
    estimate = _report(store, "estimate", basis, actor="ana", kind="estimate", end=_NOON,
                       unit="elapsed_hours", amount=1)
    pins = {**basis, **source_pins(store, [estimate])}
    fields = dict(scope=_SCOPE, kind="completed", start=_START, end=_NOON, realized=estimate, sources=pins)
    actual = history.observe("mira", "result", **fields)
    prior = history.cohort("ravi", _SCOPE, _NOON)
    del users["ana"]
    other = history.cohort("ravi", _SCOPE, _NOON)
    worker = history.cohort("system", _SCOPE, _NOON)
    with store.locked():
        timers = list(expirations(store))

    assert prior["errors"][0]["error"] == 2
    assert other == worker == _EMPTY
    assert timers == [] and pending(store, "germinate", _NOON) == []
    for key in (estimate, actual):
        assert not is_current_observation(store, _WORKSPACE, key)
        assert observation_scope(store, _WORKSPACE, key) is None
    with pytest.raises(ValueError):
        history.observe("mira", "result", **fields)


def test_supplier_timers_include_starts_without_an_expiration(store, basis):
    """A lasting estimate needs one activation. A corrected one-window
    availability needs its start and exclusive end, with no old timers left.
    """
    estimate = _report(store, "estimate", basis, kind="estimate", start=_NOON)
    first = _report(store, "schedule", basis, kind="availability", end=_NOON)
    change = "2026-06-15T10:00:00+00:00"
    latest = _report(store, "latest", basis, kind="availability", start=change, end=_NOON, corrects=first)
    _report(store, "ongoing wait", basis)
    copy = _rebuild(store)
    with copy.locked():
        timers = list(expirations(copy))

    assert timers == [(estimate, "availability", _NOON), (latest, "availability", change),
                      (latest, "observation", _NOON)]


def test_active_ids_honor_time_scope_and_current_author_without_reading_derived_decisions(live_store, monkeypatch):
    """A current wait and supplier report become a wait and a new estimate at
    noon. Restricting the supplier removes the estimate without hiding the wait.
    """
    store, users = live_store
    source = store.write_entry("observation", "Schedule.", "ravi")
    basis = source_pins(store, [source])
    wait = _report(store, "open", basis)
    past = _report(store, "old", basis, actor="ana", kind="availability", end=_NOON)
    present = _report(store, "correction", basis, actor="ana", kind="availability", end=_NOON, corrects=past)
    future = _report(store, "future", basis, actor="ana", kind="estimate", start=_NOON)
    _report(store, "other", basis, scope="unrelated")

    def recursive(*args, **kwargs):
        pytest.fail("Structural identity cannot read the derived decision it is validating")

    monkeypatch.setattr("opal.knowledge.planning.current_sources", recursive)
    monkeypatch.setattr("opal.knowledge.planning_history.current_sources", recursive)
    before = active_ids(store, _WORKSPACE, _SCOPE, _START)
    after = active_ids(store, _WORKSPACE, _SCOPE, _NOON)
    del users["ana"]
    remaining = active_ids(store, _WORKSPACE, _SCOPE, _NOON)

    assert before == {wait, present} and after == {wait, future}
    assert remaining == {wait} and active_ids(store, "other", _SCOPE, _NOON) == set()


@pytest.mark.parametrize("change", ["private", "revoked", "pending_review", "revised", "stale"])
def test_restricted_or_changed_ancestor_removes_all_observation_hints(store, change):
    """After privatization, revocation, review hold, revision or retirement of
    indirect support, every viewer sees the same empty cohort, counts and timers.
    """
    root = store.write_entry("open_question", "When is the next opening?", "mira")
    source = store.write_entry("observation", "An opening was reported.", "mira", [root])
    key = _report(store, "estimate", source_pins(store, [source]), kind="availability",
                  amount=3, unit="slots", end=_NOON)
    before = _history(store).cohort("ravi", _SCOPE, _START)
    if change == "private":
        store = _rebuild(store, lambda rows: rows[0].update(share_scope="private"))
    elif change == "revised":
        store.update_entry_metadata(root, "need", "When does the queue close?")
    elif change == "stale":
        store.flag_stale(root, "Schedule replaced", "new schedule")
    else:
        store.update_entry_metadata(root, change, True)
    remaining = [_history(store).cohort(viewer, _SCOPE, _START) for viewer in ("ravi", "mira", "system")]
    with store.locked():
        timers = list(expirations(store))

    assert before["n"] == 1 and remaining == [_EMPTY] * 3
    assert observation_scope(store, _WORKSPACE, key) is None and timers == []
    assert active_ids(store, _WORKSPACE, _SCOPE, _START) == set()


@pytest.mark.parametrize("damage", ["content", "actor", "retirement", "missing retirement"])
def test_tamper_cannot_replace_an_observation_or_restore_a_retired_version(store, basis, damage):
    """Change the reported quantity, author or retirement proof on disk.
    Neither version may enter the shared cohort or serve as a current source.
    """
    old = _report(store, "first", basis)
    key = _report(store, "reply", basis, kind="completed", end=_NOON, corrects=old)

    def corrupt(rows):
        report, marker = rows[-2:]
        if damage == "content":
            report["content"] = report["content"].replace("12:00:00", "10:00:00")
        elif damage == "actor":
            report["source_user"] = "ana"
        elif damage == "retirement":
            marker["content"] = "unrelated proof"
        else:
            rows.pop()

    copy = _rebuild(store, corrupt)
    current = _history(copy).cohort("system", _SCOPE, _NOON)

    assert current == _EMPTY
    assert not is_current_observation(copy, _WORKSPACE, key)
    assert not is_current_observation(copy, _WORKSPACE, old)

"""Verify signed effort comparisons, owner adoption and documented actuals in the Knowledge Store.

Real publications and membership changes exercise retries, access and retained versions.
The owner-response tests cover the validated history fields after the response writer commits.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from opal.optimization.browser_command_validation import CommandError
from opal.optimization.browser_record_reader import record_token
from opal.optimization.impact_economics import apply_action, economics_for, validate_estimate_choice
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def _workspace(path):
    config = SimpleNamespace(users={"sam": {}, "lin": {}, "kai": {}}, raw={})
    return SimpleNamespace(workspace_id="planning", store=KnowledgeStore(str(path / "knowledge_store.jsonl")),
                           project_config=config)


def _ref(ctx, entry_id):
    return dict(id=entry_id, record_token=record_token(ctx.workspace_id, ctx.store.get_entry(entry_id)))


def _setup(tmp_path):
    ctx = _workspace(tmp_path)
    decision = ctx.store.write_entry("decision", "Use pooled analysis.", "lin", metadata={
        "decision_version": 1, "decision_state": "active", "selected_option": "pool"})
    return ctx, decision


def _save(ctx, decision, *, previous=None, request="first", chance=0.1):
    inputs = dict(pool_hours=4, stratify_hours=8, rework_hours=12, rework_probability=chance,
                  rate_per_hour=100, currency="USD", feasible={"pool": True, "stratify": True}, unit="analyst_hours")
    return dict(action="economics.save", request_id=request, target_id=decision,
                record_token=_ref(ctx, decision)["record_token"], previous=previous, discoveries=[], objective=None,
                inputs=inputs, sources=dict.fromkeys(inputs, "human_estimate"))


def _accepted(ctx, viewer, payload):
    status, ack = apply_action(ctx, viewer, payload)
    assert status == 200, ack
    return _ref(ctx, ack["record_id"])


def _respond(ctx, decision, estimate, disposition):
    entry = ctx.store.get_entry(decision)
    option = "stratify" if disposition == "change" else "pool"
    fields = validate_estimate_choice(ctx, "lin", entry, estimate, option, disposition)
    response_time = datetime.now(timezone.utc) - timedelta(days=2)
    row = dict(operation="confirmed-response", action="decision.respond", actor="lin", disposition=disposition,
               timestamp=response_time.isoformat(), evidence=[], **fields)
    ctx.store.update_entry_metadata_fields(decision, dict(browser_history=[row], selected_option=option,
                                                         decision_version=2))
    return row


def _observe(ctx, decision, estimate, row):
    support = ctx.store.write_entry("observation", "The completed analysis took nine analyst-hours.", "sam")
    end = datetime.now(timezone.utc) - timedelta(minutes=2)
    period = dict(start=(end - timedelta(days=1)).isoformat(), end=end.isoformat())
    return dict(action="economics.observe", request_id="hours", target_id=decision,
                record_token=_ref(ctx, decision)["record_token"], estimate=estimate, response=row["operation"],
                support=_ref(ctx, support), observed_hours=9, unit="analyst_hours", period=period)


def _view(ctx, decision, viewer="lin"):
    return economics_for(ctx, viewer, ctx.store.get_entry(decision))


@pytest.mark.parametrize("disposition", ["keep", "change"])
def test_saved_forecast_comparison_and_observed_variance(tmp_path, disposition):
    """Persist both forecasts and the owner's choice; compare actual hours only with that chosen plan."""
    ctx, decision = _setup(tmp_path)
    first = _accepted(ctx, "sam", _save(ctx, decision))
    second = _accepted(ctx, "lin", _save(ctx, decision, previous=first, request="next", chance=0.5))
    row = _respond(ctx, decision, second, disposition)
    _accepted(ctx, "lin", _observe(ctx, decision, second, row))
    view = _view(_workspace(tmp_path), decision)
    change, plan, actual = view["forecast_change"], view["plan_comparison"], view["actual"]
    assert (change["old_expected_hours"], change["new_expected_hours"], change["delta_hours"]) == (5.2, 10, 4.8)
    assert (plan["delta_expected_hours"], plan["delta_expected_labor_cost"], plan["currency"]) == (-2, -200, "USD")
    assert (plan["saved_by"], plan["rework_probability"], plan["break_even_probability"]) == ("lin", 0.5, 1 / 3)
    assert plan["adoption"] == ("adopted" if disposition == "change" else "not_adopted")
    assert actual["variance_hours"] == (1 if disposition == "change" else -1)
    assert actual["own_forecast_hours"] == (8 if disposition == "change" else 10)
    assert actual["observer"] == "lin" and "savings" not in actual


@pytest.mark.parametrize(("changes", "hours", "money"), [
    ({"rework_probability": 0}, 4, 400),
    ({"rework_probability": 1}, -8, -800),
    ({"rework_hours": 0}, 4, 400),
    ({"rework_probability": 0.5, "rework_hours": 8}, 0, 0),
    ({"rate_per_hour": 0}, 2.8, 0),
    ({"rate_per_hour": None}, 2.8, None),
    ({"currency": {"pool": "USD", "stratify": "CAD"}}, 2.8, None),
    ({"feasible": {"pool": True, "stratify": False}}, None, None),
    ({"rework_probability": None}, None, None),
])
def test_values_missing_inputs_and_feasibility(tmp_path, changes, hours, money):
    """An absent rate suppresses money; an infeasible or unknown plan suppresses both deltas."""
    ctx, decision = _setup(tmp_path)
    cmd = _save(ctx, decision)
    cmd["inputs"].update(changes)
    _accepted(ctx, "lin", cmd)
    plan = _view(ctx, decision)["plan_comparison"]
    assert (plan["delta_expected_hours"], plan["delta_expected_labor_cost"]) == (hours, money)


@pytest.mark.parametrize(("field", "invalid"), [
    ("pool_hours", -1), ("pool_hours", True), ("unit", "minutes"), ("rate_per_hour", float("inf")),
    ("rework_probability", 1.1), ("stratify_hours", float("nan")), ("rework_hours", "12"),
])
def test_invalid_inputs_have_no_effect(tmp_path, field, invalid):
    """Reject each invalid planning input without creating an estimate or changing scientific memory."""
    ctx, decision = _setup(tmp_path)
    cmd = _save(ctx, decision)
    cmd["inputs"][field] = invalid
    before = ctx.store.store_path.read_bytes()
    status, _ = apply_action(ctx, "lin", cmd)
    assert status == 422 and before == ctx.store.store_path.read_bytes() and _view(ctx, decision) is None


def test_racing_edits_and_idempotent_retry(tmp_path):
    """One edit of the displayed estimate wins, and only an identical request replays its acknowledgement."""
    ctx, decision = _setup(tmp_path)
    first = _accepted(ctx, "lin", _save(ctx, decision))
    commands = [_save(ctx, decision, request=key, previous=first, chance=p) for key, p in (("a", 0.2), ("b", 0.7))]
    with ThreadPoolExecutor(2) as workers:
        results = list(workers.map(lambda body: apply_action(ctx, "lin", body), commands))
    assert sorted(result[0] for result in results) == [200, 409]
    index = next(i for i, result in enumerate(results) if result[0] == 200)
    reopened = _workspace(tmp_path)
    before = reopened.store.store_path.read_bytes()
    assert apply_action(reopened, "lin", commands[index]) == results[index]
    altered = {**commands[index], "previous": None}
    assert apply_action(reopened, "lin", altered)[0] == 409 and reopened.store.store_path.read_bytes() == before


def test_owner_authority_observation_support_and_obsolete_decision(tmp_path):
    """Only the owner can adopt; observers need authorization, documented support and an ordered period that starts
    after the owner's response and has already ended."""
    ctx, decision = _setup(tmp_path)
    estimate = _accepted(ctx, "sam", _save(ctx, decision))
    with pytest.raises(CommandError) as forbidden:
        validate_estimate_choice(ctx, "sam", ctx.store.get_entry(decision), estimate, "stratify", "change")
    row = _respond(ctx, decision, estimate, "change")
    observation = _observe(ctx, decision, estimate, row)
    assert forbidden.value.status == 403 and apply_action(ctx, "sam", observation)[0] == 403
    ctx.project_config.raw["economics_observers"] = ["sam"]
    assert apply_action(ctx, "sam", {**observation, "observed_savings": 97})[0] == 422
    assert apply_action(ctx, "sam", {**observation, "support": estimate})[0] == 422
    start, end = observation["period"]["start"], observation["period"]["end"]
    before_response = (datetime.fromisoformat(row["timestamp"]) - timedelta(hours=1)).isoformat()
    unfinished = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    for period in (dict(start="future", end="tomorrow"), dict(start=before_response, end=end),
                   dict(start=start, end=unfinished), dict(start=end, end=start)):
        assert apply_action(ctx, "sam", {**observation, "period": period})[0] == 422, period
    _accepted(ctx, "sam", observation)
    assert apply_action(ctx, "sam", {**observation, "request_id": "duplicate"})[0] == 409
    assert _view(ctx, decision)["actual"]["observer"] == "sam"
    with pytest.raises(CommandError) as stale:
        validate_estimate_choice(ctx, "lin", ctx.store.get_entry(decision), estimate, "stratify", "change")
    assert stale.value.status == 409


def test_revocation_hides_actual_and_retry(tmp_path):
    """Revoking the only supporting observation removes the actual and its acknowledgement for all readers."""
    ctx, decision = _setup(tmp_path)
    estimate = _accepted(ctx, "lin", _save(ctx, decision))
    expected = _view(ctx, decision)
    row = _respond(ctx, decision, estimate, "change")
    observation = _observe(ctx, decision, estimate, row)
    _accepted(ctx, "lin", observation)
    ctx.store.update_entry_metadata(observation["support"]["id"], "revoked", True)
    assert _view(ctx, decision, "sam")["actual"] is None and _view(ctx, decision, "lin")["actual"] is None
    assert apply_action(ctx, "lin", observation)[0] == 404
    assert _view(ctx, decision)["plan_comparison"]["delta_expected_hours"] == expected["plan_comparison"]["delta_expected_hours"]


def test_saved_default_revision_and_withdrawal(tmp_path):
    """Changing the default rate leaves the saved price fixed; withdrawal hides the dependent comparison."""
    ctx, decision = _setup(tmp_path)
    default = ctx.store.write_entry("relationship", "Approved rate edition 1", "system",
                                    metadata={"planning_defaults": {"rate_per_hour": 100}})
    ctx.project_config.raw["planning_defaults"] = {"revision": _ref(ctx, default)}
    cmd = _save(ctx, decision, chance=0.5)
    cmd["sources"]["rate_per_hour"] = "workspace_default"
    _accepted(ctx, "lin", cmd)
    default2 = ctx.store.write_entry("relationship", "Approved rate edition 2", "system",
                                     metadata={"planning_defaults": {"rate_per_hour": 300}})
    ctx.project_config.raw["planning_defaults"] = {"revision": _ref(ctx, default2)}
    before = ctx.store.store_path.read_bytes()
    assert _view(ctx, decision)["plan_comparison"]["delta_expected_labor_cost"] == -200
    assert _view(_workspace(tmp_path), decision)["default_revisions"] == [_ref(ctx, default)]
    assert before == ctx.store.store_path.read_bytes()
    ctx.store.update_entry_metadata(default, "revoked", True)
    assert _view(ctx, decision) is None and apply_action(ctx, "lin", cmd)[0] == 404


def test_baseline_option_is_frozen_at_estimation(tmp_path):
    """Once stratification is selected, a new comparison evaluates switching back to the pooled alternative."""
    ctx, decision = _setup(tmp_path)
    first = _accepted(ctx, "lin", _save(ctx, decision, chance=0.5))
    _respond(ctx, decision, first, "change")
    _accepted(ctx, "lin", _save(ctx, decision, request="replan", previous=first, chance=0.5))
    comparison = _view(ctx, decision)["plan_comparison"]
    assert (comparison["baseline"], comparison["alternative"], comparison["delta_expected_labor_cost"]) == ("stratify", "pool", 200)


def test_hidden_response_basis_removes_dependent_adoption_and_outcome(tmp_path):
    """A revoked response citation leaves an independently saved comparison in its original proposed state."""
    ctx, decision = _setup(tmp_path)
    estimate = _accepted(ctx, "lin", _save(ctx, decision, chance=0.5))
    before = _view(ctx, decision, "sam")
    response = _respond(ctx, decision, estimate, "change")
    basis = ctx.store.write_entry("observation", "Owner's additional basis", "lin")
    response["required_basis"] = [_ref(ctx, basis)]
    ctx.store.update_entry_metadata(decision, "browser_history", [response])
    observation = _observe(ctx, decision, estimate, response)
    _accepted(ctx, "lin", observation)
    ctx.store.update_entry_metadata(basis, "revoked", True)
    assert _view(ctx, decision, "sam") == before and apply_action(ctx, "lin", observation)[0] == 404


def test_explicit_source_author_and_private_scope(tmp_path):
    """Neither a private planning source nor one written by a member can supply a shared estimate or appear in a peer's
    numbers, and a removed member cannot save an estimate that needs no planning source."""
    ctx, decision = _setup(tmp_path)
    default = ctx.store.write_entry("relationship", "Private labor rate", "system", share_scope="private",
                                    metadata={"planning_defaults": {"rate_per_hour": 100}})
    ctx.project_config.raw["planning_defaults"] = {"revision": _ref(ctx, default)}
    cmd = _save(ctx, decision)
    cmd["sources"]["rate_per_hour"] = "workspace_default"
    assert apply_action(ctx, "lin", cmd)[0] == 404 and _view(ctx, decision, "lin") is None
    peer_rate = ctx.store.write_entry("relationship", "Peer labor rate", "sam",
                                      metadata={"planning_defaults": {"rate_per_hour": 100}})
    ctx.project_config.raw["planning_defaults"] = {"revision": _ref(ctx, peer_rate)}
    assert apply_action(ctx, "lin", cmd)[0] == 409 and _view(ctx, decision, "sam") is None
    unsourced = _save(ctx, decision)
    membership = ctx.project_config.users.pop("lin")
    assert apply_action(ctx, "lin", unsourced)[0] == 404 and _view(ctx, decision, "sam") is None
    ctx.project_config.users["lin"] = membership
    _accepted(ctx, "lin", unsourced)


def test_cost_and_hours_follow_independent_saved_inputs(tmp_path):
    """A named save is required for monetary readback, including when the user chooses illustrative assumptions. Those
    price 2.8 extra hours (8 against 4 + 0.1 x 12) at 100 per hour, and a later save without a rate removes the price."""
    ctx, decision = _setup(tmp_path)
    assert _view(ctx, decision, "sam") is None
    command = _save(ctx, decision)
    command["sources"] = dict.fromkeys(command["inputs"], "illustrative")
    previous = _accepted(ctx, "lin", command)
    illustrative = _view(ctx, decision, "sam")
    assert illustrative["sources"] == command["sources"] and illustrative["plan_comparison"]["saved_by"] == "lin"
    assert illustrative["plan_comparison"]["delta_expected_labor_cost"] == 280
    revised = _save(ctx, decision, request="updated", previous=previous)
    revised["inputs"]["rate_per_hour"] = None
    _accepted(ctx, "sam", revised)
    current = _view(ctx, decision, "lin")
    comparison = current["plan_comparison"]
    assert current["sources"] == revised["sources"] and comparison["saved_by"] == "sam"
    assert comparison["delta_expected_hours"] == 2.8 and comparison["delta_expected_labor_cost"] is None
    assert current["forecast_change"]["delta_hours"] == 0

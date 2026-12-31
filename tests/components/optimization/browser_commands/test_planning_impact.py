"""Test contract: only an authorized owner response to a proven review delivery earns planning credit.

How: carry a sealed discovery review, submit a browser response and compare the
owner and contributor projections before and after withdrawing its exact basis.
Out of scope: generation, scientific merit and external communication.
"""

from datetime import datetime, timedelta, timezone

import pytest

from opal.networking.inbox import InboxStore
from opal.networking.planning_delivery import deliver
from opal.networking.planning_effects import request_id
from opal.networking.planning_journal import read_decision
from opal.optimization.browser_commands import apply_browser_command
from opal.optimization.impact_presentation import apply_action
from opal.optimization.impact_projection import main_view
from tests.components.optimization.browser_commands.test_discovery_responses import example, _reference, _response
from tests.components.optimization.browser_commands.test_planning_decision_readers import _cold, _proposal, _step


pytestmark = pytest.mark.gate


def _prepare(example):
    ctx, decision, thread, finding = example
    ctx.project_config.raw["planning"] = dict(mode="active", signal=True, contacts={"alice": ["review"]})
    journal = _proposal(ctx, _step(*example))
    group = read_decision(ctx.store, ctx.workspace_id, "alice", journal)
    step, = group["steps"]
    key = request_id(ctx.workspace_id, step)
    payload = dict(step, journal_id=journal, sources=group["sources"], reason=group["reason"], occurrence="initial")
    at = datetime(2026, 5, 1, 10, tzinfo=timezone.utc)
    status, delivery = deliver(ctx, ctx.project_config, request_id=key, payload=payload,
                               now=at.isoformat(), check=lambda: None)
    assert status == "delivered"
    ctx.session_mgr._clock = lambda: at + timedelta(minutes=2)
    review = _response(ctx, decision, finding, discovery_ref=_reference(ctx, thread), delivery_id=delivery)
    return delivery, review


def test_delivery_and_response_are_bound_to_owner_and_exact_version(example, monkeypatch):
    """A genuine owner response earns one review. Only its recipient gets the three-minute display interval."""
    ctx, decision, _, _ = example
    delivery, review = _prepare(example)
    owner = main_view(ctx, "alice", decision_id=decision)
    peer = main_view(ctx, "bob", decision_id=decision)
    assert owner["delivery"] and owner["delivery"]["id"] == delivery and peer["delivery"] is None
    assert not InboxStore(ctx.root).surfaced_delivery_ids("alice")
    assert apply_browser_command(ctx, "bob", review)[0] == 403
    unlinked = dict(review, request_id="unlinked")
    del unlinked["delivery_id"]
    assert apply_browser_command(ctx, "alice", unlinked)[0] == 409
    presented = dict(action="delivery.present", request_id="opened", delivery_id=delivery)
    assert apply_action(ctx, "alice", presented)[0] == 200
    prior = ctx.session_mgr._now()
    ctx.session_mgr._clock = lambda: prior + timedelta(minutes=3)
    assert apply_browser_command(ctx, "alice", review)[0] == 200
    prepared = InboxStore.prepared_items

    def deny_owner_inbox(inbox, viewer):
        assert viewer != "alice", "A contributor view must never inspect the owner's inbox"
        return prepared(inbox, viewer)

    for current in (ctx, _cold(ctx)):
        owner = main_view(current, "alice", decision_id=decision)
        with monkeypatch.context() as fault:
            fault.setattr(InboxStore, "prepared_items", deny_owner_inbox)
            peer = main_view(current, "bob", decision_id=decision)
        assert owner["delivery"] is None and owner["impact"]["reviewed"] == peer["impact"]["kept"] == 1
        assert owner["latency"]["minutes"] == [3.0] and peer["latency"] is None
        assert delivery.removeprefix("mycelium:") not in str(peer)


@pytest.mark.parametrize("change", ["source", "contact", "receipt", "response"])
def test_revoked_or_unproven_delivery_cannot_retain_credit(example, change):
    """Withdrawing evidence, contact or worker proof, or editing the response, removes the credited outcome."""
    ctx, decision, _, finding = example
    delivery, review = _prepare(example)
    assert apply_browser_command(ctx, "alice", review)[0] == 200
    assert main_view(ctx, "bob", decision_id=decision)["impact"]["kept"] == 1
    if change == "source":
        ctx.store.update_entry_metadata(finding, "revoked", True)
    elif change == "contact":
        ctx.project_config.raw["planning"]["contacts"].clear()
    elif change == "receipt":
        prepared, = InboxStore(ctx.root).prepared_items("alice")
        assert prepared.delivery_id == delivery
        ctx.store.update_entry_metadata(prepared.authoring_id, "revoked", True)
    else:
        history = ctx.store.get_entry(decision).metadata["browser_history"]
        history[0]["disposition"] = "change"
        ctx.store.update_entry_metadata(decision, "browser_history", history)

    for viewer in ("alice", "bob"):
        projection = main_view(ctx, viewer, decision_id=decision)
        assert projection["responses"] == [] and projection["impact"]["reviewed"] == 0

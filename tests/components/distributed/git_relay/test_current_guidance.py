"""Verify that current scientific decisions reach only their authorized consumers.

Real local records and a pinned peer feed supply decisions and later changes.
The tests inspect the exact wording at session, review and execution boundaries.
Model choices made from that wording are evaluated separately.
"""
import base64
import json

import pytest

from opal.distributed.current_guidance import GuidanceCheckpoint, current_guidance, guidance_text, review_guidance
from opal.networking.guidance_delivery import prepare_guidance_updates
from opal.networking.inbox import InboxStore
from opal.distributed.relay_protocol import canonical, digest
from opal.distributed.relay_receiver import receive_workspace_pages
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager
from opal.networking.signal_stage import current_inbox_item
from test_relay_exchange import Network, publication, push
from test_workspace_receiver import receiver, notice

pytestmark = pytest.mark.gate


def _decision(store, text, owner="reader", **metadata):
    return store.write_entry("decision", text, owner, metadata={"decision_state": "active", **metadata})


def test_local_scopes_are_complete_at_review_and_execution(tmp_path):
    """Keep the final exception, restrict personal guidance, and reassess before the next tool runs."""
    ctx = receiver(tmp_path / "b")
    store = ctx.store
    late = "ordinary calibration data " * 190 + "except when the cover is open"
    active = _decision(store, "Use the local reading", condition="daylight", limitations=late)
    private = store.write_entry("decision", "Personal condition", "reader", share_scope="private")
    _decision(store, "For another person", intended_people=["other"])
    _decision(store, "Resolved", decision_state="resolved")
    _decision(store, "Awaiting a peer review", owner="other", pending_review=True)
    rows = current_guidance(store, "reader")
    assert {r["id"] for r in rows} == {active, private}
    assert {r["id"] for r in current_guidance(store, None, team=True)} == {active}
    context = review_guidance(store, "reader")
    assert late in guidance_text(context["rows"])
    assert context["receipt"]["unknown"] is False
    assert {s["scope"] for s in context["receipt"]["sources"]} == {"private", "workspace"}
    checkpoint = GuidanceCheckpoint(store, "reader")
    calls = []
    def execute(name, arguments, viewer):
        calls.append((name, viewer))
        return "executed"
    store.update_entry_metadata_fields(active, {"decision_state": "resolved"})
    outcome = json.loads(checkpoint.execute(execute, "inspect", {}))
    assert outcome["status"] == "guidance_changed" and not calls
    assert checkpoint.execute(execute, "inspect", {}) == "executed" and calls == [("inspect", "reader")]


def _remote(ctx, network, page="decision-a", text="Use this reading in daylight"):
    fingerprint = digest(b"selected")
    (ctx.root / "sample.txt").write_bytes(b"selected")
    request = publication(page, text, [fingerprint])
    body = json.loads(base64.b64decode(request["body_b64"]))
    body.update(type="decision", condition="daylight", limitations="except during maintenance",
                decision=dict(state="active", audience=["group"], rationale="shared calibration"))
    raw = canonical(body)
    request.update(body_b64=base64.b64encode(raw).decode())
    request["event"].update(review="approved", version=digest(raw))
    network.sender.request("publish", push(network.sender.request("publish", request)))
    receive_workspace_pages(ctx, client=network.receiver)
    ctx.project_config.raw["relay_import"]["close_projects"] = {
        "a": dict(workspace="ws-a", authors=["researcher"], audiences=["group"],
                  recipients={"group": ["reader"]}, accepted_reviews=["approved"])}
    return {k:request["event"][k] for k in ("site", "workspace", "page", "version")}


def test_remote_editions_require_current_receiver_authority(tmp_path):
    """Changing the local origin, author, recipients or review policy withdraws guidance from that viewer."""
    network = Network(tmp_path.resolve())
    ctx = receiver(tmp_path / "b-local")
    _remote(ctx, network)
    row, = current_guidance(ctx.store, "reader")
    assert row["origin"]["site"] == "a" and row["limitations"] == "except during maintenance"
    assert current_guidance(ctx.store, "unrelated") == current_guidance(ctx.store, None, team=True) == []
    grant = ctx.project_config.raw["relay_import"]["close_projects"]["a"]
    original = dict(grant)
    for change in ({"workspace": "wrong"}, {"authors": []}, {"accepted_reviews": []}, {"recipients": {}}):
        grant.update(change)
        assert current_guidance(ctx.store, "reader") == []
        grant.update(original)


def test_every_simultaneous_peer_decision_is_prepared(tmp_path):
    """Two peer decisions received before one preparation each become an arrival that carries its own version and wording."""
    network = Network(tmp_path.resolve())
    ctx = receiver(tmp_path / "b-local")
    daylight = _remote(ctx, network)
    night = _remote(ctx, network, page="decision-b", text="Repeat the reading at night")
    inbox = InboxStore(ctx.root)
    prepare_guidance_updates(ctx.store, inbox, ctx.workspace_id, "reader")
    messages = {item.material_version: item.message for item in inbox.prepared_items("reader")}
    assert set(messages) == {daylight["version"], night["version"]}
    assert "Use this reading in daylight" in messages[daylight["version"]]
    assert "Repeat the reading at night" in messages[night["version"]]


def test_explicit_session_consumes_arrival_then_withdrawal_once(tmp_path):
    """Repeated prefetches return the exact ruling without consuming it. Each session reopens the store from disk,
    and the reader's receipts name that ruling, then the withdrawal of the same version, once each.
    """
    network = Network(tmp_path.resolve())
    ctx = receiver(tmp_path / "b-local")
    ref = _remote(ctx, network)
    inbox = InboxStore(ctx.root)
    def start(viewer):
        store = KnowledgeStore(ctx.store.store_path, hub_id="b", browser_config=lambda: ctx.project_config)
        manager = SessionManager(store, {}, [], ctx.root / "sessions", workspace_id=ctx.workspace_id)
        return manager.start_session(viewer)
    mirror, = ctx.store.read_entries(entry_type="decision")
    prepare_guidance_updates(ctx.store, inbox, ctx.workspace_id, "reader")
    arrival = current_inbox_item(ctx.store, inbox, "reader")
    assert arrival is not None
    assert (arrival.source_entry_id, arrival.material_version) == (mirror.entry_id, ref["version"])
    assert current_inbox_item(ctx.store, inbox, "reader") == arrival
    assert not inbox.surfaced_delivery_ids("reader")
    assert "except during maintenance" in start("reader")
    assert inbox.surfaced_delivery_ids("reader") == {arrival.delivery_id}
    assert "Nothing new" in start("reader")
    notice(network, ref, "withdrawn", reason="withdrawn")
    receive_workspace_pages(ctx, client=network.receiver)
    assert "no longer current" in start("reader") and "Nothing new" in start("reader")
    assert "Nothing new" in start("unrelated")
    withdrawal, = [item for item in inbox.prepared_items("reader") if item.delivery_id != arrival.delivery_id]
    assert (withdrawal.source_entry_id, withdrawal.material_version) == (mirror.entry_id, ref["version"])
    assert inbox.surfaced_delivery_ids("reader") == {arrival.delivery_id, withdrawal.delivery_id}
    assert not inbox.surfaced_delivery_ids("unrelated")

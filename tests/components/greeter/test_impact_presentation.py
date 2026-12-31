"""Verify browser and MCP presentation of a Signal item through a recipient's session log.

Real session managers, published threads, and inboxes exercise receipt recovery and
recipient isolation. Viewport eligibility is exercised by the browser driver.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import count
import json
import shutil
from threading import Barrier, BrokenBarrierError
from types import SimpleNamespace

import pytest

from opal.optimization.impact_presentation import apply_action
from opal.networking.inbox import InboxItem, InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.session_integration import SessionManager
from tests.components.greeter.thread_version_support import publish_thread_version

pytestmark = pytest.mark.gate

START = datetime(2026, 5, 1, 10, tzinfo=timezone.utc)


def _workspace(root, clock):
    store = KnowledgeStore(root / "knowledge_store.jsonl")
    manager = SessionManager(store, {}, [], root / "sessions", workspace_root=root,
                             workspace_id=root.name, clock=clock)
    return SimpleNamespace(store=store, session_mgr=manager, root=root, sessions_dir=root / "sessions",
                           workspace_id=root.name, project_config=SimpleNamespace(users={"alice": {}, "bob": {}}))


def _overlapping_clock():
    """Return a later time on every reading. Each reading first waits half a second for a second concurrent reader,
    so two unserialized displays both look for an earlier receipt before either writes one."""
    seconds = count()
    readers = Barrier(2)

    def read():
        try:
            readers.wait(timeout=0.5)
        except BrokenBarrierError:
            pass
        return START + timedelta(minutes=5, seconds=next(seconds))

    return read


def _prepare(ctx):
    thread, version = publish_thread_version(ctx.store, "calibration")
    return _enqueue(ctx, thread, version)


def _enqueue(ctx, thread, version):
    item = InboxItem.create(workspace_id=ctx.workspace_id, recipient_user_id="alice", thread_id="calibration",
                            source_entry_id=thread, material_version=version, message="Review the calibration.",
                            reason="A measurement changed.", target_advanced="Check calibration.",
                            evidence_entry_ids=tuple(ctx.store.get_entry(thread).derived_from), utility=1)
    item = replace(item, prepared_at=START.isoformat())
    InboxStore(ctx.root).enqueue(item)
    return item


def _body(item, request="display"):
    return dict(action="delivery.present", request_id=request, delivery_id=item.delivery_id)


def _presentations(ctx):
    rows = [json.loads(line) for p in ctx.sessions_dir.rglob("*.jsonl") for line in p.read_text().splitlines()]
    return [r for r in rows if r["event"] == "delivery_presented" or r.get("surfaced_delivery_ids")]


@pytest.mark.parametrize("first_channel", ["mcp", "browser"])
def test_first_receipt_survives_both_channels_and_restart(tmp_path, first_channel):
    """Present once at 10:05 and retry at 10:07 through both channels. Recover the original time and channel."""
    clock = [START + timedelta(minutes=5)]
    ctx = _workspace(tmp_path, lambda: clock[0])
    item = _prepare(ctx)
    before = ctx.store.store_path.read_bytes()
    assert InboxStore(ctx.root).unread("alice") == (item,) and not _presentations(ctx)
    if first_channel == "mcp":
        assert item.message in ctx.session_mgr.start_session("alice")
    else:
        apply_action(ctx, "alice", _body(item))
    clock[0] = START + timedelta(minutes=7)
    recovered = _workspace(tmp_path, lambda: clock[0])
    status, ack = apply_action(recovered, "alice", _body(item))
    assert item.message not in recovered.session_mgr.start_session("alice")
    assert status == 200 and ack["channel"] == first_channel
    assert ack["presented_at"] == (START + timedelta(minutes=5)).isoformat()
    assert before == ctx.store.store_path.read_bytes() and len(_presentations(ctx)) == 1


def test_racing_devices_and_hidden_sources(tmp_path):
    """Two simultaneous renders share one first receipt and its time. A peer, a withdrawn source, or another workspace
    that prepared its own message for Alice from a copy of the same thread version cannot read it."""
    ctx = _workspace(tmp_path / "team", _overlapping_clock())
    item = _prepare(ctx)
    (tmp_path / "other").mkdir()
    shutil.copy(ctx.store.store_path, tmp_path / "other")
    other = _workspace(tmp_path / "other", lambda: START + timedelta(minutes=5))
    counterpart = _enqueue(other, item.source_entry_id, item.material_version)
    requests = [_body(item, "phone"), _body(item, "desktop")]
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda body: apply_action(ctx, "alice", body), requests)
    assert a[0] == b[0] == 200 and a[1]["presented_at"] == b[1]["presented_at"]
    assert len(_presentations(ctx)) == 1 and not InboxStore(ctx.root).unread("alice")
    denied = apply_action(ctx, "bob", requests[0])
    assert denied[0] == 404 and apply_action(other, "alice", requests[0]) == denied
    ctx.store.flag_stale(item.source_entry_id, "withdrawn", item.source_entry_id)
    assert apply_action(ctx, "alice", requests[0]) == denied
    assert InboxStore(other.root).unread("alice") == (counterpart,)
    assert apply_action(other, "alice", _body(counterpart))[0] == 200

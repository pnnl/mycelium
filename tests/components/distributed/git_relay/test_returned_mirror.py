"""Verify the exact local mirror and session delivery for a returned result.

Use two local bare feeds, real publication and selected body reads, and the normal
session pull. Host permissions and the producer's scientific clearance are separate.
"""
import base64
import json
from types import SimpleNamespace

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_import import import_selected_page
from opal.distributed.relay_protocol import canonical, digest
from opal.session_integration import SessionManager
from opal.session_updates import select_session_updates
from test_relay_exchange import Network, publication, push, read_body

pytestmark = pytest.mark.gate


def publish_result(sender, target):
    payload = publication("return-one", "The input gave a different reading.")
    record = json.loads(base64.b64decode(payload["body_b64"]))
    record.update(deps=[target], limitations="This comparison covers one sample.",
                  result=dict(outcome="not_reproduced", quantity="difference", value=4,
                              reference_value=6, unit="reading units", reason=None), file_hashes=[])
    raw = canonical(record)
    payload["event"].update(deps=[target], review="pending", version=digest(raw), file_hashes=[])
    payload["body_b64"] = base64.b64encode(raw).decode()
    assert sender.request("publish", push(sender.request("publish", payload)))["status"] == "confirmed"


def receiving_workspace(directory):
    users = {"owner": {}, "peer": {}}
    store = KnowledgeStore(str(directory / "knowledge_store.jsonl"), hub_id="b")
    config = SimpleNamespace(users=users, project_objectives=[])
    return SimpleNamespace(store=store, root=directory, workspace_id="ws-b", project_config=config)


@pytest.mark.parametrize("producer", ["owner", "system"])
def test_selected_mirror_delivers_once(tmp_path, producer):
    """A selected remote result reaches the local author or beneficiary once and keeps its pending limitation."""
    network = Network(tmp_path.resolve())
    ctx = receiving_workspace(tmp_path)
    local = ctx.store.write_entry("finding", "Local comparison procedure.", producer,
                                  metadata={"derived_from_user": "owner"} if producer == "system" else {})
    target = dict(site="b", workspace="ws-b", page=local, version=digest(b"confirmed local edition"))
    publish_result(network.sender, target)
    member = dict(site="a", workspace="ws-a")
    row, = network.receiver.request("scan", {"site": "a"})["events"]
    selected = read_body(network.receiver, row, {"released": [target]})
    assert selected["reasons"] == ["dependency"]
    mirror = import_selected_page(ctx, "network", member, row, selected, confirmed_releases=[target])
    reopened = receiving_workspace(tmp_path)
    assert import_selected_page(reopened, "network", member, row, selected, confirmed_releases=[target]) == mirror
    entry = reopened.store.get_entry(mirror)
    assert (entry.source_user, entry.source_hub, entry.derived_from, entry.metadata["pending_review"]) == (
        "remote_import", "b", [], True)
    assert entry.metadata["delivery"]["recipient_user_ids"] == ["owner"]
    from opal.optimization.browser_reader import BrowserReader
    from opal.knowledge.project_memory import memory_record_for_entry
    from opal.tool_executors import build_tool_executors
    tools = build_tool_executors(reopened.store, data_dir=str(tmp_path), schema_dir=str(tmp_path),
                                 project_config=reopened.project_config)
    ack = json.loads(tools["review_entry"](entry_id=mirror, user_id="owner"))
    assert ack["status"] == "no-op" and reopened.store.get_entry(mirror).metadata["pending_review"]
    view = BrowserReader(reopened, "owner").record(mirror)["record"]
    assert view["origin"] == memory_record_for_entry(entry)["origin"]
    assert (view["authorship"]["author_id"], view["authorship"]["site"]) == ("researcher", "a")
    result = json.loads(tools["search_findings"](user_id="owner", contains="different reading"))
    assert result[0]["origin"] == view["origin"]
    assert select_session_updates(reopened.store.read_entries(viewer="owner"), "owner", None)[0].entry_id == mirror
    sessions = tmp_path / "sessions"
    manager = SessionManager(reopened.store, {}, [], sessions, workspace_root=tmp_path)
    manager.log_tool_call("owner", "workspace_files", {}, "{}", 1)
    assert "different reading" not in manager.start_session("peer")
    greeting = manager.start_session("owner")
    assert all(part in greeting for part in ("researcher at a", "Pending review", "different reading", "one sample"))
    again = SessionManager(reopened.store, {}, [], sessions, workspace_root=tmp_path)
    assert "different reading" not in again.start_session("owner")
    events = [json.loads(line) for path in (sessions / "owner").glob("*.jsonl") for line in path.read_text().splitlines()]
    shown = [event for event in events if event.get("role") == "assistant" and "different reading" in event["content"]]
    assert [event.get("surfaced_record_ids") for event in shown] == [[mirror]]
    assert any("returned_result" in event.get("cursor", {}) for event in events)

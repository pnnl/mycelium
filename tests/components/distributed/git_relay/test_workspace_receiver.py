"""Verify that the receiving worker matches current local data and applies pinned remote changes.

Two local bare feeds provide real Git pages to a real receiving store. The tests
exercise bounded worker cycles, muted mismatches, restart and independent review
and qualification state. They do not exercise a paid scientific operator.
"""
from types import SimpleNamespace

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_protocol import canonical, digest
from opal.distributed.relay_receiver import receive_workspace_pages
from test_relay_exchange import Network, address, publication, push

pytestmark = pytest.mark.gate


def receiver(path):
    path.mkdir(exist_ok=True)
    settings = dict(enabled=True, site="b", workspace="ws-b", network="network",
                    destination="lab", file_inputs=["sample"])
    config = SimpleNamespace(raw={"relay_import":settings}, users={"reader":{}}, datasets={"sample":{"file":"sample.txt"}})
    store = KnowledgeStore(str(path / "knowledge_store.jsonl"), hub_id="b", browser_config=lambda:config)
    return SimpleNamespace(root=path, data_dir=path, store=store, project_config=config, workspace_id="ws-b")


def notice(network, address, kind, **more):
    header = dict(protocol=1, network="network", kind=kind, **address, **more)
    payload = dict(action="prepare", publication_id=digest(canonical(header)), event=header)
    assert network.sender.request("publish", push(network.sender.request("publish", payload)))["status"] == "confirmed"


def test_worker_reconsiders_changed_bytes_and_preserves_qualification(tmp_path):
    """Only the exact matching input admits a mirror and a later review leaves its changed basis intact."""
    network = Network(tmp_path.resolve())
    ctx = receiver(tmp_path / "site-b")
    file = ctx.root / "sample.txt"
    file.write_bytes(b"name match only")
    network.submit(page="one", fingerprints=[digest(b"shared")])
    network.submit(page="two", fingerprints=[digest(b"unrelated")])
    receive_workspace_pages(ctx, client=network.receiver)
    assert ctx.store.count() == 0
    file.write_bytes(b"shared")
    receive_workspace_pages(ctx, client=network.receiver)
    first, = ctx.store.read_entries(entry_type="finding")
    ref = {k:first.metadata["remote"][k] for k in ("site", "workspace", "page", "version")}
    assert ref == address(publication("one", "selected control", [digest(b"shared")])["event"])
    notice(network, ref, "qualified", reason="basis_changed", review="pending")
    notice(network, ref, "qualified", reason="review_updated", review="approved")
    ctx = receiver(ctx.root)
    receive_workspace_pages(ctx, client=network.receiver)
    through = ctx.store.change_frontier()
    receive_workspace_pages(ctx, client=network.receiver)
    after, = ctx.store.read_entries(entry_type="finding")
    assert (after.entry_id, after.metadata["remote"]["review"], after.metadata["pending_review"],
            after.metadata["basis_changed"]) == (first.entry_id, "approved", False, True)
    assert through == ctx.store.change_frontier()


def test_first_scan_applies_existing_withdrawal(tmp_path):
    """A receiver joining after withdrawal cannot expose the obsolete copy as current."""
    network = Network(tmp_path.resolve())
    ctx = receiver(tmp_path / "site-b")
    (ctx.root / "sample.txt").write_bytes(b"shared")
    network.submit(page="one", fingerprints=[digest(b"shared")])
    scanned = network.receiver.request("scan", {"site":"a"})["events"][0]["event"]
    address = {k:scanned[k] for k in ("site","workspace","page","version")}
    notice(network, address, "withdrawn", reason="withdrawn")
    receive_workspace_pages(ctx, client=network.receiver)
    result, = ctx.store.read_entries(entry_type="finding")
    assert result.stale and result.metadata["remote"]["page"] == "one"

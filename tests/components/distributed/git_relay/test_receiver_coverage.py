"""Verify the receiving worker's current-feed signal across bounded windows and outages.

Script only the transport responses for ordinary stored dispositions and real
boundaries between directory members. The receiver uses a real workspace and
persistent cursors. The real Git adapter is covered by the exchange tests.
"""
from types import SimpleNamespace

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_protocol import canonical, digest
from opal.distributed.relay_receiver import origin_caught_up, receive_workspace_pages
from opal.distributed.transport_ipc import TransportError

pytestmark = pytest.mark.gate


class OrdinaryFeeds:
    def __init__(self):
        self.members = [dict(site=s, workspace="ws-" + s, url="https://relay.example/" + s)
                        for s in ("a", "b", "c")]
        self.counts = {"a": 17, "c": 1}
        self.offline = set()
        self.window_sites = []

    def request(self, operation, args):
        if operation == "directory":
            if "directory" in self.offline:
                raise TransportError("unavailable")
            return dict(members=self.members, commit=digest(canonical(self.members)))
        assert operation == "scan", "A terminal rejection must not request a body"
        site = args["site"]
        if args["limit"] == 16:
            self.window_sites.append(site)
        if site in self.offline:
            raise TransportError("unavailable")
        count = self.counts[site]
        start, limit = args["after"], args["limit"]
        commit = digest(canonical([site, count]))
        # The transport retains an ordinary page header when a previously selected body was rejected.
        rows = [dict(commit=commit, seq=i, digest=digest(str(i).encode()), event={"kind": "page"},
                     status="rejected") for i in range(start + 1, min(start + limit, count) + 1)]
        return dict(site=site, workspace="ws-" + site, commit=commit, events=rows, more=start + limit < count)


def fixture(tmp_path):
    settings = dict(enabled=True, site="b", workspace="ws-b", network="network", destination="local")
    config = SimpleNamespace(raw={"relay_import": settings}, datasets={})
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"), hub_id="b", browser_config=lambda: config)
    return SimpleNamespace(store=store, root=tmp_path, data_dir=tmp_path, workspace_id="ws-b"), settings


def test_current_requires_complete_windows_restart_and_all_live_tips(tmp_path):
    """A second window and the second site must finish before True; a later unsampled update revokes it immediately."""
    ctx, settings = fixture(tmp_path)
    feeds = OrdinaryFeeds()
    assert not receive_workspace_pages(ctx, client=feeds)
    ctx, _ = fixture(tmp_path)
    assert not receive_workspace_pages(ctx, client=feeds)
    assert receive_workspace_pages(ctx, client=feeds)
    origin = {"site": "a", "workspace": "ws-a"}
    assert origin_caught_up(ctx, settings, origin)
    feeds.counts["a"] += 1
    assert not receive_workspace_pages(ctx, client=feeds)
    assert not origin_caught_up(ctx, settings, origin)


def test_disconnected_peer_and_directory_hold_work_while_healthy_peer_advances(tmp_path):
    """A failed feed still rotates; directory failure invalidates previous readiness, and disabling import is local-only."""
    ctx, settings = fixture(tmp_path)
    feeds = OrdinaryFeeds()
    feeds.offline.add("a")
    assert not receive_workspace_pages(ctx, client=feeds)
    assert not receive_workspace_pages(ctx, client=feeds)
    assert feeds.window_sites == ["a", "c"]
    feeds.offline.clear()
    assert not receive_workspace_pages(ctx, client=feeds)
    assert not receive_workspace_pages(ctx, client=feeds)
    assert receive_workspace_pages(ctx, client=feeds)
    feeds.offline.add("directory")
    assert not receive_workspace_pages(ctx, client=feeds)
    assert not origin_caught_up(ctx, settings, {"site": "c", "workspace": "ws-c"})
    settings["enabled"] = False
    assert receive_workspace_pages(ctx, client=feeds)

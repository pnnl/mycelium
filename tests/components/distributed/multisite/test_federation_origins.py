"""Trace a member's question through an imported publication to the exact source method.

Publish cleared fictional pages to real Git repositories and inspect them through
the authenticated record view. The transport decision uses the live registry.
Peer request submission and source-side processing are separate operations.
"""
import json
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from opal.optimization.browser_http import PREFIX, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.distributed.federation_origin import select_origin
from opal.distributed.relay_protocol import ADDRESS, canonical, digest
from test_federation_subscriptions import Exchange, question

pytestmark = pytest.mark.gate


def test_member_selects_forwarded_method_and_public_actor_gets_no_peer_route(tmp_path, monkeypatch):
    """A signed-in member can select the cited PNNL edition, while the public reader can only see the bulletin."""
    fixture = Exchange(tmp_path, monkeypatch)
    fixture.follow()
    method = question("method", "Compare both readings.")
    address = {key: method[0][key] for key in ADDRESS}
    event, raw = question("report", "Which method produced the feature?")
    forwarded = canonical(dict(json.loads(raw), deps=[address]))
    fixture.push("restricted", [method, (dict(event, version=digest(forwarded), deps=[address]), forwarded)])
    fixture.push("cleared", [question("bulletin", "Calibration schedule.")])
    fixture.receive(8)
    records = {entry.content: entry for entry in fixture.ctx.store.read_entries(viewer="local-jeff")}
    report = records["Which method produced the feature?"].entry_id
    target = records["Compare both readings."].entry_id
    origin = "http://127.0.0.1:8791"
    sessions = LocalSessions(tmp_path / "credentials", origin)
    catalog = SimpleNamespace(context=lambda _: fixture.ctx, member=lambda ws, user: ws == "lab" and user == "local-jeff")
    with TestClient(create_browser_app(sessions, catalog), base_url=origin) as client:
        path = f"{PREFIX}/workspaces/lab/records/{report}/origins"
        assert client.get(path).status_code == 401
        client.post(PREFIX + "/session/exchange", data={"grant": sessions.issue(Principal("local-jeff", "lab"))},
                    headers={"Origin": origin})
        hits = client.get(path).json()["origins"]
    assert {row["mirror"] for row in hits} == {report, target}
    assert next(row for row in hits if row["mirror"] == target)["path"] == [report, target]
    with pytest.raises(ValueError, match="select_one_visible_source"):
        select_origin(fixture.ctx, "local-jeff", report)
    selected = select_origin(fixture.ctx, "local-jeff", report, target)
    assert selected["edition"] == ["enterprise", "org-a", "lab", "method", address["version"]]
    assert selected["service_identity"] == "service-a" and selected["feed"] == "restricted"
    with pytest.raises(ValueError, match="peer_authority_unavailable"):
        select_origin(fixture.ctx, "other-jeff", records["Calibration schedule."].entry_id)

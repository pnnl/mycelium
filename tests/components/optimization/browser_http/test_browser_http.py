"""Verify that local HTTP clients only reach authorized workspace and artifact adapters.

Issue real local grants, exchange cookies through ASGI and compare actual
responses across two tenants. Test adapters stand in for scientific projections
and worker execution, which have separate domain contracts.
"""
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from opal.optimization.browser_http import BrowserAdapters, COOKIE, DEMO_COOKIE, PREFIX, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal


pytestmark = pytest.mark.gate
ORIGIN = "http://127.0.0.1:8791"


class Catalog:
    def __init__(self):
        self.members = {"east": {"a", "b"}, "west": {"a"}}
        self.opened = []

    def member(self, tenant, viewer):
        return viewer in self.members.get(tenant, set())

    def context(self, tenant):
        self.opened.append(tenant)
        return SimpleNamespace(workspace_id=tenant)


class Adapters(BrowserAdapters):
    def reader(self, ctx, viewer):
        def record(entry_id):
            if entry_id != "same-id" or viewer != "a":
                raise KeyError(entry_id)
            return {"record": {"id": entry_id, "text": ctx.workspace_id}}
        return SimpleNamespace(record=record, task=record,
                               topic=lambda key, cursor=None: {"id": key, "cursor": cursor})

    def command(self, ctx, viewer, body):
        return 200, {"actor": viewer, "tenant": ctx.workspace_id}

    def artifact(self, ctx, viewer, record_id, artifact_id):
        if (viewer, record_id, artifact_id) != ("a", "same-id", "notebook"):
            raise KeyError(record_id)
        return ctx.workspace_id.encode(), "application/json", "experiment.ipynb"


@dataclass
class Fixture:
    db: LocalSessions
    catalog: Catalog
    clock: list
    client: TestClient

    def login(self, viewer="a", tenant="east"):
        token = self.db.issue(Principal(viewer, tenant))
        response = self.exchange(token)
        assert response.status_code == 303
        return token

    def exchange(self, token):
        return self.client.post(PREFIX + "/session/exchange", data={"grant": token}, headers={"Origin": ORIGIN},
                                follow_redirects=False)

    def record(self, tenant="east", record_id="same-id", **kwargs):
        return self.client.get(f"{PREFIX}/workspaces/{tenant}/records/{record_id}", **kwargs)


@pytest.fixture
def browser(tmp_path):
    now = [5000]
    db = LocalSessions(tmp_path / "auth", ORIGIN, clock=lambda: now[0])
    catalog = Catalog()
    app = create_browser_app(db, catalog, services=Adapters())
    with TestClient(app, base_url=ORIGIN) as client:
        yield Fixture(db, catalog, now, client)


def test_colliding_tenant_ids(browser):
    """Each grant reads only its linked tenant, including after a workspace switch."""
    browser.login()
    assert browser.record().json()["record"]["text"] == "east"
    denied = browser.record("west", headers={"X-User-Id": "a"})
    assert denied.status_code == 404 and browser.catalog.opened == ["east"]
    browser.login(tenant="west")
    assert browser.record("west").json()["record"]["text"] == "west"


def test_private_and_missing(browser):
    """The same denied response covers a private record, missing record and private notebook."""
    browser.login(viewer="b")
    private = browser.record(params={"user_id": "a"})
    unknown = browser.record(record_id="unknown")
    notebook = browser.record(record_id="same-id/artifacts/notebook")
    assert private.status_code == unknown.status_code == notebook.status_code == 404
    assert private.content == unknown.content == notebook.content
    assert private.headers["cache-control"] == "private, no-store"


def test_permitted_notebook(browser):
    """The owning viewer can retrieve the authorized notebook as an inert download."""
    browser.login()
    result = browser.record(record_id="same-id/artifacts/notebook")
    assert (result.status_code, result.content, result.headers["Content-Disposition"]) == (200, b"east", "attachment")


def test_revoked_membership_and_expired_session(browser):
    """Membership removal and cookie expiry take effect even after a successful request."""
    browser.login()
    assert browser.record().status_code == 200
    browser.catalog.members["east"].remove("a")
    assert browser.record().status_code == 404
    browser.catalog.members["east"].add("a")
    browser.clock[0] += 3600
    assert browser.record().status_code == 401


def test_session_exchange_and_logout(browser):
    """Reusing a consumed grant fails, and logging out invalidates an old cookie server-side."""
    grant = browser.login()
    session = browser.client.cookies[COOKIE]
    assert browser.exchange(grant).status_code == 401
    assert browser.client.post(PREFIX + "/session/logout", headers={"Origin": ORIGIN}).status_code == 204
    assert browser.db.principal(session) is None and browser.record().status_code == 401


def test_credential_switch(browser):
    """An identity switch at sign-in revokes the previous session even if its cookie was retained."""
    browser.login()
    previous = browser.client.cookies[COOKIE]
    browser.login("b")
    assert browser.db.principal(previous) is None
    assert browser.client.get(PREFIX + "/session").json()["viewer"]["id"] == "b"


def test_command_identity_and_origin(browser):
    """A same-origin write uses the session actor, while foreign origins and supplied actors are rejected."""
    browser.login()
    url = PREFIX + "/workspaces/east/commands"
    payload = {"action": "revise"}
    assert browser.client.post(url, json=payload).status_code == 403
    assert browser.client.post(url, headers={"Origin": "http://localhost:8444"}, json=payload).status_code == 403
    assert browser.client.post(url, headers={"Origin": ORIGIN}, json={**payload, "actor": "b"}).status_code == 422
    assert browser.client.post(url, headers={"Origin": ORIGIN}, json=payload).json() == {"actor": "a", "tenant": "east"}


def test_peer_question_preparation_binding(browser, monkeypatch):
    """Prepare an exact local proof under the authenticated viewer and reject a switched identity before review."""
    from opal.distributed import federation_requester
    from opal.distributed.relay_protocol import canonical, digest

    payload = dict(trigger="finding", mirror="method", question="How were these features computed?",
                   request_id="example", deadline=42000)
    url = PREFIX + "/workspaces/east/peer/questions/prepare"
    subject = {"viewer": "a", "edition": ["enterprise", "pnnl", "features", "method", "1" * 64]}
    content = dict(payload, inputs=[["finding", "2" * 64]])
    calls = []

    def proof(ctx, viewer, **fields):
        calls.append((ctx.workspace_id, viewer, fields))
        return dict(subject=subject, content=content, route={"private_descriptor": "outside review"})

    monkeypatch.setattr(federation_requester, "question_for_review", proof)
    browser.login()
    headers = {"Origin": ORIGIN, "X-Mycelium-Expected-Viewer": "a"}
    wrong_origin = browser.client.post(url, headers={**headers, "Origin": "null"}, json=payload)
    result = browser.client.post(url, headers=headers, json=payload)
    browser.login(viewer="b")
    stale_view = browser.client.post(url, headers=headers, json=payload)

    assert wrong_origin.status_code == 403 and stale_view.status_code == 401
    assert calls == [("east", "a", payload)]
    assert result.json() == dict(subject=subject, content=content, preparation=digest(canonical([subject, content])))
    assert result.headers["x-mycelium-viewer"] == "a" and result.headers["x-mycelium-workspace"] == "east"


def test_expired_grant_and_host(browser):
    """An expired grant and a request addressed to a different host never establish identity."""
    grant = browser.db.issue(Principal("a", "east"))
    browser.clock[0] += 301
    assert browser.exchange(grant).status_code == 401
    assert browser.client.get(PREFIX + "/session", headers={"Host": "different.local"}).status_code == 400
    assert browser.record().status_code == 401 and not browser.catalog.opened


def test_map_routes_leave_retired_web_unserved(tmp_path, browser):
    """Serve Map independently, return 404 for retired Web, and advertise only Map."""
    dist = tmp_path / "map"
    dist.mkdir()
    (dist / "index.html").write_text("map")
    app = create_browser_app(browser.db, browser.catalog, map_dist=dist)
    with TestClient(app, base_url=ORIGIN) as client:
        assert client.get("/map/").text == "map"
        assert client.get("/web/").status_code == 404
        grant = browser.db.issue(Principal("a", "east"))
        client.post(PREFIX + "/session/exchange", data={"grant": grant}, headers={"Origin": ORIGIN})
        assert client.get(PREFIX + "/session").json()["applications"] == ["map"]


def test_api_only_advertises_no_frontend(browser):
    """An API-only service advertises no frontend and leaves Map and retired Web unserved."""
    browser.login()
    assert browser.client.get("/map/").status_code == 404
    assert browser.client.get("/web/").status_code == 404
    assert browser.client.get(PREFIX + "/session").json()["applications"] == []



def test_workspace_selection(browser):
    """A multi-workspace grant lists and opens only its currently authorized workspaces."""
    grant = browser.db.issue(Principal("a", "east", ("west",)))
    assert browser.exchange(grant).status_code == 303
    assert browser.record("east").json()["record"]["text"] == "east"
    assert browser.record("west").json()["record"]["text"] == "west"
    browser.catalog.members["west"].remove("a")
    visible = browser.client.get(PREFIX + "/session").json()["workspaces"]
    assert visible == [{"id": "east", "name": "east"}] and browser.record("west").status_code == 404


def test_native_form_policy(browser):
    """Keep the browser's same-origin POST identity and reject opaque origins before consuming a grant."""
    grant = browser.db.issue(Principal("a", "east"))
    document = browser.client.get("/local-login")
    assert document.headers["referrer-policy"] == "same-origin"
    denied = browser.client.post(PREFIX + "/session/exchange", data={"grant": grant}, headers={"Origin": "null"})
    assert denied.status_code == 403 and browser.exchange(grant).status_code == 303


def test_api_routing_errors(browser):
    """Unknown API routes and unsupported same-origin methods get standard safe error envelopes."""
    missing = browser.client.get(PREFIX + "/unknown")
    method = browser.client.post(PREFIX + "/session", headers={"Origin": ORIGIN})
    for result, status, code in [(missing, 404, "not_found"), (method, 405, "method_not_allowed")]:
        assert result.status_code == status
        assert result.json()["error"] == {"code": code, "message": code.replace("_", " "), "current": None}
        assert result.headers["cache-control"] == "private, no-store"
    assert "GET" in method.headers["allow"]

def test_response_context_and_topic_continuation(browser):
    """Records, topics, tasks, protected files and writes carry the identity actually used by the server."""
    browser.login()
    root = PREFIX + "/workspaces/east/"
    topic = browser.client.get(root + "topics/t1", params={"cursor": "next"})
    assert topic.json() == {"id": "t1", "cursor": "next"}
    ack = browser.client.post(root + "commands", json={"action": "revise"}, headers={"Origin": ORIGIN})
    responses = (topic, browser.record(), browser.client.get(root + "tasks/same-id"),
                 browser.record(record_id="same-id/artifacts/notebook"), ack)
    for response in responses:
        assert response.status_code == 200
        assert response.headers["x-mycelium-viewer"] == "a"
        assert response.headers["x-mycelium-workspace"] == "east"


def test_viewer_precondition_guards_reads_and_commands(browser):
    """A stale tab cannot open even a shared workspace after its cookie changes identity."""
    browser.login(viewer="b")
    headers = {"X-Mycelium-Expected-Viewer": "a", "Origin": ORIGIN}
    read = browser.record(headers=headers)
    write = browser.client.post(PREFIX + "/workspaces/east/commands", content="not-json", headers=headers)

    assert read.status_code == write.status_code == 401
    assert read.json()["error"]["code"] == write.json()["error"]["code"] == "identity_changed"
    assert browser.catalog.opened == []


def test_viewer_precondition_guards_logout(browser):
    """A stale view cannot revoke the browser's current identity by signing out."""
    browser.login(viewer="b")
    headers = {"X-Mycelium-Expected-Viewer": "a", "Origin": ORIGIN}
    logout = browser.client.post(PREFIX + "/session/logout", headers=headers)

    assert logout.status_code == 401
    assert logout.json()["error"]["code"] == "identity_changed"
    assert browser.client.get(PREFIX + "/session").json()["viewer"]["id"] == "b"


def test_regenerate_replaces_unconsumed_grant(browser):
    """Regeneration keeps the same person's active session and invalidates only their pending grant."""
    browser.login()
    old_session = browser.client.cookies[COOKIE]
    previous = browser.db.issue(Principal("a", "east"), replace_outstanding=True)
    another_viewer = browser.db.issue(Principal("b", "east"), replace_outstanding=True)
    replacement = browser.db.issue(Principal("a", "east"), replace_outstanding=True)

    assert browser.exchange(previous).status_code == 401
    assert browser.db.principal(old_session).viewer == "a"
    assert browser.exchange(replacement).status_code == browser.exchange(another_viewer).status_code == 303


def test_https_tunnel_requires_opt_in_and_preserved_origin(tmp_path):
    """Enable one canonical HTTPS host, check forwarded browser identity, and scope its Secure cookie."""
    origin = "https://dispatch.example"
    db = LocalSessions(tmp_path / "auth", origin)
    with pytest.raises(ValueError):
        create_browser_app(db, Catalog())
    app = create_browser_app(db, Catalog(), services=Adapters(), allow_https=True)
    with TestClient(app, base_url=origin) as client:
        grant = db.issue(Principal("a", "east"))
        exchange = PREFIX + "/session/exchange"
        form = {"grant": grant}
        assert client.post(exchange, data=form, headers={"Host": "127.0.0.1:8791", "Origin": origin}).status_code == 400
        assert client.post(exchange, data=form, headers={"Origin": "https://other.example"}).status_code == 403
        assert client.post(exchange, data=form, headers=[("Origin", origin), ("Origin", origin)]).status_code == 403
        session = client.post(exchange, data=form, headers={"Origin": origin}, follow_redirects=False)
        current_session = PREFIX + "/session"

        assert session.status_code == 303
        assert all(flag in session.headers["set-cookie"] for flag in ("Secure", "HttpOnly", "SameSite=strict"))
        assert client.get(current_session).json()["viewer"]["id"] == "a"
        assert client.get(current_session, headers={"Origin": "https://other.example"}).status_code == 403
        assert client.get("http://dispatch.example" + current_session).status_code == 401


def test_loopback_guest_bootstrap_and_role_selection(tmp_path):
    """Fresh demo clients get separate scoped sessions, with the requested role and workspace preserved."""
    db = LocalSessions(tmp_path / "auth", ORIGIN)
    guests = (Principal("a", "east", ("west",)), Principal("b", "east"))
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "index.html").write_text("<h1>Demo</h1>")
    app = create_browser_app(db, Catalog(), map_dist=assets, services=Adapters(), local_guests=guests)
    with TestClient(app, base_url=ORIGIN) as primary, TestClient(app, base_url=ORIGIN) as reviewer:
        endpoint = PREFIX + "/session"
        assert primary.get(endpoint, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 401
        assert primary.get("/").url.path == "/map/"
        first = primary.get(endpoint)
        selected = reviewer.get("/map/?demo_viewer=b&workspace=east&mode=feed")
        alternate = reviewer.get(endpoint).json()

        assert first.json()["demo"] and first.json()["viewer"]["id"] == "a"
        assert [workspace["id"] for workspace in first.json()["workspaces"]] == ["east", "west"]
        assert DEMO_COOKIE in primary.cookies and COOKIE not in primary.cookies
        assert selected.url.path == "/map/" and dict(selected.url.params) == {"workspace": "east", "mode": "feed"}
        assert alternate["viewer"]["id"] == "b" and alternate["workspaces"] == [{"id": "east", "name": "east"}]
        assert primary.get(endpoint).json()["viewer"]["id"] == "a"
        denied = reviewer.get(PREFIX + "/workspaces/west/records/same-id")
        assert denied.status_code == 404


def test_loopback_guest_mode_disables_grants_and_https(tmp_path):
    """Guest bootstrap is explicit, accepts one local origin, and does not expose grant exchange."""
    db = LocalSessions(tmp_path / "auth", ORIGIN)
    guests = (Principal("a", "east"),)
    app = create_browser_app(db, Catalog(), map_dist=tmp_path, services=Adapters(), local_guests=guests)
    with TestClient(app, base_url=ORIGIN) as client:
        endpoint = PREFIX + "/session"
        spoof = client.get(endpoint, headers={"Origin": "http://foreign.test"})
        outside = client.get(endpoint + "/demo?demo_viewer=a", headers={"Sec-Fetch-Site": "cross-site"})
        arbitrary = client.get(endpoint + "/demo?demo_viewer=unknown")
        grant = db.issue(guests[0])
        exchange = client.post(endpoint + "/exchange", data={"grant": grant}, headers={"Origin": ORIGIN})

    assert spoof.status_code == outside.status_code == 403
    assert arbitrary.status_code == exchange.status_code == 404
    db.origin = "https://dispatch.example"
    with pytest.raises(ValueError, match="loopback"):
        create_browser_app(db, Catalog(), map_dist=tmp_path, local_guests=guests, allow_https=True)

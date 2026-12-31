"""Verify that an HTTPS science demo admits visitors through an origin-bound invitation.

Browser requests exchange a temporary invitation for a secure session and read the
protected Map. An adjustable clock checks deadlines. The study data has separate tests.
"""

from dataclasses import dataclass
from http.cookies import SimpleCookie
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from opal.optimization.browser_http import PREFIX, PUBLIC_DEMO_COOKIE, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal


pytestmark = pytest.mark.gate
ORIGIN = "https://science.example"
SESSION = PREFIX + "/session"
ROLES = tuple(Principal(viewer, "study", ("second-study",)) for viewer in ("demo-jeff", "demo-lummy"))


@dataclass
class Demo:
    sessions: LocalSessions
    app: object
    time: list[int]

    def invite(self):
        return self.sessions.issue_invitation(ROLES[0])

    def client(self):
        return TestClient(self.app, base_url=ORIGIN)


@pytest.fixture
def demo(tmp_path):
    now = [0]
    sessions = LocalSessions(tmp_path / "auth", ORIGIN, clock=lambda: now[0])
    catalog = SimpleNamespace(member=lambda workspace, viewer: any(
        viewer == role.viewer and workspace in role.workspaces for role in ROLES))
    assets = tmp_path / "map"
    assets.mkdir()
    (assets / "index.html").write_text("<main>Reviewed study map</main>", encoding="utf-8")
    (assets / "study-map.mjs").write_text("export const label = 'Reviewed study';", encoding="utf-8")
    app = create_browser_app(sessions, catalog, map_dist=assets, local_guests=ROLES,
                             allow_https=True, guest_invites=True)
    return Demo(sessions, app, now)


def enter(client, token):
    return client.post(SESSION + "/invitation", json={"token": token}, headers={"Origin": ORIGIN})


def switch(client):
    return client.get(SESSION + "/demo", params={"demo_viewer": "demo-lummy"}, follow_redirects=False)


def test_public_role_selector_requires_invitation(demo):
    """The first invitation opens the configured study workspaces with a secure host-only cookie."""
    with demo.client() as client:
        assert client.get(SESSION).status_code == 401
        assert switch(client).status_code == 401
        admitted = enter(client, demo.invite())
        assert admitted.is_success
        info = client.get(SESSION).json()
        cookie = SimpleCookie(admitted.headers["set-cookie"])[PUBLIC_DEMO_COOKIE]
        assert cookie.key.startswith("__Host-") and cookie["path"] == "/" and not cookie["domain"]
        assert cookie["secure"] and cookie["httponly"] and cookie["samesite"].lower() == "strict"
        assert info["viewer"]["id"] == "demo-jeff"
        assert [w["id"] for w in info["workspaces"]] == ["study", "second-study"]


def test_map_and_study_assets_follow_invitation_session(demo):
    """Anonymous navigation opens neutral sign-in, and protected files become readable until logout."""
    with demo.client() as client:
        for navigation in ("/", "/map", "/map/"):
            result = client.get(navigation, follow_redirects=False)
            assert result.is_redirect and result.headers["location"] == "/open"
        assert client.get("/open").is_success and client.get("/open.js").is_success
        assert client.get("/map/study-map.mjs").status_code == 401
        assert enter(client, demo.invite()).is_success
        assert client.get("/", follow_redirects=False).headers["location"] == "/map/"
        assert "Reviewed study map" in client.get("/map/").text
        asset = client.get("/map/study-map.mjs")
        assert asset.is_success and "Reviewed study" in asset.text
        assert "no-store" in asset.headers["cache-control"]
        assert client.post(SESSION + "/logout", headers={"Origin": ORIGIN}).status_code == 204
        assert client.get("/map/study-map.mjs").status_code == 401


def test_invited_browsers_choose_roles_and_log_out_independently(demo):
    """The same invitation opens separate sessions, and changing or ending one preserves the other."""
    token = demo.invite()
    with demo.client() as first, demo.client() as second:
        assert enter(first, token).status_code == enter(second, token).status_code == 200
        assert first.cookies.get(PUBLIC_DEMO_COOKIE) != second.cookies.get(PUBLIC_DEMO_COOKIE)
        assert switch(second).is_redirect
        assert second.get(SESSION).json()["viewer"]["id"] == "demo-lummy"
        assert second.post(SESSION + "/logout", headers={"Origin": ORIGIN}).status_code == 204
        assert second.get(SESSION).status_code == 401
        assert first.get(SESSION).json()["viewer"]["id"] == "demo-jeff"


def test_invitation_deadline_limits_late_entry_and_role_switch(demo):
    """A visitor arriving seconds before a day-old link expires retains that deadline across roles."""
    token = demo.invite()
    demo.time[0] += 24 * 3600 - 5
    with demo.client() as client:
        assert enter(client, token).is_success and switch(client).is_redirect
        demo.time[0] += 5
        assert client.get(SESSION).status_code == 401 and enter(client, token).status_code == 401


def test_guest_switch_preserves_browser_session_deadline(demo):
    """Selecting another persona just before the original browser hour ends keeps that deadline."""
    with demo.client() as client:
        assert enter(client, demo.invite()).is_success
        demo.time[0] += 3598
        assert switch(client).is_redirect and client.get(SESSION).json()["viewer"]["id"] == "demo-lummy"
        demo.time[0] += 2
        assert client.get(SESSION).status_code == 401


def test_invitation_and_ordinary_sessions_have_distinct_credentials(demo):
    """The credential store binds each session to its original admission method as well as its identity."""
    ordinary = demo.sessions.exchange(demo.sessions.issue(ROLES[0]))
    admitted, _ = demo.sessions.exchange_invitation(demo.invite())
    assert demo.sessions.principal(ordinary) == demo.sessions.principal(admitted, invited=True) == ROLES[0]
    assert demo.sessions.principal(ordinary, invited=True) is None
    assert demo.sessions.principal(admitted) is None


def test_role_switching_requires_identical_workspace_configuration(demo, tmp_path):
    """A public launcher refuses guest personas that would change the workspace scope when switching."""
    roles = (ROLES[0], Principal("demo-lummy", "second-study"))
    with pytest.raises(ValueError, match="workspace scope"):
        create_browser_app(demo.sessions, SimpleNamespace(), map_dist=tmp_path,
                           local_guests=roles, allow_https=True, guest_invites=True)


def test_invitation_is_bound_to_its_issued_origin(demo, tmp_path):
    """Two configured hosts sharing the credential store each refuse the other's invitation and admit their own visitor."""
    other = LocalSessions(tmp_path / "auth", "https://other.example", clock=lambda: demo.time[0])
    token, other_token = demo.invite(), other.issue_invitation(ROLES[1])
    assert other.exchange_invitation(token) is None
    assert demo.sessions.exchange_invitation(other_token) is None
    for sessions, own_token, role in ((demo.sessions, token, ROLES[0]), (other, other_token, ROLES[1])):
        admitted = sessions.exchange_invitation(own_token)
        assert admitted is not None and sessions.principal(admitted[0], invited=True) == role

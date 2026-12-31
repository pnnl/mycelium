"""Verify attributed owner responses and addressed updates through authenticated browser sessions.

Exchange separate grants, issue real HTTP commands, and refresh projections over a Knowledge Store.
The prepared inbox setup covers delivery eligibility after publication. Operator inference has its own evaluation.
"""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from opal.optimization.browser_http import PREFIX, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.networking.inbox import InboxItem, InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import publish_thread

pytestmark = pytest.mark.gate
ORIGIN = "http://127.0.0.1:8791"
BASE = PREFIX + "/workspaces/east/"


class Team:
    def __init__(self, root):
        config = SimpleNamespace(users={"alex": {}, "noor": {}}, project_objectives=[], raw={})
        self.ctx = SimpleNamespace(workspace_id="east", root=root, project_config=config,
                                   store=KnowledgeStore(str(root / "knowledge_store.jsonl")))
        self.sessions = LocalSessions(root / "auth", ORIGIN)
        self.app = create_browser_app(self.sessions, self)
        self.alex = self.login("alex")
        self.noor = self.login("noor")

    def member(self, workspace, viewer):
        return workspace == "east" and viewer in self.ctx.project_config.users

    def context(self, workspace):
        assert workspace == "east"
        return self.ctx

    def login(self, viewer):
        client = TestClient(self.app, base_url=ORIGIN, headers={"Origin": ORIGIN})
        grant = self.sessions.issue(Principal(viewer, "east"))
        response = client.post(PREFIX + "/session/exchange", data={"grant": grant}, follow_redirects=False)
        assert response.status_code == 303
        return client


@pytest.fixture
def team(tmp_path):
    return Team(tmp_path)


def create(client, key="first"):
    payload = dict(action="decision.create", request_id=key, text="Keep 09:00.", rationale="Confirmed booking.",
                   scope="workspace", audience="workspace", condition="Loading is available.")
    reply = client.post(BASE + "commands", json=payload)
    assert reply.status_code == 200
    return reply.json()["record_id"]


def get_record(client, entry_id):
    reply = client.get(BASE + "records/" + entry_id)
    assert reply.status_code == 200
    return reply.json()["record"]


def feed(client, view, **kwargs):
    reply = client.get(BASE + "feed", params=dict(view=view, **kwargs))
    assert reply.status_code == 200
    return reply.json()


def respond(client, decision, source, disposition, key):
    target = get_record(client, decision)
    evidence = get_record(client, source)
    return dict(action="decision.respond", request_id=key, target_id=decision, record_token=target["record_token"],
                disposition=disposition, text=target["text"] if disposition == "keep" else "Move to 13:00.",
                rationale="The received bulletin changes the available window.",
                evidence=[dict(id=source, record_token=evidence["record_token"])])


@pytest.mark.parametrize(("disposition", "totals"), [("change", (1, 0)), ("keep", (0, 1))])
def test_owner_response_impact_and_restart(team, disposition, totals):
    """Only the owner can act, and each retried response leaves one attributed version and distinct impact count."""
    decision = create(team.noor)
    source = team.ctx.store.write_entry("observation", "Berth 4 closes at 08:00.", "alex")
    command = respond(team.noor, decision, source, disposition, "review")
    assert team.alex.post(BASE + "commands", json=command).status_code == 403
    ack = team.noor.post(BASE + "commands", json=command)
    assert ack.status_code == 200
    reopened = Team(team.ctx.root)
    assert reopened.noor.post(BASE + "commands", json=command).json() == ack.json()
    assert reopened.noor.post(BASE + "commands", json={**command, "rationale": "Another reason."}).status_code == 409
    result = feed(reopened.alex, "impact")
    row, = result["items"]
    assert (row["owner"], row["disposition"], row["before"], row["after"]) == (
        "noor", disposition, "Keep 09:00.", command["text"])
    assert (row["prior_version"], row["decision_version"], row["rationale"]) == (1, 2, command["rationale"])
    assert row["evidence"] == [{**command["evidence"][0], "needs_reassessment": False}]
    assert row == get_record(reopened.noor, decision)["latest_response"]
    assert result["counts"] == dict(zip(("changed", "kept"), totals))
    assert feed(reopened.noor, "impact")["items"] == []


def test_conflict_and_stale_evidence(team):
    """Reject a changed citation and a mismatched disposition, then accept one of two simultaneous owner writes."""
    decision = create(team.noor)
    source = team.ctx.store.write_entry("hypothesis", "Window may close.", "alex")
    old = respond(team.noor, decision, source, "keep", "old")
    team.ctx.store.update_entry_metadata(source, "statement", "Window will close.")
    assert team.noor.post(BASE + "commands", json=old).json()["error"]["code"] == "stale_evidence"
    keep = respond(team.noor, decision, source, "keep", "keep")
    assert team.noor.post(BASE + "commands", json={**keep, "disposition": "change"}).status_code == 422
    change = {**keep, "request_id": "change", "disposition": "change", "text": "Move to 13:00."}
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda cmd: team.noor.post(BASE + "commands", json=cmd), (keep, change)))
    assert sorted(result.status_code for result in results) == [200, 409]
    assert len(feed(team.alex, "impact")["items"]) == 1


def test_private_ancestry_and_later_revocation(team):
    """Withhold a restricted response while preserving the independently published decision and its original version."""
    decision = create(team.noor)
    private = team.ctx.store.write_entry("observation", "Private details", "noor", share_scope="private")
    derived = team.ctx.store.write_entry("finding", "Narrow material", "noor", [private], share_scope="private")
    command = respond(team.noor, decision, derived, "keep", "private")
    denied = team.noor.post(BASE + "commands", json=command)
    assert denied.status_code == 403 and denied.json()["error"]["code"] == "private_basis"
    assert team.alex.get(BASE + "records/" + derived).status_code == 404
    source = team.ctx.store.write_entry("observation", "Port notice.", "alex")
    initial = get_record(team.alex, decision)
    accepted = respond(team.noor, decision, source, "change", "visible")
    assert team.noor.post(BASE + "commands", json=accepted).status_code == 200
    team.ctx.store.update_entry_metadata(source, "revoked", True)
    assert team.noor.post(BASE + "commands", json=accepted).status_code == 404
    assert get_record(team.alex, decision) == initial
    assert feed(team.alex, "impact")["counts"] == {"changed": 0, "kept": 0}


def test_feed_identity_and_pagination(team):
    """Two pages list each of five owner responses once. Continuation and counts belong to the signed-in viewer and
    workspace, and a membership change takes effect at once."""
    source = team.ctx.store.write_entry("observation", "A shared schedule.", "alex")
    responses = []
    for index in range(5):
        decision = create(team.noor, "d" + str(index))
        cmd = respond(team.noor, decision, source, "keep", "r" + str(index))
        assert team.noor.post(BASE + "commands", json=cmd).status_code == 200
        saved = team.ctx.store.get_entry(decision).metadata["browser_history"][-1]
        responses.append((decision, saved["operation"]))
    first = feed(team.alex, "impact")
    cursor = first["coverage"]["next_cursor"]
    second = feed(team.alex, "impact", cursor=cursor)
    assert first["counts"] == second["counts"] == {"changed": 0, "kept": 5}
    listed = [(row["record_id"], row["id"]) for row in first["items"] + second["items"]]
    assert sorted(listed) == sorted(responses)
    assert team.noor.get(BASE + "feed", params={"view": "impact", "cursor": cursor}).status_code == 422
    assert team.alex.get(PREFIX + "/workspaces/west/feed").status_code == 404
    team.ctx.project_config.users.pop("alex")
    assert team.alex.get(BASE + "feed").status_code == 404


def test_following_reads_current_addressed_inbox_without_consumption(team):
    """An addressed row is visible only to its recipient until its evidence goes stale, and reads leave receipts intact."""
    store = team.ctx.store
    source = store.write_entry("observation", "Port notice.", "alex")
    thread = publish_thread(store, team.ctx.root, evidence_ids=[source], question="When can we load?", key="loading")
    version = store.read_entries(entry_type="thread")[0]
    item = InboxItem.create(workspace_id="east", recipient_user_id="noor", thread_id=thread.thread_id,
                            source_entry_id=version.entry_id, material_version=f"{thread.thread_id}:{version.metadata['material_version']}",
                            message="Review loading times.", reason="The closure overlaps the booking.",
                            target_advanced="loading", evidence_entry_ids=(source,), utility=1)
    inbox = InboxStore(team.ctx.root)
    inbox.enqueue(item)
    row, = feed(team.noor, "following")["items"]
    assert row["id"] == item.delivery_id and row["evidence"] == [
        dict(id=source, record_token=get_record(team.noor, source)["record_token"])]
    assert feed(team.alex, "following")["items"] == [] and not inbox.surfaced_delivery_ids("noor")
    store.flag_stale(source, "Bulletin superseded.", source)
    assert feed(team.noor, "following")["items"] == [] and len(inbox.prepared_items("noor")) == 1


def test_impact_excludes_results_requested_by_viewer(team):
    """A human who requested an agent analysis receives no author credit for an owner citing its result."""
    decision = create(team.noor)
    finding = team.ctx.store.write_entry("finding", "The agent estimated the delay.", "alex",
                                         metadata={"system_generated": True, "requested_by": "alex"})
    command = respond(team.noor, decision, finding, "keep", "review-agent-finding")
    assert team.noor.post(BASE + "commands", json=command).status_code == 200
    assert get_record(team.alex, finding)["authorship"]["producer"] == "agent"
    assert feed(team.alex, "impact")["counts"] == {"changed": 0, "kept": 0}

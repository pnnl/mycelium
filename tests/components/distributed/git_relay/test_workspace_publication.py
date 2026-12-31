"""Check that the workspace publisher applies current edition approval to the exact reachable Git bytes.

A locally prepared fictional review supplies the post-review input. Real local store
writes, the real eligibility reader and two bare Git feeds exercise the publication
boundary. Model interpretation and deployment credentials have separate checks.
"""
import json
from types import SimpleNamespace

import pytest

from opal.knowledge.browser_basis import canonical, sha256
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.relay_release import publish_workspace_changes
from opal.review_journal import SessionReviewJournal
from opal.session_integration import SessionManager
from opal.distributed.session_release_basis import review_capture
from opal.distributed.statement_release import bind_review_statement, statement_edition
from test_relay_exchange import Network

pytestmark = pytest.mark.gate

TEXT = "Pause this camera summary through Friday."


def recorded_decision(root, *, git_enabled=True, private=False):
    fields = dict(effective_text=TEXT, condition="Through Friday", decision_state="active",
                  rationale="The calibration is scheduled.", audience=["operator"])
    edition = statement_edition(SimpleNamespace(metadata=fields, source_user="author"))
    route = dict(site="a", workspace="ws-a", network="network", enabled=git_enabled)
    policy = dict(git_feed=route, approval_id="local-fictional", actors=["author"], statement_roles=["lead"],
                  inputs=[], model="fictional-review", statement_editions=[sha256(edition)])
    settings = SimpleNamespace(users={"author":{"role":"lead"}}, raw={"release_destinations":{"lab":policy}})
    store = KnowledgeStore(str(root / "knowledge_store.jsonl"), hub_id="a", browser_config=lambda:settings)
    ctx = SimpleNamespace(store=store, root=root, project_config=settings, workspace_id="ws-a")
    manager = SessionManager(store, {}, [], root / "sessions", settings)
    manager.start_session("author")
    manager.record_user_turn("author", TEXT)
    path, = (root / "sessions" / "author").glob("*.jsonl")
    journal = SessionReviewJournal(path)
    request = journal.next_interval(user_id="author", session_id=path.stem)
    payload = dict(model="fictional-review", system="review", messages=[dict(role="user",content=TEXT)])
    review_capture(journal, settings, store, "author", [], [], None, payload, injections=[],
                   expected_prompt=TEXT, expected_system="review")
    journal.append(dict(event="review_prepared", operation_id=request["operation_id"], parsed={}))
    md = dict(**fields, session_id=path.stem, session_review_operation=request["operation_id"])
    result = store.write_entry("decision", TEXT, "author", metadata=md, share_scope="private" if private else "workspace")
    bind_review_statement(journal, store, "author", result, source_excerpt=TEXT)
    journal.complete({})
    return ctx, result, edition


def test_worker_publication_matches_exact_decision(tmp_path):
    """A current approved local decision creates one page with its recorded fields, and a replay adds no commit."""
    network = Network(tmp_path.resolve())
    ctx, key, approved = recorded_decision(tmp_path)
    publish_workspace_changes(ctx, client=network.sender)
    confirmed = network.a.remote("rev-parse", "main")
    publish_workspace_changes(ctx, client=network.sender)
    assert network.a.remote("rev-parse", "main") == confirmed
    pinned = network.receiver.request("scan", {"site":"a"})
    row, = pinned["events"]
    address = row["event"]
    assert address["page"] == key and address["version"] == sha256(approved)
    actual = network.a.remote("show", f"{pinned['commit']}:pages/{key}@{sha256(approved)}.json")
    assert actual == approved
    assert json.loads(actual) == dict(
        type="decision", author="author", text=TEXT, condition="Through Friday", limitations="", method=None, result=None,
        decision=dict(state="active", audience=["operator"], rationale="The calibration is scheduled."),
        file_hashes=[], deps=[], links=[])


@pytest.mark.parametrize(("enabled", "private"), [(False,False),(True,True)])
def test_local_or_private_decision_stays_at_origin(tmp_path, enabled, private):
    """An on-machine approval and a private record each produce an empty reachable feed."""
    network = Network(tmp_path.resolve())
    ctx, _, _ = recorded_decision(tmp_path, git_enabled=enabled, private=private)
    publish_workspace_changes(ctx, client=network.sender)
    assert network.receiver.request("scan", {"site":"a"})["events"] == []


def test_recover_lost_push_then_withdraw_revoked_edition(tmp_path):
    """An acknowledgement lost after push is reconciled before the worker withdraws the exact revoked edition."""
    from opal.distributed.transport_ipc import TransportError

    network = Network(tmp_path.resolve())
    ctx, key, approved = recorded_decision(tmp_path)

    class LoseFirstPush:
        def request(self, operation, payload):
            response = network.sender.request(operation, payload)
            if payload.get("action") == "push":
                raise TransportError("lost_acknowledgment")
            return response

    publish_workspace_changes(ctx, client=LoseFirstPush())
    ctx.store.update_entry_metadata(key, "revoked", True)
    publish_workspace_changes(ctx, client=network.sender)
    publish_workspace_changes(ctx, client=network.sender)
    rows = network.receiver.request("scan", {"site":"a"})["events"]
    assert [(row["event"]["kind"],row["event"]["version"]) for row in rows] == [
        ("page",sha256(approved)), ("withdrawn",sha256(approved))]


def test_policy_change_between_preparation_and_push(tmp_path):
    """Revoking the destination's exact edition while it is prepared leaves the reachable feed empty."""
    network = Network(tmp_path.resolve())
    ctx, key, _ = recorded_decision(tmp_path)
    preparations = []

    class ChangePolicy:
        def request(self, operation, payload):
            response = network.sender.request(operation, payload)
            if payload.get("action") == "prepare":
                preparations.append(response["status"])
                ctx.project_config.raw["release_destinations"]["lab"]["statement_editions"] = []
            return response

    publish_workspace_changes(ctx, client=ChangePolicy())
    assert "prepared" in preparations
    assert network.receiver.request("scan", {"site":"a"})["events"] == []

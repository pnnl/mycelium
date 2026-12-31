"""Verify ordered scientific changes and authenticated retirement of exact local findings.

Real browser commands and store writers mutate isolated JSONL files. Tests compare
the resulting transitions with snapshots, restart across interrupted writes and
rebuild the disposable index. Cross-site publication is exercised separately.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from opal.optimization.browser_commands import apply_browser_command
from opal.optimization.browser_http import PREFIX, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.optimization.browser_reader import BrowserReader
from opal.knowledge.knowledge_store import KnowledgeStore

pytestmark = pytest.mark.gate


def workspace(path):
    users = {"author": {}, "member": {}, "reviewer": {"can_review_findings": True}}
    return SimpleNamespace(workspace_id="site", root=path, store=KnowledgeStore(str(path / "knowledge.jsonl")),
                           project_config=SimpleNamespace(users=users, project_objectives=[]))


def record(ctx, key, actor="author"):
    return BrowserReader(ctx, actor).record(key)["record"]


def replacement(ctx, key, actor="author", request="replace"):
    target = record(ctx, key, actor)
    return dict(action="finding.replace", confirmed=True, request_id=request, target_id=key,
                record_token=target["record_token"], target_version=target["effective_version"],
                text="Recalibrated value is 8.", reason="Recalibration", evidence=[])


def review(ctx, key):
    shown = record(ctx, key, "reviewer")
    return dict(action="finding.review", request_id="review-" + key, target_id=key,
                record_token=shown["record_token"], target_version=shown["effective_version"])


def system_finding(ctx, **extra):
    return ctx.store.write_entry("finding", "Initial estimate", "system", metadata={
        "producer": "investigator", "derived_from_user": "author", "pending_review": True, **extra})


def action_receipts(ctx):
    return [e["action"] for e in ctx.store.read_changes() if "action" in e]


@pytest.mark.parametrize(("owner", "actor", "authority"), [
    ("author", "author", "author"), ("system", "author", "beneficiary"), ("system", "reviewer", "reviewer"),
])
def test_exact_replacement(tmp_path, owner, actor, authority):
    """Retire the exact predecessor, keep authorship, and replay one finding with the requested text and one link with
    the requested reason."""
    ctx = workspace(tmp_path)
    key = system_finding(ctx) if owner == "system" else ctx.store.write_entry("finding", "Earlier result", owner)
    if actor == "reviewer":
        assert apply_browser_command(ctx, actor, review(ctx, key))[0] == 200
    command = replacement(ctx, key, actor)
    status, ack = apply_browser_command(ctx, actor, command)
    reopened = workspace(tmp_path)
    assert status == 200 and apply_browser_command(reopened, actor, command) == (status, ack)
    prior, new = reopened.store.get_entry(key), reopened.store.get_entry(ack["record_id"])
    edge, = [e for e in reopened.store.read_entries(entry_type="relationship") if e.metadata.get("predicate") == "refines"]
    intent = action_receipts(reopened)[-1]
    assert (new.content, edge.content) == (command["text"], command["reason"])
    assert record(reopened, new.entry_id, actor)["text"] == command["text"]
    assert prior.stale and prior.metadata["replaced_by"] == new.entry_id
    assert (new.entry_type, new.source_user, new.metadata["pending_review"]) == ("finding", owner, True)
    assert edge.derived_from == [new.entry_id, key] and edge.source_user == actor
    assert (intent["actor"], intent["authority"], intent["target_id"]) == (actor, authority, key)
    assert (intent["target_version"], intent["replacement_version"]) == (
        command["target_version"], record(reopened, new.entry_id, actor)["effective_version"])
    assert record(reopened, new.entry_id, actor)["authorship"]["producer"] == ("agent" if owner == "system" else "member")


def test_member_authority_controls(tmp_path):
    """Reject a peer, forged review metadata, a stale request and a reviewer of a different version."""
    ctx = workspace(tmp_path)
    human = ctx.store.write_entry("finding", "Human record", "author")
    first = system_finding(ctx)
    other = system_finding(ctx, reviewed_by="reviewer", pending_review=False)
    command = replacement(ctx, human)
    assert apply_browser_command(ctx, "member", command)[0] == 403
    assert apply_browser_command(ctx, "author", {**command, "confirmed": False})[0] == 422
    assert apply_browser_command(ctx, "member", review(ctx, first))[0] == 403
    assert apply_browser_command(ctx, "reviewer", review(ctx, first))[0] == 200
    approved = replacement(ctx, first, "reviewer")
    assert apply_browser_command(ctx, "reviewer", replacement(ctx, other, "reviewer"))[0] == 403
    ctx.store.update_entry_metadata(first, "method", {"parameters": {"offset": 3}})
    assert apply_browser_command(ctx, "reviewer", approved)[0] == 409
    assert apply_browser_command(ctx, "reviewer", replacement(ctx, first, "reviewer"))[0] == 403
    assert apply_browser_command(ctx, "member", replacement(ctx, first, "member"))[0] == 403
    assert [a["kind"] for a in action_receipts(ctx)] == ["finding.review"]


def test_role_revocation_and_remote_origin(tmp_path):
    """A revoked reviewer grant and a beneficiary named on an imported mirror confer no local ownership."""
    ctx = workspace(tmp_path)
    key = system_finding(ctx)
    assert apply_browser_command(ctx, "reviewer", review(ctx, key))[0] == 200
    cmd = replacement(ctx, key, "reviewer")
    ctx.project_config.users["reviewer"].clear()
    assert apply_browser_command(ctx, "reviewer", cmd)[0] == 403
    remote = ctx.store.write_entry("finding", "Imported result", "remote_import",
                                   metadata=dict(system_generated=True, requester="author", remote={"site": "other"}))
    assert apply_browser_command(ctx, "author", replacement(ctx, remote))[0] == 403


@pytest.mark.parametrize("relation", ["refines", "challenges"])
def test_ordinary_relationship_does_not_retire(tmp_path, relation):
    """A signed peer contribution qualifies the exact referenced finding and retains its original current state."""
    ctx = workspace(tmp_path)
    basis = ctx.store.write_entry("observation", "Calibration", "author")
    target = ctx.store.write_entry("finding", "Claim", "author", [basis])
    observed = record(ctx, target)
    cmd = dict(action="contribute", request_id="peer", target_id=target, record_token=observed["record_token"],
               text="Alternative", reason="Calibration", scope="workspace", relation=relation,
               evidence=[dict(id=basis, record_token=record(ctx, basis)["record_token"])])
    assert apply_browser_command(ctx, "member", cmd)[0] == 200
    event, = [e for e in ctx.store.read_changes() if e.get("relation")]
    assert event["relation"]["target_version"] == observed["effective_version"]
    assert event["relation"]["predicate"] == relation
    assert not ctx.store.get_entry(target).stale and not action_receipts(ctx)


def snapshot(store):
    rows = {}
    for line in store.store_path.read_bytes().splitlines():
        row = json.loads(line)
        row.pop("_local_changes", None)
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        rows[row["entry_id"]] = sha256(canonical).hexdigest()
    return rows


def test_independent_snapshots_and_rebuild(tmp_path):
    """Compare each committed before/after digest to file bytes and reconstruct the entire ordering from JSONL."""
    ctx = workspace(tmp_path)
    store = ctx.store
    key = store.write_entry("hypothesis", "Original", "author")
    changes = [
        (lambda: store.update_entry_metadata(key, "statement", "Revised"), "scientific", True),
        (lambda: store.update_entry_metadata(key, "pending_review", True), "review", False),
        (lambda: store.update_entry_metadata(key, "basis_changed", True), "qualification", False),
        (lambda: store.update_entry_source_user(key, "member"), "attribution", True),
        (lambda: store.flag_stale(key, "changed source", key), "staleness", False),
        (lambda: store.update_entry_metadata(key, "revoked", True), "eligibility", False),
        (lambda: store.update_entry_metadata(key, "last_seen", "now"), "metadata", False),
    ]
    for change, effect, version_changed in changes:
        before, cursor = snapshot(store), store.change_frontier()
        change()
        after = snapshot(store)
        event, = store.read_changes(cursor)
        assert (event["before_state"], event["after_state"]) == (before[key], after[key])
        assert event["effects"] == [effect]
        assert (event["previous_version"] != event["effective_version"]) == version_changed
    history = store.read_changes()
    store._index.path.unlink()
    reopened = workspace(tmp_path).store
    assert reopened.read_changes() == history and [e["sequence"] for e in history] == list(range(1, len(history) + 1))
    assert reopened.read_changes(after=2, limit=2) == history[2:4]
    assert "_local_changes" not in reopened.get_entry(key).to_dict()


def test_equal_time_concurrent_changes(tmp_path, monkeypatch):
    """Independent store handles sharing one clock tick allocate contiguous sequence numbers without losing updates."""
    from opal.knowledge import knowledge_store

    class StillClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 1, tzinfo=timezone.utc)

    monkeypatch.setattr(knowledge_store, "datetime", StillClock)
    stores = [workspace(tmp_path).store for _ in range(4)]

    def create(i):
        return stores[i % len(stores)].write_entry("observation", str(i), "author")

    with ThreadPoolExecutor(max_workers=4) as pool:
        keys = list(pool.map(create, range(16)))
    events = stores[0].read_changes()
    assert {e["entry_id"] for e in events} == set(keys)
    assert [e["sequence"] for e in events] == list(range(1, 17))
    assert len({e.timestamp for e in stores[0].read_entries()}) == 1


def test_partial_pending_append_recovers_once(tmp_path, monkeypatch):
    """Interrupt a normal scientific append after a partial row and recover the original row and sequence once."""
    from opal.knowledge import knowledge_store

    store = workspace(tmp_path).store
    store.write_entry("finding", "Prior", "author")
    prepare = knowledge_store.prepare_append

    def interrupt(source, payload):
        prepare(source, payload)
        with source.open("ab") as stream:
            stream.write(payload[:47])
        raise OSError("interrupted")

    monkeypatch.setattr(knowledge_store, "prepare_append", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        store.write_entry("finding", "Interrupted", "author")
    reopened = workspace(tmp_path).store
    assert reopened.change_frontier() == 1
    assert [e["sequence"] for e in reopened.read_changes(after=1)] == [2]
    reopened.recover_pending_append()
    assert [row.content for row in reopened.read_entries()] == ["Prior", "Interrupted"]
    assert [e["sequence"] for e in reopened.read_changes()] == [1, 2]


@pytest.mark.parametrize("cut", ["before_rename", "after_rename"])
def test_replacement_crash_boundary(tmp_path, monkeypatch, cut):
    """Before the atomic rename the old finding remains current, and after it the complete replacement survives."""
    from opal.optimization import browser_command_publication

    ctx = workspace(tmp_path)
    key = ctx.store.write_entry("finding", "Before", "author")
    command = replacement(ctx, key)
    original = browser_command_publication.os.replace

    def interrupt(source, dest):
        if Path(dest) == ctx.store.store_path and Path(source).parent != Path(dest).parent:
            if cut == "after_rename":
                original(source, dest)
            raise OSError(cut)
        return original(source, dest)

    with monkeypatch.context() as fault:
        fault.setattr(browser_command_publication.os, "replace", interrupt)
        with pytest.raises(OSError, match=cut):
            apply_browser_command(ctx, "author", command)
    reopened = workspace(tmp_path)
    assert reopened.store.get_entry(key).stale == (cut == "after_rename")
    assert len(action_receipts(reopened)) == int(cut == "after_rename")
    outcome = apply_browser_command(reopened, "author", command)
    assert outcome[0] == 200 and apply_browser_command(reopened, "author", command) == outcome
    assert len(action_receipts(reopened)) == 1 and len(reopened.store.read_entries(entry_type="finding")) == 2


def test_authenticated_http_replacement(tmp_path):
    """Only the signed-in owner's request from the application's own origin replaces the finding. A missing session, an
    actor named in the payload, another origin and a peer are each refused, leaving the finding as it was and adding
    no record except a log of the refusal."""
    ctx = workspace(tmp_path)
    key = ctx.store.write_entry("finding", "Earlier", "author")
    earlier = ctx.store.get_entry(key).to_dict()
    origin = "http://127.0.0.1:8791"
    sessions = LocalSessions(tmp_path / "auth", origin)
    catalog = SimpleNamespace(member=lambda ws, user: ws == "site" and user in ctx.project_config.users,
                              context=lambda ws: ctx)
    app = create_browser_app(sessions, catalog)
    url = PREFIX + "/workspaces/site/commands"
    cmd = replacement(ctx, key)
    with TestClient(app, base_url=origin, headers={"Origin": origin}) as client:
        assert client.post(url, json=cmd).status_code == 401
        for actor, expected in [("member", 403), ("author", 200)]:
            grant = sessions.issue(Principal(actor, "site"))
            client.post(PREFIX + "/session/exchange", data={"grant": grant}, follow_redirects=False)
            assert client.post(url, json={**cmd, "actor": "author"}).status_code == 422
            assert client.post(url, json=cmd, headers={"Origin": "http://127.0.0.1:8792"}).status_code == 403
            kept = [entry for entry in ctx.store.read_entries() if entry.metadata.get("outcome") != "rejected"]
            assert [entry.to_dict() for entry in kept] == [earlier] and action_receipts(ctx) == []
            assert client.post(url, json=cmd).status_code == expected
    assert [entry.content for entry in ctx.store.read_entries(entry_type="finding")] == ["Earlier", cmd["text"]]
    assert [action["actor"] for action in action_receipts(ctx)] == ["author"]


def test_worker_maintenance_and_old_records(tmp_path):
    """Direct quarantine of a pre-journal task records its lifecycle and staleness without inventing earlier history."""
    from opal.background_worker import BackgroundWorker

    ctx = workspace(tmp_path)
    task = dict(entry_type="background_task", content="{}", source_user="system", entry_id="legacy",
                timestamp="2025-01-01T00:00:00Z", metadata={"pollination_status": "executing"})
    ctx.store.store_path.write_text(json.dumps(task) + "\n")
    assert ctx.store.read_changes() == []
    clock = SimpleNamespace(_now_iso=lambda: "2026-01-01T00:00:00Z")
    BackgroundWorker._quarantine_unsupported_pollination_task(clock, ctx.store, ctx.store.get_entry("legacy"))
    quarantine, retirement = ctx.store.read_changes()
    assert quarantine["status"]["pollination_status"] == "quarantined" and quarantine["effects"] == ["lifecycle"]
    assert retirement["effects"] == ["staleness"] and retirement["stale"]
    assert quarantine["after_state"] == retirement["before_state"]


def test_decision_and_nonsemantic_edge_changes(tmp_path):
    """Decision revision and resolution identify the old version, while reviewing a link changes only that link and
    leaves its target exactly as it was."""
    ctx = workspace(tmp_path)
    make = dict(action="decision.create", request_id="initial", text="Use A", scope="workspace",
                audience="workspace", condition="Above threshold", rationale="Calibration")
    _, ack = apply_browser_command(ctx, "author", make)
    key = ack["record_id"]
    revise = dict(make, action="decision.revise", request_id="reverse", text="Use B", target_id=key,
                  record_token=ack["record_token"])
    _, new = apply_browser_command(ctx, "author", revise)
    close = dict(action="decision.resolve", request_id="complete", target_id=key,
                 record_token=new["record_token"], rationale="Calibration finished")
    assert apply_browser_command(ctx, "author", close)[0] == 200
    changes = [e for e in ctx.store.read_changes() if e["entry_id"] == key]
    assert [(e["action"]["kind"], e["decision_state"]) for e in changes[1:]] == [
        ("decision.revise", "active"), ("decision.resolve", "resolved")]
    assert [e["action"]["target_version"] for e in changes[1:]] == [e["effective_version"] for e in changes[:2]]
    basis = ctx.store.write_entry("observation", "Source", "member")
    rel = ctx.store.write_entry("relationship", "Source supports decision", "member", [basis, key],
                               metadata=dict(predicate="supports", source_id=basis, target_id=key))
    target = ctx.store.get_entry(key).to_dict()
    cursor = ctx.store.change_frontier()
    ctx.store.update_entry_metadata(rel, "pending_review", False)
    assert [(e["entry_id"], e["effects"]) for e in ctx.store.read_changes(cursor)] == [(rel, ["review"])]
    assert ctx.store.get_entry(key).to_dict() == target


def test_competing_replacements(tmp_path):
    """Only one of two fresh requests to retire the same displayed version can commit."""
    first = workspace(tmp_path)
    key = first.store.write_entry("finding", "Initial", "author")
    contexts = [first, workspace(tmp_path)]
    commands = [replacement(ctx, key, request="replace-" + str(i)) for i, ctx in enumerate(contexts)]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda i: apply_browser_command(contexts[i], "author", commands[i]), range(2)))
    assert sorted(s for s, _ in results) == [200, 409]
    assert len(action_receipts(first)) == 1


@pytest.mark.parametrize("committed", [False, True])
def test_process_death_during_replacement(tmp_path, committed):
    """A new writer recovers one replacement after the previous owning process dies on either side of its commit."""
    import os
    import subprocess
    import sys

    program = """
import json, os, sys
from pathlib import Path
from test_authoritative_changes import workspace, replacement, apply_browser_command
from opal.optimization import browser_command_publication
root = Path(sys.argv[1])
ctx = workspace(root)
key = ctx.store.write_entry('finding', 'Initial', 'author')
payload = replacement(ctx, key)
(root / 'request.json').write_text(json.dumps(payload))
rename = os.replace
def cut(src, dst):
    if Path(dst) == ctx.store.store_path and Path(src).parent != Path(dst).parent:
        if sys.argv[2] == 'True':
            rename(src, dst)
        os._exit(23)
    return rename(src, dst)
browser_command_publication.os.replace = cut
apply_browser_command(ctx, 'author', payload)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), *sys.path]))
    result = subprocess.run([sys.executable, "-c", program, str(tmp_path), str(committed)], env=env, timeout=30)
    ctx = workspace(tmp_path)
    command = json.loads((tmp_path / "request.json").read_text())
    assert result.returncode == 23 and ctx.store.get_entry(command["target_id"]).stale == committed
    assert apply_browser_command(ctx, "author", command)[0] == 200 and len(action_receipts(ctx)) == 1


@pytest.mark.parametrize("writer", ["browser", "review_entry"])
def test_exact_review_survives_peer_acknowledgment(tmp_path, writer):
    """A peer can acknowledge the result and a designated reviewer can still clear its exact science once."""
    from opal.tool_executors import build_tool_executors

    ctx = workspace(tmp_path)
    key = system_finding(ctx)
    tools = build_tool_executors(ctx.store, data_dir=str(tmp_path), schema_dir=str(tmp_path),
                                 project_config=ctx.project_config)
    acknowledge = tools["review_entry"]
    assert json.loads(acknowledge(entry_id=key, user_id="member", note="Reviewed locally."))["status"] == "reviewed"
    original = dict(ctx.store.get_entry(key).metadata)
    assert ctx.store.get_entry(key).metadata["pending_review"] is False
    assert ctx.store.read_changes()[-1]["review"] == "unreviewed"
    assert ctx.store.current_finding_review(key) is None
    assert "finding.review" in record(ctx, key, "reviewer")["permissions"]
    if writer == "review_entry":
        assert json.loads(acknowledge(entry_id=key, user_id="reviewer"))["status"] == "no-op"
        assert ctx.store.current_finding_review(key) is None
    assert apply_browser_command(ctx, "reviewer", review(ctx, key))[0] == 200
    assert ctx.store.get_entry(key).metadata == original
    cleared = ctx.store.current_finding_review(key)
    assert (cleared["actor"], cleared["version"]) == ("reviewer", record(ctx, key)["effective_version"])
    assert cleared["at"] >= original["reviewed_at"]
    finding_changes = [change for change in ctx.store.read_changes() if change["entry_id"] == key]
    assert finding_changes[-1]["review"] == "approved"
    assert json.loads(acknowledge(entry_id=key, user_id="reviewer"))["status"] == "no-op"


def test_normal_review_writer_binds_exact_version(tmp_path):
    """The existing review tool binds a configured reviewer to the exact version they really cleared."""
    from opal.tool_executors import build_tool_executors

    ctx = workspace(tmp_path)
    key = system_finding(ctx)
    tools = build_tool_executors(ctx.store, data_dir=str(tmp_path), schema_dir=str(tmp_path),
                                 project_config=ctx.project_config)
    result = json.loads(tools["review_entry"](entry_id=key, user_id="reviewer"))
    request = replacement(ctx, key, "reviewer")
    assert result["status"] == "reviewed" and ctx.store.current_finding_review(key)["version"] == request["target_version"]
    assert apply_browser_command(ctx, "reviewer", request)[0] == 200


@pytest.mark.parametrize("scope", ["org", "federation", "public"])
def test_replacement_contains_all_new_evidence_at_existing_scope(tmp_path, scope):
    """Keep the existing scope and reject narrower evidence even when a broader record cites it indirectly."""
    ctx = workspace(tmp_path)
    prior = ctx.store.write_entry("finding", "Initial result", "author", share_scope=scope)
    restricted = ctx.store.write_entry("observation", "Team calibration", "author")
    exposed = ctx.store.write_entry("observation", "Calibration summary", "author", [restricted], share_scope=scope)
    command = replacement(ctx, prior)
    wider = {**command, "evidence": [{"id": exposed, "record_token": record(ctx, exposed)["record_token"]}]}
    assert apply_browser_command(ctx, "author", wider)[0] == 403
    status, ack = apply_browser_command(ctx, "author", command)
    assert status == 200 and ctx.store.get_entry(ack["record_id"]).share_scope == scope


def test_direct_method_change_renews_review_and_edit_token(tmp_path):
    """A direct method edit invalidates the reviewed version while an operational metadata change preserves it."""
    ctx = workspace(tmp_path)
    key = system_finding(ctx)
    assert apply_browser_command(ctx, "reviewer", review(ctx, key))[0] == 200
    approved = record(ctx, key, "reviewer")
    ctx.store.update_entry_metadata(key, "last_seen", "today")
    assert record(ctx, key, "reviewer")["record_token"] == approved["record_token"]
    ctx.store.update_entry_metadata(key, "method", {"offset": 8})
    updated = record(ctx, key, "reviewer")
    assert updated["pending_review"] and updated["record_token"] != approved["record_token"]
    assert "reviewed_by" not in ctx.store.get_entry(key).metadata
    assert apply_browser_command(ctx, "reviewer", {**review(ctx, key), "request_id": "renewed"})[0] == 200

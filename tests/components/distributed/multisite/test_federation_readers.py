"""Verify live audience checks on transport, cached work, and retained session inputs.

Exercise actual browser, MCP, Signal, Pollinate and session entry points with a
local Knowledge Store and changed grants. The tests observe selection and replay
before provider dispatch and do not evaluate scientific model output.
"""

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import time
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest
from starlette.requests import Request
from starlette.testclient import TestClient

from opal.optimization.browser_http import PREFIX, create_browser_app
from opal.optimization.browser_http_auth import LocalSessions, Principal
from opal.distributed.federation_access import bind_route, replace_grants
from opal.intent_review import IntentReviewResult
from opal.knowledge.planning import source_pins
from opal.networking.germinate_planner import build_snapshot, propose
from opal.networking.planning_wake import Wake
from opal.networking.session_direction import direction
from opal.networking.inbox import InboxItem, InboxStore
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate import run_pollinate_impl
from opal.networking.pollinate_batch import ThreadState
from opal.networking.pollinate_batch_runtime import dispatch_batch_task
from opal.project_config import ProjectConfig
from opal.session_integration import SessionManager
from opal.tool_executors import get_context_evidence
from opal.web_companion import make_file_explorer_token
from tests.components.networking.germination.test_planning_effects import _queue as queued_jobs, _requests as propose_job
from tests.components.networking.germination.test_planning_journal import site

pytestmark = pytest.mark.gate
EDITION = ["enterprise", "instruments", "east", "comparison", "f" * 64]
SECRET = "Indigo-only calibration series"
ORIGIN = "http://127.0.0.1:8791"


def workspace(root):
    store = KnowledgeStore(str(root / "knowledge_store.jsonl"))
    mirror = store.write_entry("finding", SECRET, "remote_import", metadata={"federation_edition": EDITION})
    bind_route(root, EDITION, "restricted")
    replace_grants(root, "enterprise", "reviewed", {"restricted": ["analyst"]}, observed_at=time.time() - 1)
    return SimpleNamespace(workspace_id="east", root=root, store=store,
                           project_config=SimpleNamespace(project_objectives=())), mirror


def publish_thread(store, key, title, evidence):
    state = ThreadState(thread_id=key, title=title, synthesis=title, open_question=title,
                        material_evidence_ids=(evidence,), objective_ids=(), version=key,
                        updated_at=datetime.now(timezone.utc).isoformat())
    from dataclasses import asdict
    metadata = dict(thread_state=asdict(state), thread_id=key, material_version=key,
                    priority=1.0, operation="material_update", change_type="new_thread")
    row = dict(output_id="thread", entry_type="thread", content=title, metadata=metadata, derived_from=[evidence])
    return store.publish("thread-version:" + key, [row], source_user="analyst")[0]


def single_workspace_registry(ctx, distros):
    """Stand in for the server's workspace registry on entry points that cannot verify the caller.

    It provides only the three operations those entry points read. Lookup and configuration
    reload answer for the fixture workspace alone, so a request naming any other id fails here
    instead of reaching this context. The reloaded configuration is a real ProjectConfig read from
    a project.yaml that declares no `llm` credential, so the MCP tool lane's unpatched credential
    scope binds the server's shared credential, as it does for every workspace without a
    declaration. The lane asks `get_cached` only for an active session to attribute its timing
    record to, and answering that no context is cached reports that there is none.
    """
    folder = distros / ctx.workspace_id
    folder.mkdir(parents=True)
    (folder / "project.yaml").write_text(f"project:\n  name: {ctx.workspace_id}\n")
    contexts = {ctx.workspace_id: ctx}
    return SimpleNamespace(
        get=lambda workspace_id: contexts[workspace_id],
        get_cached=lambda workspace_id: None,
        reload_project_config=lambda workspace_id: ProjectConfig(str(distros / workspace_id)),
    )


def test_general_mcp_and_companion_file_tokens_cannot_claim_a_member(tmp_path, monkeypatch):
    """An unverified caller naming a real member is refused at an MCP tool call, at session entry and at a file listing.

    General MCP and companion requests cannot prove who is calling, so the server withholds a
    whole workspace from them while it holds a received edition without a public route. Here that
    edition is granted to the member `analyst` alone; the test first reads it as that member, so
    the refusals are not an empty store or a missing grant. Three requests then make the same
    claim to be that member: the MCP `get_context` tool call, sent through the real tool lane and
    its workspace credential scope, the `session_start` binding, and a file-list request carrying
    an explorer token signed with the server's secret for the claim. The test passes when each is
    turned away with the transport's own refusal text: as the PermissionError that FastMCP wraps
    in its ToolError, as the PermissionError raised at session entry, and as the companion's
    status 400 JSON error. FastMCP and the companion report a broken registry stand-in through the
    same ToolError and status 400, so only that exact refusal counts. None of the three may
    surface the edition's text.
    """
    import server
    from mcp.server.fastmcp.exceptions import ToolError
    ctx, mirror = workspace(tmp_path)
    monkeypatch.setattr(server, "workspaces", single_workspace_registry(ctx, tmp_path / "distros"))
    claim = {"workspace_id": "east", "user_id": "analyst"}
    refusal = "Workspace unavailable on this transport"
    assert ctx.store.get_visible_entry(mirror, claim["user_id"]).content == SECRET

    with pytest.raises(ToolError) as tool_call:
        asyncio.run(server.mcp.call_tool("get_context", {**claim, "context_id": "ctx:" + mirror}))
    tool_refusal = tool_call.value.__cause__
    assert isinstance(tool_refusal, PermissionError) and str(tool_refusal) == refusal
    assert str(tool_call.value).endswith(refusal)

    with pytest.raises(PermissionError) as session_entry:
        server.session_start(**claim)
    assert str(session_entry.value) == refusal

    token = make_file_explorer_token(secret=server.UPLOAD_TOKEN_SECRET, **claim)
    request = Request({"type": "http", "query_string": ("t=" + token).encode(), "headers": []})
    file_list = asyncio.run(server.files_list_route(request))
    assert file_list.status_code == 400
    assert json.loads(file_list.body) == {"status": "error", "error": refusal}

    for surfaced in (str(tool_call.value), str(tool_refusal), str(session_entry.value), file_list.body.decode()):
        assert SECRET not in surfaced


def test_authenticated_browser_rechecks_each_request(tmp_path):
    """The same authenticated cookie reads the mirror before revocation and receives a normal missing response afterward."""
    ctx, mirror = workspace(tmp_path)
    catalog = SimpleNamespace(context=lambda _: ctx, member=lambda ws, user: ws == "east" and user == "analyst")
    sessions = LocalSessions(tmp_path / "credentials", ORIGIN)
    with TestClient(create_browser_app(sessions, catalog), base_url=ORIGIN) as client:
        path = f"{PREFIX}/workspaces/east/records/{mirror}"
        token = sessions.issue(Principal("analyst", "east"))
        client.post(PREFIX + "/session/exchange", data={"grant": token}, headers={"Origin": ORIGIN})
        assert SECRET in client.get(path).text
        replace_grants(tmp_path, "enterprise", "reviewed", {}, observed_at=time.time())
        denied = client.get(path)
        missing = client.get(f"{PREFIX}/workspaces/east/records/missing")
        assert denied.status_code == 404 and denied.json() == missing.json()


def shared_planner_prompt(ctx, *keys):
    """Capture the shared planner request at the completion boundary without making a provider call."""
    wake = Wake("batch", "batch", source_pins(ctx.store, keys), (), {"new_entry_ids": list(keys)})
    snapshot = build_snapshot(ctx, ctx.project_config, [wake], datetime.now(timezone.utc).isoformat())
    calls = []

    def complete(prompt, schema, stage):
        calls.append(prompt)
        return dict(questions=[], tasks=[], queue=[])

    propose(snapshot, complete)
    prompt, = calls
    return prompt


def test_direction_and_shared_worker_filter_before_synthesis(tmp_path):
    """A named viewer sees a restricted thread while a shared operator still selects an independent finding and thread."""
    ctx, mirror = workspace(tmp_path)
    local = ctx.store.write_entry("finding", "Nightly balance check", "analyst")
    night = publish_thread(ctx.store, "night", "Check nightly balance", local)
    publish_thread(ctx.store, "indigo", SECRET, mirror)
    ctx.store.write_entry("dataset", SECRET, "analyst", [mirror])
    kwargs = dict(objectives=[], referenced_entry_ids=[])
    assert SECRET in str(direction(ctx.store, user_id="analyst", **kwargs))
    assert SECRET not in str(direction(ctx.store, user_id="another", **kwargs))
    prompt = shared_planner_prompt(ctx, night)
    assert SECRET not in prompt and mirror not in prompt and "nightly balance" in prompt
    result = run_pollinate_impl(ctx.store, tmp_path, triggered_by="analyst")
    task = json.loads(ctx.store.get_entry(result["task_entry_id"]).content)
    assert local in str(task) and mirror not in str(task)


def test_frozen_batch_and_unattributed_cache_do_not_replay(tmp_path):
    """A frozen restricted candidate and an old result lacking authoring history each stop before synthesis."""
    from hashlib import sha256
    ctx, mirror = workspace(tmp_path)
    local = ctx.store.write_entry("finding", "Local reading", "analyst")
    call = Mock(side_effect=AssertionError("No provider call expected"))
    args = dict(store=ctx.store, workspace_root=tmp_path, workspace_id="east",
                project_description="", objectives=[], scan_cursor=None, complete=call)
    with pytest.raises(ValueError, match="unavailable"):
        dispatch_batch_task(candidate_ids=[mirror], **args)
    op = "pollinate-prepared:" + sha256(json.dumps([local]).encode()).hexdigest()
    ctx.store.publish(op, [dict(output_id="result", entry_type="relationship", content=SECRET)], source_user="system")
    with pytest.raises(PermissionError, match="verified shared inputs"):
        dispatch_batch_task(candidate_ids=[local], **args)
    call.assert_not_called()


def test_inbox_rechecks_uncited_authoring_input(tmp_path):
    """Revocation suppresses old prepared text even when its visible source and cited evidence are both local."""
    ctx, mirror = workspace(tmp_path)
    local = ctx.store.write_entry("finding", "Open observation", "analyst")
    thread = publish_thread(ctx.store, "night", "Open thread", local)
    authoring = ctx.store.write_entry("relationship", "Source for message", "analyst",
                                     metadata=dict(federation_reader_version=1, federation_input_ids=[mirror]))
    inbox = InboxStore(tmp_path)
    inbox.enqueue(InboxItem.create(workspace_id="east", recipient_user_id="analyst", thread_id="night",
                                   source_entry_id=thread, material_version="night", message=SECRET,
                                   authoring_id=authoring, reason="new", target_advanced="",
                                   evidence_entry_ids=(local,), utility=1.0))
    manager = SessionManager(ctx.store, {}, [], tmp_path / "sessions", workspace_id="east")
    from opal.networking.signal_stage import current_inbox_item
    assert current_inbox_item(ctx.store, inbox, "analyst").message == SECRET
    replace_grants(tmp_path, "enterprise", "reviewed", {}, observed_at=time.time())
    assert SECRET not in manager.start_session("analyst")
    assert len(inbox.unread("analyst", limit=None)) == 1


def record_mirror_read(manager, ctx, mirror):
    """Open the analyst's session, log the tool result that disclosed the mirror and return that result."""
    manager.start_session("analyst")
    manager.record_user_turn("analyst", "Read the calibration")
    result = json.dumps(ctx.store.get_entry(mirror).to_dict())
    manager.log_tool_call("analyst", "get_finding", {"entry_id": mirror}, result, 1)
    return result


def test_shared_review_follows_the_current_public_audience_of_a_recorded_read(tmp_path, monkeypatch):
    """Two identical sessions each record one attributed read. The first closes while the record is public and is reviewed
    once. The second closes after the public route is removed and is withheld, although its own member still reads the record."""
    from opal.distributed.federation_access import remove_route
    ctx, mirror = workspace(tmp_path)
    replace_grants(tmp_path, "enterprise", "catalog", {"public": None}, observed_at=time.time())
    bind_route(tmp_path, EDITION, "public")
    review = Mock(return_value=IntentReviewResult())
    monkeypatch.setattr("opal.session_integration.review_user_intent", review)

    def close(manager):
        manager.end_session("analyst")
        manager.wait_for_reviews(raise_errors=True)

    public = SessionManager(ctx.store, {}, [], tmp_path / "sessions", workspace_id="east")
    record_mirror_read(public, ctx, mirror)
    close(public)
    assert review.call_count == 1

    restricted = SessionManager(ctx.store, {}, [], tmp_path / "sessions", workspace_id="east")
    record_mirror_read(restricted, ctx, mirror)
    remove_route(tmp_path, EDITION, "public")
    assert ctx.store.get_visible_entry(mirror, "analyst").content == SECRET
    close(restricted)
    assert review.call_count == 1


def test_expired_session_replay_holds_opaque_turns_and_keeps_audit(tmp_path, monkeypatch):
    """Session close withholds revoked historical text before intent review and the local owner can inspect its raw audit."""
    ctx, mirror = workspace(tmp_path)
    manager = SessionManager(ctx.store, {}, [], tmp_path / "sessions", workspace_id="east")
    manager.start_session("analyst")
    manager.record_user_turn("analyst", "Review my earlier result")
    manager.record_assistant_turn("analyst", SECRET)
    session = manager.active_session_id("analyst")
    log_path = tmp_path / "sessions" / "analyst" / (session + ".jsonl")
    replace_grants(tmp_path, "enterprise", "reviewed", {}, observed_at=time.time())
    review = Mock(side_effect=AssertionError("Withheld work must not call intent review"))
    monkeypatch.setattr("opal.session_integration.review_user_intent", review)
    manager.end_session("analyst")
    manager.wait_for_reviews(raise_errors=True)
    review.assert_not_called()
    assert os.stat(log_path).st_mode & 0o077 == 0
    parse = runpy.run_path(str(Path(__file__).resolve().parents[4] / "scripts" / "session_view"))["parse_session"]
    with pytest.raises(PermissionError, match="operator audit"):
        parse(log_path)
    assert SECRET in str(parse(log_path, operator_audit=True).turns)


def test_member_session_http_rechecks_original_tool_result(tmp_path):
    """A named member can reopen a verified historical result and its later echo in order until revocation hides both."""
    ctx, mirror = workspace(tmp_path)
    manager = SessionManager(ctx.store, {}, [], tmp_path / "sessions", workspace_id="east")
    result = record_mirror_read(manager, ctx, mirror)
    session = manager.active_session_id("analyst")
    manager.record_user_turn("analyst", "Continue with " + SECRET)
    opening = dict(role="user", content="Read the calibration")
    sessions = LocalSessions(tmp_path / "credentials", ORIGIN)
    catalog = SimpleNamespace(context=lambda _: ctx, member=lambda ws, user: ws == "east" and user == "analyst")
    with TestClient(create_browser_app(sessions, catalog), base_url=ORIGIN) as client:
        path = f"{PREFIX}/workspaces/east/sessions/{session}"
        assert client.get(path).status_code == 401
        token = sessions.issue(Principal("analyst", "east"))
        client.post(PREFIX + "/session/exchange", data={"grant": token}, headers={"Origin": ORIGIN})
        complete = [opening, dict(role="tool", content=result), dict(role="user", content="Continue with " + SECRET)]
        assert client.get(path).json() == dict(session_id=session, messages=complete, history_withheld=False)
        replace_grants(tmp_path, "enterprise", "reviewed", {}, observed_at=time.time())
        assert client.get(path).json() == dict(session_id=session, messages=[opening], history_withheld=True)


def test_worker_rechecks_cached_input_at_provider_dispatch(tmp_path):
    """A withdrawn edition already in model history stops the next SDK request before the provider is contacted."""
    from opal.core_utils import _create_message
    from opal.distributed.federation_access import remove_route
    from opal.distributed.federation_readers import shared_work
    ctx, mirror = workspace(tmp_path)
    replace_grants(tmp_path, "enterprise", "catalog", {"public": None}, observed_at=time.time())
    bind_route(tmp_path, EDITION, "public")
    provider = Mock()

    @shared_work
    def followup():
        prior = ctx.store.get_visible_entry(mirror, "analyst")
        assert prior is not None
        remove_route(tmp_path, EDITION, "public")
        _create_message(provider, messages=[dict(role="user", content=prior.content)])

    with pytest.raises(PermissionError, match="authority unavailable"):
        followup()
    assert not provider.mock_calls


def test_signal_task_inherits_the_uncited_journal_input(tmp_path):
    """A retired job stays off the queue and loses visibility when an uncited journal input is withdrawn."""
    from opal.distributed.federation_access import remove_route
    ctx, mirror = workspace(tmp_path)
    replace_grants(tmp_path, "enterprise", "catalog", {"public": None}, observed_at=time.time())
    bind_route(tmp_path, EDITION, "public")
    authoring, = ctx.store.publish("germinate-decision:run", [dict(output_id="decision", entry_type="decision",
        content="Check the paired instrument.", metadata=dict(federation_reader_version=1, federation_input_ids=[mirror]))],
        source_user="system")
    scope = dict(description="Check the instrument.", consumer="analyst", required_data=[], source="inferred")
    archived = dict(output_id="task", entry_type="background_task",
                    content=json.dumps(dict(pending_investigation=True, scope=scope)),
                    metadata=dict(origin="germinate", thread_id="method-thread", federation_reader_version=1,
                                  federation_input_ids=[authoring]))
    key, = ctx.store.publish("germinate-step:" + authoring, [archived], source_user="system")

    assert ctx.store.get_visible_entry(key, "other") is not None
    assert not ctx.store.read_work_queue("investigation", ("pending",))
    remove_route(tmp_path, EDITION, "public")
    assert ctx.store.get_visible_entry(authoring, "other") is None
    assert ctx.store.get_visible_entry(key, "other") is None
    assert not ctx.store.read_work_queue("investigation", ("pending",))


def test_queued_planning_job_inherits_a_note_its_planner_saw_without_citing(site, monkeypatch):
    """The worker queues a job after its planner was shown a member's note based on a public imported record. The job
    names neither, and every team member loses it when the imported record's public route is removed."""
    from opal.distributed.federation_access import remove_route
    replace_grants(site.root, "enterprise", "catalog", {"public": None}, observed_at=time.time())
    mirror = site.store.write_entry("finding", SECRET, "remote_import", metadata={"federation_edition": EDITION})
    bind_route(site.root, EDITION, "public")
    note = site.store.write_entry("observation", "The series suggests a drift.", "lee", derived_from=[mirror],
                                  metadata=dict(tag="note", capture="explicit"))
    propose_job(site, monkeypatch)
    site.drain()

    job, = queued_jobs(site)
    assert note not in str(job.to_dict()) and mirror not in str(job.to_dict())
    assert all(site.store.get_visible_entry(job.entry_id, user) is not None for user in ("lee", "pat"))
    remove_route(site.root, EDITION, "public")
    assert all(site.store.get_visible_entry(job.entry_id, user) is None for user in ("lee", "pat"))


def test_notebook_attached_after_last_uncited_read_inherits_its_audience(tmp_path, monkeypatch):
    """A saved report and attached notebook both become unavailable after a later tool input is withdrawn. The notebook
    request, which returned that input before, then gets the same answer as a record that never existed."""
    from opal.agentic_analysis.background_investigator import BackgroundInvestigator, TaskScope
    from opal.distributed.federation_access import remove_route
    ctx, mirror = workspace(tmp_path)
    replace_grants(tmp_path, "enterprise", "catalog", {"public": None}, observed_at=time.time())
    bind_route(tmp_path, EDITION, "public")
    legacy = ctx.store.write_entry("finding", "Historical uncaptured report.", "analyst",
        metadata=dict(producer="investigator", validation_status="generated", notebook_path="notebooks/old.ipynb"))
    assert ctx.store.get_visible_entry(legacy, "other") is None
    def completed_tool_sequence(**call):
        report = ctx.store.write_entry("finding", "Observed a reading.", "analyst")
        call["messages"].append(dict(role="assistant", tool_calls=[
            dict(name="store_write", arguments={}, result=json.dumps(dict(entry_id=report))),
            dict(name="get_finding", arguments={}, result=ctx.store.get_visible_entry(mirror, "analyst").content)]))
        return "Recorded."
    monkeypatch.setattr("opal.agentic_analysis.background_investigator.agent_loop", completed_tool_sequence)
    runner = BackgroundInvestigator({}, [], ctx.store, context_mode="none")
    scope = TaskScope(description="Record a reading", benefit="", required_data=[], consumer="analyst",
                      estimated_cost="light", source="explicit")
    key = runner.investigate(scope)
    report = ctx.store.get_visible_entry(key, "other")
    assert mirror in report.metadata["federation_input_ids"] and (tmp_path / report.metadata["notebook_path"]).is_file()
    assert SECRET in get_context_evidence(ctx.store, "other", "ctx:" + key, "all")
    remove_route(tmp_path, EDITION, "public")
    assert ctx.store.get_visible_entry(key, "other") is None
    withheld = get_context_evidence(ctx.store, "other", "ctx:" + key, "all")
    assert withheld == get_context_evidence(ctx.store, "other", "ctx:" + str(UUID(int=0)), "all")

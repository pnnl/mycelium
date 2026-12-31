"""Test contract: Signal carries and displays exact authorized requests once per recipient.

How: publish sealed synthetic task proposals, interrupt the writer, then compare
browser and session reads against the private receipts before and after changes.
Out of scope: model behavior, job execution and communication outside the local test workspace.
"""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import Plan, digest, source_pins
from opal.networking import planning_delivery
from opal.networking.inbox import InboxStore
from opal.networking.planning_context import LostClaim
from opal.networking.planning_effects import request_id
from opal.networking.planning_journal import _save_group, _save_manifest
from opal.networking.signal_stage import current_inbox_item, current_items
from opal.optimization.browser_reader import BrowserReader
from opal.optimization.impact_presentation import apply_action
from opal.session_integration import SessionManager


pytestmark = pytest.mark.gate
NOW = datetime(2026, 5, 1, 10, tzinfo=timezone.utc)


@pytest.fixture
def workspace(tmp_path):
    people = {"lee": {}, "sam": {}}
    options = dict(mode="active", signal=True, contacts={"lee": ["invite", "review"]}, reviewers={})
    config = SimpleNamespace(users=people, raw=dict(planning=options, project={"workspace_id": "team"}),
                             project_objectives=[])
    store = KnowledgeStore(tmp_path / "knowledge_store.jsonl", browser_config=lambda: config)
    sessions = tmp_path / "sessions"
    manager = SessionManager(store, {}, [], sessions, workspace_id="team", workspace_root=tmp_path,
                             project_config=config, clock=lambda: NOW + timedelta(minutes=2))
    return SimpleNamespace(root=tmp_path, store=store, workspace_id="team", project_config=config,
                           sessions_dir=sessions, session_mgr=manager, inbox=InboxStore(tmp_path))


def _proposals(ctx, *messages, review=None):
    store = ctx.store
    question = store.write_entry("open_question", "Are the two readings consistent?", "sam")
    plan = Plan(store, "team", ctx.project_config.users)
    steps = []
    tasks = []
    for message in messages:
        instruction = dict(owner="sam" if review else "lee", questions=[question], inputs=[],
                           output=message, check="A signed report.", reason="Compare the records.")
        key = plan.propose("system", message, instruction, source_pins(store, [question]))
        tasks.append(key)
        steps.append(dict(task_id=key, revision=key, actor="lee", purpose="review" if review else "invite",
                          subject=review or key, record_ids=[review or question], step=message))
    pins = source_pins(store, [question, *tasks, review or question])
    group = dict(steps=steps, proposals=[], status="proposed", reason="Check the readings.",
                 sources=pins, questions=[question], tasks=tasks)
    key = digest([tasks, review])
    journal = _save_group(store, "team", key, 0, group, {})
    _save_manifest(store, "team", key, SimpleNamespace(key="change"), "ack", [journal])
    return [dict(step, journal_id=journal, sources=pins, reason=group["reason"], occurrence="initial")
            for step in steps]


def _send(ctx, row, *, check=lambda: None, at=NOW):
    key = request_id("team", row)
    return planning_delivery.deliver(ctx, ctx.project_config, request_id=key, payload=row,
                                     now=at.isoformat(), check=check)


def _current(ctx, viewer="lee"):
    return current_inbox_item(ctx.store, ctx.inbox, viewer, workspace_id="team")


def _following(ctx, viewer="lee"):
    return BrowserReader(ctx, viewer).feed("following")["items"]


def _present(ctx, delivery_id):
    body = dict(action="delivery.present", request_id="display", delivery_id=delivery_id)
    return apply_action(ctx, "lee", body)[0]


def test_two_tasks_survive_replay_without_consuming_prefetch(workspace):
    """Two tasks in one journal prepare distinct IDs, and the two actual pulls consume exactly one each."""
    ctx = workspace
    rows = _proposals(ctx, "Review the first trace.", "Review the second trace.")
    outcomes = [_send(ctx, row) for row in rows]
    ids = {item.delivery_id for item in ctx.inbox.prepared_items("lee")}
    before = ctx.store.store_path.read_bytes()
    assert len(ids) == 2 and [status for status, _ in outcomes] == ["delivered", "delivered"]
    assert {outcome[1] for outcome in outcomes} == ids
    for row, (_, key) in zip(rows, outcomes):
        assert _send(ctx, row, at=NOW + timedelta(minutes=1)) == ("replayed", key)
        with pytest.raises(ValueError, match="Conflicting"):
            _send(ctx, dict(row, step="Different work."))

    assert _following(ctx, "sam") == [] and _current(ctx, "sam") is None
    assert {row["id"] for row in _following(ctx)} == ids
    assert len(ctx.inbox.unread("lee")) == 2 and not ctx.inbox.surfaced_delivery_ids("lee")
    first = _current(ctx)
    assert first == _current(ctx) and first.delivery_id in ids
    greeting = ctx.session_mgr.start_session("lee")
    assert first.message in greeting and ctx.inbox.surfaced_delivery_ids("lee") == {first.delivery_id}
    second = _current(ctx)
    assert second.message not in greeting and _present(ctx, second.delivery_id) == 200
    assert ctx.inbox.surfaced_delivery_ids("lee") == ids and _current(ctx) is None
    assert before == ctx.store.store_path.read_bytes()
    assert all(entry.metadata.get("origin") != "planning_delivery" for entry in ctx.store.read_entries(viewer="lee"))


@pytest.mark.parametrize("stop", [1, 2, 3])
def test_claim_loss_hides_uncommitted_rows_and_restart_reconciles(workspace, stop):
    """Losing the lease before intent, append or completion never exposes a partial effect or duplicates it."""
    ctx = workspace
    row, = _proposals(ctx, "Complete this reading.")
    fences = []

    def check():
        fences.append(len(fences) + 1)
        if len(fences) == stop:
            raise LostClaim

    with pytest.raises(LostClaim):
        _send(ctx, row, check=check)
    assert len(ctx.inbox.prepared_items("lee")) == int(stop == 3)
    assert _current(ctx) is None and _following(ctx) == []
    assert planning_delivery.sent(ctx.store, "team", request_id("team", row)) is None
    if stop > 1:
        with pytest.raises(ValueError, match="Conflicting"):
            _send(ctx, dict(row, reason="Change the payload."))

    ctx.store = KnowledgeStore(ctx.store.store_path, browser_config=lambda: ctx.project_config)
    status, key = _send(ctx, row, at=NOW + timedelta(minutes=1))
    assert status == ("replayed" if stop == 3 else "delivered")
    assert _current(ctx).delivery_id == planning_delivery.sent(ctx.store, "team", request_id("team", row)) == key
    assert len(ctx.inbox.prepared_items("lee")) == 1


@pytest.mark.parametrize("change", ["contact", "reviewer", "roster", "revoked", "approved", "stale", "pending_parent"])
def test_review_exception_is_exact_and_withdraws_before_presentation(workspace, change):
    """Only an authorized reviewer sees the exact pending subject until a grant, state or ancestor changes."""
    ctx = workspace
    parent = ctx.store.write_entry("observation", "Instrument calibration.", "sam")
    subject = ctx.store.write_entry("finding", "Provisional measurement.", "sam", derived_from=[parent],
                                    metadata={"pending_review": True})
    row, = _proposals(ctx, "Please check the file.", review=subject)
    options = ctx.project_config.raw["planning"]
    assert _send(ctx, row) == ("held", None) and ctx.inbox.prepared_items("lee") == ()
    options["reviewers"][subject] = ["lee"]
    status, key = _send(ctx, row)
    item = _current(ctx)
    assert status == "delivered" and item.purpose == "review"
    assert "Pending review" in item.message and f"ctx:{subject}" in item.message
    assert _following(ctx)[0]["text"] == item.message and _following(ctx, "sam") == []
    if change == "contact":
        options["contacts"]["lee"].remove("review")
    elif change == "reviewer":
        options["reviewers"][subject] = ["sam"]
    elif change == "roster":
        del ctx.project_config.users["lee"]
    elif change == "approved":
        ctx.store.update_entry_metadata(subject, "pending_review", False)
    elif change == "stale":
        ctx.store.flag_stale(parent, "Correction", parent)
    elif change == "pending_parent":
        ctx.store.update_entry_metadata(parent, "pending_review", True)
    else:
        ctx.store.update_entry_metadata(parent, "revoked", True)

    assert _current(ctx) is None and _present(ctx, key) == 404
    if change != "roster":
        assert _following(ctx) == []
    assert item.message not in ctx.session_mgr.start_session("lee")
    assert not ctx.inbox.surfaced_delivery_ids("lee")
    assert planning_delivery.sent(ctx.store, "team", request_id("team", row)) == key


def test_row_integrity_scope_and_receipt_are_all_required(workspace):
    """Reject a substituted row, wrong workspace, missing policy and edited private receipt despite a valid ID."""
    ctx = workspace
    row, = _proposals(ctx, "Review the sample.")
    assert _send(ctx, row)[0] == "delivered"
    item = _current(ctx)
    assert item is not None
    with ctx.store.locked():
        for fault in (replace(item, message="New text"), replace(item, purpose=None), replace(item, reason="current_guidance")):
            assert list(current_items(ctx.store, ctx.inbox, "lee", [fault], workspace_id="team")) == []
        assert list(current_items(ctx.store, ctx.inbox, "lee", [item], workspace_id="other")) == []
    anonymous = KnowledgeStore(ctx.store.store_path)
    assert current_inbox_item(anonymous, ctx.inbox, "lee", workspace_id="team") is None
    ctx.store.update_entry_metadata(item.authoring_id, "origin", "different_origin")
    assert _current(ctx) is None and _following(ctx) == [] and _present(ctx, item.delivery_id) == 404


def test_pending_evidence_never_uses_a_review_grant_for_an_invitation(workspace):
    """A reviewer who may receive invitations still cannot be asked to act on pending evidence."""
    ctx = workspace
    row, = _proposals(ctx, "Prepare the comparison.")
    source, = row["record_ids"]
    ctx.project_config.raw["planning"]["reviewers"][source] = ["lee"]
    ctx.store.update_entry_metadata(source, "pending_review", True)

    assert _send(ctx, row) == ("held", None)
    assert not ctx.inbox.prepared_items("lee") and not _following(ctx)


def test_work_projection_keeps_distinct_tasks_and_hides_pending_reviews(workspace):
    """Two public proposals share a question. A separate pending review stays outside public work lists."""
    ctx = workspace
    rows = _proposals(ctx, "Prepare one comparison.", "Prepare another comparison.")
    question, = rows[0]["record_ids"]
    pending = ctx.store.write_entry("finding", "Preliminary result.", "sam", metadata={"pending_review": True})
    review, = _proposals(ctx, "Please check the finding.", review=pending)
    unrelated = BrowserReader(ctx, "sam").record(pending)
    projected = BrowserReader(ctx, "lee").record(question)["work"]

    assert len({item["id"] for item in projected}) == 2
    assert {item["planning_task_id"] for item in projected} == {row["task_id"] for row in rows}
    assert all(item["state"] == "proposed" and item["task_id"] is None for item in projected)
    assert unrelated["work"] == [] and review["step"] not in str(unrelated)


def _admitted_job(ctx, explicit):
    from opal.networking import planning_jobs
    from tests.components.greeter.thread_version_support import publish_thread_version

    config = ctx.project_config
    config.raw["planning"]["agent_jobs"] = {"lee": ["investigate"]}
    thread, _ = publish_thread_version(ctx.store, "comparison")
    question = ctx.store.write_entry("open_question", "What changed?", "sam")
    plan = Plan(ctx.store, "team", config.users)
    instruction = dict(owner="agent", beneficiary="lee", reviewer="sam", questions=[question],
                       inputs=[], output="Compile a comparison.", check="Verified counts.",
                       reason="Resolve the inconsistency.", origin="inferred")
    if explicit:
        instruction.update(origin="explicit", requester="sam")
    task = plan.propose("sam" if explicit else "system", "request", instruction,
                        source_pins(ctx.store, [question]))
    step = dict(actor="agent", beneficiary="lee", purpose="job", task_id=task, revision=task,
                thread_id="comparison", thread_entry_id=thread,
                step=instruction["output"], record_ids=[question])
    group = dict(steps=[step], proposals=[], status="proposed", reason=instruction["reason"],
                 sources=source_pins(ctx.store, [thread, question, task]), questions=[question], tasks=[task])
    key = request_id("team", step)
    journal = _save_group(ctx.store, "team", key, 0, group, {})
    _save_manifest(ctx.store, "team", key, SimpleNamespace(key="work"), "ack", [journal])
    status, job = planning_jobs.admit(ctx, config, step, journal, key, NOW.isoformat(), lambda: None)
    assert status == "admitted"
    return job


@pytest.mark.parametrize("explicit", [True, False])
def test_planned_job_requires_current_beneficiary_and_preserves_origin(workspace, explicit):
    """The admitted job is visible only to Lee. After execution an explicit request credits Sam alone and an
    inferred job credits the team's open work alone. Neither is described as Lee's own request."""
    from opal.networking import planning_jobs
    from opal.session_updates import select_session_updates

    ctx = workspace
    config = ctx.project_config
    job = _admitted_job(ctx, explicit)
    record = BrowserReader(ctx, "lee").task(job)
    assert record["consumer"] == "lee" and record["requested_by"] == ("sam" if explicit else None)
    with pytest.raises(KeyError):
        BrowserReader(ctx, "sam").task(job)
    assert select_session_updates(ctx.store.read_entries(viewer="lee"), "lee", None) == []

    def investigate(scope):
        return ctx.store.write_entry("finding", "Comparison complete.", "system")

    worker = SimpleNamespace(_current_project_config=lambda *args: config, _now=lambda: NOW,
                             _now_iso=NOW.isoformat, _stale_threshold=30,
                             _build_investigator=lambda ctx: SimpleNamespace(investigate=investigate),
                             _record_investigation_execution=lambda store, key, agent, finding:
                             store.update_entry_metadata(key, "investigation_finding_id", finding))
    assert planning_jobs.execute(worker, ctx, config, ctx.store.get_entry(job))
    assert "Comparison complete." not in ctx.session_mgr.start_session("sam")
    shown = ctx.session_mgr.start_session("lee")
    assert "Comparison complete." in shown
    credits = [credit for credit in ("sam requested", "you requested", "team's open work") if credit in shown]
    assert credits == ["sam requested" if explicit else "team's open work"]
    config.raw["planning"]["agent_jobs"].clear()
    with pytest.raises(KeyError):
        BrowserReader(ctx, "lee").task(job)
    restart = SessionManager(ctx.store, {}, [], ctx.root / "fresh-sessions", workspace_id="team",
                             workspace_root=ctx.root, project_config=config)
    assert "Comparison complete." not in restart.start_session("lee")


@pytest.mark.parametrize("change", ["paused", "grant", "role"])
def test_direction_withdraws_private_job_without_forgetting_shared_duplicate(workspace, change):
    """A pause, withdrawn grant or removed requester hides work from Lee and the capture, preserving deduplication."""
    from opal.networking.session_direction import direction, in_flight_investigations

    ctx = workspace
    job = _admitted_job(ctx, explicit=True)
    captures = []

    def read(viewer):
        block = direction(ctx.store, objectives=[], user_id=viewer, referenced_entry_ids=[],
                          capture=lambda block, selection: captures.append(selection.records))
        return block["open_threads"][0]["in_flight"]

    assert read("lee") == [{"for": "lee", "what": "Compile a comparison."}] and job in captures[-1]
    options = ctx.project_config.raw["planning"]
    if change == "paused":
        options["mode"] = "paused"
    elif change == "grant":
        options["agent_jobs"].clear()
    else:
        del ctx.project_config.users["sam"]

    assert read("lee") == [] and job not in captures[-1]
    assert read("sam") == [] and job not in captures[-1]
    shared = in_flight_investigations(ctx.store, {"comparison"}, viewer=None)
    assert [record.entry_id for record in shared["comparison"]] == [job]

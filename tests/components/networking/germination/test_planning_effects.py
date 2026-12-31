"""Test contract: the worker carries only currently authorized requests on sealed instructions.

How: stage synthetic decisions, advance a controlled clock and interrupt local writes and launches.
Out of scope: the usefulness of model recommendations and external investigator execution.
"""

from datetime import timedelta
from types import SimpleNamespace

import pytest

from opal.knowledge.planning import Plan, source_pins
from opal.networking import planning_effects as effects, planning_jobs as jobs, pollinate
from opal.networking.inbox import InboxStore
from opal.networking.planning_journal import read_decision
from opal.networking.signal_stage import current_inbox_item
from tests.components.networking.germination.test_planning_journal import (
    _EMPTY, _journals, _record, _wait_target, site,
)
from tests.components.networking.pollination.test_pollinate_publication import _restart


pytestmark = pytest.mark.gate


def _settings(site, **options):
    site.config.raw["planning"].update(dict(mode="active", signal=True, contacts={"pat": ["invite"]},
                                            agent_jobs={"lee": ["investigate"]}) | options)
    site.config.germinate["enabled"] = False
    return site.config.raw["planning"]


def _save(site, monkeypatch, answer):
    _record(site)
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: answer)
    assert site.drain()["germinate"]["status"] == "proposed"
    groups = [(entry.entry_id, read_decision(site.store, site.workspace_id, "system", entry.entry_id))
              for entry in _journals(site)]
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: pytest.fail("Unexpected generation"))
    return [(key, step) for key, group in groups for step in group["steps"]]


def _invites(site, monkeypatch):
    plan, question, task = _wait_target(site)
    other = dict(owner="pat", questions=[question], inputs=[], output="Receipt", check="Dated", reason="Evidence.")
    second = plan.propose("system", "receipt", other, source_pins(site.store, [question]))
    actions = [dict(action="invite", ref=key, head=key, sources=[question], reason="Provide the record.")
               for key in (task, second)]
    return _save(site, monkeypatch, dict(_EMPTY, tasks=actions))


def _items(site):
    return InboxStore(site.root, site.sessions_dir).prepared_items("pat")


def _displayed(site):
    inbox = InboxStore(site.root, site.sessions_dir)
    return current_inbox_item(site.store, inbox, "pat", workspace_id=site.workspace_id, config=site.config)


def _requests(site, monkeypatch, *, explicit=False, deadline=None):
    plan, question, _ = _wait_target(site)
    task = dict(owner="agent", beneficiary="lee", reviewer="pat", questions=[question], inputs=[],
                output="Index", check="Verified", reason="Allow lookup.", origin="inferred")
    if explicit:
        task.update(origin="explicit", requester="pat")
    if deadline:
        task["deadline"] = deadline
    key = plan.propose("pat" if explicit else "system", "index", task, source_pins(site.store, [question]))
    (journal, step), = _save(site, monkeypatch, dict(_EMPTY, queue=[key]))
    _settings(site)
    return plan, journal, step


def _queue(site):
    return [row for row in site.store.read_entries(entry_type="background_task") if jobs.planned(row)]


def _run(site, investigator):
    worker = site.worker()
    worker._build_investigator = lambda ctx: SimpleNamespace(investigate=investigator)
    worker._pollinate_enabled = False
    return worker._drain_workspace(site.workspace_id, site, site.config)


@pytest.mark.parametrize("planner,signal", [(False, False), (True, False), (False, True), (True, True)])
def test_switches_resume_known_work_after_restart(site, monkeypatch, planner, signal):
    """Each switch gates one stage. Two requests to Pat survive pause and resume without any generation."""
    requests = _invites(site, monkeypatch)
    settings = _settings(site, signal=signal)
    site.config.germinate["enabled"] = planner
    result = site.drain()
    assert ("germinate" in result) == planner
    assert len(_items(site)) == (2 if signal else 0)
    settings.update(mode="paused", signal=True)
    site.store = _restart(site.store)
    assert site.drain()["status"] == "paused"
    settings["mode"] = "active"
    site.drain()
    site.drain()
    expected = {"mycelium:" + effects.request_id(site.workspace_id, step) for _, step in requests}
    assert len(expected) == 2 and {item.delivery_id for item in _items(site)} == expected
    assert all(task["state"] == "possible" for task in Plan(site.store, site.workspace_id, ["pat"]).view("pat")["tasks"].values())


def test_authority_and_reminders_require_exact_versions(site, monkeypatch):
    """A named authority approves only the observed instruction. One authorized reminder is a new occurrence."""
    (journal, step), _ = _invites(site, monkeypatch)
    _settings(site, authorizers=["lee"])
    site.drain()
    assert not _items(site)
    with pytest.raises(PermissionError):
        effects.authorize_request(site, site.config, "pat", journal, step, allow=True)
    grant = effects.authorize_request(site, site.config, "lee", journal, step, allow=True)
    with pytest.raises(ValueError):
        effects.authorize_request(site, site.config, "lee", journal, dict(step, step="changed"), allow=True)
    site.drain()
    assert len(_items(site)) == 1
    effects.authorize_request(site, site.config, "lee", journal, step, occurrence="next meeting", allow=True)
    site.drain()
    site.drain()
    assert len({item.delivery_id for item in _items(site)}) == 2
    effects.authorize_request(site, site.config, "lee", journal, step, head=grant, allow=False)
    assert not effects.authorized(site, site.config, journal, step)


def test_mandatory_incident_uses_confirmed_authority(site):
    """A reporter and required contact must be independently permitted. Revoking the reporter hides the notice."""
    options = _settings(site, contacts={"pat": ["notice"]}, required_notices={"archive": ["pat"]}, authorizers=["lee"])
    key = site.store.write_entry("observation", "Archiving failed.", "pat")
    args = dict(responsibility="archive", description="Review the failed transfer.", sources=source_pins(site.store, [key]))
    with pytest.raises(PermissionError):
        effects.report_blocker(site, site.config, "pat", "failure", **args)
    report = effects.report_blocker(site, site.config, "lee", "failure", **args)
    site.drain()
    item, = _items(site)
    assert item.delivery_id == "mycelium:" + effects.notice_id(site.workspace_id, report, "pat")
    assert _displayed(site) == item
    options["authorizers"].clear()
    assert _displayed(site) is None
    assert not effects.confirmed_blocker(site.store, site.workspace_id, report, "archive", config=site.config)


@pytest.mark.parametrize("explicit", [False, True])
def test_exact_consumer_receives_a_submission_without_automatic_approval(site, monkeypatch, explicit):
    """Only explicit work credits Pat. Lee alone receives the submitted report, still awaiting independent review."""
    plan, _, step = _requests(site, monkeypatch, explicit=explicit)
    site.drain()
    entry, = _queue(site)
    scopes = []

    def work(scope):
        scopes.append(scope)
        return site.store.write_entry("finding", "Index available.", "system")

    assert _run(site, work) == 1
    assert _run(site, work) == 0
    scope, = scopes
    assert scope.consumer == "lee" and scope.requested_by == ("pat" if explicit else None)
    task = plan.view("lee")["tasks"][step["task_id"]]
    assert [event["action"] for event in task["history"]] == ["propose", "accept", "start", "submit"]
    current = site.store.get_entry(entry.entry_id)
    assert jobs.visible(site, site.config, current, "lee")
    assert not jobs.visible(site, site.config, current, "pat")
    site.config.raw["planning"]["agent_jobs"].clear()
    assert not jobs.visible(site, site.config, current, "lee")


@pytest.mark.parametrize("change", ["source", "role", "deadline", "capability", "switch", "withdraw", "at_launch"])
def test_revocation_blocks_launch(site, monkeypatch, change):
    """Each independent change after admission must prevent even one invocation of the local investigator."""
    plan, _, step = _requests(site, monkeypatch, explicit=True, deadline=(site.time + timedelta(hours=1)).isoformat())
    site.drain()
    entry, = _queue(site)
    settings = site.config.raw["planning"]
    question, = step["record_ids"]
    if change == "source":
        site.store.update_entry_metadata(question, "condition", "replaced")
    if change == "role":
        site.config.users.pop("pat")
    if change == "capability":
        settings["agent_jobs"].clear()
    if change == "deadline":
        site.time += timedelta(hours=1)
    if change == "switch":
        settings["signal"] = False
    if change == "withdraw":
        plan.resolve("pat", "cancel", question, question, "withdraw", reason="No longer needed.",
                     sources=source_pins(site.store, [question]))
    if change == "at_launch":
        worker = site.worker()
        def revoke(ctx):
            settings["agent_jobs"].clear()
            return SimpleNamespace(investigate=lambda s: pytest.fail("Revoked job"))
        worker._build_investigator = revoke
        assert not jobs.execute(worker, site, site.config, entry)
    else:
        assert _run(site, lambda scope: pytest.fail("Revoked job")) == 0
    assert not site.store.get_entry(entry.entry_id).metadata.get("investigation_finding_id")


@pytest.mark.parametrize("boundary", ["queue", "receipt"])
def test_crash_after_durable_effect_reuses_exact_admission(site, monkeypatch, boundary):
    """Losing a lease after the job or its receipt recovers a single exact task after the 30-second lease."""
    plan, _, step = _requests(site, monkeypatch)
    original = site.store.publish
    def interrupt(operation, *args, **kwargs):
        result = original(operation, *args, **kwargs)
        if operation.startswith(jobs._JOB if boundary == "queue" else jobs._RECEIPT):
            raise RuntimeError("interrupted")
        return result
    monkeypatch.setattr(site.store, "publish", interrupt)
    assert site.drain()["mandatory"] == {"failed": 1}
    entry, = _queue(site)
    assert jobs.ready(site, site.config, entry, site.time.isoformat()) == (boundary == "receipt")
    site.time += timedelta(seconds=31)
    site.store = _restart(site.store)
    assert site.drain()["mandatory"] == {"admitted": 1}
    assert [e.entry_id for e in _queue(site)] == [entry.entry_id]
    assert jobs.ready(site, site.config, entry, site.time.isoformat())


def test_interrupted_launch_is_never_retried_automatically(site, monkeypatch):
    """A missing worker after launch cannot prove the external action failed. Keep it held across restarts."""
    _requests(site, monkeypatch)
    site.drain()
    entry, = _queue(site)
    class Stop(BaseException):
        pass
    def disconnect(scope):
        raise Stop()
    with pytest.raises(Stop):
        _run(site, disconnect)
    site.store = _restart(site.store)
    site.time += timedelta(seconds=31)
    assert _run(site, lambda scope: pytest.fail("Duplicate launch")) == 0
    assert site.store.get_entry(entry.entry_id).metadata["investigation_status"] == "held"


def test_submission_is_a_new_planning_input(site, monkeypatch):
    """A submitted report wakes Germinate exactly once without reinterpreting each internal claim as new evidence."""
    from opal.networking.planning_wake import pending
    plan, _, step = _requests(site, monkeypatch)
    site.drain()
    assert _run(site, lambda scope: site.store.write_entry("finding", "Draft only.", "system")) == 1
    event = plan.view("lee")["tasks"][step["task_id"]]["head"]
    changes = [wake.details.get("entry_id") for wake in pending(site.store, "germinate", site.time.isoformat())]
    assert changes == [event]


def test_no_reuse_of_a_preexisting_finding(site, monkeypatch):
    """A prior workspace finding is not the missing result of the newly launched job."""
    unrelated = site.store.write_entry("finding", "Other outcome.", "system")
    _requests(site, monkeypatch)
    site.drain()
    result = _run(site, lambda scope: unrelated)
    assert result == 0 and not site.store.get_entry(unrelated).metadata.get("delivery")


@pytest.mark.parametrize("field", ["revoked", "pending_review", "request_origin", "requested_by"])
def test_queue_drift_cannot_expand_permission(site, monkeypatch, field):
    """A review hold, revocation, route or attributed requester change on the queue row stops admission to the executor."""
    _requests(site, monkeypatch)
    site.drain()
    entry, = _queue(site)
    altered = {"request_origin": "browser", "requested_by": "pat"}.get(field, True)
    site.store.update_entry_metadata(entry.entry_id, field, altered)
    assert not jobs.ready(site, site.config, site.store.get_entry(entry.entry_id), site.time.isoformat())


def test_worker_policy_has_workspace_identity(site, monkeypatch):
    """A copied configuration naming a different workspace cannot authorize jobs for a matching roster."""
    _, journal, step = _requests(site, monkeypatch)
    site.config.raw["project"] = {"workspace_id": "other"}
    assert not effects.authorized(site, site.config, journal, step)


def test_lost_answer_does_not_undo_a_job_or_repeat_successful_groups(site, monkeypatch):
    """Two single-recipient groups abstain and fail once respectively. Only the failed group is retried.
    The one job admitted earlier keeps its ID and its verified admission after every drain.
    """
    import json
    from opal.networking import planning_signal_view
    from tests.components.networking.pollination.test_pollinate_publication import _dispatch, _row

    _requests(site, monkeypatch)
    site.drain()
    admitted, = _queue(site)
    site.config.raw["planning"]["contacts"] = {"pat": ["update"], "lee": ["update"]}
    source = site.store.write_entry("finding", "Changed timing.", "lee")
    _dispatch(site.store, [source], dict(inputs=[], changes=[_row(source)]))
    monkeypatch.setattr(planning_signal_view, "MAX_ROUTING_USERS", 1)
    called = []
    def complete(prompt, **kwargs):
        actor, = json.loads(prompt.split("\n", 1)[1])["data"]["recipients"]
        called.append(actor)
        if len(called) == 2:
            raise RuntimeError("unavailable")
        return dict(deliveries=[], escalations=[])
    monkeypatch.setattr(pollinate, "complete_structured", complete)
    for status in ("pending", "failed", "completed"):
        assert site.drain()["signal"]["status"] == status
        job, = _queue(site)
        assert job.entry_id == admitted.entry_id
        assert jobs.ready(site, site.config, job, site.time.isoformat())
    assert called == ["lee", "pat", "pat"]


@pytest.mark.parametrize("condition", ["calendar", "confirmation"])
def test_future_queue_request_preserves_the_plan_and_wait(site, monkeypatch, condition):
    """A dated wait postpones admission until due. A named condition still needs explicit confirmation."""
    _, question, _ = _wait_target(site)
    later = (site.time + timedelta(hours=1)).isoformat()
    task = dict(owner="agent", beneficiary="lee", reviewer="pat", questions=[question], inputs=[], output="Reference",
                check="An index number.")
    change = dict(action="add", ref="index", sources=[question], instruction=task,
                  reason="Use the new index.", wait_until=later)
    if condition == "confirmation":
        change["wake"] = "The owner confirms the index is complete"
    (journal, step), = _save(site, monkeypatch, dict(_EMPTY, tasks=[change], queue=["index"]))
    _settings(site)
    assert site.drain()["mandatory"] == {"held": 1}
    assert not _queue(site)
    site.time += timedelta(hours=1)
    site.drain()
    if condition == "confirmation":
        assert not _queue(site)
        site.config.raw["planning"]["authorizers"] = ["lee"]
        effects.authorize_request(site, site.config, "lee", journal, step, allow=True)
        site.drain()
    assert len(_queue(site)) == 1


def test_completed_work_keeps_its_exact_submission(site, monkeypatch):
    """Independent approval closes the task, preserving a retrievable and addressed report without a second dispatch."""
    plan, journal, step = _requests(site, monkeypatch, explicit=True)
    site.drain()
    entry, = _queue(site)
    assert _run(site, lambda scope: site.store.write_entry("finding", "Accepted report.", "pat")) == 1
    row = site.store.get_entry(entry.entry_id)
    task = plan.view("lee")["tasks"][step["task_id"]]
    plan.event("pat", "check", task["id"], task["head"], "approve")
    assert not effects.authorized(site, site.config, journal, step)
    assert jobs.visible(site, site.config, row, "lee")
    assert not jobs.ready(site, site.config, row, site.time.isoformat())


@pytest.mark.parametrize("when", ["after", "during"])
def test_finding_publication_requires_current_job_authority(site, monkeypatch, when):
    """Every report inherits the job evidence even without model citations. A withdrawn grant stops the write itself:
    the running investigator's own attempt is refused, so no report is saved and the job does not complete.
    """
    _, journal, step = _requests(site, monkeypatch, explicit=True)
    site.drain()
    attempts = []
    def report(scope):
        if when == "during":
            site.config.raw["planning"]["agent_jobs"].clear()
        try:
            key = site.store.write_entry("finding", "Local report.", "pat")
        except PermissionError:
            attempts.append("refused")
            raise
        attempts.append("saved")
        return key
    completed = _run(site, report)
    findings = site.store.read_entries(entry_type="finding")
    if when == "during":
        assert attempts == ["refused"] and not completed and not findings
    else:
        assert attempts == ["saved"] and completed == 1
        finding, = findings
        site.store.update_entry_metadata(step["record_ids"][0], "revoked", True)
        assert journal in finding.derived_from and not site.store.get_visible_entry(finding.entry_id, "lee")


@pytest.mark.parametrize("boundary", ["record", "delivery", "submit", "approval", "deadline"])
def test_partial_report_commit_recovers_without_new_work(site, monkeypatch, boundary):
    """A result recorded before a crash recovers at any submission boundary. No second investigator runs."""
    from opal.background_worker import BackgroundWorker
    from opal.session_updates import select_session_update_batch
    deadline = (site.time + timedelta(seconds=20)).isoformat() if boundary == "deadline" else None
    plan, _, step = _requests(site, monkeypatch, explicit=True, deadline=deadline)
    site.drain()
    entry, = _queue(site)
    class Crash(BaseException):
        pass
    def interrupt(*args, **kwargs):
        raise Crash()
    with monkeypatch.context() as fault:
        if boundary in ("record", "approval", "deadline"):
            fault.setattr(BackgroundWorker, "_record_investigation_execution", interrupt)
        elif boundary == "delivery":
            fault.setattr(jobs, "_submit", interrupt)
        else:
            original = jobs._event
            def stop(ctx, config, task, key, action, **kwargs):
                original(ctx, config, task, key, action, **kwargs)
                if action == "submit":
                    raise Crash()
            fault.setattr(jobs, "_event", stop)
        with pytest.raises(Crash):
            _run(site, lambda scope: site.store.write_entry("finding", "Original report.", "pat"))
    if boundary == "approval":
        task = plan.view("pat")["tasks"][step["task_id"]]
        plan.event("pat", "approve", task["id"], task["head"], "approve")
    # A different session can advance its cursor while the worker is down.
    through = (site.time + timedelta(seconds=15)).isoformat()
    cursor = select_session_update_batch([], "lee", None, through=through).next_cursor
    site.time += timedelta(seconds=31)
    site.store = _restart(site.store)
    assert _run(site, lambda scope: pytest.fail("Duplicate")) == 0
    row = site.store.get_entry(entry.entry_id)
    finding, = site.store.read_entries(entry_type="finding")
    assert row.metadata["investigation_status"] == "completed"
    assert row.metadata["investigation_finding_id"] == finding.entry_id and jobs.visible(site, site.config, row, "lee")
    batch = select_session_update_batch([row, finding], "lee", cursor, authorize_job=lambda job: True)
    assert [item.entry_id for item in batch.updates] == [finding.entry_id]


def test_pending_report_preserves_explicit_requester(site, monkeypatch):
    """A report pending review still credits the explicit requester and avoids claiming unsolicited work."""
    from opal.session_updates import render_session_briefing, select_session_update_batch

    _requests(site, monkeypatch, explicit=True)
    site.drain()
    assert _run(site, lambda scope: site.store.write_entry(
        "finding", "Preliminary index.", "system", metadata={"pending_review": True})) == 1
    batch = select_session_update_batch(site.store.read_entries(), "lee", None,
                                        authorize_job=lambda job: jobs.visible(site, site.config, job, "lee"))
    message = render_session_briefing("lee", batch.updates).message
    assert "Pending review" in message and "pat requested" in message and "on my own" not in message


def test_ambiguous_work_wakes_the_planner_once(site, monkeypatch):
    """Uncertain external status requires a human reconciliation event and survives a restart as a single wait.
    The interrupted investigator is launched once in total, before the restart.
    """
    from opal.networking.planning_wake import pending
    _, _, step = _requests(site, monkeypatch)
    site.drain()
    launches = []
    def interrupted(scope):
        launches.append(scope.consumer)
        raise RuntimeError("Private failure data.")
    assert _run(site, interrupted) == 0 and launches == ["lee"]
    site.store = _restart(site.store)
    assert _run(site, interrupted) == 0 and launches == ["lee"]
    task = Plan(site.store, site.workspace_id, site.config.users).view("lee")["tasks"][step["task_id"]]
    wake, = pending(site.store, "germinate", site.time.isoformat())
    assert task["wait"] and "reconcile" in task["wait"]["reason"].lower()
    assert task["head"] in wake.sources and "Private failure" not in str(task)


def test_review_preserves_the_qualification_seen_at_issue(tmp_path):
    """A corrected caveat on an ancestor invalidates review even when the subject's own text is unchanged."""
    from tests.components.greeter import test_planning_delivery as delivery
    ctx = delivery.workspace.__wrapped__(tmp_path)
    parent = ctx.store.write_entry("observation", "Reading", "sam")
    subject = ctx.store.write_entry("finding", "Check the reading.", "sam", metadata={"pending_review": True},
                                    derived_from=[parent])
    row, = delivery._proposals(ctx, "Review the finding.", review=subject)
    ctx.project_config.raw["planning"]["reviewers"][subject] = ["lee"]
    assert delivery._send(ctx, row)[0] == "delivered"
    ctx.store.update_entry_metadata(parent, "qualification", "Limited scope")
    assert not delivery._current(ctx)


def test_imported_selection_cannot_be_stripped_to_get_an_ordinary_job(tmp_path):
    """A journal that loses its trial choice still cites an imported method. The ordinary executor stays unavailable."""
    from tests.components.distributed.git_relay import test_planned_trials as trial
    ctx = trial._workspace(tmp_path)
    config = ctx.project_config
    config.raw["planning"]["agent_jobs"] = {"lee": ["investigate"]}
    step = dict(ctx.east)
    step.pop("imported_trial")
    journal = trial._seal(ctx, [step], name="stripped")
    assert not effects.authorized(ctx, config, journal, step)


@pytest.mark.parametrize("change", ["revoked", "qualification", "pending_review", "stale"])
def test_loss_of_wait_evidence_is_not_a_release(site, monkeypatch, change):
    """A changed basis blocks a previously admitted job. Only still-authorized terms can be shown.
    Restoring from disk keeps the hold. A separately supported replacement wait can release the job once due.
    """
    from opal.optimization.browser_reader import BrowserReader

    plan, _, step = _requests(site, monkeypatch)
    site.drain()
    job, = _queue(site)
    key = step["task_id"]
    task = plan.view("system")["tasks"][key]
    note = site.store.write_entry("observation", "Embargoed terms.", "lee")
    plan.event("system", "pause", key, task["head"], "wait", reason="Embargoed terms.", wake="Private meeting",
               sources=source_pins(site.store, [note]))
    if change == "stale":
        site.store.flag_stale(note, "Superseded", key)
    else:
        site.store.update_entry_metadata(note, change, "Limited." if change == "qualification" else True)
    site.store = _restart(site.store)
    plan = Plan(site.store, site.workspace_id, site.config.users)
    launches = []

    def work(scope):
        launches.append(scope.consumer)
        return site.store.write_entry("finding", "Checked.", "system")

    assert not jobs.ready(site, site.config, job, site.time.isoformat())
    assert _run(site, work) == 0 and not launches
    row, = [r for r in BrowserReader(site, "lee").overview()["planning"]["rows"] if r["id"] == key]
    assert row["state"] == "accepted" and "Review required" in row["blockers"]
    if change == "pending_review":
        assert row["pending_review"] and row["wake"] == "Private meeting"
    else:
        assert "Embargoed terms." not in str(row) and "Private meeting" not in str(row)
        assert note not in str(row)
    task = plan.view("system")["tasks"][key]
    replacement = site.store.write_entry("finding", "New release decision.", "lee")
    plan.event("system", "new-terms", key, task["head"], "wait", reason="Revised terms.",
               wake=site.time.isoformat(), sources=source_pins(site.store, [replacement]))
    assert _run(site, work) == 1 and launches == ["lee"]
    assert _run(site, work) == 0 and launches == ["lee"]


def test_naming_a_reviewer_preserves_reconsideration_without_reviving_the_job(site, monkeypatch):
    """The old queue step retires while both the event and due timer remain after revision and restart."""
    from opal.networking.planning_wake import pending
    from opal.optimization.browser_reader import BrowserReader

    plan, question, _ = _wait_target(site)
    when = (site.time + timedelta(hours=2)).isoformat()
    instruction = dict(owner="agent", beneficiary="lee", questions=[question], inputs=[],
                       output="Chart", check="Signoff required.")
    change = dict(action="add", ref="chart", instruction=instruction, sources=[question],
                  reason="Separate review.", wake="Verify the inputs", wait_until=when)
    (journal, step), = _save(site, monkeypatch, dict(_EMPTY, tasks=[change], queue=["chart"]))
    _settings(site)
    site.drain()
    key = step["task_id"]
    task = plan.view("lee")["tasks"][key]
    original = task["history"][0]["task"]
    plan.revise("lee", "reviewer", key, task["head"], dict(original, reviewer="pat"), task["sources"])
    site.store = _restart(site.store)
    site.drain()

    due = [w for w in pending(site.store, "germinate", when) if w.kind == "due"]
    assert len(due) == 1 and due[0].details["due_at"] == when
    row, = [r for r in BrowserReader(site, "lee").overview()["planning"]["rows"] if r["id"] == key]
    assert row["wait_until"] == when and row["wake"] == change["wake"] and row["journal_id"] == journal
    assert row["reviewer"] == "pat" and not _queue(site)
    assert not effects.authorized(site, site.config, journal, step)

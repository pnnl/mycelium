"""Test contract: paused investigation results remain unread until an authorized session shows them.

How: submit synthetic reports through the worker, change workspace controls and inspect real session logs after restart.
Out of scope: model behavior, investigator analysis and inbox message selection.
"""

from datetime import timedelta
import json

import pytest

from opal.knowledge.planning import source_pins
from opal.session_integration import SessionFileWriter, SessionManager
from opal.session_updates import INVESTIGATION_RESULT
from tests.components.greeter.test_investigation_session_updates import _completed
from tests.components.networking.germination import test_planning_effects as jobs
from tests.components.networking.germination.test_planning_journal import site


pytestmark = pytest.mark.gate
_PLANNED = "planned_investigation_result"
_EMPTY = "Welcome back. Nothing new is ready for you."


def _report(site, monkeypatch):
    jobs._requests(site, monkeypatch, explicit=True)
    site.drain()
    assert jobs._run(site, lambda scope: site.store.write_entry("finding", "Archive verified.", "pat")) == 1
    job, = jobs._queue(site)
    return job.metadata["investigation_finding_id"]


def _manager(site):
    return SessionManager(site.store, {}, [], site.sessions_dir, workspace_id=site.workspace_id,
                          workspace_root=site.root, project_config=site.config, clock=lambda: site.time)


def _pull(site, *, turn=False):
    site.time += timedelta(minutes=1)
    manager = _manager(site)
    before = site.store.store_path.read_bytes()
    message = manager.record_user_turn("lee", "Any news?") if turn else manager.start_session("lee")
    assert site.store.store_path.read_bytes() == before
    path = site.sessions_dir / "lee" / f"{manager.active_session_id('lee')}.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    cursor, = [event["cursor"] for event in events if event["event"] == "delivery_pull"]
    assert [event["content"] for event in events if event.get("role") == "assistant"] == (
        [] if message in ("", _EMPTY) else [message])
    return message, cursor


@pytest.mark.parametrize("switch", ["paused", "observe", "signal_off", "removed"])
def test_pause_defers_only_planned_results(site, monkeypatch, switch):
    """Each pause hides the submitted report while ordinary work advances. Reopening restores only the unread report."""
    key = _report(site, monkeypatch)
    submitted = site.time.isoformat()
    options = site.config.raw["planning"].copy()
    if switch == "removed":
        del site.config.raw["planning"]
    elif switch == "signal_off":
        site.config.raw["planning"]["signal"] = False
    else:
        site.config.raw["planning"]["mode"] = switch
    _completed(site.store, "Ordinary report.", submitted, consumer="lee")

    paused, cursor = _pull(site)
    assert "Ordinary report." in paused and "Archive verified." not in paused
    assert cursor[INVESTIGATION_RESULT] == {"available_at": site.time.isoformat(), "entry_id": "\uffff"}
    assert key not in str(cursor) and submitted not in str(cursor)
    site.store = jobs._restart(site.store)
    assert _pull(site, turn=True)[0] == ""

    site.config.raw["planning"] = options
    resumed, cursor = _pull(site, turn=True)
    assert "Archive verified." in resumed and "Ordinary report." not in resumed
    assert cursor[_PLANNED] == {"available_at": submitted, "entry_id": key}
    site.store = jobs._restart(site.store)
    assert _pull(site)[0] == _EMPTY


def test_resume_rechecks_permission_without_acknowledging_denied_report(site, monkeypatch):
    """Restoring Signal while Lee lacks the job grant must neither show nor consume the report."""
    key = _report(site, monkeypatch)
    options = site.config.raw["planning"]
    options["mode"] = "paused"
    assert _pull(site)[0] == _EMPTY
    options["mode"] = "active"
    grant = options["agent_jobs"].pop("lee")
    site.store = jobs._restart(site.store)
    denied, cursor = _pull(site)
    assert denied == _EMPTY and key not in str(cursor)
    options["agent_jobs"]["lee"] = grant

    assert "Archive verified." in _pull(site)[0]
    assert _pull(site)[0] == _EMPTY


def _reports(site, monkeypatch, assignments, *, gap=timedelta()):
    plan, question, _ = jobs._wait_target(site)
    task = dict(owner="agent", beneficiary="lee", questions=[question], inputs=[],
                check="Signoff required.", origin="explicit", requester="pat", reason="Separate review.")
    pins = source_pins(site.store, [question])
    requests = []
    for name, reviewer in assignments.items():
        instruction = dict(task, output=name, reviewer=reviewer)
        requests.append(plan.propose("pat", name, instruction, pins))
    jobs._save(site, monkeypatch, dict(jobs._EMPTY, queue=requests))
    jobs._settings(site)
    site.drain()

    def investigate(scope):
        return site.store.write_entry("finding", scope.description + " ready.", "pat")

    for _ in requests:
        assert jobs._run(site, investigate) == 1
        site.time += gap
    reports = [site.store.get_entry(row.metadata["investigation_finding_id"]) for row in jobs._queue(site)]
    assert len(reports) == len(requests)
    return sorted(reports, key=lambda item: (item.metadata["delivery"]["available_at"], item.entry_id))


def _rewrite_as_shared_frontier(site, frontier):
    """Leave the log's pull as older servers wrote it, with one frontier for all results and no shown report IDs."""
    log, = (site.sessions_dir / "lee").glob("*.jsonl")
    events = [json.loads(line) for line in log.read_text().splitlines()]
    pull, = [event for event in events if event["event"] == "delivery_pull"]
    del pull["surfaced_planned_result_ids"]
    pull["cursor"] = {INVESTIGATION_RESULT: frontier}
    log.write_text("".join(json.dumps(event) + "\n" for event in events))


@pytest.mark.parametrize("receipts", ["current", "shared_frontier_only", "shared_frontier_after_current"])
def test_equal_time_catchup_survives_pause_and_old_receipts(site, monkeypatch, receipts):
    """A three-result pull leaves two tied reports. The boundary survives in a current receipt, in a history that
    holds only an older shared frontier, and in an older receipt written after a current one."""
    names = ["Chart", "Tables", "Notes", "Summary", "Appendix"]
    reports = _reports(site, monkeypatch, dict.fromkeys(names, "pat"))
    submitted = site.time.isoformat()
    first, cursor = _pull(site)
    assert [report.content in first for report in reports] == [True, True, True, False, False]
    boundary = {"available_at": submitted, "entry_id": reports[2].entry_id}
    assert cursor[INVESTIGATION_RESULT] == boundary
    if receipts == "shared_frontier_only":
        _rewrite_as_shared_frontier(site, boundary)
    elif receipts == "shared_frontier_after_current":
        site.time += timedelta(seconds=1)
        writer = SessionFileWriter(site.sessions_dir, "lee", clock=lambda: site.time)
        writer.write_delivery_pull({INVESTIGATION_RESULT: boundary})

    site.config.raw["planning"]["mode"] = "paused"
    _completed(site.store, "Unrelated report.", site.time.isoformat(), consumer="lee")
    paused, cursor = _pull(site)
    assert "Unrelated report." in paused and all(report.content not in paused for report in reports)
    site.store = jobs._restart(site.store)
    site.config.raw["planning"]["mode"] = "active"
    resumed, final = _pull(site)
    assert [report.content in resumed for report in reports] == [False, False, False, True, True]
    assert "Unrelated report." not in resumed and cursor[_PLANNED] == boundary
    assert final[_PLANNED] == {"available_at": submitted, "entry_id": reports[-1].entry_id}
    assert _pull(site)[0] == _EMPTY


def test_later_report_never_consumes_an_earlier_denied_report(site, monkeypatch):
    """A missing reviewer hides just one report. Each pull records only the report actually shown after restart."""
    site.config.users.update(sam={}, terry={})
    assignments = {"Chart": "sam", "Tables": "terry"}
    older, later = _reports(site, monkeypatch, assignments, gap=timedelta(minutes=1))
    reviewer = assignments[older.content.removesuffix(" ready.")]
    membership = site.config.users.pop(reviewer)
    during, _ = _pull(site)
    log, = (site.sessions_dir / "lee").glob("*.jsonl")
    assert later.content in during and older.content not in during and older.entry_id not in log.read_text()
    site.store = jobs._restart(site.store)
    site.config.users[reviewer] = membership

    resumed, _ = _pull(site)
    assert older.content in resumed and later.content not in resumed
    assert _pull(site)[0] == _EMPTY
    pulls = []
    for path in sorted((site.sessions_dir / "lee").glob("*.jsonl")):
        events = [json.loads(line) for line in path.read_text().splitlines()]
        pulls.extend(event["surfaced_planned_result_ids"] for event in events if event["event"] == "delivery_pull")
    assert pulls == [[later.entry_id], [older.entry_id], []]


def test_ordinary_task_cannot_claim_a_paused_report(site, monkeypatch):
    """A second task that points at a planned finding cannot bypass delivery's original task and its grant."""
    key = _report(site, monkeypatch)
    alias, _ = _completed(site.store, "Unrelated report.", site.time.isoformat(), consumer="lee")
    site.store.update_entry_metadata(alias, "investigation_finding_id", key)
    site.config.raw["planning"]["mode"] = "paused"

    message, cursor = _pull(site)
    assert message == _EMPTY and key not in str(cursor)
    site.config.raw["planning"]["mode"] = "active"
    assert _pull(site)[0].count("Archive verified.") == 1


@pytest.mark.parametrize("gap_seconds", [0, 30])
def test_restart_recovers_a_later_pull_in_an_earlier_conversation(site, monkeypatch, gap_seconds):
    """After the six-hour sitting gap, the older conversation receives the report even if both pulls share a clock tick."""
    _report(site, monkeypatch)
    manager = _manager(site)
    options = site.config.raw["planning"]
    options["mode"] = "paused"
    assert manager.start_session("lee", conversation_id="early") == _EMPTY
    site.time += timedelta(minutes=1)
    assert manager.start_session("lee", conversation_id="late") == _EMPTY
    site.time += timedelta(hours=6)
    assert manager.record_user_turn("lee", "Any news?", conversation_id="late") == ""
    options["mode"] = "active"
    site.time += timedelta(seconds=gap_seconds)

    shown = manager.record_user_turn("lee", "Any news?", conversation_id="early")
    site.time += timedelta(minutes=1)
    manager.record_assistant_turn("lee", "This turn has no pull.", conversation_id="late")
    site.store = jobs._restart(site.store)
    assert "Archive verified." in shown and _pull(site)[0] == _EMPTY

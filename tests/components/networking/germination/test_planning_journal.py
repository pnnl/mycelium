"""Test contract: the worker records independent plan proposals once before any effect.

How: exercise a real workspace with a controlled clock, saved completions, interruptions and fresh readers.
Out of scope: useful model judgment, distributed permissions and carrying a request.
"""

from datetime import timedelta
import shutil

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import Plan, source_pins
from opal.networking import planning_journal, pollinate
from opal.networking.planning_wake import pending
from tests.components.networking.pollination.test_planning_worker import _Workspace, _quiet
from tests.components.networking.pollination.test_pollinate_publication import _dispatch, _restart, _row


pytestmark = pytest.mark.gate
_EMPTY = dict(questions=[], tasks=[], queue=[])


@pytest.fixture
def site(tmp_path):
    location = tmp_path / "live"
    location.mkdir()
    ctx = _Workspace(location)
    ctx.config.project_objectives = [dict(id="goal", outcome="Verify coverage")]
    ctx.config.users = dict(pat={"role": "author"}, lee={"role": "reviewer"})
    ctx.config.pollinate_user_profiles = ctx.config.users
    ctx.config.germinate["enabled"] = True
    ctx.project_config = ctx.config
    ctx.sessions_dir = ctx.root / "sessions"
    return ctx


def _record(ctx):
    key = ctx.store.write_entry("observation", "A shared check lacks a record.", "pat")
    _dispatch(ctx.store, [key], _quiet(key))
    return key


def _proposal(key):
    return dict(questions=[dict(ref="shared", action="add", text="Is the record available?",
                                settlement="A signed reference.", objectives=["goal"], sources=[key],
                                reason="Record absent.")], tasks=[], queue=[])


def _journals(ctx):
    return [entry for entry in ctx.store.read_entries() if entry.metadata.get("origin") == "planning_decision"]


def _pending(ctx):
    return pending(ctx.store, "germinate", ctx.time.isoformat())


def _read(ctx, key):
    return planning_journal.read_decision(ctx.store, ctx.workspace_id, "lee", key)


def test_unlinked_evidence_is_considered_before_no_change(site, monkeypatch):
    """A nonmaterial observation still merits consideration once. A second tick with no input calls neither model."""
    key = site.queue("Unmatched note.")
    calls = []

    def complete(prompt, **kwargs):
        calls.append((key in prompt, kwargs["reasoning_effort"], site.store.locked()._is_owned()))
        return _quiet(key) if len(calls) == 1 else _EMPTY

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    first = site.drain()
    idle = site.drain()
    assert calls == [(True, "high", False), (True, "xhigh", False)]
    assert first["germinate"]["status"] == "no_change" and idle["germinate"]["status"] == "idle"
    assert not _journals(site) and not _pending(site)


@pytest.mark.parametrize("boundary", ["question", "journal", "acknowledgement"])
def test_interrupted_proposal_is_recovered_in_a_relocated_workspace(site, monkeypatch, boundary):
    """An interruption before journal, receipt or manifest cannot expose a partial proposal or spend a fourth call."""
    key = _record(site)
    calls = []

    def complete(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) < 3:
            return {"questions": [], "queue": []}
        return _proposal(key)

    def interrupt(*args, **kwargs):
        raise RuntimeError("Interrupted publication")

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    assert [site.drain()["germinate"]["status"] for _ in range(2)] == ["failed", "failed"]
    stop = dict(question="_save_group", journal="acknowledge", acknowledgement="_save_manifest")
    with monkeypatch.context() as fault:
        fault.setattr(planning_journal, stop[boundary], interrupt)
        assert site.drain()["germinate"]["status"] == "failed"
    assert not _journals(site) and not site.store.read_entries(entry_type="open_question") and _pending(site)

    # A complete move removes the original absolute preparation path.
    prior = site.root
    destination = prior.parent / (prior.name + "-restored")
    site.store._index.connection.close()
    shutil.copytree(prior, destination)
    prior.rename(prior.with_name("offline"))
    site.root = destination
    site.sessions_dir = site.root / "sessions"
    site.store = KnowledgeStore(site.root / "knowledge_store.jsonl")
    result = site.drain()
    site.store = _restart(site.store)

    assert result["germinate"]["status"] == "proposed" and len(calls) == 3
    journal, = _journals(site)
    question, = site.store.read_entries(entry_type="open_question")
    assert question.metadata["pending_review"] and _read(site, journal.entry_id)["questions"] == [question.entry_id]
    assert not _pending(site) and not site.store.read_entries(entry_type="background_task")
    assert site.drain()["germinate"]["status"] == "idle"


@pytest.mark.parametrize("mutation", ["journal", "manifest", "source", "origin", "workspace"])
def test_journal_reader_requires_current_complete_authority(site, monkeypatch, mutation):
    """An exact decision is readable across rebuild. Changing any one binding hides that decision."""
    key = _record(site)
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: _proposal(key))
    result = site.drain()
    assert result["germinate"]["status"] == "proposed"
    journal, = _journals(site)
    site.store = _restart(site.store)
    assert _read(site, journal.entry_id)["status"] == "proposed"

    if mutation == "manifest":
        seal, = [e for e in site.store.read_entries() if e.metadata.get("origin") == "planning_manifest"]
        site.store.update_entry_metadata(seal.entry_id, "workspace_id", "other")
    elif mutation == "source":
        site.store.update_entry_metadata(key, "condition", "Different subset.")
    elif mutation == "workspace":
        site.workspace_id = "other"
    else:
        field = "origin" if mutation == "origin" else "request_id"
        site.store.update_entry_metadata(journal.entry_id, field, "mismatch")
    assert _read(site, journal.entry_id) is None


def test_deferral_retains_only_the_unresolved_input(site, monkeypatch):
    """Hidden evidence cannot fulfill a context request. An independent input proceeds without revealing it."""
    secret = site.store.write_entry("finding", "Confidential budget.", "lee", share_scope="private")
    first = _record(site)
    calls = []

    def complete(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return dict(defer=dict(target=first, reason="Need approval", source=secret))
        return _EMPTY

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    assert site.drain()["germinate"]["status"] == "deferred"
    assert site.drain()["germinate"]["status"] == "idle"
    later = _record(site)
    assert site.drain()["germinate"]["status"] == "no_change"
    assert len(calls) == 2 and later in calls[1] and all(secret not in p and "Confidential" not in p for p in calls)
    remaining, = _pending(site)
    assert first in remaining.sources and later not in remaining.sources


def test_authorized_retrieval_and_stale_lease(site, monkeypatch):
    """A reclaimed planner uses the requested source, while an expired worker cannot commit a competing answer."""
    extra = site.store.write_entry("finding", "Additional context.", "lee", metadata={"limits": "One segment."})
    key = _record(site)
    calls, nested = [], []

    def complete(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return dict(defer=dict(target=key, reason="Need detail", source=extra))
        if len(calls) == 2:
            site.time += timedelta(seconds=31)
            nested.append(site.drain()["germinate"]["status"])
            return _proposal(key)
        return _EMPTY

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    assert site.drain()["germinate"]["status"] == "deferred"
    assert site.drain()["germinate"]["status"] == "claim_lost"
    assert nested == ["no_change"] and len(calls) == 3 and "One segment." in calls[2]
    assert not _pending(site) and not _journals(site)


def test_unused_claim_does_not_consume_a_disabled_switch(site, monkeypatch):
    """Disabling generation between request and publication keeps the input pending until re-enabled."""
    key = _record(site)
    site.config.germinate["enabled"] = False
    calls = []

    def complete(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            site.config.germinate["enabled"] = False
        return _proposal(key)

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    site.drain()
    assert not calls and _pending(site)
    site.config.germinate["enabled"] = True
    assert site.drain()["germinate"]["status"] == "claim_lost"
    assert not _journals(site) and _pending(site)
    site.time += timedelta(seconds=31)
    site.config.germinate["enabled"] = True
    assert site.drain()["germinate"]["status"] == "proposed"
    assert len(calls) == 2 and not _pending(site)


def test_bad_supplement_cannot_reenter_the_prompt(site):
    """A committed thread with modified producer fields cannot be read as additional planner evidence."""
    from opal.networking.planning_context import _retrieve

    key = site.store.write_entry("observation", "Material check.", "pat")
    _dispatch(site.store, [key], dict(inputs=[], changes=[_row(key)]))
    thread, = site.store.read_entries(entry_type="thread")
    assert _retrieve(site.store, thread.entry_id, "system")
    site.store.update_entry_metadata(thread.entry_id, "supersedes", ["changed"])
    assert _retrieve(site.store, thread.entry_id, "system") == {}


@pytest.mark.parametrize("target", ["questions", "tasks"])
def test_timed_wait_is_a_single_reconsideration_without_new_intake(site, monkeypatch, target):
    """A one-hour wait on an existing question or task gets one new model call when the clock reaches its deadline."""
    question = site.store.write_entry("open_question", "Was the release approved?", "pat")
    plan = Plan(site.store, site.workspace_id, site.config.users)
    task = dict(owner="pat", questions=[question], inputs=[], output="Copy", check="Signed", reason="Need authority.")
    task_id = plan.propose("system", "copy", task, source_pins(site.store, [question]))
    ref = question if target == "questions" else task_id
    new = _record(site)
    at = (site.time + timedelta(hours=1)).isoformat()
    wait = dict(action="wait", ref=ref, head=ref, reason="Review due", sources=[new], wait_until=at)
    calls = []

    def complete(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return {**_EMPTY, target: [wait]}
        return _EMPTY

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    assert site.drain()["germinate"]["status"] == "waiting"
    assert not _pending(site)
    site.time += timedelta(hours=1)
    assert len(_pending(site)) == 1
    assert site.drain()["germinate"]["status"] == "no_change"
    assert site.drain()["germinate"]["status"] == "idle"
    assert len(calls) == 2 and "Review due" in calls[1]
    assert plan.view("pat")["tasks"][task_id]["state"] == "possible"


def test_revised_input_does_not_erase_an_independent_proposal(site, monkeypatch):
    """A changed observation holds only its question. Its revised wording still gets a separate wake."""
    unchanged = site.store.write_entry("observation", "An invoice needs a signature.", "pat")
    changed = site.store.write_entry("observation", "Travel has a constraint.", "lee")
    inputs = [dict(entry_id=key, reason="Unmatched") for key in (unchanged, changed)]
    _dispatch(site.store, [unchanged, changed], dict(inputs=inputs, changes=[]))

    def complete(prompt, **kwargs):
        site.store.update_entry_metadata(changed, "condition", "Only the return trip.")
        first = _proposal(unchanged)
        other = dict(_proposal(changed)["questions"][0], ref="travel", text="Can we travel?")
        first["questions"].append(other)
        return first

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    result = site.drain()["germinate"]
    assert result["status"] == "mixed"
    visible = [q.content for q in site.store.read_entries(entry_type="open_question", viewer="lee")]
    assert visible == ["Is the record available?"]
    assert len(_journals(site)) == 2 and sum(j.share_scope == "private" for j in _journals(site)) == 1
    wake, = _pending(site)
    assert wake.kind == "change" and changed in wake.sources


def test_requested_dataset_outside_the_window_keeps_its_scope(site):
    """A shared dataset description can resolve an omitted source. A held or private one reveals nothing.
    The 16 KiB bound counts UTF-8 bytes: 7,000 two-byte letters fit, while 9,000 exceed it and are not supplied.
    """
    from opal.networking.planning_context import _retrieve

    key = site.store.write_entry("dataset", "Archived catalog", "lee", metadata={"limits": "2025 only"})
    hidden = site.store.write_entry("dataset", "Withheld catalog", "lee", share_scope="private")
    allowed = _retrieve(site.store, key, "system")
    site.store.update_entry_metadata(key, "pending_review", True)
    assert allowed.get("text") == "Archived catalog" and allowed.get("limits") == "2025 only"
    assert _retrieve(site.store, key, "system") == _retrieve(site.store, hidden, "system") == {}
    fitting = site.store.write_entry("dataset", "\u03b1" * 7_000, "lee")
    oversize = site.store.write_entry("dataset", "\u03b1" * 9_000, "lee")
    assert _retrieve(site.store, fitting, "system")["text"] == "\u03b1" * 7_000
    assert _retrieve(site.store, oversize, "system") == {}


def _wait_target(site):
    question = site.store.write_entry("open_question", "Has the release come through?", "pat")
    plan = Plan(site.store, site.workspace_id, site.config.users)
    task = dict(owner="pat", questions=[question], inputs=[], output="Copy", check="Signed", reason="Need authority.")
    task_id = plan.propose("system", "copy", task, source_pins(site.store, [question]))
    return plan, question, task_id


@pytest.mark.parametrize("target", ["questions", "tasks"])
@pytest.mark.parametrize("timer", ["due", "past", "naive", "expires_during_call"])
def test_cannot_schedule_a_wait_that_is_already_due(site, monkeypatch, target, timer):
    """A wait cannot renew a trigger immediately through a stale time or a timezone-free calendar date."""
    plan, question, task = _wait_target(site)
    ref = question if target == "questions" else task
    key = _record(site)
    wait = dict(ref=ref, head=ref, action="wait", reason="Need confirmation", sources=[key])
    if timer == "due":
        wait.update(wait_until=site.time.isoformat())
    elif timer == "past":
        wait.update(wake=(site.time - timedelta(minutes=2)).isoformat())
    elif timer == "naive":
        wait.update(wake=site.time.date().isoformat())
    else:
        wait.update(wait_until=(site.time + timedelta(seconds=1)).isoformat())

    def complete(*args, **kwargs):
        site.time += timedelta(seconds=2)
        return {**_EMPTY, target: [wait]}

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    result = site.drain()["germinate"]
    assert result["status"] == "held" and not _pending(site)
    assert not plan.view("pat")["tasks"][task]["wait"]


@pytest.mark.parametrize("target", ["questions", "tasks"])
def test_resolved_wait_cannot_call_a_model_on_the_old_deadline(site, monkeypatch, target):
    """An answered question or an ignored task retires both the named wait and its timer.
    Its closure is considered once. A drain at the old deadline is idle and makes no further model call.
    """
    plan, question, task = _wait_target(site)
    ref = question if target == "questions" else task
    key = _record(site)
    wait = dict(ref=ref, head=ref, action="wait", reason="Need confirmation", sources=[key],
                wake="The reference arrives", wait_until=(site.time + timedelta(hours=2)).isoformat())
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: {**_EMPTY, target: [wait]})
    assert site.drain()["germinate"]["status"] == "waiting"
    if target == "questions":
        plan.resolve("pat", "answer", question, question, "answer", reason="Signed.",
                     sources=source_pins(site.store, [question, key]))
    else:
        latest = plan.view("pat")["tasks"][task]["head"]
        plan.event("pat", "ignore", task, latest, "ignore", reason="No longer needed.")
    calls = []

    def complete(prompt, **kwargs):
        calls.append(prompt)
        return _EMPTY

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    assert site.drain()["germinate"]["status"] == "no_change"
    site.time += timedelta(hours=2)
    assert not _pending(site)
    assert site.drain()["germinate"]["status"] == "idle" and len(calls) == 1


def test_invitation_does_not_repeat_while_only_a_proposal(site, monkeypatch):
    """A quiet interval and a new unrelated observation cannot duplicate the unsent invitation on one revision."""
    plan, question, task = _wait_target(site)
    _record(site)
    invite = dict(action="invite", ref=task, head=task, sources=[question], reason="Please send a copy.")
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: dict(_EMPTY, tasks=[invite]))
    assert site.drain()["germinate"]["status"] == "proposed"
    site.time += timedelta(days=5)
    _record(site)
    site.drain()

    current = [_read(site, item.entry_id) for item in _journals(site)]
    assert [step["purpose"] for group in current if group for step in group["steps"]] == ["invite"]
    assert plan.view("pat")["tasks"][task]["head"] == task and not _pending(site)


@pytest.mark.parametrize("manual", [True, False])
def test_changed_credential_declaration_blocks_generation(site, monkeypatch, manual):
    """A declaration added after entering the tick cannot put a new planner call on the previous credential.
    The same tick makes that one call when the declaration stays unchanged.
    """
    from copy import deepcopy

    _record(site)
    changed = deepcopy(site.config)
    changed.llm = dict(credential="unconfigured-local-test-name", provider="anthropic")
    changed.raw["llm"] = changed.llm
    worker = site.worker()
    worker._pollinate_enabled = True
    monkeypatch.setattr(worker, "_maybe_enqueue_scheduled_pollinate", lambda *args: None)
    declarations = [site.config, changed]
    calls = []

    def reload(workspace):
        return declarations.pop(0) if len(declarations) > 1 else declarations[0]

    def complete(*args, **kwargs):
        calls.append(True)
        return _EMPTY

    monkeypatch.setattr(site, "reload_project_config", reload)
    monkeypatch.setattr(pollinate, "complete_structured", complete)

    def tick():
        if manual:
            worker.run_pollination_once(site.workspace_id)
        else:
            worker._tick_workspace(site.workspace_id, site)

    tick()
    assert not calls and len(_pending(site)) == 1
    declarations[:] = [site.config]
    tick()
    assert calls == [True] and not _pending(site)


def test_scientific_model_reloads_its_own_declaration(site, monkeypatch):
    """A newly named, unavailable credential must stop the scientific model hook before entering a provider path.
    Once that credential can be read, the same hook runs the step on it.
    """
    from opal import llm_credentials
    from opal.knowledge import mycelium_model_runtime

    site.config.llm = {"provider": "anthropic", "credential": "unconfigured"}
    site.config.mycelium_model = {"enabled": True}
    calls = []

    def missing(*args):
        raise llm_credentials.WorkspaceCredentialError("No test credential configured")

    def model(*args, **kwargs):
        scope = llm_credentials.current_scope()
        calls.append(scope and scope.llm and scope.llm.credential)
        return {"status": "idle"}

    monkeypatch.setattr(llm_credentials, "_read_credential_value", missing)
    monkeypatch.setattr(mycelium_model_runtime, "run_model_step", model)
    site.worker()._run_model_step(site, site.workspace_id, attempt_batch=True)
    assert not calls
    monkeypatch.setattr(llm_credentials, "_read_credential_value", lambda *args: "synthetic")
    site.worker()._run_model_step(site, site.workspace_id, attempt_batch=True)
    assert calls == ["unconfigured"]


@pytest.mark.parametrize("postponed", [False, True])
def test_one_question_wait_tracks_the_latest_reconsideration_time(site, monkeypatch, postponed):
    """Two identical waits fire once. Postponing the same wait suppresses the earlier deadline.
    One model call at the latest time settles it, so the next drain is idle with nothing pending.
    """
    _, question, _ = _wait_target(site)
    initial = site.time + timedelta(hours=1)
    later = initial + timedelta(hours=1) if postponed else initial
    from opal.networking.planning_wake import Wake

    sources = source_pins(site.store, [question])
    for request, deadline in [("first", initial), ("later", later)]:
        wait = dict(ref=question, action="wait", head=question, sources=[question], reason="Approval due",
                    wait_until=deadline.isoformat())
        group = dict(status="waiting", reason=wait["reason"], sources=sources, proposals=[wait],
                     tasks=[], questions=[question], steps=[])
        wake = Wake(request, "batch", sources, (), {})
        with site.store.atomic_publication() as staged:
            journal = planning_journal._save_group(staged, site.workspace_id, request, 0, group, {})
            planning_journal._save_manifest(staged, site.workspace_id, request, wake, request, [journal])
    site.time = initial
    assert len(_pending(site)) == (0 if postponed else 1)
    site.time = later
    wake, = _pending(site)
    assert wake.details["due_at"] == later.isoformat()
    calls = []

    def complete(prompt, **kwargs):
        calls.append(prompt)
        return _EMPTY

    monkeypatch.setattr(pollinate, "complete_structured", complete)
    outcomes = [site.drain()["germinate"]["status"] for _ in range(2)]
    assert outcomes == ["no_change", "idle"] and len(calls) == 1 and not _pending(site)


def test_new_question_in_a_sparse_edit_survives_the_next_read(site, monkeypatch):
    """A proposed edit must replace a local handle with its published ID without expanding the patch or granting consent."""
    from opal.networking.germinate_planner import build_snapshot

    plan, existing, task = _wait_target(site)
    key = _record(site)
    response = _proposal(key)
    response["tasks"].append(dict(action="edit", ref=task, head=task, reason="Share the check.", sources=[key],
                                  instruction=dict(questions=[existing, "shared"])))
    monkeypatch.setattr(pollinate, "complete_structured", lambda *a, **kw: response)
    site.drain()
    view = plan.view("system")
    added, = set(view["questions"]) - {existing}
    data = build_snapshot(site, site.config, [], site.time.isoformat())["data"]
    assert data["prior_proposals"][0]["instruction"] == {"questions": [existing, added]}
    assert view["tasks"][task]["questions"] == [existing]
    assert response["tasks"][0]["instruction"]["questions"] == [existing, "shared"]

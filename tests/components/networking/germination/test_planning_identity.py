"""Test contract: planning decisions require a live workspace identity and intact events.

How: retain services across policy changes, stage nested writes and restore damaged synthetic histories.
Out of scope: session authentication, model judgment and actual investigation execution.
"""

import json

import pytest

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import Plan, current_sources, source_pins
from opal.knowledge.planning_forecast import ForecastBook
from opal.knowledge.planning_history import PlanHistory
from opal.knowledge.planning_integrity import recorded_state
from opal.knowledge.planning_preferences import Preferences
from opal.networking import planning_effects
from tests.components.networking.germination.test_planning_effects import _queue, _save, _settings
from tests.components.networking.germination.test_planning_forecast import _options
from tests.components.networking.germination.test_planning_journal import _EMPTY, _wait_target, site


pytestmark = pytest.mark.gate


def _bind(site):
    site.config.raw["project"] = {"workspace_id": site.workspace_id}
    site.store = KnowledgeStore(site.store.store_path, workspace_id=site.workspace_id, browser_config=lambda: site.config)


def _restore(site, damaged=None, **edits):
    """Restore JSONL alone. A deliberate content change leaves the creation receipt untouched."""
    path = site.root / "restored" / "knowledge_store.jsonl"
    path.parent.mkdir()
    with path.open("w") as target:
        for line in site.store.store_path.read_text().splitlines():
            row = json.loads(line)
            if row["entry_id"] == damaged:
                row["content"] = json.dumps(dict(json.loads(row["content"]), **edits))
            target.write(json.dumps(row) + "\n")
    site.store = KnowledgeStore(path, workspace_id=site.workspace_id, browser_config=lambda: site.config)
    if damaged:
        assert not recorded_state(site.store, site.store.get_entry(damaged))


def _operations(site, store, service, question):
    api = service(store, site.workspace_id, site.config.users)
    basis = source_pins(store, [question])
    if service is Plan:
        task = dict(owner="pat", questions=[question], inputs=[], output="Copy", check="Signed", reason="Verify.")
        return api.view, lambda request: api.propose("pat", request, task, basis)
    if service is Preferences:
        return api.view, lambda request: api.edit("pat", request, subject="pat", topic=request, text="Morning",
                                                   shared=True)
    if service is PlanHistory:
        def read(viewer):
            return api.cohort(viewer, "release", site.time)["items"]

        return read, lambda request: api.observe("pat", request, scope="release", kind="open", start=site.time,
                                                  sources=basis)
    return (lambda viewer: api.view(viewer, site.time),
            lambda request: api.record("pat", request, scope=request, at=site.time, sources=basis,
                                       decision=_options(site)))


def _assert_closed(store, read, write, *, departed):
    before = store.store_path.read_bytes()
    with pytest.raises(PermissionError):
        read("pat")
    if not departed:
        with pytest.raises(PermissionError):
            read("system")
    with pytest.raises(PermissionError):
        write("first")
    with pytest.raises(PermissionError):
        write("second")
    assert store.store_path.read_bytes() == before


@pytest.mark.parametrize("service", [Plan, Preferences, PlanHistory, ForecastBook])
@pytest.mark.parametrize("change", ["store", "resolver", "departure"])
def test_retained_service_rechecks_each_access_after_rebuild(site, service, change):
    """An unbound store supports the original roster. After restoring with bindings, changing either
    workspace or removing Pat denies reads, exact retries and new writes with no JSONL changes.
    """
    question = site.store.write_entry("open_question", "Is the release ready?", "pat")
    _, write = _operations(site, site.store, service, question)
    first = write("first")
    site.config.raw["project"] = {"workspace_id": site.workspace_id}
    _restore(site)
    read, write = _operations(site, site.store, service, question)
    assert read("pat") and read("system") and write("first") == first

    if change == "store":
        site.store.workspace_id = "another"
    elif change == "resolver":
        site.config.raw["project"]["workspace_id"] = "another"
    else:
        del site.config.users["pat"]

    _assert_closed(site.store, read, write, departed=change == "departure")


def test_staged_plan_cannot_accept_on_behalf_of_departed_owner(site):
    """A nested atomic publication inherits the resolver. Only an unaffected member may still read the proposal."""
    _bind(site)
    _, question, task = _wait_target(site)
    before = site.store.store_path.read_bytes()
    with site.store.atomic_publication() as outer, outer.atomic_publication() as staged:
        plan = Plan(staged, site.workspace_id, site.config.users)
        initial = plan.view("pat")["tasks"][task]
        assert initial["state"] == "possible"
        pins = source_pins(staged, [question])
        del site.config.users["pat"]
        with pytest.raises(PermissionError):
            plan.event("pat", "accept", task, task, "accept")
        with pytest.raises(PermissionError):
            plan.propose("system", "assign", initial["history"][0]["task"], pins)
        assert plan.view("lee")["tasks"][task]["state"] == "possible"
    assert site.store.store_path.read_bytes() == before


def test_membership_is_resolved_inside_the_store_lock_even_on_exact_retries(site):
    """Record the resolver's lock state on every access, including preference head lookup and private export.
    Each first write, exact retry and read must consult the resolver itself and never outside the lock.
    """
    _bind(site)
    _, question, _ = _wait_target(site)
    calls = []

    def current():
        calls.append(site.store.locked()._is_owned())
        return site.config

    def resolved(operation, *args):
        calls.clear()
        result = operation(*args)
        assert calls and all(calls)
        return result

    site.store._browser_config = current
    for service in (Plan, Preferences, PlanHistory, ForecastBook):
        read, write = _operations(site, site.store, service, question)
        first = resolved(write, "first")
        assert resolved(write, "first") == first
        assert resolved(read, "pat")
    notes = Preferences(site.store, site.workspace_id, site.config.users)
    profile = site.root / "profile"
    profile.mkdir(mode=0o700)
    assert resolved(notes.head, "pat", "first")
    assert resolved(notes.export_private, "pat", profile).exists()


@pytest.mark.parametrize("origin", ["explicit", "inferred"])
def test_beneficiary_can_supply_only_the_missing_reviewer(site, origin):
    """The beneficiary may add a reviewer to a proposal without changing its author, basis or scope.
    A fresh revision confers neither acceptance nor a queue entry, even on an exact retry.
    """
    _bind(site)
    plan, question, _ = _wait_target(site)
    pins = source_pins(site.store, [question])
    task = dict(owner="agent", beneficiary="lee", origin=origin, questions=[question], inputs=[],
                output="Index", check="Signed", reason="Find the record.")
    if origin == "explicit":
        task["requester"] = "pat"
    actor = task.get("requester", "system")
    key = plan.propose(actor, "index", task, pins)
    revision = dict(task, reviewer="pat")
    extra = site.store.write_entry("observation", "Separate issue", "pat")
    changed = source_pins(site.store, [question, extra])
    with pytest.raises(PermissionError):
        plan.revise("pat", "peer", key, key, revision, pins)
    with pytest.raises(PermissionError):
        plan.revise("lee", "scope", key, key, dict(revision, output="Full report"), pins)
    with pytest.raises(PermissionError):
        plan.revise("lee", "basis", key, key, revision, changed)

    wait = dict(reason="Pending release.", wake="Release confirmed.")
    pause = plan.event("system", "pause", key, key, "wait", **wait)
    head = plan.revise("lee", "designate", key, pause, revision, pins)
    assert plan.revise("lee", "designate", key, pause, revision, pins) == head
    with pytest.raises(PermissionError):
        plan.revise("lee", "replace", key, head, dict(revision, reviewer="lee"), pins)
    current = plan.view("lee")["tasks"][key]
    assert current["revision"] == head != key and current["state"] == "possible" and not _queue(site)
    assert current["wait"] == wait
    assert [event["actor"] for event in current["history"]] == [actor, "system", "lee"]
    assert current["history"][-1]["task"] == revision and current["sources"] == pins


def test_changed_event_receipt_cannot_be_replayed_or_cited(site):
    """Editing only task metadata invalidates the original acceptance even when its request bytes still match."""
    _bind(site)
    plan, _, task = _wait_target(site)
    key = plan.event("pat", "accept", task, task, "accept")
    pins = source_pins(site.store, [key])
    site.store.update_entry_metadata(key, "claim", "Rewritten.")
    before = site.store.store_path.read_bytes()

    with pytest.raises(ValueError):
        plan.event("pat", "accept", task, task, "accept")
    assert not current_sources(site.store, pins, "pat")
    assert site.store.store_path.read_bytes() == before


@pytest.mark.parametrize("field", ["origin", "plan_version", "workspace_id", "publication_operation",
                                   "publication_output"])
def test_damaged_wait_metadata_cannot_restore_prior_acceptance(site, field):
    """Losing a producer, workspace or publication binding cannot lift a hold on accepted work.
    An independently accepted task on the same question stays available after the index is rebuilt.
    """
    _bind(site)
    plan, question, task = _wait_target(site)
    accepted = plan.event("pat", "accept", task, task, "accept")
    other = dict(owner="lee", questions=[question], inputs=[], output="Index", check="Signed", reason="Find it.")
    sibling = plan.propose("system", "index", other, source_pins(site.store, [question]))
    plan.event("lee", "independent", sibling, sibling, "accept")
    wait = plan.event("system", "pause", task, accepted, "wait", reason="Pending.", wake="Confirmation")
    assert plan.view("lee")["tasks"][task]["wait"]["wake"] == "Confirmation"
    site.store.update_entry_metadata(wait, field, "changed")
    _restore(site)

    restored = Plan(site.store, site.workspace_id, site.config.users)
    tasks = restored.view("lee")["tasks"]

    assert set(tasks) == {sibling} and tasks[sibling]["state"] == "accepted"
    with pytest.raises(ValueError):
        restored.event("pat", "start", task, accepted, "start")


@pytest.mark.parametrize("action", ["read", "wait", "answer"])
def test_damaged_event_never_changes_consent_wait_or_question(site, action):
    """A changed acknowledgement cannot grant consent, a changed wait cannot release work and
    a changed answer cannot settle a question. An unrelated task must stay available after restore.
    """
    _bind(site)
    plan, question, task = _wait_target(site)
    untouched = plan.propose("system", "other", dict(owner="lee", questions=[question], inputs=[],
                             output="Index", check="Signed", reason="Find it."), source_pins(site.store, [question]))
    if action == "answer":
        report = site.store.write_entry("observation", "Available", "pat")
        event = plan.resolve("pat", "settle", question, question, action, reason="Signed.",
                             sources=source_pins(site.store, [question, report]))
        edits = {"reason": "Changed answer"}
    elif action == "wait":
        event = plan.event("pat", "pause", task, task, action, reason="Pending", wake="Confirmation")
        edits = {"wake": "2001-01-01T00:00:00Z"}
    else:
        event = plan.event("pat", "read", task, task, action)
        edits = {"action": "accept"}
    _restore(site, event, **edits)
    plan = Plan(site.store, site.workspace_id, site.config.users)
    view = plan.view("lee")
    assert view["tasks"][untouched]["state"] == "possible"
    if action == "answer":
        assert view["questions"][question]["state"] == "open" and "Changed answer" not in str(view)
    else:
        assert task not in view["tasks"]
        with pytest.raises(ValueError):
            plan.event("pat", "start", task, event, "start")


@pytest.mark.parametrize("damage", ["review", "consent"])
def test_unverified_prerequisite_cannot_authorize_a_job(site, monkeypatch, damage):
    """A changed rejection or a damaged acceptance below a real approval leaves the required copy
    missing. The existing request cannot authorize, admit or queue the dependent investigation.
    """
    # The synthetic batch dispatcher in _save uses this workspace identity.
    site.workspace_id = "site"
    _bind(site)
    plan, question, _ = _wait_target(site)
    pins = source_pins(site.store, [question])
    source = dict(owner="pat", reviewer="lee", questions=[question], inputs=[],
                  output="Checked copy", check="Signed", reason="Verify.")
    key = plan.propose("system", "check", source, pins)
    job = dict(owner="agent", beneficiary="lee", reviewer="pat", questions=[question], inputs=[["Checked copy"]],
               output="Index", check="Verified", reason="Allow lookup.", origin="inferred")
    target = plan.propose("system", "index", job, pins)
    (journal, step), = _save(site, monkeypatch, dict(_EMPTY, queue=[target]))
    _settings(site)
    accepted = plan.event("pat", "accept", key, key, "accept")
    started = plan.event("pat", "start", key, accepted, "start")
    report = site.store.write_entry("finding", "Copy attached", "pat")
    submitted = plan.event("pat", "submit", key, started, "submit", sources=source_pins(site.store, [report]))
    if damage == "review":
        rejected = plan.event("lee", "review", key, submitted, "reject", reason="Unsigned")
        _restore(site, rejected, action="approve")
    else:
        plan.event("lee", "review", key, submitted, "approve")
        assert planning_effects.authorized(site, site.config, journal, step)
        _restore(site, accepted, reason="Altered consent")

    tasks = Plan(site.store, site.workspace_id, site.config.users).view("lee")["tasks"]
    assert tasks[target]["missing"] == [["Checked copy"]] and not tasks[target]["satisfied_by"]
    assert not planning_effects.authorized(site, site.config, journal, step)
    site.drain()
    assert not _queue(site)


@pytest.mark.parametrize("damage", ["entry_type", "metadata"])
def test_wait_restore_uses_creation_receipt_even_without_current_label(site, monkeypatch, damage):
    """Losing one label on a binding must never turn a held job into an authorized one."""
    site.workspace_id = "site"
    _bind(site)
    from tests.components.networking.germination.test_planning_effects import _requests
    plan, journal, step = _requests(site, monkeypatch)
    key = step["task_id"]
    assert planning_effects.authorized(site, site.config, journal, step)
    last = plan.event("system", "review", key, key, "wait", reason="Owner review", wake="Confirmation")
    assert not planning_effects.authorized(site, site.config, journal, step)
    rows = [json.loads(line) for line in site.store.store_path.read_text().splitlines()]
    target, = [entry for entry in rows if entry["entry_id"] == last]
    target[damage] = "relationship" if damage == "entry_type" else {}
    restored = site.root / "restored" / "knowledge_store.jsonl"
    restored.parent.mkdir()
    restored.write_text("".join(json.dumps(row) + "\n" for row in rows))
    site.store = KnowledgeStore(restored, workspace_id=site.workspace_id, browser_config=lambda: site.config)

    assert not planning_effects.authorized(site, site.config, journal, step)


@pytest.mark.parametrize("mismatch", ["store", "config"])
def test_confirmed_incident_and_notice_require_the_same_workspace(site, mismatch):
    """A mismatched workspace can neither publish a confirmed blocker nor renew an earlier notice."""
    _bind(site)
    _settings(site, authorizers=["pat"], contacts={"lee": ["notice"]}, required_notices={"catalog": ["lee"]})
    _, question, _ = _wait_target(site)
    facts = dict(responsibility="catalog", description="Archive unavailable.", sources=source_pins(site.store, [question]))
    key = planning_effects.report_blocker(site, site.config, "pat", "original", **facts)
    notice = planning_effects._notice(site, key, "lee")
    request = planning_effects.notice_id(site.workspace_id, key, "lee")
    assert planning_effects.notice_current(site, site.config, request, notice)
    if mismatch == "store":
        site.store.workspace_id = "another"
    else:
        site.config.raw["project"] = {"workspace_id": "another"}
    before = site.store.store_path.read_bytes()
    assert not planning_effects.confirmed_blocker(site.store, site.workspace_id, key, "catalog", config=site.config)
    assert not planning_effects.notice_current(site, site.config, request, notice)
    with pytest.raises(PermissionError):
        planning_effects.report_blocker(site, site.config, "pat", "other", **facts)
    assert site.store.store_path.read_bytes() == before


@pytest.mark.parametrize("followup", ["reviewer", "invite"])
def test_later_contact_cannot_clear_a_damaged_hold(site, monkeypatch, followup):
    """A beneficiary designating a reviewer or an invitation cannot repair a damaged wait after restore."""
    from tests.components.networking.germination import test_planning_effects as jobs

    _bind(site)
    if followup == "reviewer":
        plan, question, _ = _wait_target(site)
        task = dict(owner="agent", beneficiary="lee", origin="inferred", questions=[question],
                    inputs=[], check="Independent signoff.", output="Index", reason="Check references.")
        pins = source_pins(site.store, [question])
        key = plan.propose("system", "index", task, pins)
    else:
        plan, _, step = jobs._requests(site, monkeypatch)
        site.drain()
        key = step["task_id"]
    head = plan.view("lee")["tasks"][key]["head"]
    wait = plan.event("system", "pause", key, head, "wait", reason="Pending.", wake="Confirmation")
    if followup == "reviewer":
        plan.revise("lee", "designate", key, wait, dict(task, reviewer="pat"), pins)
    else:
        plan.event("system", "invitation", key, wait, "invite")
    assert plan.view("lee")["tasks"][key]["wait"]["wake"] == "Confirmation"

    site.store.update_entry_metadata(wait, "origin", "changed")
    _restore(site)
    restored = Plan(site.store, site.workspace_id, site.config.users)
    tasks = restored.view("lee")["tasks"]
    if followup == "reviewer":
        if key in tasks:
            _save(site, monkeypatch, dict(_EMPTY, queue=[key]))
        _settings(site)
        site.drain()
    calls = []

    def investigate(scope):
        calls.append(scope.consumer)
        return site.store.write_entry("finding", "Index verified.", "system")

    assert jobs._run(site, investigate) == 0 and not calls
    assert key not in tasks


def test_correcting_a_withdrawal_label_cannot_reactivate_approval(site, monkeypatch):
    """A corrected producer label on the last permission must not revive an earlier grant."""
    from tests.components.networking.germination.test_planning_effects import _requests

    site.workspace_id = "site"
    _bind(site)
    _, journal, step = _requests(site, monkeypatch)
    _settings(site, authorizers=["pat"])
    grant = planning_effects.authorize_request(site, site.config, "pat", journal, step, allow=True)
    assert planning_effects.authorized(site, site.config, journal, step)
    withdrawal = planning_effects.authorize_request(site, site.config, "pat", journal, step, allow=False, head=grant)
    assert not planning_effects.authorized(site, site.config, journal, step)

    site.store.update_entry_metadata(withdrawal, "publication_operation", "changed")
    before = planning_effects.authorized(site, site.config, journal, step)
    site.store._index.rebuild()
    after = planning_effects.authorized(site, site.config, journal, step)
    site.drain()

    assert not _queue(site)
    assert not before and not after
    with pytest.raises(ValueError):
        planning_effects.authorize_request(site, site.config, "pat", journal, step, allow=True, head=grant)

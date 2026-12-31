"""Test contract: Signal admits and executes only the exact approved imported trial.

How: seal two scoped shelf checks, interrupt the real local queue and change one
grant at a time. A recording broker writes controlled, verifiable arithmetic.
Out of scope: model selection, live transports, confinement and remote release.
"""

import base64
from dataclasses import asdict
from datetime import datetime, timedelta
import json
from types import SimpleNamespace

import pytest

from opal.agentic_analysis.background_investigator import TaskScope
from opal.distributed import imported_trial_queue, trial_budget, trial_finding
from opal.distributed.linux_execution import BoundaryUnavailable
from opal.distributed.paired_trial_operator import PUBLISHED_PROCEDURE
from opal.distributed.relay_import import import_selected_page
from opal.distributed.relay_protocol import canonical, digest
from opal.distributed.session_release_basis import direction_receipt, snapshot_receipt
from opal.distributed.trial_selection import TrialConflict, carry_planned_trial, trial_choices, verify_planned_trial
from opal.knowledge.browser_basis import atomic_write
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.knowledge.planning import Plan, source_pins
from opal.networking import planning_jobs
from opal.networking.planning_context import LostClaim
from opal.networking.planning_effects import authorize_request, request_id
from opal.networking.planning_journal import _save_group, _save_manifest, read_decision
from opal.networking.pollinate_batch import publish_thread_updates
from opal.networking.session_direction import direction, in_flight_investigations
from opal.optimization.browser_reader import BrowserReader
from opal.session_integration import SessionManager
from opal.workspace import WorkspaceRegistry
from tests.components.networking.germination.historical_steps import seed_historical_job
from tests.components.networking.germination.thread_fixtures import _thread

pytestmark = pytest.mark.gate
DAY = "2026-12-14T08:00:00+00:00"
NEXT = "2026-12-15T08:00:00+00:00"
QUESTION = "How did shelf counts change?"
FILES = {"east": b"row,before,after\na,10,13\n", "west": b"row,before,after\nb,9,7\n"}


def _import(ctx, route):
    method = dict(purpose="Compare stock counts", inputs=["Shelf counts"], limits=["Paired rows"],
                  procedure=PUBLISHED_PROCEDURE, parameters={"after_offset": 0})
    references = dict(file_hashes=[digest(data) for data in FILES.values()], deps=[], links=[])
    raw = canonical(dict(type="finding", author="Pat", text="Compare the counts.", condition="Same shelf",
                         limitations="Paired counts", method=method, result=None, decision=None, **references))
    member = dict(site="other", workspace="inventory")
    event = dict(protocol=1, network="team", seq=1, page="check", version=digest(raw), kind="page",
                 review="approved", **member, **references)
    row = dict(commit="a" * 40, seq=1, digest=digest(canonical(event)), event=event)
    selected = dict(status="selected", reasons=["input"], body_b64=base64.b64encode(raw).decode(), **row)
    mirror = import_selected_page(ctx, "team", member, row, selected, confirmed_releases=[])
    feed = ctx.root / "relay-receiver" / digest(canonical(["stock", route]))
    feed.mkdir(parents=True)
    snapshot = dict(current=True, bindings={"other/inventory": "peer"}, peer={"complete_commit": row["commit"]})
    atomic_write(feed / "feeds.json", canonical(snapshot))
    return mirror, {key: event[key] for key in ("site", "workspace", "page", "version")}


def _step(ctx, name, address):
    plan = Plan(ctx.store, ctx.workspace_id, ctx.project_config.users)
    text = f"Check {name} shelf counts."
    request = dict(origin="explicit", requester="pat") if name == "east" else dict(origin="inferred")
    task = dict(owner="agent", beneficiary="lee", questions=[ctx.question], inputs=[], output=text,
                reason="Check inventory", check="Recompute change", reviewer="pat", **request)
    pins = source_pins(ctx.store, [ctx.question, ctx.thread, ctx.mirror])
    key = plan.propose(request.get("requester", "system"), name, task, pins)
    mirror_hash = digest(canonical(ctx.store.get_entry(ctx.mirror).to_dict()))
    grant = dict(id=name, name="measurements.csv", sha256=digest(FILES[name]))
    choice = dict(mirror=ctx.mirror, mirror_sha256=mirror_hash, address=address, dataset=grant,
                  question=QUESTION, comparison=text, guidance=digest(canonical([])))
    return dict(task_id=key, revision=key, purpose="job", actor="agent", step=text, beneficiary="lee",
                record_ids=[ctx.mirror], thread_id="thread-01", thread_entry_id=ctx.thread, imported_trial=choice)


def _seal(ctx, steps, name="count"):
    tasks = [row["task_id"] for row in steps]
    pins = source_pins(ctx.store, [ctx.thread, ctx.question, ctx.mirror, *tasks])
    group = dict(status="proposed", reason="Check both shelves", sources=pins, steps=steps,
                 tasks=tasks, questions=[ctx.question], proposals=[])
    with ctx.store.atomic_publication() as staged:
        key = _save_group(staged, ctx.workspace_id, name, 0, group, {})
        _save_manifest(staged, ctx.workspace_id, name, SimpleNamespace(key=name), "receipt", [key])
    return key


def _restart(ctx):
    ctx.store = KnowledgeStore(ctx.root / "knowledge_store.jsonl", hub_id="here", browser_config=lambda: ctx.project_config,
                               workspace_id=ctx.workspace_id, data_dir=ctx.data_dir)


def _workspace(folder):
    root = folder / "shelves"
    root.mkdir(parents=True)
    for name, data in FILES.items():
        (root / (name + ".csv")).write_bytes(data)
    route = dict(network="team", site="here", workspace="shelves")
    relay = dict(enabled=True, destination="stock", file_inputs=list(FILES), **route)
    policy = dict(mode="active", signal=True, agent_jobs={"lee": ["imported_trial"]})
    config = SimpleNamespace(users={"lee": {}, "pat": {}}, germinate={"enabled": True}, hub_id="here", project_objectives=[],
                             raw={"relay_import": relay, "planning": policy},
                             datasets={name: {"file": name + ".csv"} for name in FILES})
    ctx = SimpleNamespace(root=root, data_dir=root, workspace_id="shelves", project_config=config)
    _restart(ctx)
    ctx.mirror, address = _import(ctx, route)
    update, state = _thread(ctx.store, 1, priority=0, open_question=QUESTION, remaining_gap="",
                            evidence_ids=(ctx.mirror,))
    ctx.thread, = publish_thread_updates(ctx.store, (update,), (state,), ())
    ctx.question = ctx.store.write_entry("open_question", QUESTION, "pat")
    ctx.east, ctx.west = [_step(ctx, name, address) for name in FILES]
    ctx.journal = _seal(ctx, [ctx.east, ctx.west])
    return ctx


def _carry(ctx, step, now=DAY, **options):
    key = request_id(ctx.workspace_id, step)
    return carry_planned_trial(ctx, step, ctx.journal, key, now, **options)


def _claim(ctx, key):
    ctx.store.update_entry_metadata_fields(key, dict(investigation_status="executing", started_at=NEXT, planning_claim=1))
    return ctx.store.get_entry(key)


class _Broker:
    def __init__(self, ctx):
        self.ctx = ctx
        self.calls = []

    def run_imported_python(self, task, code, inputs, *, invocation):
        """Record one simulated successful broker response with before and after differences of +3 and −2."""
        name = inputs[1].identity
        self.calls.append((task, name, invocation))
        folder = self.ctx.root / "confined-trials" / invocation
        folder.mkdir(mode=0o700)
        value = {"east": 3, "west": -2}[name]
        result = dict(quantity="signed_median_change", unit="reading units", value=value, reason=None)
        outputs = {}
        for path, data in {"result": canonical(result), "stdout": b"", "stderr": b""}.items():
            atomic_write(folder / path, data)
            outputs[path] = dict(bytes=len(data), sha256=digest(data))
        pins = [dict(identity=item.identity, name=item.name, sha256=item.sha256) for item in inputs]
        receipt = dict(task_id=task, invocation=invocation, code_sha256=digest(code.encode()), inputs=pins,
                       opened_inputs=[item.identity for item in inputs], capture_status="complete", exit_code=0,
                       reason="declared_inputs_confined", outbound=[], observer_complete=True,
                       remote_input_unknown=False, outputs=outputs)
        atomic_write(folder / "receipt.json", canonical(receipt))


def _execute(ctx, task, broker):
    return imported_trial_queue.execute_imported_task(ctx, task, lambda _: broker, lambda: NEXT)


def test_two_trials_survive_replay_without_double_spending(tmp_path):
    """Two files for one beneficiary share a journal. Admit at most one per UTC day, then run each once.
    An explicit requester belongs only to the east shelf. Signal can carry both while Germinate is off.
    """
    ctx = _workspace(tmp_path)
    ctx.project_config.germinate["enabled"] = False
    before = ctx.store.get_entry(ctx.journal).to_dict()
    broker = _Broker(ctx)

    first, east = _carry(ctx, ctx.east)
    denied = _carry(ctx, ctx.west)
    _restart(ctx)
    second, west = _carry(ctx, ctx.west, NEXT)

    assert (first, denied, second) == ("admitted", ("daily_budget", None), "admitted")
    assert east != west
    for step, key, source, requester in [(ctx.east, east, "explicit", "pat"), (ctx.west, west, "inferred", None)]:
        assert _carry(ctx, step, NEXT) == ("already_admitted", key)
        task = _claim(ctx, key)
        request = request_id(ctx.workspace_id, step)
        assert task.metadata["publication_operation"] == "imported-trial:mycelium-plan:" + request
        assert (task.metadata["planning_request"], task.metadata["planning_journal"]) == (request, ctx.journal)
        scope = json.loads(task.content)["scope"]
        assert (scope["consumer"], scope["source"], scope["requested_by"]) == ("lee", source, requester)
        assert _execute(ctx, task, broker)
        assert not _execute(ctx, task, broker)
        finished = ctx.store.get_entry(key)
        finding = ctx.store.get_entry(finished.metadata["investigation_finding_id"])
        assert finding.metadata["planning_request"] == request
        assert finding.derived_from == [ctx.mirror, ctx.journal]
    assert [(task, name) for task, name, _ in broker.calls] == [(east, "east"), (west, "west")]
    assert len({invocation for _, _, invocation in broker.calls}) == 2
    assert ctx.store.get_entry(ctx.journal).to_dict() == before
    assert read_decision(ctx.store, ctx.workspace_id, "lee", ctx.journal)["steps"] == [ctx.east, ctx.west]


@pytest.mark.parametrize("boundary", ["manifest", "queue", "charge"])
def test_interruption_recovers_the_original_admission(tmp_path, monkeypatch, boundary):
    """Interrupt immediately after each durable write. Only a published task can spend a site allowance."""
    ctx = _workspace(tmp_path)
    original = trial_budget._charge

    class Interrupted(Exception):
        pass

    def interrupt(directory, intent):
        if boundary == "charge":
            original(directory, intent)
        raise Interrupted()

    def fence():
        if boundary == "manifest" and (ctx.root / "imported-trial-admissions").is_dir():
            if list((ctx.root / "imported-trial-admissions").iterdir()):
                raise LostClaim()

    with monkeypatch.context() as patch:
        patch.setattr(trial_budget, "_charge", interrupt)
        with pytest.raises(LostClaim if boundary == "manifest" else Interrupted):
            _carry(ctx, ctx.east, check=fence)
    _restart(ctx)
    trial_budget.recover_trial_charge(ctx)
    queued = ctx.store.read_work_queue("investigation", ("pending",))

    status, key = _carry(ctx, ctx.east)
    _, directory = trial_budget._site_directory(ctx)
    charges = list(directory.glob("on-*"))
    intents = list(directory.glob("key-*"))

    assert [task.entry_id for task in queued] == ([] if boundary == "manifest" else [key])
    assert status == ("admitted" if boundary == "manifest" else "already_admitted")
    assert len(charges) == len(intents) == 1 and charges[0].read_bytes() == intents[0].read_bytes()
    assert json.loads(charges[0].read_bytes())["operation"] == ctx.store.get_entry(key).metadata["publication_operation"]
    assert _carry(ctx, ctx.west) == ("daily_budget", None)


def test_conflicting_selection_and_ambiguous_identity_never_replace_a_grant(tmp_path):
    """Changing a comparison, substituting a sibling request, or resealing two choices for one key fails closed."""
    ctx = _workspace(tmp_path)
    status, key = _carry(ctx, ctx.east)
    assert status == "admitted"
    changed = dict(ctx.east, imported_trial=dict(ctx.east["imported_trial"], comparison="Use a different comparison"))
    second_request = request_id(ctx.workspace_id, ctx.west)
    ambiguous = _seal(ctx, [ctx.east, changed], "conflict")
    alternate = _seal(ctx, [ctx.east], "other")
    request = request_id(ctx.workspace_id, ctx.east)

    with pytest.raises(TrialConflict):
        _carry(ctx, changed)
    with pytest.raises(TrialConflict):
        carry_planned_trial(ctx, ctx.east, ctx.journal, second_request, NEXT)
    for journal in (ambiguous, alternate):
        with pytest.raises(TrialConflict):
            carry_planned_trial(ctx, ctx.east, journal, request, NEXT)

    queued, = ctx.store.read_work_queue("investigation", ("pending",))
    assert queued.entry_id == key
    assert imported_trial_queue._admission(ctx, queued)["selection"]["choice"] == ctx.east["imported_trial"]


def _change(ctx, change):
    config = ctx.project_config
    if change == "guidance":
        ctx.store.write_entry("decision", "Pause inventory checks.", "pat")
    elif change == "file grant":
        config.raw["relay_import"]["file_inputs"] = ["west"]
    elif change == "malformed grant":
        config.raw["relay_import"]["file_inputs"] = "northeast"
    elif change == "private file":
        config.datasets["east"].update(share_scope="private", source_user="lee")
    elif change == "file bytes":
        (ctx.root / "east.csv").write_bytes(FILES["west"])
    elif change == "capability":
        config.raw["planning"]["agent_jobs"]["lee"] = ["investigate"]
    elif change == "review":
        ctx.store.update_entry_metadata(ctx.mirror, "pending_review", True)
    elif change == "source version":
        ctx.store.update_entry_metadata(ctx.question, "need", "Count a different shelf?")
    elif change == "thread":
        update, state = _thread(ctx.store, 1, priority=0, open_question="", remaining_gap="",
                                previous_version=ctx.store.get_entry(ctx.thread).metadata["thread_state"]["version"],
                                evidence_ids=(ctx.mirror,))
        publish_thread_updates(ctx.store, (update,), (state,), ())
    elif change == "requester":
        del config.users["pat"]
    elif change == "beneficiary":
        del config.users["lee"]
    elif change == "observe":
        del config.raw["planning"]
    elif change == "pause":
        config.raw["planning"]["signal"] = False
    else:
        raise AssertionError(change)


@pytest.mark.parametrize("change", [
    "guidance", "file grant", "malformed grant", "private file", "file bytes", "capability", "review",
    "source version", "thread", "requester", "beneficiary", "pause", "observe",
])
def test_changed_basis_holds_before_admission_and_execution(tmp_path, change):
    """Any change must block admission, execution and replay. A string containing 'east' grants no file."""
    fresh = _workspace(tmp_path / "before")
    queued = _workspace(tmp_path / "after")
    status, key = _carry(queued, queued.east)
    assert status == "admitted"
    _change(fresh, change)
    _change(queued, change)
    _restart(queued)
    broker = _Broker(queued)

    initial = _carry(fresh, fresh.east)
    replay = _carry(queued, queued.east)
    executed = _execute(queued, _claim(queued, key), broker)

    assert initial == replay == ("held", None)
    assert not fresh.store.read_work_queue("investigation", ("pending",))
    assert executed is False and broker.calls == []
    assert queued.store.get_entry(key).metadata["investigation_status"] == "blocked"
    assert not any("germination_status" in item.metadata for item in queued.store.read_entries())


def test_scoped_authority_and_withdrawal(tmp_path):
    """Approval for the second request cannot authorize the first. Withdrawal blocks execution and replay."""
    ctx = _workspace(tmp_path)
    config = ctx.project_config
    config.raw["planning"]["authorizers"] = ["pat"]
    grant = authorize_request(ctx, config, "pat", ctx.journal, ctx.west, allow=True)
    assert _carry(ctx, ctx.east) == ("held", None)
    status, key = _carry(ctx, ctx.west)
    assert status == "admitted"
    authorize_request(ctx, config, "pat", ctx.journal, ctx.west, allow=False, head=grant)
    broker = _Broker(ctx)

    executed = _execute(ctx, _claim(ctx, key), broker)

    assert executed is False and broker.calls == []
    assert _carry(ctx, ctx.west, NEXT) == ("held", None)


def test_method_offers_respect_rollback_and_input_changes(tmp_path):
    """Only the real import and its two matching grants are offered. A removed activation pauses even after restart."""
    from opal.networking.planning_runtime import activate

    ctx = _workspace(tmp_path)
    activate(ctx, ctx.project_config)
    candidates = [ctx.question, ctx.mirror, "missing"]
    choices = trial_choices(ctx, candidates)
    assert list(choices) == [ctx.mirror]
    assert choices[ctx.mirror]["trial_inputs"] == [ctx.east["imported_trial"]["dataset"],
                                                  ctx.west["imported_trial"]["dataset"]]
    _change(ctx, "private file")
    assert trial_choices(ctx, candidates)[ctx.mirror]["trial_inputs"] == [ctx.west["imported_trial"]["dataset"]]

    del ctx.project_config.raw["planning"]
    _restart(ctx)

    assert trial_choices(ctx, candidates) == {}


@pytest.mark.parametrize("status", ["pending", "executing"])
def test_retired_job_cannot_hold_a_new_trial_after_restart(tmp_path, status):
    """An abandoned step for Lee survives restart as history and only the new approved job becomes in flight."""
    ctx = _workspace(tmp_path)
    step = dict(actor="agent", result_for="lee", record_ids=[ctx.question], thread_id="thread-01",
                step="Check the old counts.", reason="Compare prior inventory.")
    old = seed_historical_job(ctx.store, step, "old")
    ctx.store.update_entry_metadata_fields(old, dict(investigation_status=status))
    original = ctx.store.get_entry(old).to_dict()
    _restart(ctx)

    before = in_flight_investigations(ctx.store, {"thread-01"}, viewer=None)["thread-01"]
    outcome, key = _carry(ctx, ctx.east)
    after = in_flight_investigations(ctx.store, {"thread-01"}, viewer=None)["thread-01"]

    assert (before, outcome) == ((), "admitted")
    assert [job.entry_id for job in after] == [key]
    assert ctx.store.get_entry(old).to_dict() == original


@pytest.mark.parametrize("status", ["pending", "executing"])
def test_map_omits_retired_agent_work_and_preserves_its_outcome(tmp_path, status):
    """An unfinished job and its old proposal disappear from the map. A recorded failure stays readable."""
    ctx = _workspace(tmp_path)
    step = dict(actor="agent", result_for="lee", record_ids=[ctx.question], thread_id="thread-01",
                thread_entry_id=ctx.thread, step="Check the old counts.", reason="Compare prior inventory.")
    journal = ctx.store.write_entry("relationship", json.dumps(dict(steps=[step])), "system",
                                    metadata=dict(origin="germinate_decision"))
    key = seed_historical_job(ctx.store, step, journal)
    ctx.store.update_entry_metadata_fields(key, dict(investigation_status=status))
    _restart(ctx)
    reader = BrowserReader(ctx, "lee")

    work = reader.topic("thread-01")["work"]

    assert step["step"] not in [row.get("text") for row in work]
    with pytest.raises(KeyError, match="not_found"):
        reader.task(key)
    ctx.store.update_entry_metadata_fields(key, dict(investigation_status="failed"))
    assert reader.task(key)["state"] == "failed"


def _historical_admission(ctx):
    """Reconstruct an earlier single-choice journal, private receipt and site charge without a retired writer."""
    step = dict(ctx.east, reason="Check inventory", result_for="lee")
    row = dict(output_id="decision", entry_type="relationship", content=json.dumps(dict(steps=[step])),
               metadata={"origin": "germinate_decision"})
    journal, = ctx.store.publish("germinate-decision:retained", [row], source_user="system")
    operation = "imported-trial:germinate-step:" + journal
    key = ctx.store.publication_entry_id(operation, "task")
    choice = step["imported_trial"]
    scope = TaskScope(step["step"], "lee", step["reason"], [ctx.mirror], "moderate", "inferred", imported_trial=True)
    content = dict(pending_investigation=True, scope=asdict(scope))
    grant = dict(task_id=key, operation=operation, workspace=ctx.workspace_id, content=content,
                 mirror=dict(id=ctx.mirror, sha256=choice["mirror_sha256"]), datasets=[choice["dataset"]],
                 selection=dict(choice=choice, journal=journal, thread=step["thread_id"]),
                 invocation="retained", notebook=None, code="pass", code_sha256=digest(b"pass"))
    folder = ctx.root / "imported-trial-admissions"
    folder.mkdir(mode=0o700)
    atomic_write(folder / key, canonical(grant))
    metadata = dict(germinate_trial=True, thread_id=step["thread_id"], request_origin="imported_trial",
                    imported_admission_sha256=digest(canonical(grant)), investigation_status="pending",
                    system_generated=True, derived_from_user="lee")
    task = dict(output_id="task", entry_type="background_task", content=canonical(content).decode(), metadata=metadata)

    def publish():
        return ctx.store.publish(operation, [task], source_user="system", share_scope="private")[0]

    identity = digest(canonical([choice["address"], ctx.workspace_id, "east", digest(FILES["east"]), QUESTION.casefold()]))
    assert trial_budget.admit_once(ctx, identity, operation, lambda: datetime.fromisoformat(DAY), publish) == "admitted"
    return key, grant, scope


def test_retained_trial_stays_inert_and_preserves_its_site_charge(tmp_path):
    """An old admission remains readable after restart. Neither a direct launch nor a second charge is possible."""
    ctx = _workspace(tmp_path)
    key, grant, scope = _historical_admission(ctx)
    ctx.store.update_entry_metadata_fields(key, dict(investigation_status="executing", started_at=DAY))
    _restart(ctx)
    task = ctx.store.get_entry(key)
    broker = _Broker(ctx)

    executed = _execute(ctx, task, broker)
    duplicate = _carry(ctx, ctx.east, NEXT)

    assert not executed and not broker.calls
    assert duplicate == ("duplicate", None)
    assert imported_trial_queue._admission(ctx, task) == grant
    assert ctx.store.get_entry(key).to_dict() == task.to_dict()
    with pytest.raises(BoundaryUnavailable, match="retired_trial_operation"):
        imported_trial_queue.admit_imported_task(
            ctx, operation_id="germinate-step:another", scope=scope, mirror_id=ctx.mirror,
            mirror_sha256=grant["mirror"]["sha256"], datasets=grant["datasets"], code=grant["code"],
            selection=grant["selection"])


def test_recovery_skips_old_trial_without_losing_its_receipt(tmp_path):
    """An old, complete broker receipt remains readable while its stale pending marker cannot publish a finding."""
    ctx = _workspace(tmp_path)
    key, grant, scope = _historical_admission(ctx)
    inputs = imported_trial_queue._inputs(ctx, scope, grant["mirror"], grant["datasets"])
    (ctx.root / "confined-trials").mkdir(mode=0o700)
    _Broker(ctx).run_imported_python(key, grant["code"], inputs, invocation=grant["invocation"])
    receipt, pointer = imported_trial_queue._pointer(ctx, grant)
    ctx.store.update_entry_metadata_fields(key, dict(investigation_status="completed", imported_execution=pointer))
    marker = ctx.root / "imported-trial-admissions" / (key + ".finding-pending")
    atomic_write(marker, canonical({"task": key}))
    _restart(ctx)

    imported_trial_queue.recover_trial_findings(ctx)

    assert ctx.store.get_publication("paired-trial-finding:" + key, "finding") is None
    assert marker.is_file() and imported_trial_queue.resolve_imported_task_receipt(ctx, key) == dict(
        receipt, admission_policies={})


def _corrupt(ctx, key, change):
    if change == "journal":
        ctx.store.update_entry_metadata(key, "planning_journal", ctx.thread)
    elif change == "request":
        ctx.store.update_entry_metadata(key, "planning_request", request_id(ctx.workspace_id, ctx.west))
    elif change == "legacy override":
        ctx.store.update_entry_metadata(key, "trial_decision_journal", ctx.journal)
    elif change == "selection":
        path = ctx.root / "imported-trial-admissions" / key
        admission = json.loads(path.read_bytes())
        admission["selection"]["choice"] = ctx.west["imported_trial"]
        atomic_write(path, canonical(admission))
        ctx.store.update_entry_metadata(key, "imported_admission_sha256", digest(path.read_bytes()))
    elif change == "budget":
        _, directory = trial_budget._site_directory(ctx)
        charge, = directory.glob("on-*")
        reservation = json.loads(charge.read_bytes())
        atomic_write(charge, canonical(dict(reservation, operation="other-job")))
    else:
        raise AssertionError(change)


@pytest.mark.parametrize("change", ["journal", "request", "legacy override", "selection", "budget"])
def test_unproven_private_receipt_cannot_launch(tmp_path, change):
    """A substituted identity, sibling selection, legacy override or mismatched site charge fails closed."""
    ctx = _workspace(tmp_path)
    status, key = _carry(ctx, ctx.east)
    assert status == "admitted"
    _corrupt(ctx, key, change)
    _restart(ctx)
    task = _claim(ctx, key)
    broker = _Broker(ctx)

    with pytest.raises((ValueError, RuntimeError), match="untrusted_planned_trial|trial_receipt_changed|unverified_trial_charge"):
        verify_planned_trial(ctx, task)
    executed = _execute(ctx, task, broker)

    assert executed is False and broker.calls == []


def test_old_claim_and_ambiguous_invocation_never_launch_again(tmp_path):
    """A stale token cannot capture a replacement claim. An unknown saved attempt cannot run twice."""
    ctx = _workspace(tmp_path)
    status, key = _carry(ctx, ctx.east)
    assert status == "admitted"
    first = _claim(ctx, key)
    ctx.store.update_entry_metadata(key, "planning_claim", 2)
    broker = _Broker(ctx)

    first_result = _execute(ctx, first, broker)
    replacement = ctx.store.get_entry(key)
    invocation = imported_trial_queue._admission(ctx, replacement)["invocation"]
    folder = ctx.root / "confined-trials"
    folder.mkdir(mode=0o700, exist_ok=True)
    receipt = folder / invocation
    receipt.mkdir(mode=0o700, exist_ok=True)
    unknown = dict(task_id=key, invocation=invocation, capture_status="unknown", reason="interrupted")
    atomic_write(receipt / "receipt.json", canonical(unknown))
    second_result = _execute(ctx, replacement, broker)

    assert replacement.metadata["investigation_status"] == "executing"
    assert first_result is second_result is False and broker.calls == []
    assert ctx.store.get_entry(key).metadata["issue_code"] == "imported_execution_unconfirmed"


@pytest.mark.parametrize("revoked", [False, True])
def test_finding_recovery_revalidates_beneficiary_grant(tmp_path, monkeypatch, revoked):
    """Lose the finding write after completion, then restart and recover. The measured change of 3 is published
    without another launch while the beneficiary keeps the capability, and stays unpublished once it is revoked.
    """
    ctx = _workspace(tmp_path)
    status, key = _carry(ctx, ctx.east)
    assert status == "admitted"
    broker = _Broker(ctx)

    def interrupt(*unused):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(trial_finding, "persist_completed_trial_finding", interrupt)
        assert _execute(ctx, _claim(ctx, key), broker)
    marker = ctx.root / "imported-trial-admissions" / (key + ".finding-pending")
    assert marker.is_file()
    assert ctx.store.get_publication("paired-trial-finding:" + key, "finding") is None
    if revoked:
        _change(ctx, "capability")
    _restart(ctx)

    imported_trial_queue.recover_trial_findings(ctx)

    finding = ctx.store.get_publication("paired-trial-finding:" + key, "finding")
    recorded = ctx.store.get_entry(key).metadata.get("investigation_finding_id")
    assert len(broker.calls) == 1
    if revoked:
        assert finding is None and recorded is None
    else:
        assert finding is not None and recorded == finding.entry_id
        assert finding.metadata["trial_measurement"]["value"] == 3


def test_worker_reconciles_only_approved_trial_and_its_consumer(tmp_path):
    """The worker launches once, and only after the separate planning receipt. A replay changes nothing.
    The job is reported to Lee alone. Its finding is shared with project members, such as the reviewer Pat,
    and hidden from anyone outside the project.
    """
    from opal.networking import planning_jobs

    ctx = _workspace(tmp_path)
    config = ctx.project_config
    broker = _Broker(ctx)
    worker = SimpleNamespace(_now=lambda: datetime.fromisoformat(NEXT), _now_iso=lambda: NEXT, _stale_threshold=90,
                             _current_project_config=lambda *_: config, _build_investigator=lambda _: broker)
    status, key = _carry(ctx, ctx.east)
    assert status == "admitted"
    unadmitted = ctx.store.get_entry(key)
    assert not planning_jobs.ready(ctx, config, unadmitted, DAY)
    assert not planning_jobs.execute(worker, ctx, config, unadmitted) and not broker.calls
    assert ctx.store.get_entry(key).to_dict() == unadmitted.to_dict()
    request = request_id(ctx.workspace_id, ctx.east)
    admission = planning_jobs.admit(ctx, config, ctx.east, ctx.journal, request, DAY, lambda: None)
    queued = ctx.store.get_entry(key)
    assert admission == ("already_admitted", key) and planning_jobs.ready(ctx, config, queued, NEXT)

    completed = planning_jobs.execute(worker, ctx, config, queued)
    _restart(ctx)
    planning_jobs.recover_submissions(ctx, config)
    current = ctx.store.get_entry(key)
    task = Plan(ctx.store, ctx.workspace_id, config.users).view("lee")["tasks"][ctx.east["task_id"]]

    assert completed and len(broker.calls) == 1
    finding = current.metadata["investigation_finding_id"]
    assert task["state"] == "submitted" and list(task["submission"]) == [finding]
    assert planning_jobs.visible(ctx, config, current, "lee")
    assert not planning_jobs.visible(ctx, config, current, "pat")
    assert ctx.store.get_visible_entry(finding, "lee") and ctx.store.get_visible_entry(finding, "pat")
    assert ctx.store.get_visible_entry(finding, "visitor") is None
    assert not planning_jobs.execute(worker, ctx, config, queued)
    assert len(broker.calls) == 1 and ctx.store.get_entry(key).to_dict() == current.to_dict()


def _rebuild(ctx):
    _restart(ctx)
    ctx.store._index.ensure()
    ctx.store._index.rebuild()


@pytest.mark.parametrize("change", ["private", "remapped", "different grant", "invalid receipt"])
def test_worker_file_access_requires_the_exact_shared_admission(tmp_path, change):
    """Only a verified planned result can enter the shared plan after rebuilding the index.
    A rebuild alone keeps that permission. A private or remapped file, another shelf's grant
    or an altered admission removes it.
    """
    from opal.networking import planning_jobs

    ctx = _workspace(tmp_path)
    config = ctx.project_config
    request = request_id(ctx.workspace_id, ctx.east)
    status, task = planning_jobs.admit(ctx, config, ctx.east, ctx.journal, request, DAY, lambda: None)
    assert status == "admitted" and _execute(ctx, _claim(ctx, task), _Broker(ctx))
    key = ctx.store.get_entry(task).metadata["investigation_finding_id"]
    assert source_pins(ctx.store, [key])
    assert ctx.store.get_visible_entry(key, "visitor") is None
    _rebuild(ctx)
    assert ctx.store.get_visible_entry(key, "system") and source_pins(ctx.store, [key])
    if change == "private":
        config.datasets["east"].update(share_scope="private", source_user="lee")
    elif change == "remapped":
        config.datasets["east"]["file"] = "west.csv"
    elif change == "different grant":
        ctx.store.update_entry_metadata(key, "trial_file_grants", [dict(id="west", path="west.csv")])
    else:
        receipt = ctx.store.get_publication("mycelium-plan:admission:" + request, "job")
        ctx.store.update_entry_metadata(receipt.entry_id, "origin", "revoked")
    _rebuild(ctx)

    shared = ctx.store.get_visible_entry(key, "system")

    assert shared is None
    with pytest.raises(ValueError, match="unavailable"):
        source_pins(ctx.store, [key])


def _admit(ctx, step):
    request = request_id(ctx.workspace_id, step)
    status, key = planning_jobs.admit(ctx, ctx.project_config, step, ctx.journal, request, DAY, lambda: None)
    assert status == "admitted"
    return key


def _finish(ctx, key):
    broker = _Broker(ctx)
    worker = SimpleNamespace(_now=lambda: datetime.fromisoformat(NEXT), _now_iso=lambda: NEXT, _stale_threshold=90,
                             _current_project_config=lambda *_: ctx.project_config, _build_investigator=lambda _: broker)
    assert planning_jobs.execute(worker, ctx, ctx.project_config, ctx.store.get_entry(key))
    assert len(broker.calls) == 1
    return ctx.store.get_entry(key).metadata["investigation_finding_id"]


@pytest.mark.parametrize("before,after,launches,completed", [(90, 0, 0, False), (0, 90, 1, False), (0, 89, 1, True)],
                         ids=["expired before launch", "expired after launch", "still held"])
def test_expired_worker_cannot_publish_or_relaunch(tmp_path, before, after, launches, completed):
    """Let the given seconds of a 90-second claim pass before or after the broker call. An expired claim publishes
    nothing, and only a post-launch expiry can leave an unconfirmed attempt. One second less completes the same run.
    Replaying the original claim or the queued job never launches again. Only the first run is slow to launch, so a
    replay that wrongly took a new claim would have time to reach the broker.
    """
    ctx = _workspace(tmp_path)
    key = _admit(ctx, ctx.east)
    clock = SimpleNamespace(now=datetime.fromisoformat(NEXT))
    claims = []

    class SlowBroker(_Broker):
        def run_imported_python(self, *args, **options):
            super().run_imported_python(*args, **options)
            clock.now += timedelta(seconds=after)

    broker = SlowBroker(ctx)

    def build(unused):
        if not claims:
            clock.now += timedelta(seconds=before)
        claims.append(ctx.store.get_entry(key))
        return broker

    worker = SimpleNamespace(_now=lambda: clock.now, _now_iso=lambda: clock.now.isoformat(), _stale_threshold=90,
                             _current_project_config=lambda *_: ctx.project_config, _build_investigator=build)
    queued = ctx.store.get_entry(key)

    result = planning_jobs.execute(worker, ctx, ctx.project_config, queued)

    assert result is completed and len(broker.calls) == launches
    assert (ctx.store.get_publication("paired-trial-finding:" + key, "finding") is not None) is completed
    assert not _execute(ctx, claims[0], broker)
    assert not planning_jobs.execute(worker, ctx, ctx.project_config, queued)
    assert len(broker.calls) == launches
    assert (ctx.store.get_publication("paired-trial-finding:" + key, "finding") is not None) is completed


def _greeting(ctx, viewer, *, at=NEXT):
    session = SessionManager(ctx.store, {}, [], ctx.root / "sessions", workspace_id=ctx.workspace_id,
                             workspace_root=ctx.root, project_config=ctx.project_config,
                             clock=lambda: datetime.fromisoformat(at) + timedelta(minutes=1))
    return session.start_session(viewer)


def _direction(ctx, viewer):
    captured = []
    block = direction(ctx.store, objectives=[], user_id=viewer, referenced_entry_ids=[],
                      capture=lambda block, sources: captured.append(sources))
    return block["open_threads"][0]["in_flight"], direction_receipt(ctx.store, viewer, block, captured[0])


@pytest.mark.parametrize("shelf", ["east", "west"])
def test_private_pending_job_uses_registry_inputs_and_consumer(tmp_path, shelf):
    """A reloaded workspace resolves the configured inputs even with decoys at its store.
    Lee sees Pat's request or inferred work, Pat sees neither queue, and private direction cannot be released.
    """
    ctx = _workspace(tmp_path)
    step = getattr(ctx, shelf)
    key = _admit(ctx, step)
    inputs = tmp_path / "inputs"
    (inputs / ctx.workspace_id).mkdir(parents=True)
    for name in FILES:
        path = ctx.root / (name + ".csv")
        path.rename(inputs / ctx.workspace_id / path.name)
        path.write_bytes(b"decoy")
    registry = WorkspaceRegistry(tmp_path, build_tool_executors=lambda *args, **kwargs: {}, tool_definitions=[],
                                 project_config=ctx.project_config, data_inputs_root=inputs)
    loaded = registry.get(ctx.workspace_id)
    greeting = _greeting(loaded, "lee")
    pending, receipt = _direction(loaded, "lee")

    assert step["step"] in greeting
    assert ("Pat's investigation" if shelf == "east" else "the team's open work") in greeting
    assert pending == [{"for": "lee", "what": step["step"]}]
    assert any(row["id"] == key and row["scope"] == "private" for row in receipt["sources"])
    assert BrowserReader(loaded, "lee").task(key)["state"] == "pending"
    pending_work = BrowserReader(loaded, "lee").topic("thread-01")["work"]
    assert any(row.get("task_id") == key and row.get("text") == step["step"] for row in pending_work)
    assert {row["text"] for row in pending_work if "text" in row} == {ctx.east["step"], ctx.west["step"]}
    assert loaded.store.get_visible_entry(key, "lee") is None
    assert step["step"] not in _greeting(loaded, "pat") and not _direction(loaded, "pat")[0]
    with pytest.raises(KeyError, match="not_found"):
        BrowserReader(loaded, "pat").task(key)
    loaded.project_config.raw["relay_import"]["file_inputs"] = []
    assert step["step"] not in _greeting(loaded, "lee") and not _direction(loaded, "lee")[0]
    with pytest.raises(KeyError, match="not_found"):
        BrowserReader(loaded, "lee").task(key)
    assert not BrowserReader(loaded, "lee").topic("thread-01")["work"]
    job, = in_flight_investigations(loaded.store, {"thread-01"}, viewer=None)["thread-01"]
    assert job.entry_id == key


@pytest.mark.parametrize("approved", [False, True])
def test_completed_job_survives_review_and_delivers_once(tmp_path, approved):
    """Before or after Pat accepts the report, a fresh Lee session sees the completed finding once."""
    ctx = _workspace(tmp_path)
    key = _admit(ctx, ctx.east)
    assert "Pat's investigation is queued" in _greeting(ctx, "lee", at=DAY)
    finding = _finish(ctx, key)
    if approved:
        ctx.store.update_entry_metadata(finding, "pending_review", False)
        plan = Plan(ctx.store, ctx.workspace_id, ctx.project_config.users)
        task = plan.view("pat")["tasks"][ctx.east["task_id"]]
        plan.event("pat", "accept-result", task["id"], task["head"], "approve")
    _restart(ctx)
    text = ctx.store.get_entry(finding).content
    greeting = _greeting(ctx, "lee")

    assert text in greeting and "pat requested" in greeting
    assert ("Pending review" in greeting) is not approved
    assert text not in _greeting(ctx, "lee") and text not in _greeting(ctx, "pat")
    assert BrowserReader(ctx, "lee").task(key)["result_record_id"] == finding
    assert trial_finding.trial_material(ctx, key).measurement["value"] == 3
    assert not planning_jobs.ready(ctx, ctx.project_config, ctx.store.get_entry(key), NEXT)
    with pytest.raises(KeyError, match="not_found"):
        BrowserReader(ctx, "pat").task(key)


@pytest.mark.parametrize("change", ["file grant", "permission", "file bytes", "requester", "capability", "private file"])
def test_withdrawal_hides_finding_and_dependent_records(tmp_path, change):
    """Withdraw one authorization after publication and restart. No reader, inherited record or export can reuse it."""
    ctx = _workspace(tmp_path)
    config = ctx.project_config
    config.raw["planning"]["authorizers"] = ["pat"]
    grant = authorize_request(ctx, config, "pat", ctx.journal, ctx.east, allow=True)
    key = _admit(ctx, ctx.east)
    finding = _finish(ctx, key)
    prior = ctx.store.get_entry(finding)
    dependent = ctx.store.write_entry("finding", "Aisle total", "lee", derived_from=[finding])
    assert ctx.store.get_visible_entry(dependent, "lee") and source_pins(ctx.store, [finding])
    if change == "permission":
        authorize_request(ctx, config, "pat", ctx.journal, ctx.east, allow=False, head=grant)
    else:
        _change(ctx, change)
    assert ctx.store.get_visible_entry(finding, "lee") is None
    _restart(ctx)

    for viewer in ("lee", "pat", "system"):
        assert ctx.store.get_visible_entry(finding, viewer) is None
        assert ctx.store.get_visible_entry(dependent, viewer) is None
        assert {finding, dependent}.isdisjoint(entry.entry_id for entry in ctx.store.read_entries(viewer=viewer))
    assert snapshot_receipt(ctx.store, "lee", {finding: prior}, prior.content.encode())["unknown"]
    assert prior.content not in _greeting(ctx, "lee")
    with pytest.raises(KeyError, match="not_found"):
        BrowserReader(ctx, "lee").record(finding)
    with pytest.raises(KeyError, match="not_found"):
        BrowserReader(ctx, "lee").task(key)
    with pytest.raises((PermissionError, ValueError)):
        imported_trial_queue.resolve_imported_task_receipt(ctx, key)
    with pytest.raises((PermissionError, ValueError)):
        trial_finding.trial_material(ctx, key)


def test_reader_reopens_the_granted_file_without_launch_inputs(tmp_path, monkeypatch):
    """A read reuses the exact file digest until replacement. Losing a workspace binding denies even identical bytes."""
    ctx = _workspace(tmp_path)
    key = _admit(ctx, ctx.east)
    task = ctx.store.get_entry(key)

    def unexpected_materialization(*args):
        raise AssertionError("Status read requested launch bytes")

    monkeypatch.setattr(imported_trial_queue, "_inputs", unexpected_materialization)
    assert planning_jobs.visible(ctx, ctx.project_config, task, "lee")
    path = ctx.data_dir / "east.csv"
    atomic_write(path, FILES["east"].replace(b"13", b"12"))
    assert not planning_jobs.visible(ctx, ctx.project_config, task, "lee")
    atomic_write(path, FILES["east"])
    assert planning_jobs.visible(ctx, ctx.project_config, task, "lee")
    ctx.store = KnowledgeStore(ctx.root / "knowledge_store.jsonl", hub_id="here", browser_config=lambda: ctx.project_config)
    assert not planning_jobs.visible(ctx, ctx.project_config, task, "lee")

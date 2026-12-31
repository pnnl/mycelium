"""Test contract: a selected imported method may become one authorized, confined investigation.

How: receive a real local relay page, inspect the planner request and carry a scripted choice through Signal.
Out of scope: model judgment, deployment confinement and remote publication.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import base64
import json
from types import SimpleNamespace

import pytest

from opal.knowledge.browser_basis import canonical, sha256
from opal.knowledge.planning import source_pins
from opal.networking.germinate_planner import build_snapshot, propose
from opal.networking.planning_effects import request_id
from opal.networking.planning_journal import _commit, read_decision
from opal.networking.planning_wake import Wake
from opal.networking.session_direction import in_flight_investigations
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.distributed.paired_trial_operator import PUBLISHED_PROCEDURE, run
from opal.networking.pollinate_batch import _evidence_item
from opal.distributed.relay_receiver import receive_workspace_pages
from opal.distributed.trial_budget import admit_once
from opal.distributed.trial_selection import carry_planned_trial, verify_planned_trial
from test_relay_exchange import Network, push
from tests.components.networking.germination.thread_fixtures import _publish_threads, _thread

pytestmark = pytest.mark.gate
DAY = datetime(2026, 1, 10, 12, tzinfo=timezone.utc)
DATA = b"row,before,after\na,10,13\nb,10,18\nc,8,19\n"


def workspace(root, name="ws-b"):
    folder = root / name
    folder.mkdir(exist_ok=True)
    settings = dict(enabled=True, network="network", site="b", workspace=name, destination="local",
                    file_inputs=["paired", "private"])
    policy = dict(mode="active", signal=True, agent_jobs={"ana": ["imported_trial"]})
    config = SimpleNamespace(raw={"relay_import": settings, "planning": policy}, users={"ana": {}},
                             germinate={"enabled": True},
                             datasets={"paired": {"file": "paired.csv"},
                                       "private": {"file": "private.csv", "share_scope": "private", "source_user": "ana"}})
    store = KnowledgeStore(str(folder / "knowledge_store.jsonl"), hub_id="b", browser_config=lambda: config,
                           workspace_id=name, data_dir=folder)
    return SimpleNamespace(root=folder, store=store, workspace_id=name, data_dir=folder, project_config=config)


def publish_method(network, limits, offset):
    method = dict(purpose="Estimate signed change", inputs=["Integer before and after pairs"],
                  procedure=PUBLISHED_PROCEDURE, limits=[limits], parameters={"after_offset": offset})
    page = dict(type="finding", author="Ann", text="Compare the paired readings.", condition="One row per pair.",
                limitations="Applies to this input.", method=method, result=None, decision=None, deps=[], links=[],
                file_hashes=[sha256(DATA)])
    raw = canonical(page)
    event = dict(protocol=1, network="network", site="a", workspace="ws-a", page=f"local-method-{offset}",
                 version=sha256(raw), kind="page", review="unreviewed", file_hashes=page["file_hashes"], deps=[], links=[])
    proposed = network.sender.request("publish", dict(action="prepare", publication_id=event["page"],
                                      event=event, body_b64=base64.b64encode(raw).decode()))
    network.sender.request("publish", push(proposed))


def selection_case(tmp_path, limits="Stop for incomplete pairs.", *, offsets=(1,)):
    network = Network(tmp_path.resolve())
    ctx = workspace(tmp_path)
    for name in ("paired", "private"):
        (ctx.root / (name + ".csv")).write_bytes(DATA)
    for offset in offsets:
        publish_method(network, limits, offset)
    assert receive_workspace_pages(ctx, client=network.receiver)
    mirrors = ctx.store.read_entries(entry_type="finding")
    ctx.methods = {m.metadata["method"]["parameters"]["after_offset"]: m.entry_id for m in mirrors}
    assert set(ctx.methods) == set(offsets)
    thread = _thread(ctx.store, 1, priority=1, open_question="Does the paired change reproduce?",
                     remaining_gap="Evaluate paired readings.", evidence_ids=tuple(ctx.methods.values()))
    _publish_threads(ctx.store, [thread])
    ctx.thread = ctx.store.publication_entry_id("thread-version:" + thread[1].version, "thread")
    ctx.method = ctx.methods[1]
    ctx.trigger = ctx.method
    ctx.question = ctx.store.write_entry("open_question", thread[1].open_question, "ana")
    return ctx


def _snapshot(ctx):
    sources = source_pins(ctx.store, [ctx.thread, ctx.trigger])
    wake = Wake("local", "batch", sources, (), {"new_entry_ids": [ctx.trigger]})
    return wake, build_snapshot(ctx, ctx.project_config, [wake], DAY.isoformat())


def _answer(ctx, file="paired"):
    instruction = dict(owner="agent", beneficiary="ana", reviewer="ana", questions=[ctx.question],
                       inputs=[], output="Signed change.", check="Recompute the change for complete pairs.")
    trial = dict(method=ctx.method, input=file, comparison="Compare to the released quantity.")
    task = dict(ref="compare", action="add", sources=[ctx.method], thread_entry_id=ctx.thread,
                reason="Settle the local reproducibility question.", instruction=instruction, imported_trial=trial)
    return dict(questions=[], tasks=[task], queue=["compare"])


def _journal(ctx, answer):
    wake, snapshot = _snapshot(ctx)
    calls = []

    def complete(prompt, schema, stage):
        calls.append(prompt)
        return answer

    result, proof = propose(snapshot, complete)
    claim = SimpleNamespace(check=lambda: None, clock=lambda: DAY)
    prepared = dict(request="local", snapshot=snapshot, answer=result, proof=proof)
    status, keys = _commit(ctx, wake, claim, prepared)
    prompt, = calls
    return status, keys, prompt


def _choice(ctx):
    status, keys, prompt = _journal(ctx, _answer(ctx))
    assert status == "proposed"
    journal, = keys
    step, = read_decision(ctx.store, ctx.workspace_id, "system", journal)["steps"]
    return step, journal, prompt


def _carry(ctx, step, journal):
    return carry_planned_trial(ctx, step, journal, request_id(ctx.workspace_id, step), DAY.isoformat())


def test_selected_method_pins_shared_bytes_and_surfaces_in_flight(tmp_path):
    """The planner sees a complete method and only its matching shared file. Replay finds the same private task."""
    ctx = selection_case(tmp_path)
    row, journal, prompt = _choice(ctx)

    status, key = _carry(ctx, row, journal)
    replay = _carry(ctx, row, journal)

    mirror = ctx.store.get_entry(ctx.method)
    assert "Ann @ a/ws-a" in _evidence_item(mirror).summary and "Stop for incomplete pairs." in prompt
    assert '"private"' not in prompt and row["imported_trial"]["mirror"] == ctx.method
    assert (status, replay) == ("admitted", ("already_admitted", key))
    task, = ctx.store.read_work_queue("investigation", ("pending",))
    assert task.entry_id == key and task.share_scope == "private"
    manifest = json.loads((ctx.root / "imported-trial-admissions" / key).read_bytes())
    assert (manifest["mirror"]["id"], manifest["datasets"], manifest["selection"]["journal"]) == (
        ctx.method, [dict(id="paired", name="measurements.csv", sha256=sha256(DATA))], journal)
    jobs = in_flight_investigations(ctx.store, {row["thread_id"]}, viewer=None)[row["thread_id"]]
    assert [job.entry_id for job in jobs] == [key]


@pytest.mark.parametrize("choice", ["generic", "private", "no change"])
def test_method_choice_requires_a_matching_file_and_explicit_intent(tmp_path, choice):
    """An unspecified method or private matching copy is held. A deliberate no-change produces no request."""
    ctx = selection_case(tmp_path)
    answer = _answer(ctx, "private" if choice == "private" else "paired")
    if choice == "generic":
        del answer["tasks"][0]["imported_trial"]
    elif choice == "no change":
        answer = dict(questions=[], tasks=[], queue=[])

    status, keys, _ = _journal(ctx, answer)

    assert status == ("no_change" if choice == "no change" else "held")
    assert not any(json.loads(ctx.store.get_entry(key).content)["steps"] for key in keys)
    assert not ctx.store.read_work_queue("investigation", ("pending",))


@pytest.mark.parametrize("change", ["missing", "different", "private", "qualified", "disabled", "decision"])
def test_changed_authority_holds_a_saved_choice(tmp_path, change):
    """Changing file access, method evidence, Signal or guidance after selection holds the saved step."""
    ctx = selection_case(tmp_path)
    row, journal, _ = _choice(ctx)
    if change == "missing":
        (ctx.root / "paired.csv").unlink()
    elif change == "different":
        (ctx.root / "paired.csv").write_bytes(DATA + b"d,1,9\n")
    elif change == "private":
        ctx.project_config.datasets["paired"].update(share_scope="private", source_user="ana")
    elif change == "qualified":
        ctx.store.update_entry_metadata_fields(ctx.method, {"basis_changed": True})
    elif change == "disabled":
        ctx.project_config.raw["planning"]["signal"] = False
    else:
        ctx.store.write_entry("decision", "Pause analysis of paired readings.", "ana")

    assert _carry(ctx, row, journal) == ("held", None)
    assert not ctx.store.read_work_queue("investigation", ("pending",))


def test_late_limit_and_procedure_reach_the_planner_intact(tmp_path):
    """Keep the full procedure, offset and restriction beyond 500 characters when the whole request fits."""
    limits = "Read together. " * 40 + "Only use the withheld controls."
    ctx = selection_case(tmp_path, limits)

    row, journal, prompt = _choice(ctx)

    records = json.loads(prompt.split("\n", 1)[1])["data"]["records"]
    evidence = records[ctx.method]["text"]
    assert limits in evidence and all(line in evidence for line in PUBLISHED_PROCEDURE)
    assert '"after_offset":1' in evidence and _carry(ctx, row, journal)[0] == "admitted"


def test_earlier_method_is_offered_for_a_new_local_update(tmp_path):
    """A later version that adds only a local finding can still select the first version's shared method."""
    ctx = selection_case(tmp_path)
    prior = ctx.store.get_entry(ctx.thread).metadata["thread_state"]
    ctx.trigger = ctx.store.write_entry("finding", "A second reader confirms the file match.", "ana")
    update = _thread(ctx.store, 1, priority=1, open_question=prior["open_question"],
                     remaining_gap=prior["remaining_gap"], evidence_ids=(ctx.trigger,), previous_version=prior["version"])
    _publish_threads(ctx.store, [update])
    ctx.thread = ctx.store.publication_entry_id("thread-version:" + update[1].version, "thread")

    row, journal, prompt = _choice(ctx)

    data = json.loads(prompt.split("\n", 1)[1])["data"]
    assert ctx.method not in data["triggers"][0]["sources"]
    assert data["records"][ctx.thread]["trial_inputs"] == {ctx.method: ["paired"]}
    assert _carry(ctx, row, journal)[0] == "admitted"


def test_comparison_pins_both_methods_but_runs_only_the_selected_offset(tmp_path):
    """Cite offsets one and three, select three, and expose only that mirror and the file to execution."""
    ctx = selection_case(tmp_path, offsets=(1, 3))
    answer = _answer(ctx)
    task = answer["tasks"][0]
    task["sources"] = [ctx.methods[1], ctx.methods[3]]
    task["imported_trial"]["method"] = ctx.methods[3]
    task["imported_trial"]["comparison"] = "Apply offset three and compare to the offset-one reference."

    status, keys, prompt = _journal(ctx, answer)

    assert status == "proposed"
    journal, = keys
    group = read_decision(ctx.store, ctx.workspace_id, "system", journal)
    row, = group["steps"]
    records = json.loads(prompt.split("\n", 1)[1])["data"]["records"]
    assert set(ctx.methods.values()) <= group["sources"].keys()
    for offset, key in ctx.methods.items():
        assert records[ctx.thread]["trial_inputs"][key] == ["paired"]
        assert f'"after_offset":{offset}' in records[key]["text"]
    disposition, key = _carry(ctx, row, journal)
    assert disposition == "admitted"
    queued = ctx.store.get_entry(key)
    assert json.loads(queued.content)["scope"]["required_data"] == [ctx.methods[3]]
    mirror, data = verify_planned_trial(ctx, queued, now=DAY.isoformat())
    assert (mirror.identity, data.identity) == (ctx.methods[3], "paired")
    assert json.loads(mirror.data)["metadata"]["method"]["parameters"] == {"after_offset": 3}
    ctx.store.update_entry_metadata_fields(ctx.methods[1], {"basis_changed": True})
    assert _carry(ctx, row, journal) == ("held", None)


def test_explicit_selection_requires_its_own_citation(tmp_path):
    """Citing only the offset-one reference cannot authorize the offset-three method even when both are shown."""
    ctx = selection_case(tmp_path, offsets=(1, 3))
    answer = _answer(ctx)
    answer["tasks"][0]["imported_trial"]["method"] = ctx.methods[3]

    status, keys, _ = _journal(ctx, answer)

    assert status == "held" and not json.loads(ctx.store.get_entry(keys[0]).content)["steps"]


@pytest.mark.parametrize("mode", ["implicit", "observe", "signal paused"])
def test_observation_can_propose_without_authorizing_a_launch(tmp_path, mode):
    """The old enable switch alone, observation or paused Signal allows a proposal and grants no execution."""
    ctx = selection_case(tmp_path)
    if mode == "implicit":
        del ctx.project_config.raw["planning"]
    elif mode == "observe":
        ctx.project_config.raw["planning"]["mode"] = "observe"
    else:
        ctx.project_config.raw["planning"]["signal"] = False

    row, journal, prompt = _choice(ctx)

    assert '"paired"' in prompt and row["imported_trial"]["dataset"]["id"] == "paired"
    assert _carry(ctx, row, journal) == ("held", None)
    assert not ctx.store.read_work_queue("investigation", ("pending",))


def budget(ctx, key, day, publish=None):
    operation = "imported-trial:" + key
    def write():
        task, = ctx.store.publish(operation, [dict(output_id="task", entry_type="background_task",
                                 content="{}", metadata={})], source_user="system", share_scope="private")
        return task
    return admit_once(ctx, key, operation, lambda: day, publish or write)


def test_site_budget_survives_competing_workspaces_restart_and_rollover(tmp_path):
    """Two workspaces race for one site slot; only the next UTC day allows the independent losing task."""
    sites = [workspace(tmp_path, "left"), workspace(tmp_path, "right")]
    with ThreadPoolExecutor(2) as pool:
        attempts = list(pool.map(lambda ctx: budget(ctx, ctx.workspace_id, DAY), sites))
    winner, loser = attempts.index("admitted"), attempts.index("daily_budget")
    restarted = [workspace(tmp_path, ctx.workspace_id) for ctx in sites]
    assert budget(restarted[winner], sites[winner].workspace_id, DAY + timedelta(days=1)) == "already_admitted"
    assert budget(restarted[loser], sites[loser].workspace_id, DAY + timedelta(days=1)) == "admitted"


@pytest.mark.parametrize("published", [False, True])
def test_interrupted_site_admission_charges_only_a_durable_task(tmp_path, published):
    """After a crash, another workspace can take the slot exactly when the first task was never published."""
    first, second = workspace(tmp_path, "first"), workspace(tmp_path, "second")
    def crash():
        if published:
            first.store.publish("imported-trial:first", [dict(output_id="task", entry_type="background_task",
                                content="{}", metadata={})], source_user="system", share_scope="private")
        raise InterruptedError
    with pytest.raises(InterruptedError):
        budget(first, "first", DAY, crash)
    assert budget(second, "second", DAY) == ("daily_budget" if published else "admitted")


@pytest.mark.parametrize(("offset", "data", "value"), [(1, DATA, 7), (3, DATA, 5), (1, DATA + b"d,1,\n", None)])
def test_fixed_operator_reads_offset_and_writes_exact_canonical_output(tmp_path, offset, data, value):
    """Changing only the mirror offset changes the measured value; a missing pair yields an explicit null."""
    mirror, csv, output = [tmp_path / name for name in ("mirror", "csv", "output")]
    mirror.write_bytes(canonical({"metadata": {"method": {"procedure": PUBLISHED_PROCEDURE,
                                                           "parameters": {"after_offset": offset}}}}))
    csv.write_bytes(data)
    run(mirror, csv, output)
    assert output.read_bytes() == canonical(dict(quantity="signed_median_change", unit="reading units", value=value,
                                                  reason="incomplete_pair" if value is None else None))


def test_duplicate_key_keeps_original_consumption_but_correction_has_a_new_day(tmp_path):
    """A second journal cannot spend another day on the same work; a different method version can use it."""
    ctx = workspace(tmp_path)
    assert budget(ctx, "original", DAY) == "admitted"
    unexpected = lambda: pytest.fail("The duplicate or over-budget task reached the queue")
    assert admit_once(ctx, "original", "imported-trial:replay", lambda: DAY + timedelta(days=1),
                      unexpected) == "duplicate"
    assert admit_once(ctx, "corrected", "imported-trial:corrected", lambda: DAY, unexpected) == "daily_budget"
    assert budget(ctx, "corrected", DAY + timedelta(days=1)) == "admitted"

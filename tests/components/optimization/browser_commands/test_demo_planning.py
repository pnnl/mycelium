"""Test contract: the isolated live demo uses current planning and an authorized owner review,
and keeps the credit the owner earns by answering that review.

How: use synthetic publications and scripted SDK replies to examine the sealed proposal,
delivery receipts, scoped browser projection and offline recording.
Out of scope: scientific merit, credentials and real model behavior.
"""

import hashlib
import json
from types import SimpleNamespace

import pytest
import yaml

from opal import core_utils
from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.inbox import InboxStore
from opal.networking.planning_delivery import committed_intent
from opal.networking.planning_journal import read_decision
from opal.optimization import science_demo_source
from opal.optimization.browser_commands import apply_browser_command
from opal.optimization.browser_record_reader import record_token
from opal.optimization.impact_live_calls import RELEASE_MODEL
from opal.optimization.impact_live_demo import run_live_case
from opal.optimization.impact_presentation import apply_action
from opal.optimization.impact_projection import main_view
from opal.optimization.science_demo_catalog import ScienceDemoCatalog, WORKSPACES
from opal.optimization.science_workspace import CONTRIBUTOR, OWNER

pytestmark = pytest.mark.gate


def _world(root, monkeypatch):
    def stage(source, destination):
        store = KnowledgeStore(destination)
        for name in ("lipid_comparison", "proteomics_pca"):
            output = dict(output_id=name, entry_type="observation", content="Synthetic source " + name)
            key, = store.publish("demo-fixture", [output], source_user=CONTRIBUTOR)
            monkeypatch.setitem(science_demo_source.EVIDENCE_IDS, name, key)

    source = root / "source"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.touch()
    monkeypatch.setattr(science_demo_source, "stage_science_evidence", stage)
    monkeypatch.setattr(core_utils, "_usage_ledger_path", lambda: None)
    monkeypatch.setattr(core_utils, "_log_prompt", lambda *args, **kwargs: None)
    monkeypatch.setattr(core_utils, "_BEDROCK_MODEL", RELEASE_MODEL)
    catalog = ScienceDemoCatalog(root / "workspaces", source, operator_review=True)
    return catalog.context(WORKSPACES[0])


def _synthesis(data, mismatch):
    if not mismatch:
        unmatched = [dict(entry_id=row["entry_id"], reason="No conflict.") for row in data["inputs"]]
        return dict(inputs=unmatched, changes=[])
    pair = {row["role"]: key for key, row in data["comparison_sources"].items()}
    comparison = dict(**pair, explanation="The expected split is missing.", limitation="Separate values unknown.")
    change = dict(new_thread_key="comparison", objective_ids=[data["objectives"][0]["objective_id"]],
                  synthesis="Only a pooled result.", update_summary="Separate values are missing.",
                  change_type="new_connection", material_evidence_ids=list(pair.values()), discovery=comparison)
    return dict(inputs=[], changes=[change])


def _review(data):
    thread, = [key for key, item in data["records"].items() if item.get("candidate_discovery")]
    record = data["records"][thread]
    target, = record["reviewable_decisions"]
    pair = record["candidate_discovery"]
    citations = [pair["expectation"]["id"], pair["finding"]["id"], target["id"]]
    question, = data["plan"]["questions"]
    common = dict(ref="review", sources=citations, thread_entry_id=thread, reason="Check the discrepancy.")
    instruction = dict(owner=OWNER, questions=[question], inputs=[], output="Review", check="Owner replies.")
    task = dict(action="add", instruction=instruction, **common)
    review = dict(action="review", recipient=OWNER, subject=target["id"], decision_ref={"id": target["id"]}, **common)
    return dict(questions=[], tasks=[task, review], queue=[])


def _sdk(monkeypatch, case, *, propose=_review):
    requests = []

    def create(**request):
        message, = request["messages"]
        packet = json.loads(message["content"].split("\n", 1)[1])
        requests.append(packet)
        data = packet["data"]
        if len(requests) == 1:
            answer = _synthesis(data, case == "mismatch")
        elif case == "mismatch":
            answer = propose(data)
        else:
            answer = dict(questions=[], tasks=[], queue=[])
        text = SimpleNamespace(type="text", text=json.dumps(answer))
        return SimpleNamespace(stop_reason="end_turn", usage={}, content=[text])

    monkeypatch.setattr(core_utils, "_get_client", lambda: SimpleNamespace(messages=SimpleNamespace(create=create)))
    return requests


def test_demo_binds_the_fresh_batch_and_exact_owner_review(tmp_path, monkeypatch):
    """The seeded decision must not displace the new batch. A sealed owner review needs both sources and proof."""
    ctx = _world(tmp_path, monkeypatch)
    requests = _sdk(monkeypatch, "mismatch")
    manifest = run_live_case(ctx, tmp_path / "first.json")
    group = read_decision(ctx.store, ctx.workspace_id, OWNER, manifest["journal"])
    step, = group["steps"]
    inbox = InboxStore(ctx.root, ctx.sessions_dir)
    item, = inbox.prepared_items(OWNER)
    intent = committed_intent(ctx.store, ctx.workspace_id, item)
    assert len(requests) == 2
    assert "queue" in requests[1]["response_schema"]["oneOf"][0]["properties"]
    trigger, = requests[1]["data"]["triggers"]
    assert trigger["kind"] == "batch" and manifest["thread_version"] in trigger["sources"]
    assert step["purpose"] == "review" and step["actor"] == OWNER and step["subject"] == manifest["decision"]
    assert {manifest["expectation"], manifest["finding"]} <= set(step["record_ids"])
    assert step["generation_sha256"] == manifest["calls"][1]["output_sha256"]
    assert item.planned and item.delivery_id == manifest["delivery"] and not inbox.prepared_items(CONTRIBUTOR)
    assert intent["payload"]["journal_id"] == manifest["journal"]
    assert not ctx.store.read_entries_by_metadata("origin", "germinate_decision")


def _task_cites_pair_only(data):
    """Drop the decision from the recorded task's citations, keeping the expectation and finding."""
    answer = _review(data)
    answer["tasks"][0]["sources"] = answer["tasks"][0]["sources"][:2]
    return answer


def _owner_response(view, request_id, disposition, text, **fields):
    decision = view["decision"]
    return dict(action="decision.respond", request_id=request_id, target_id=decision["id"],
                record_token=decision["record_token"], disposition=disposition, text=text,
                rationale="The owner explains this answer.", **fields)


@pytest.mark.parametrize("propose", [_task_cites_pair_only, _review], ids=["task-cites-pair", "task-cites-decision"])
def test_owner_keep_of_the_delivered_review_keeps_its_credit(tmp_path, monkeypatch, propose):
    """An owner keep in answer to the delivered review earns one reviewed decision and one latency sample.

    The recorded review task either cites only the compared pair, reaching the decision through the
    planner's exposure, or also cites the decision. Either way the owner's later direct change, which has
    no discovery link and earns no credit of its own, and a contributor's correction of the note that
    change cites, leave the keep listed, the decision counted once through it and its sample unchanged.
    """
    ctx = _world(tmp_path, monkeypatch)
    _sdk(monkeypatch, "mismatch", propose=propose)
    manifest = run_live_case(ctx, tmp_path / "first.json")
    view = main_view(ctx, OWNER, decision_id=manifest["decision"])
    delivery = view["delivery"]["id"]
    discovery_ref = dict(id=view["discovery"]["revision"], record_token=view["discovery"]["record_token"])
    assert apply_action(ctx, OWNER, dict(action="delivery.present", request_id="shown", delivery_id=delivery))[0] == 200
    keep = _owner_response(view, "owner-keep", "keep", view["decision"]["text"], evidence=[],
                           discovery_ref=discovery_ref, delivery_id=delivery)
    assert apply_browser_command(ctx, OWNER, keep)[0] == 200
    kept = main_view(ctx, OWNER, decision_id=manifest["decision"])

    note = ctx.store.write_entry("interpretation", "The pooled contrast hides each sampling time.", CONTRIBUTOR,
                                 share_scope="workspace", derived_from=[manifest["finding"]])
    cited = dict(id=note, record_token=record_token(ctx.workspace_id, ctx.store.get_entry(note)))
    change = _owner_response(kept, "owner-change", "change", "Compare each sampling time separately.", evidence=[cited])
    assert apply_browser_command(ctx, OWNER, change)[0] == 200
    correction = ctx.store.write_entry("interpretation", "The contrast pools two sampling times.", CONTRIBUTOR,
                                       share_scope="workspace", derived_from=[manifest["finding"]])
    ctx.store.flag_stale(note, "The contributor corrected this note.", correction)
    corrected = main_view(ctx, OWNER, decision_id=manifest["decision"])

    assert kept["impact"]["reviewed"] == kept["impact"]["kept"] == 1 and kept["latency"]["sample_count"] == 1
    assert corrected["impact"]["reviewed"] == 1
    assert kept["responses"][0]["id"] in [row["id"] for row in corrected["responses"]]
    assert corrected["latency"] == kept["latency"]


@pytest.mark.parametrize("case", ["agreement", "unrelated", "superseded"])
def test_control_preserves_a_verified_no_change_outcome(tmp_path, monkeypatch, case):
    """Agreement, unrelated and withdrawn inputs permit a quiet plan and no review. A withdrawn record stays absent."""
    ctx = _world(tmp_path, monkeypatch)
    requests = _sdk(monkeypatch, case)
    manifest = run_live_case(ctx, tmp_path / "control.json", case)
    assert len(requests) == 2 and manifest["outcome"] == "no_change" and manifest["journals"] == []
    trigger, = requests[1]["data"]["triggers"]
    assert trigger["kind"] == "batch" and manifest["expectation"] in trigger["sources"]
    assert "discovery" not in manifest and not InboxStore(ctx.root).prepared_items(OWNER)
    if case == "superseded":
        assert manifest["finding"] not in json.dumps(requests)


def _withdraw(ctx, manifest, change):
    if change == "source":
        ctx.store.update_entry_metadata(manifest["finding"], "revoked", True)
    else:
        path = ctx.root.parent.parent / "distros" / ctx.workspace_id / "project.yaml"
        data = yaml.safe_load(path.read_text())
        data["planning"]["contacts"].clear()
        path.write_text(yaml.safe_dump(data))


@pytest.mark.parametrize("change", ["source", "permission"])
def test_withdrawal_prevents_export(tmp_path, monkeypatch, change):
    """Withdrawing a source or review permission before packaging invalidates the recorded owner offer."""
    from opal.optimization.impact_replay import capture_replay

    ctx = _world(tmp_path, monkeypatch)
    _sdk(monkeypatch, "mismatch")
    manifest = run_live_case(ctx, tmp_path / "first.json")
    _withdraw(ctx, manifest, change)
    destination = tmp_path / "copy.json"
    with pytest.raises(ValueError):
        capture_replay(ctx, manifest, destination)
    assert not destination.exists()


def _checksums(recording):
    fingerprint = hashlib.sha256(recording.read_bytes()).hexdigest()
    path = recording.parent / "SHA256SUMS"
    path.write_text(f"{fingerprint}  apps/mycelium-demo/science/operator-replay.json\n")
    return path


def test_recording_restores_a_sealed_review_offline(tmp_path, monkeypatch):
    """A replay in a clean demo retains both citations and one authorized delivery without repeating inference."""
    from opal.optimization.impact_replay import capture_replay, install_replay

    ctx = _world(tmp_path / "original", monkeypatch)
    requests = _sdk(monkeypatch, "mismatch")
    manifest = run_live_case(ctx, tmp_path / "first.json")
    destination = tmp_path / "copy.json"
    capture_replay(ctx, manifest, destination)
    restored = _world(tmp_path / "copy", monkeypatch)
    sums = _checksums(destination)
    for _ in range(2):
        install_replay(restored, destination, sums)

    owner = main_view(restored, OWNER, decision_id=manifest["decision"])
    peer = main_view(restored, CONTRIBUTOR, decision_id=manifest["decision"])
    item, = InboxStore(restored.root).prepared_items(OWNER)
    assert len(requests) == 2 and item.planned and owner["delivery"]["id"] == item.delivery_id
    assert owner["step"]["operator_mode"] == "replay" and peer["delivery"] is None
    assert {manifest["expectation"], manifest["finding"]} <= set(item.evidence_entry_ids)
    assert not InboxStore(restored.root).prepared_items(CONTRIBUTOR)


def _historical_copy(ctx, recording):
    from opal.networking.germinate_history import JOURNAL_OPERATION

    archived = json.loads(recording.read_text())
    archived["version"] = 1
    del archived["support"]
    journal = archived["publications"][-1]
    group = json.loads(journal["output"]["content"])
    review, = group["steps"]
    fields = ("thread_id", "thread_entry_id", "actor", "step", "record_ids", "decision_id", "decision_ref",
              "operator_mode", "discovery_ref", "model", "generation_sha256")
    step = {field: review[field] for field in fields}
    step["reason"] = group["reason"]
    operation = JOURNAL_OPERATION + "saved-demo"
    journal.update(operation=operation, id=ctx.store.publication_entry_id(operation, "decision"))
    journal["output"].update(content=json.dumps(dict(steps=[step])),
                             metadata=dict(origin="germinate_decision", pollinate_eligible=False),
                             derived_from=[step["thread_entry_id"], step["decision_id"]])
    recording.write_text(json.dumps(archived))


def test_historical_recording_only_restores_the_archived_owner_item(tmp_path, monkeypatch):
    """A version-one recording restores the original recipient's item without planning or executing a task."""
    from opal.optimization.impact_replay import capture_replay, install_replay

    ctx = _world(tmp_path / "original", monkeypatch)
    requests = _sdk(monkeypatch, "mismatch")
    manifest = run_live_case(ctx, tmp_path / "first.json")
    destination = tmp_path / "copy.json"
    capture_replay(ctx, manifest, destination)
    _historical_copy(ctx, destination)
    restored = _world(tmp_path / "copy", monkeypatch)
    install_replay(restored, destination, _checksums(destination))

    inbox = InboxStore(restored.root)
    item, = inbox.prepared_items(OWNER)
    view = main_view(restored, OWNER, decision_id=manifest["decision"])
    assert len(requests) == 2 and not item.planned and item.delivery_id == view["delivery"]["id"]
    assert not inbox.prepared_items(CONTRIBUTOR) and not restored.store.read_entries(entry_type="task")
    assert not restored.store.read_entries_by_metadata("origin", "planning_decision")


def test_demo_refuses_to_infer_without_explicit_review_permission(tmp_path, monkeypatch):
    """After the contact policy is withdrawn, a fresh launch must fail before sending any request."""
    ctx = _world(tmp_path, monkeypatch)
    _withdraw(ctx, {}, "permission")
    ctx.project_config = ctx.store.current_browser_config()
    requests = _sdk(monkeypatch, "mismatch")
    path = tmp_path / "attempt.json"
    with pytest.raises(ValueError):
        run_live_case(ctx, path)
    assert not requests and json.loads(path.read_text())["result"] == "failed"


def test_planner_deferral_stops_the_demo_without_delivery(tmp_path, monkeypatch):
    """A request for missing context leaves the demo incomplete without retrying or publishing a review."""
    def defer(data):
        return dict(defer=dict(target="review", reason="Missing note", source="note"))

    ctx = _world(tmp_path, monkeypatch)
    requests = _sdk(monkeypatch, "mismatch", propose=defer)
    path = tmp_path / "attempt.json"
    with pytest.raises(ValueError):
        run_live_case(ctx, path)
    manifest = json.loads(path.read_text())
    assert len(requests) == 2 and manifest["result"] == "failed" and manifest["outcome"] == "deferred"
    assert not manifest.get("delivery") and not InboxStore(ctx.root).prepared_items(OWNER)


def _archived_demo(tmp_path, monkeypatch):
    from opal.optimization.impact_replay import capture_replay

    source = _world(tmp_path / "original", monkeypatch)
    _sdk(monkeypatch, "mismatch")
    manifest = run_live_case(source, tmp_path / "first.json")
    destination = tmp_path / "copy.json"
    capture_replay(source, manifest, destination)
    _historical_copy(source, destination)
    return _world(tmp_path / "copy", monkeypatch), manifest, destination


def test_archived_review_withdrawn_before_install_stays_unprepared(tmp_path, monkeypatch):
    """Revoking the owner contact on disk before install must leave both inboxes empty despite cached permission."""
    from opal.optimization.impact_replay import install_replay

    ctx, manifest, recording = _archived_demo(tmp_path, monkeypatch)
    _withdraw(ctx, manifest, "permission")
    install_replay(ctx, recording, _checksums(recording))

    inbox = InboxStore(ctx.root)
    assert not inbox.prepared_items(OWNER) and not inbox.prepared_items(CONTRIBUTOR)
    assert main_view(ctx, OWNER, decision_id=manifest["decision"])["delivery"] is None


def _change_archived_basis(ctx, manifest, change):
    if change == "decision":
        ctx.store.update_entry_metadata(manifest["decision"], "decision_version", 2)
        return
    if change == "pending":
        parent, = ctx.store.get_entry(manifest["finding"]).derived_from
        ctx.store.update_entry_metadata(parent, "pending_review", True)
        return
    path = ctx.root.parent.parent / "distros" / ctx.workspace_id / "project.yaml"
    data = yaml.safe_load(path.read_text())
    if change == "permission":
        data["planning"]["contacts"].clear()
    elif change == "paused":
        data["planning"]["mode"] = "paused"
    elif change == "signal":
        data["planning"]["signal"] = False
    elif change == "workspace":
        data["project"]["workspace_id"] = WORKSPACES[1]
    elif change == "owner":
        del data["users"][OWNER]
    elif change == "approval":
        data["planning"]["authorizers"] = [CONTRIBUTOR]
    path.write_text(yaml.safe_dump(data))


@pytest.mark.parametrize("change", ["permission", "paused", "signal", "owner", "workspace", "decision",
                                    "pending", "approval"])
def test_archived_review_rechecks_current_authority_at_display(tmp_path, monkeypatch, change):
    """Changed contact, Signal, identity, decision, evidence or approval policy hides the archived review."""
    from opal.networking.signal_stage import current_inbox_item
    from opal.optimization.impact_replay import install_replay

    ctx, manifest, recording = _archived_demo(tmp_path, monkeypatch)
    install_replay(ctx, recording, _checksums(recording))
    inbox = InboxStore(ctx.root)
    item, = inbox.prepared_items(OWNER)
    assert current_inbox_item(ctx.store, inbox, OWNER) == item

    _change_archived_basis(ctx, manifest, change)

    assert inbox.prepared_items(OWNER) == (item,)
    assert current_inbox_item(ctx.store, inbox, OWNER) is None
    if change not in ("workspace", "owner"):
        assert main_view(ctx, OWNER, decision_id=manifest["decision"])["delivery"] is None

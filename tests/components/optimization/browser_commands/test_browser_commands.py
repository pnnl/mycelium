"""Verify that an authenticated browser command records one attributable, authorized change.

Real Knowledge Stores and the browser reader exercise competing writers, interrupted
publication, source visibility and decision history. Scientific synthesis runs separately.
"""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from opal.optimization.browser_commands import apply_browser_command
from opal.optimization.browser_reader import BrowserReader
from opal.knowledge.knowledge_store import KnowledgeStore, revised_text
from opal.knowledge.mycelium_model import qualification_index
from opal.networking.pollinate_batch import _evidence_item

pytestmark = pytest.mark.gate


def workspace(path):
    return SimpleNamespace(workspace_id="team", root=path, store=KnowledgeStore(str(path / "knowledge_store.jsonl")),
                           project_config=SimpleNamespace(users={"a": {}, "b": {}}, project_objectives=[]))


def read(ctx, entry_id, viewer="a"):
    return BrowserReader(ctx, viewer).record(entry_id)["record"]


def correction(ctx, target, source, *, action="revise", request_id="edit"):
    result = dict(action=action, request_id=request_id, target_id=target,
                  record_token=read(ctx, target)["record_token"], text="Applies only to the calibrated group.",
                  reason="The calibration record identifies a subgroup.",
                  evidence=[{"id": source, "record_token": read(ctx, source)["record_token"]}])
    if action == "contribute":
        result.update(relation="refines", scope="workspace")
    return result


def decision(key="decision", **updates):
    return dict(dict(action="decision.create", request_id=key, text="Use the calibrated run.",
                     rationale="Separate instrument drift.", scope="workspace", audience="workspace",
                     condition="Calibration available."), **updates)


def test_competing_edits_and_replay(tmp_path):
    """Two requests using one displayed version have one winner whose exact response survives restart."""
    ctx = workspace(tmp_path)
    target = ctx.store.write_entry("hypothesis", "Applies to every run.", "a")
    source = ctx.store.write_entry("finding", "Calibration record", "b")
    first = correction(ctx, target, source)
    second = {**first, "request_id": "another", "text": "Use only the reference sample."}
    with ThreadPoolExecutor(2) as pool:
        outcomes = list(pool.map(lambda p: apply_browser_command(ctx, "a", p), [first, second]))
    winner = next(i for i, (code, _) in enumerate(outcomes) if code == 200)
    accepted = [first, second][winner]
    reopened = workspace(tmp_path)
    record = reopened.store.get_entry(target)
    evidence = reopened.store.read_entries(entry_type="interpretation", viewer="b")
    assert sorted(code for code, _ in outcomes) == [200, 409]
    assert revised_text(record.entry_type, record.metadata) == accepted["text"]
    assert len(evidence) == 1 and _evidence_item(evidence[0]).cites == (target, source)
    assert apply_browser_command(reopened, "a", accepted) == outcomes[winner]
    assert apply_browser_command(reopened, "a", decision(accepted["request_id"]))[0] == 409


def test_decision_versions_and_authority(tmp_path):
    """Revise and resolve one decision and retain its earlier terms and an unrelated active decision."""
    ctx = workspace(tmp_path)
    cmd = decision()
    _, ack = apply_browser_command(ctx, "a", cmd)
    _, other = apply_browser_command(ctx, "a", decision("other"))
    target = ack["record_id"]
    edit = decision("change", action="decision.revise", condition="Second instrument verified.",
                    target_id=target, record_token=ack["record_token"])
    assert apply_browser_command(ctx, "b", edit)[0] == 403
    code, revised = apply_browser_command(ctx, "a", edit)
    assert code == 200 and read(ctx, target)["decision"]["condition"] == edit["condition"]
    close = dict(action="decision.resolve", request_id="resolve", target_id=target,
                 record_token=revised["record_token"], rationale="Calibration complete.")
    assert apply_browser_command(ctx, "a", close)[0] == 200
    reopened = workspace(tmp_path)
    latest = read(reopened, target)
    assert apply_browser_command(reopened, "a", edit) == (200, revised)
    assert latest["decision"]["decision_state"] == "resolved" and latest["pending_review"]
    assert latest["decision"]["decision_version"] == 3
    assert read(reopened, other["record_id"])["decision"]["decision_state"] == "active"
    history = reopened.store.get_entry(target).metadata["browser_history"]
    assert history[-1]["previous_decision"]["condition"] == edit["condition"]
    assert history[-1]["previous_pending_review"]
    denied = [e.metadata for e in reopened.store.read_entries(entry_type="relationship", viewer="b")
              if e.metadata.get("outcome") == "rejected"]
    assert any(m["status"] == 403 and m["actor"] == "b" for m in denied)


def test_private_basis_and_member_revocation(tmp_path):
    """Shared changes with private basis fail, while a recipient-private challenge remains visible only to its author."""
    ctx = workspace(tmp_path)
    basis = ctx.store.write_entry("observation", "Source measurement", "b")
    target = ctx.store.write_entry("finding", "Shared measurement", "b", derived_from=[basis])
    secret = ctx.store.write_entry("observation", "Private calibration", "a", share_scope="private")
    shared = correction(ctx, target, secret, action="contribute")
    shared["evidence"].append(dict(id=basis, record_token=read(ctx, basis)["record_token"]))
    assert apply_browser_command(ctx, "a", shared)[0] == 403
    assert apply_browser_command(ctx, "b", shared)[0] == 404
    private = {**shared, "scope": "private"}
    code, ack = apply_browser_command(ctx, "a", private)
    assert code == 200 and read(ctx, target)["qualifications"][0]["id"] == ack["record_id"]
    assert read(ctx, target, "b")["qualifications"] == []
    assert ctx.store.get_visible_entry(ack["record_id"], "b") is None
    ctx.store.update_entry_metadata(secret, "revoked", True)
    assert apply_browser_command(ctx, "a", private)[0] == 404
    ctx.project_config.users.pop("a")
    assert apply_browser_command(ctx, "a", decision())[0] == 404


def test_recover_interrupted_qualification(tmp_path, monkeypatch):
    """A lost write between the contribution and its edge resumes on retry and creates one scientific qualification."""
    ctx = workspace(tmp_path)
    material = ctx.store.write_entry("observation", "Reading 1", "b")
    target = ctx.store.write_entry("finding", "Measured effect", "system", derived_from=[material])
    payload = correction(ctx, target, material, action="contribute")
    unrelated = ctx.store.write_entry("observation", "Different experiment", "a")
    assert apply_browser_command(ctx, "a", correction(ctx, target, unrelated, action="contribute"))[0] == 422
    publish = KnowledgeStore.publish

    def stop_before_link(store, operation, outputs, **kwargs):
        if outputs[0]["output_id"] == "qualification":
            raise OSError("simulated crash")
        return publish(store, operation, outputs, **kwargs)

    monkeypatch.setattr(KnowledgeStore, "publish", stop_before_link)
    with pytest.raises(OSError):
        apply_browser_command(ctx, "a", payload)
    monkeypatch.setattr(KnowledgeStore, "publish", publish)
    reopened = workspace(tmp_path)
    assert not reopened.store.read_entries(entry_type="interpretation", viewer="b")
    assert target not in qualification_index(reopened.store, "b")
    outcome = apply_browser_command(reopened, "a", payload)
    assert apply_browser_command(reopened, "a", payload) == outcome
    assert outcome[0] == 200 and len(qualification_index(reopened.store, "b")[target]) == 1
    evidence = reopened.store.read_entries(entry_type="interpretation", viewer="b")
    assert len(evidence) == 1 and evidence[0].source_user == "a" and _evidence_item(evidence[0]).cites == (target, material)


def test_request_identity_is_shared_with_the_investigation_queue(tmp_path):
    """Each order of editing and enqueueing with one request ID preserves the original outcome across actions."""
    from hashlib import sha256

    ctx = workspace(tmp_path)
    ctx.data_dir = tmp_path
    ctx.project_config.datasets = {"runs": {"file": "runs.csv"}}
    (tmp_path / "runs.csv").write_bytes(b"run,value\n1,8\n")
    input_hash = sha256((tmp_path / "runs.csv").read_bytes()).hexdigest()
    target = ctx.store.write_entry("open_question", "Mean calibration?", "a")
    request = dict(action="investigate", target_id=target, record_token=read(ctx, target)["record_token"],
                   question="Calculate mean calibration.", request_id="once",
                   inputs=[dict(id="runs", sha256=input_hash)])
    material = ctx.store.write_entry("observation", "Calibration reference", "a")
    request["evidence"] = [dict(id=material, record_token=read(ctx, material)["record_token"])]
    stale = {**request, "evidence": [dict(id=material, record_token="old-version")]}
    assert apply_browser_command(ctx, "a", stale)[0] == 409
    outcome = apply_browser_command(ctx, "a", request)
    assert material in ctx.store.get_entry(outcome[1]["task_id"]).derived_from
    assert outcome[0] == 202 and apply_browser_command(ctx, "a", request) == outcome
    assert apply_browser_command(ctx, "a", decision("once"))[0] == 409
    assert apply_browser_command(ctx, "a", decision("twice"))[0] == 200
    assert apply_browser_command(ctx, "a", {**request, "request_id": "twice"})[0] == 409
    assert len(ctx.store.read_entries(entry_type="background_task")) == 1


def test_replay_after_writer_process_exits(tmp_path):
    """After a process exits between the target rewrite and receipt finalization, retry completes the correction once."""
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys

    script = """
import json, os, sys
from pathlib import Path
from test_browser_commands import workspace, correction, apply_browser_command

root = Path(sys.argv[1])
ctx = workspace(root)
target = ctx.store.write_entry("open_question", "Old question", "a")
source = ctx.store.write_entry("observation", "Reference", "b")
payload = correction(ctx, target, source)
(root / "request.json").write_text(json.dumps(payload))
publish = ctx.store.publish
def crash(operation, outputs, **kwargs):
    if outputs[0]["output_id"] == "correction":
        os._exit(17)
    return publish(operation, outputs, **kwargs)
ctx.store.publish = crash
apply_browser_command(ctx, "a", payload)
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path(__file__).parent), *sys.path]))
    child = subprocess.run([sys.executable, "-c", script, str(tmp_path)], env=env, timeout=30)
    assert child.returncode == 17
    ctx = workspace(tmp_path)
    request = json.loads((tmp_path / "request.json").read_text())
    acknowledgement = apply_browser_command(ctx, "a", request)
    assert acknowledgement[0] == 200 and apply_browser_command(ctx, "a", request) == acknowledgement
    assert len(ctx.store.get_entry(request["target_id"]).metadata["browser_history"]) == 1
    assert len(ctx.store.read_entries(entry_type="interpretation")) == 1


def test_task_parent_cannot_be_replaced_by_unrelated_evidence(tmp_path):
    """A finding whose only stored parent has no browser scientific projection rejects an unrelated control."""
    ctx = workspace(tmp_path)
    task = ctx.store.write_entry("task", "Compute result", "a")
    result = ctx.store.write_entry("finding", "Effect in A.", "a", [task])
    control = ctx.store.write_entry("observation", "Unrelated measurement", "a")
    payload = correction(ctx, result, control, action="contribute")
    assert read(ctx, result)["evidence"] == []
    assert apply_browser_command(ctx, "a", payload)[0] == 422
    assert not qualification_index(ctx.store, "a")


def test_versioned_challenge_and_revised_basis(tmp_path):
    """When the target changes, flag the old challenge and list the source version used for the new wording."""
    from opal.networking.pollinate_batch import _prompt_evidence_item

    ctx = workspace(tmp_path)
    source = ctx.store.write_entry("observation", "Reference measurement", "a")
    target = ctx.store.write_entry("hypothesis", "Every run.", "a", [source])
    payload = correction(ctx, target, source, action="contribute")
    payload.update(relation="challenges")
    code, ack = apply_browser_command(ctx, "b", payload)
    assert code == 200
    entry = ctx.store.get_entry(ack["record_id"])
    prompt = _prompt_evidence_item(_evidence_item(entry), {entry.entry_id: "E1", source: "P1", target: "P2"}, {})
    assert prompt["change"]["relation"] == "challenges" and prompt["change"]["rationale"] == payload["reason"]
    assert prompt["change"]["target_version"] == payload["record_token"] and prompt["change"]["author"] == "b"
    before = read(ctx, target)
    assert not before["qualifications"][0]["needs_reassessment"]
    revise = correction(ctx, target, source, request_id="new-wording")
    assert apply_browser_command(ctx, "a", revise)[0] == 200
    after = read(ctx, target)
    assert after["qualifications"][0]["needs_reassessment"]
    cited = next(item for item in after["evidence"] if item["role"] == "revision_basis")
    assert cited["cited_token"] == revise["evidence"][0]["record_token"]
    stale = {**revise, "request_id": "stale-edit"}
    assert apply_browser_command(ctx, "a", stale)[0] == 409
    failures = [e.metadata for e in ctx.store.read_entries(entry_type="relationship", viewer="a")
                if e.metadata.get("outcome") == "rejected"]
    assert any(m["request_id"] == "stale-edit" and m["status"] == 409 for m in failures)


def test_historical_thread_conflict_returns_current_authorized_claim(tmp_path):
    """An exact older thread token yields the current visible claim for conflict resolution."""
    from tests.components.knowledge.context_graph_evolution.mycelium_model_support import publish_thread

    ctx = workspace(tmp_path)
    source = ctx.store.write_entry("observation", "Measurement", "b")
    first = publish_thread(ctx.store, ctx.root, evidence_ids=[source], key="calibration", question="When?")
    old = BrowserReader(ctx, "a").overview()["topics"][0]["current_record_id"]
    payload = correction(ctx, old, source, action="contribute")
    second = publish_thread(ctx.store, ctx.root, previous=first, evidence_ids=[source], question="When?",
                            synthesis="Only calibrated runs.")
    status, body = apply_browser_command(ctx, "a", payload)
    current = body["error"]["current"]
    assert status == 409 and current["id"] != old and current["text"] == second.synthesis


def test_scientific_basis_through_task_lineage(tmp_path):
    """Resolve an authorized material record through a task parent absent from the finding's display."""
    ctx = workspace(tmp_path)
    measured = ctx.store.write_entry("observation", "Calibration measurement", "a")
    bookkeeping = ctx.store.write_entry("task", "Measure calibration", "a", derived_from=[measured])
    finding = ctx.store.write_entry("finding", "Calibration confirmed", "a", derived_from=[bookkeeping])
    assert read(ctx, finding)["evidence"] == []
    result = apply_browser_command(ctx, "b", correction(ctx, finding, measured, action="contribute"))
    assert result[0] == 200 and read(ctx, finding)["qualifications"][0]["id"] == result[1]["record_id"]

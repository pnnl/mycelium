"""Test contract: the issue-#74 artifact-contract floor — store-side
experiment_proposal field validation and the controller-side completion check's
deterministic branches.

How: exercise the pure validator directly, then drive the chat-facing
store_write executor to prove an incomplete experiment_proposal is rejected
without writing while a complete one is stored. For the completion check, assert
the no-LLM branches and monkeypatch the classifier to prove the corrective and
retry control flow without spending an LLM call. The real classifier path is
covered end-to-end by the cross-user/experiment-design scenario evals.
Out of scope: the agent_loop retry/fail-loud control flow (exercised through the
real agent path in the scenario evals) and promotion of validation into
KnowledgeStore.write_entry.
"""

from __future__ import annotations

import json

import pytest

import opal.artifact_contracts as ac
import opal.core_utils as core_utils
from opal.artifact_contracts import (
    artifact_completion_corrective,
    missing_experiment_proposal_fields,
)
from opal.core_utils import _record_store_write, agent_loop
from opal.knowledge_store import KnowledgeStore
from opal.tool_executors import build_tool_executors


pytestmark = pytest.mark.gate


_COMPLETE_PROPOSAL = (
    "Perturbation: inducible dCas12a CRISPRi knockdown of gcd. "
    "Condition: glucose minimal medium C/N 157. "
    "Timepoint: sample at 24h. "
    "Measurement: HPLC sodium gluconate readout. "
    "Quantitative prediction: induced knockdown drops titre toward 0.53 g/L. "
    "Decision criterion: gcd is committed iff titre falls below threshold "
    "without growth collapse."
)


def test_validator_passes_complete_proposal_and_names_missing_fields():
    """A proposal naming all six fields validates clean; one missing two fields
    reports exactly those two, in canonical order."""
    assert missing_experiment_proposal_fields(_COMPLETE_PROPOSAL, {}) == []
    partial = "Perturbation: knockdown gcd. Condition: glucose. Timepoint: 24h. Prediction: lower titre."
    assert missing_experiment_proposal_fields(partial, {}) == ["measurement", "decision_criterion"]


def test_validator_accepts_fields_supplied_as_metadata():
    """Structured metadata keys satisfy the contract even with empty content."""
    meta = {f: "x" for f in (
        "perturbation", "condition", "timepoint", "measurement",
        "quantitative_prediction", "decision_criterion",
    )}
    assert missing_experiment_proposal_fields("", meta) == []


def test_store_write_rejects_incomplete_experiment_proposal(tmp_path):
    """The chat-facing store_write executor refuses an incomplete
    experiment_proposal: it returns a rejection naming the missing fields and
    writes nothing to the store."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    ex = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path), project_config=None)
    result = json.loads(ex["store_write"](
        entry_type="experiment_proposal",
        content="Perturbation: knockdown gcd. Condition: glucose. Timepoint: 24h.",
        source_user="jeff",
    ))
    assert result["status"] == "rejected"
    assert set(result["missing_fields"]) == {"measurement", "quantitative_prediction", "decision_criterion"}
    assert store.read_entries() == []


def test_store_write_accepts_complete_experiment_proposal(tmp_path):
    """A complete experiment_proposal is stored and returns an entry_id."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    ex = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path), project_config=None)
    result = json.loads(ex["store_write"](
        entry_type="experiment_proposal", content=_COMPLETE_PROPOSAL, source_user="jeff",
    ))
    assert result["status"] == "stored" and result["entry_id"]
    assert len(store.read_entries()) == 1


def test_record_store_write_ignores_rejected_writes():
    """A rejected store_write (no entry_id) must not count as a persisted
    artifact; a successful one is recorded with its type and provenance."""
    sink: list[dict] = []
    _record_store_write(sink, {"entry_type": "experiment_proposal"},
                        json.dumps({"status": "rejected", "missing_fields": ["measurement"]}))
    assert sink == []
    _record_store_write(sink, {"entry_type": "recommendation"},
                        json.dumps({"entry_id": "e1", "status": "stored", "derived_from": ["p1"]}))
    assert sink == [{"entry_type": "recommendation", "entry_id": "e1", "derived_from": ["p1"]}]


def test_completion_check_returns_none_when_artifact_already_persisted():
    """When the turn persisted an experiment_proposal (or a provenanced
    recommendation/finding), the check returns None WITHOUT classifying — so no
    LLM call is made and an already-productive turn is never nagged."""
    proposal_turn = [{"entry_type": "experiment_proposal", "entry_id": "e1", "derived_from": ["m1"]}]
    assert artifact_completion_corrective("done", "design the validation experiment", proposal_turn) is None

    novelty_turn = [{"entry_type": "recommendation", "entry_id": "e2", "derived_from": ["a", "b"]}]
    assert artifact_completion_corrective("done", "which pathways are novel", novelty_turn) is None


def test_completion_corrective_fires_per_class_when_nothing_persisted(monkeypatch):
    """With no artifact persisted this turn, the corrective is keyed to the
    classified objective: experiment_design asks for an experiment_proposal,
    novelty_curation asks for a recommendation, anything else returns None. The
    classifier is monkeypatched so the branch is tested without an LLM call."""
    monkeypatch.setattr(ac, "classify_artifact_objective", lambda _obj: "experiment_design")
    msg = artifact_completion_corrective("prose", "write the validation experiment", [])
    assert msg and "experiment_proposal" in msg

    monkeypatch.setattr(ac, "classify_artifact_objective", lambda _obj: "novelty_curation")
    msg = artifact_completion_corrective("prose", "prioritize the novel pathways", [])
    assert msg and "recommendation" in msg

    monkeypatch.setattr(ac, "classify_artifact_objective", lambda _obj: "none")
    assert artifact_completion_corrective("prose", "what did we find?", []) is None


def test_classifier_failure_does_not_enforce(monkeypatch):
    """A transient classifier (LLM) failure on an ordinary turn must return
    'none' and yield no corrective — the optional floor never fails a turn just
    because its best-effort classifier raised."""
    def _boom(**_kwargs):
        raise RuntimeError("bedrock timeout")
    monkeypatch.setattr(ac, "llm_call", _boom)
    assert ac.classify_artifact_objective("run the differential") == "none"
    assert artifact_completion_corrective("an ordinary answer", "run the differential", []) is None


def test_agent_loop_floor_passes_when_retry_persists(monkeypatch):
    """When the first pass persists nothing but the one corrective retry does,
    agent_loop returns the retry's answer (not a diagnostic) and runs the core
    loop exactly twice — proving the floor grants a real second budget."""
    calls = []

    def fake_run(*_a, **_k):
        calls.append(1)
        if len(calls) == 1:
            return ("Here is the shortlist; I'll record it.", [], "prioritize novel pathways")
        return ("Persisted the prioritized recommendation.",
                [{"entry_type": "recommendation", "entry_id": "e", "derived_from": ["p"]}],
                "prioritize novel pathways")

    monkeypatch.setattr(core_utils, "_run_agent_iterations", fake_run)
    check = lambda _f, _o, writes: None if any(w["entry_type"] == "recommendation" for w in writes) else "persist a recommendation"
    messages = [{"role": "user", "content": "prioritize"}]
    out = agent_loop("sys", messages, [], lambda n, a: "", completion_check=check)
    assert out == "Persisted the prioritized recommendation."
    assert len(calls) == 2


def test_agent_loop_floor_fails_loud_after_retry(monkeypatch):
    """When the artifact is still missing after the retry, agent_loop returns a
    loud ARTIFACT CONTRACT diagnostic and leaves it as the final assistant
    message — never a polished-but-empty answer."""
    monkeypatch.setattr(core_utils, "_run_agent_iterations",
                        lambda *_a, **_k: ("polished prose, nothing stored", [], "design the experiment"))
    messages = [{"role": "user", "content": "design it"}]
    out = agent_loop("sys", messages, [], lambda n, a: "", completion_check=lambda *_: "persist an experiment_proposal")
    assert out.startswith("ARTIFACT CONTRACT NOT MET")
    assert messages[-1]["role"] == "assistant" and messages[-1]["content"] == out


def test_agent_loop_without_completion_check_is_unchanged(monkeypatch):
    """No completion_check (greeter/investigator path) → the core loop's answer
    is returned verbatim and the core runs exactly once."""
    calls = []
    monkeypatch.setattr(core_utils, "_run_agent_iterations",
                        lambda *_a, **_k: (calls.append(1), ("greeting", [], "obj"))[1])
    out = agent_loop("sys", [{"role": "user", "content": "hi"}], [], lambda n, a: "")
    assert out == "greeting" and len(calls) == 1

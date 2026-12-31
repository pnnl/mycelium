"""Test contract: the issue-#74 artifact-contract floor — store-side
experiment_proposal field validation and the controller-side completion check's
deterministic branches.

How: exercise the pure validator directly, then drive the chat-facing
store_write executor to prove an incomplete experiment_proposal is rejected
without writing while a complete one is stored. For the completion check, assert
the no-LLM branches and monkeypatch the classifier to prove the corrective and
retry control flow without spending an LLM call. For the agent_loop floor, stub
the core iteration loop so the retry, the corrective it carries and the loud
diagnostic are observable without a model call.
Out of scope: the real classifier, how a model reads and answers a corrective
(including whether its wording permits writing nothing), and promotion of
validation into KnowledgeStore.write_entry.
"""

from __future__ import annotations

import json

import pytest

import opal.agentic_analysis.artifact_contracts as ac
import opal.core_utils as core_utils
from opal.agentic_analysis.artifact_contracts import (
    artifact_completion_corrective,
    missing_experiment_proposal_fields,
)
from opal.core_utils import _record_store_write, agent_loop
from opal.knowledge.knowledge_store import KnowledgeStore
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
    """Structured metadata keys satisfy the contract even with empty content, and
    they satisfy it one field at a time: metadata naming five of the six leaves
    the sixth reported missing, so supplying structured metadata at all does not
    waive the contract. A field is declared by a metadata key, so naming the
    sixth field only inside another key's prose value does not satisfy it."""
    meta = {f: "x" for f in (
        "perturbation", "condition", "timepoint", "measurement",
        "quantitative_prediction", "decision_criterion",
    )}
    assert missing_experiment_proposal_fields("", meta) == []

    without_timepoint = {field: "x" for field in meta if field != "timepoint"}
    without_timepoint["rationale"] = "we will choose a timepoint once the strain grows"
    assert missing_experiment_proposal_fields("", without_timepoint) == ["timepoint"]


def test_store_write_rejects_incomplete_experiment_proposal(tmp_path):
    """The chat-facing store_write executor refuses an incomplete
    experiment_proposal: it returns a rejection naming the missing fields,
    carries no entry_id (which is what the completion floor counts as a persisted
    artifact), and writes nothing to the store."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    ex = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path), project_config=None)
    result = json.loads(ex["store_write"](
        entry_type="experiment_proposal",
        content="Perturbation: knockdown gcd. Condition: glucose. Timepoint: 24h.",
        source_user="jeff",
    ))
    assert result["status"] == "rejected"
    assert set(result["missing_fields"]) == {"measurement", "quantitative_prediction", "decision_criterion"}
    assert "entry_id" not in result
    assert store.read_entries() == []


def test_store_write_accepts_complete_experiment_proposal(tmp_path):
    """A complete experiment_proposal is stored and returns an entry_id, and the
    receipt identifies the entry that was actually written: the stored entry
    carries the submitted type, author and content verbatim."""
    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    ex = build_tool_executors(store, data_dir=str(tmp_path), schema_dir=str(tmp_path), project_config=None)
    result = json.loads(ex["store_write"](
        entry_type="experiment_proposal", content=_COMPLETE_PROPOSAL, source_user="jeff",
    ))
    assert result["status"] == "stored" and result["entry_id"]
    entries = store.read_entries()
    assert len(entries) == 1
    stored = entries[0]
    assert stored.entry_id == result["entry_id"]
    assert stored.entry_type == "experiment_proposal"
    assert stored.source_user == "jeff"
    assert stored.content == _COMPLETE_PROPOSAL


def test_record_store_write_ignores_rejected_writes():
    """A rejected store_write (no entry_id) must not count as a persisted
    artifact, and neither must an errored one whose result is not JSON at all —
    recording is best-effort and may not raise into the turn. A successful write
    is recorded with its type and provenance."""
    sink: list[dict] = []
    _record_store_write(sink, {"entry_type": "experiment_proposal"},
                        json.dumps({"status": "rejected", "missing_fields": ["measurement"]}))
    assert sink == []
    _record_store_write(sink, {"entry_type": "experiment_proposal"},
                        "ERROR: ValueError: Record audience metadata is assigned by the trusted writer")
    assert sink == []
    _record_store_write(sink, {"entry_type": "recommendation"},
                        json.dumps({"entry_id": "e1", "status": "stored", "derived_from": ["p1"]}))
    assert sink == [{"entry_type": "recommendation", "entry_id": "e1", "derived_from": ["p1"]}]


def test_completion_check_returns_none_when_artifact_already_persisted(monkeypatch):
    """When the turn persisted an experiment_proposal (or a provenanced
    recommendation/finding), the check returns None WITHOUT classifying — the
    classifier spy records no call, so no LLM call is made and an
    already-productive turn is never nagged. That holds even when the artifact is
    not the kind the objective asked for, as with a finding on a design request.
    A turn is still classified, once, and corrected when all it persisted is an
    unprovenanced recommendation, an unprovenanced finding and a provenanced
    entry of another type, because none of those is a durable artifact."""
    classified = []

    def spy_classify(user_objective):
        classified.append(user_objective)
        return "novelty_curation"

    monkeypatch.setattr(ac, "classify_artifact_objective", spy_classify)

    proposal_turn = [{"entry_type": "experiment_proposal", "entry_id": "e1", "derived_from": ["m1"]}]
    assert artifact_completion_corrective("done", "design the validation experiment", proposal_turn) is None

    novelty_turn = [{"entry_type": "recommendation", "entry_id": "e2", "derived_from": ["a", "b"]}]
    assert artifact_completion_corrective("done", "which pathways are novel", novelty_turn) is None

    finding_turn = [{"entry_type": "finding", "entry_id": "e3", "derived_from": ["c"]}]
    assert artifact_completion_corrective("done", "design the validation experiment", finding_turn) is None
    assert classified == []

    turn_without_durable_artifact = [
        {"entry_type": "recommendation", "entry_id": "e4", "derived_from": []},
        {"entry_type": "finding", "entry_id": "e5", "derived_from": []},
        {"entry_type": "interpretation", "entry_id": "e6", "derived_from": ["d"]},
    ]
    assert artifact_completion_corrective("done", "which pathways are novel", turn_without_durable_artifact)
    assert classified == ["which pathways are novel"]


def test_completion_corrective_fires_per_class_when_nothing_persisted(monkeypatch):
    """With no artifact persisted this turn, the corrective is keyed to the
    classified objective and names that class's artifact type only:
    experiment_design names an experiment_proposal and not a recommendation,
    novelty_curation names a recommendation and not an experiment_proposal,
    anything else returns None. A corrective that named both would not be keyed
    to the objective at all. The classifier is monkeypatched so the branch is
    tested without an LLM call."""
    monkeypatch.setattr(ac, "classify_artifact_objective", lambda _obj: "experiment_design")
    msg = artifact_completion_corrective("prose", "write the validation experiment", [])
    assert msg and "experiment_proposal" in msg and "recommendation" not in msg

    monkeypatch.setattr(ac, "classify_artifact_objective", lambda _obj: "novelty_curation")
    msg = artifact_completion_corrective("prose", "prioritize the novel pathways", [])
    assert msg and "recommendation" in msg and "experiment_proposal" not in msg

    monkeypatch.setattr(ac, "classify_artifact_objective", lambda _obj: "none")
    assert artifact_completion_corrective("prose", "what did we find?", []) is None


def test_classifier_failure_does_not_enforce(monkeypatch):
    """A transient classifier (LLM) failure on an ordinary turn must return
    'none' and yield no corrective — the optional floor never fails a turn just
    because its best-effort classifier raised. Each classification attempts one
    model call carrying the user objective, so a floor that classified nothing at
    all is not mistaken here for one that tolerated a failure."""
    requests = []

    def _boom(**kwargs):
        requests.append(kwargs)
        raise RuntimeError("bedrock timeout")
    monkeypatch.setattr(ac, "llm_call", _boom)
    assert ac.classify_artifact_objective("run the differential") == "none"
    assert len(requests) == 1
    assert "run the differential" in requests[0]["task_prompt"]
    assert artifact_completion_corrective("an ordinary answer", "run the differential", []) is None
    assert len(requests) == 2


def test_agent_loop_floor_passes_when_retry_persists(monkeypatch):
    """When the first pass persists nothing but the one corrective retry does,
    agent_loop returns the retry's answer (not a diagnostic) and runs the core
    loop exactly twice — proving the floor grants a real second budget. The retry
    reads the check's own corrective as the latest message, from the user, and
    gets a fresh budget of at least one iteration but fewer than the first pass's
    50, so it is a short corrective attempt and not a replay of the first."""
    first_pass_budget = 50
    calls = []

    def fake_run(_system_prompt, messages, *_a, **kwargs):
        calls.append({"latest_message": dict(messages[-1]),
                      "max_iterations": kwargs.get("max_iterations")})
        if len(calls) == 1:
            return ("Here is the shortlist; I'll record it.", [], "prioritize novel pathways")
        return ("Persisted the prioritized recommendation.",
                [{"entry_type": "recommendation", "entry_id": "e", "derived_from": ["p"]}],
                "prioritize novel pathways")

    monkeypatch.setattr(core_utils, "_run_agent_iterations", fake_run)
    check = lambda _f, _o, writes: None if any(w["entry_type"] == "recommendation" for w in writes) else "persist a recommendation"
    messages = [{"role": "user", "content": "prioritize"}]
    out = agent_loop("sys", messages, [], lambda n, a: "",
                     max_iterations=first_pass_budget, completion_check=check)
    assert out == "Persisted the prioritized recommendation."
    assert len(calls) == 2
    retry = calls[1]
    assert retry["latest_message"] == {"role": "user", "content": "persist a recommendation"}
    assert retry["max_iterations"] in range(1, first_pass_budget)


@pytest.mark.parametrize("core_appends_answer", [True, False])
def test_agent_loop_floor_fails_loud_after_retry(monkeypatch, core_appends_answer):
    """When the artifact is still missing after the retry, agent_loop grants that
    retry first, then returns a loud ARTIFACT CONTRACT diagnostic that names the
    unmet requirement and leaves it as the final assistant message. It replaces
    the answer the core loop appended to the transcript, and is appended itself
    when the core loop left none, so the transcript never ends on a
    polished-but-empty answer or on the corrective."""
    answers = ["polished prose, nothing stored", "still nothing stored"]
    calls = []

    def fake_run(_system_prompt, messages, *_a, **_k):
        answer = answers[len(calls)]
        calls.append(answer)
        if core_appends_answer:
            messages.append({"role": "assistant", "content": answer})
        return (answer, [], "design the experiment")

    monkeypatch.setattr(core_utils, "_run_agent_iterations", fake_run)
    messages = [{"role": "user", "content": "design it"}]
    out = agent_loop("sys", messages, [], lambda n, a: "", completion_check=lambda *_: "persist an experiment_proposal")
    retry_answer_remains = any(message.get("content") == answers[1] for message in messages)
    assert out.startswith("ARTIFACT CONTRACT NOT MET")
    assert "persist an experiment_proposal" in out
    assert len(calls) == 2
    assert messages[-1]["role"] == "assistant" and messages[-1]["content"] == out
    assert not retry_answer_remains


def test_agent_loop_without_completion_check_is_unchanged(monkeypatch):
    """No completion_check (greeter/investigator path) → the core loop's answer
    is returned verbatim and runs exactly once, on the caller's own message list
    (which it mutates in place, as its callers' session history depends on) and
    with the caller's own tools; the wrapper appends nothing of its own to that
    transcript."""
    calls = []
    messages = [{"role": "user", "content": "hi"}]
    tools = [{"name": "store_write", "description": "persist an entry"}]

    def fake_run(_system_prompt, passed_messages, passed_tools, *_a, **_k):
        calls.append({"messages": passed_messages, "tools": passed_tools})
        return ("greeting", [], "obj")

    monkeypatch.setattr(core_utils, "_run_agent_iterations", fake_run)
    out = agent_loop("sys", messages, tools, lambda n, a: "")
    assert out == "greeting" and len(calls) == 1
    assert calls[0]["messages"] is messages
    assert calls[0]["tools"] == tools
    assert messages == [{"role": "user", "content": "hi"}]

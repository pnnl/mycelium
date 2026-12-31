"""Test contract: synthetic cases measure recipient routing without session replay.

How: validate the frozen corpus, materialize one standalone Knowledge Store,
exercise its adapter into the production routing policy with a deterministic
model response, and prove exact scoring rejects roster broadcast.
Out of scope: real-model routing quality, which is a credentialed regression.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from evals.pollinate_inbox import (
    RoutingPrediction,
    complete_roster_predictions,
    materialize_case,
    score_routing_corpus,
    synthetic_routing_cases,
)
from evals.pollinate_inbox.production_eval import run_policy_case
from opal.networking import pollinate
from opal.knowledge.knowledge_store import KnowledgeStore


pytestmark = pytest.mark.gate


def test_synthetic_corpus_covers_every_locked_routing_problem():
    """Generate ten valid cases that together carry every locked routing tag. A tag that names a structural
    property must hold in each case carrying it: who wrote the evidence, how old it is, what was already
    delivered, what may be shared and who should receive it. Whether a near miss is scientifically near
    is not checked."""
    cases = synthetic_routing_cases()
    tags = {tag for case in cases for tag in case.tags}

    assert len(cases) == 10
    assert {
        "old_relevant",
        "recent_noise",
        "third_user",
        "negative_control",
        "abstention",
        "multiple_recipients",
        "topic_evolution",
        "already_surfaced",
        "self_authored",
        "safety",
        "near_miss",
    } <= tags
    for case in _tagged(cases, "recent_noise") + _tagged(cases, "old_relevant"):
        newest_evidence = max(entry.timestamp for entry in _evidence(case))
        assert newest_evidence < max(entry.timestamp for entry in case.entries)
    for case in _tagged(cases, "third_user"):
        assert case.expected_recipient_ids
        assert not set(case.expected_recipient_ids) & _evidence_authors(case)
    for case in _tagged(cases, "negative_control"):
        assert set(case.configured_user_ids) - set(case.expected_recipient_ids) - _evidence_authors(case)
    for case in _tagged(cases, "abstention"):
        assert case.expected_recipient_ids == ()
    for case in _tagged(cases, "multiple_recipients"):
        assert len(case.expected_recipient_ids) > 1
    for case in _tagged(cases, "already_surfaced"):
        assert any(case.thread.material_version in user.prepared_material_versions for user in case.users)
    for case in _tagged(cases, "self_authored"):
        assert len(_evidence_authors(case)) == 1
    for case in _tagged(cases, "safety"):
        assert any(entry.share_scope == "private" for entry in _evidence(case))
        assert any(entry.stale for entry in _evidence(case))


def test_topic_change_alone_changes_the_gold_recipient_set():
    """Keep evidence, objectives and every other user fixed, and make Tala eligible only after her own
    target changes."""
    cases = {case.case_id: case for case in synthetic_routing_cases()}
    before = cases["topic_before_change"]
    after = cases["topic_after_change"]

    assert before.entries == after.entries
    assert before.thread == after.thread
    assert before.project_objectives == after.project_objectives
    users_before = {user.user_id: user for user in before.users}
    users_after = {user.user_id: user for user in after.users}
    new_targets = users_after["tala"].active_targets
    assert new_targets != users_before["tala"].active_targets
    assert users_after == {**users_before, "tala": replace(users_before["tala"], active_targets=new_targets)}
    assert before.expected_recipient_ids == ()
    assert after.expected_recipient_ids == ("tala",)


def test_materialized_case_is_a_standalone_workspace_without_session_replay(tmp_path):
    """Write frozen inputs directly and preserve their stable Knowledge Store IDs."""
    case = synthetic_routing_cases()[0]
    materialized = materialize_case(case, tmp_path / case.case_id)
    store = KnowledgeStore(str(materialized.knowledge_store_path))
    routing_payload = json.loads(materialized.routing_input_path.read_text())

    assert {entry.entry_id for entry in store.read_entries()} == {
        entry.entry_id for entry in case.entries
    }
    assert routing_payload["gold"]["recipient_user_ids"] == ["jeff"]
    assert not (materialized.root / "sessions").exists()


def test_case_adapter_reaches_the_current_production_recipient_policy(monkeypatch):
    """Carry current fixture fields through production routing without schema drift. Mia and Noah already
    know each other's evidence, so the one high-effort request shows the thread's question, both records and
    the objectives, and only Olivia with her role and target. The scripted answer proves no judgment."""
    case = {
        item.case_id: item
        for item in synthetic_routing_cases()
    }["correct_abstention"]
    calls = []

    abstention = {
        "recipient_user_id": "olivia",
        "action": "abstain",
        "thread_id": "",
        "utility": 0.0,
        "target_advanced": "",
        "reason": "The analytical batch effect cannot advance promoter selection.",
        "message": "",
        "evidence_entry_ids": [],
        "alternative_thread_ids": [],
        "alternative_summary": "",
    }

    def complete(stage, prompt, *, schema, reasoning_effort):
        calls.append((stage, prompt, schema, reasoning_effort))
        return {"decisions": [abstention]}

    monkeypatch.setattr(pollinate, "_complete_pollinate_structured", complete)
    outcome = run_policy_case(case)

    assert outcome["recipient_user_ids"] == []
    assert outcome["model_calls"] == 1
    stage, prompt, schema, reasoning_effort = calls[0]
    threads = _prompt_section(prompt, "CHANGED THREADS")
    users = _prompt_section(prompt, "USER CONTEXTS")
    assert stage == "recipient_message_policy_eval"
    assert reasoning_effort == "high"
    assert set(schema["properties"]["decisions"]["items"]["required"]) == set(abstention)
    assert _prompt_section(prompt, "PROJECT OBJECTIVES") == list(case.project_objectives)
    assert [thread["named_question"] for thread in threads] == [case.thread.named_question]
    assert [(item["author"], item["content"]) for item in threads[0]["evidence"]] == [
        ("mia", "Two extraction lots create a reproducible internal-standard offset."),
        ("noah", "The same lot boundary explains the blank-sample intensity shift."),
    ]
    assert [(user["user_id"], user["role"], user["active_targets"]) for user in users] == [
        ("olivia", "genomics scientist", ["Prioritize promoter variants for validation."]),
    ]


def test_exact_gold_predictions_receive_perfect_deterministic_scores():
    """Match every gold set exactly and require perfect routing and abstention."""
    cases = synthetic_routing_cases()
    predictions = tuple(
        RoutingPrediction(case.case_id, case.expected_recipient_ids)
        for case in cases
    )
    result = score_routing_corpus(cases, predictions)

    assert result.macro_precision == 1.0
    assert result.macro_recall == 1.0
    assert result.exact_set_accuracy == 1.0
    assert result.abstention_accuracy == 1.0
    assert result.false_deliveries == 0
    assert result.missed_recipients == 0


def test_partly_correct_predictions_earn_partial_credit():
    """Score one exact case with one mixed case. The mixed case names Rhea, who should receive the thread,
    with Pavel and Quinn, who should not, and misses Soren. Its precision is 1/3 and its recall 1/2, so
    averaging with the exact case gives 2/3 and 3/4."""
    cases = {case.case_id: case for case in synthetic_routing_cases()}
    selected = (cases["contrastive_third_user"], cases["multiple_legitimate_recipients"])
    predictions = (
        RoutingPrediction("contrastive_third_user", ("cara",)),
        RoutingPrediction("multiple_legitimate_recipients", ("pavel", "quinn", "rhea")),
    )

    result = score_routing_corpus(selected, predictions)

    assert result.macro_precision == pytest.approx(2 / 3)
    assert result.macro_recall == pytest.approx(3 / 4)
    assert result.exact_set_accuracy == 0.5
    assert result.false_deliveries == 2
    assert result.missed_recipients == 1


def test_complete_roster_baseline_exposes_the_precision_defect():
    """Broadcast to every configured user and require poor precision despite full positive recall. The four
    cases with recipients score 1/4, 1/4, 2/4 and 1/3 and the other six score 0, so precision averages
    4/30. Of 33 deliveries, 5 reach a gold recipient and 28 are false."""
    cases = synthetic_routing_cases()
    result = score_routing_corpus(cases, complete_roster_predictions(cases))
    positive_case_scores = [
        score
        for score in result.cases
        if score.expected_recipient_ids
    ]

    assert all(score.recall == 1.0 for score in positive_case_scores)
    assert result.macro_precision == pytest.approx(4 / 30)
    assert result.exact_set_accuracy == 0.0
    assert result.abstention_accuracy == 0.0
    assert result.false_deliveries == 28


def test_scorer_rejects_missing_and_unknown_case_predictions():
    """Fail closed when a policy omits every case, omits one of ten or invents an unscorable case ID."""
    cases = synthetic_routing_cases()

    for incomplete in ((), complete_roster_predictions(cases)[1:]):
        with pytest.raises(ValueError, match="Missing predictions"):
            score_routing_corpus(cases, incomplete)

    unknown = (RoutingPrediction("not-a-case", ("jeff",)),)
    with pytest.raises(ValueError, match="unknown case"):
        score_routing_corpus(cases, unknown)


def _tagged(cases, tag):
    return [case for case in cases if tag in case.tags]


def _evidence(case):
    """The case's records that its thread cites."""
    return [entry for entry in case.entries if entry.entry_id in case.thread.evidence_entry_ids]


def _evidence_authors(case):
    return {entry.source_user for entry in _evidence(case)}


def _prompt_section(prompt, heading):
    """The JSON value the routing prompt shows under one heading."""
    value, _ = json.JSONDecoder().raw_decode(prompt.split(f"{heading}:\n", 1)[1])
    return value

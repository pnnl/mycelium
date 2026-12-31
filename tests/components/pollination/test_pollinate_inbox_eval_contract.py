"""Test contract: synthetic cases measure recipient routing without session replay.

How: validate the frozen corpus, materialize one standalone Knowledge Store,
exercise its adapter into the production routing policy with a deterministic
model response, and prove exact scoring rejects roster broadcast.
Out of scope: real-model routing quality, which is a credentialed regression.
"""

from __future__ import annotations

import json

import pytest

from evals.pollinate_inbox import (
    RoutingPrediction,
    complete_roster_predictions,
    materialize_case,
    score_routing_corpus,
    synthetic_routing_cases,
)
from evals.pollinate_inbox.production_eval import run_policy_case
from opal import pollinate
from opal.knowledge_store import KnowledgeStore


pytestmark = pytest.mark.gate


def test_synthetic_corpus_covers_every_locked_routing_problem():
    """Generate valid cases covering all ten locked routing boundaries."""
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


def test_topic_change_alone_changes_the_gold_recipient_set():
    """Keep evidence fixed and make Tala eligible only after her target changes."""
    cases = {case.case_id: case for case in synthetic_routing_cases()}
    before = cases["topic_before_change"]
    after = cases["topic_after_change"]

    assert before.entries == after.entries
    assert before.thread == after.thread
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
    """Carry current fixture fields through production routing without schema drift."""
    case = {
        item.case_id: item
        for item in synthetic_routing_cases()
    }["correct_abstention"]
    calls = []

    def complete(stage, prompt, *, schema, reasoning_effort):
        calls.append((stage, prompt, schema, reasoning_effort))
        return {"decisions": [{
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
        }]}

    monkeypatch.setattr(pollinate, "_complete_pollinate_structured", complete)
    outcome = run_policy_case(case)

    assert outcome["recipient_user_ids"] == []
    assert outcome["model_calls"] == 1
    assert calls[0][0] == "recipient_message_policy_eval"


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


def test_complete_roster_baseline_exposes_the_precision_defect():
    """Broadcast every safe candidate and require poor precision despite full positive recall."""
    cases = synthetic_routing_cases()
    result = score_routing_corpus(cases, complete_roster_predictions(cases))
    positive_case_scores = [
        score
        for score in result.cases
        if score.expected_recipient_ids
    ]

    assert all(score.recall == 1.0 for score in positive_case_scores)
    assert result.macro_precision < 0.25
    assert result.exact_set_accuracy == 0.0
    assert result.abstention_accuracy == 0.0
    assert result.false_deliveries >= 20


def test_scorer_rejects_missing_and_unknown_case_predictions():
    """Fail closed when a policy omits a case or invents an unscorable case ID."""
    cases = synthetic_routing_cases()

    with pytest.raises(ValueError, match="Missing predictions"):
        score_routing_corpus(cases, ())

    unknown = (RoutingPrediction("not-a-case", ("jeff",)),)
    with pytest.raises(ValueError, match="unknown case"):
        score_routing_corpus(cases, unknown)

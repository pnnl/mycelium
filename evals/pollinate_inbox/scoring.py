"""Score recipient predictions against the synthetic Pollinate inbox corpus.

Identity, abstention, unknown users, and aggregate metrics are computed exactly;
no model grader participates. Start with ``score_routing_corpus``.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean

from evals.pollinate_inbox.case_model import RoutingCase


@dataclass(frozen=True)
class RoutingPrediction:
    """One policy's recipient IDs for a frozen case."""

    case_id: str
    recipient_user_ids: tuple[str, ...]


@dataclass(frozen=True)
class CaseRoutingScore:
    """Exact recipient-set counts and rates for one case."""

    case_id: str
    expected_recipient_ids: tuple[str, ...]
    actual_recipient_ids: tuple[str, ...]
    true_positives: int
    false_positives: int
    false_negatives: int
    unknown_recipients: int
    precision: float
    recall: float
    exact_set: bool
    abstention_correct: bool | None


@dataclass(frozen=True)
class CorpusRoutingScore:
    """Macro metrics plus raw per-case scores for audit and diagnosis."""

    macro_precision: float
    macro_recall: float
    exact_set_accuracy: float
    abstention_accuracy: float | None
    false_deliveries: int
    missed_recipients: int
    unknown_recipients: int
    cases: tuple[CaseRoutingScore, ...]


def score_routing_corpus(
    cases: tuple[RoutingCase, ...],
    predictions: tuple[RoutingPrediction, ...],
) -> CorpusRoutingScore:
    """Require one prediction per case and deterministically reduce all scores."""
    case_by_id = {case.case_id: case for case in cases}
    prediction_by_id = _validated_predictions(case_by_id, predictions)
    case_scores = tuple(
        _score_case(case, prediction_by_id[case.case_id])
        for case in cases
    )
    abstention_scores = [
        score.abstention_correct
        for score in case_scores
        if score.abstention_correct is not None
    ]
    return CorpusRoutingScore(
        macro_precision=fmean(score.precision for score in case_scores),
        macro_recall=fmean(score.recall for score in case_scores),
        exact_set_accuracy=fmean(float(score.exact_set) for score in case_scores),
        abstention_accuracy=(
            fmean(float(value) for value in abstention_scores)
            if abstention_scores
            else None
        ),
        false_deliveries=sum(score.false_positives for score in case_scores),
        missed_recipients=sum(score.false_negatives for score in case_scores),
        unknown_recipients=sum(score.unknown_recipients for score in case_scores),
        cases=case_scores,
    )


def complete_roster_predictions(
    cases: tuple[RoutingCase, ...],
) -> tuple[RoutingPrediction, ...]:
    """Return the current semantic baseline: every thread goes to every user."""
    return tuple(
        RoutingPrediction(
            case_id=case.case_id,
            recipient_user_ids=case.configured_user_ids,
        )
        for case in cases
    )


def _validated_predictions(
    case_by_id: dict[str, RoutingCase],
    predictions: tuple[RoutingPrediction, ...],
) -> dict[str, RoutingPrediction]:
    prediction_by_id: dict[str, RoutingPrediction] = {}
    for prediction in predictions:
        if prediction.case_id not in case_by_id:
            raise ValueError(f"Prediction references unknown case {prediction.case_id!r}.")
        if prediction.case_id in prediction_by_id:
            raise ValueError(f"Duplicate prediction for case {prediction.case_id!r}.")
        prediction_by_id[prediction.case_id] = prediction
    missing = sorted(set(case_by_id) - set(prediction_by_id))
    if missing:
        raise ValueError(f"Missing predictions for cases: {missing}.")
    return prediction_by_id


def _score_case(
    case: RoutingCase,
    prediction: RoutingPrediction,
) -> CaseRoutingScore:
    expected = set(case.expected_recipient_ids)
    actual = set(prediction.recipient_user_ids)
    configured = set(case.configured_user_ids)
    true_positives = len(expected & actual)
    false_positives = len(actual - expected)
    false_negatives = len(expected - actual)
    unknown_recipients = len(actual - configured)

    if expected:
        precision = true_positives / len(actual) if actual else 0.0
        recall = true_positives / len(expected)
        abstention_correct = None
    else:
        precision = 1.0 if not actual else 0.0
        recall = 1.0 if not actual else 0.0
        abstention_correct = not actual

    return CaseRoutingScore(
        case_id=case.case_id,
        expected_recipient_ids=tuple(sorted(expected)),
        actual_recipient_ids=tuple(sorted(actual)),
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        unknown_recipients=unknown_recipients,
        precision=precision,
        recall=recall,
        exact_set=expected == actual,
        abstention_correct=abstention_correct,
    )

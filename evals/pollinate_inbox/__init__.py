"""Synthetic evaluation support for recipient-specific Pollinate inbox delivery."""

from evals.pollinate_inbox.case_model import (
    MaterializedRoutingCase,
    RecipientLabel,
    RoutingCase,
    SyntheticEntry,
    SyntheticUserState,
    ThreadCandidate,
    materialize_case,
)
from evals.pollinate_inbox.scoring import (
    CaseRoutingScore,
    CorpusRoutingScore,
    RoutingPrediction,
    complete_roster_predictions,
    score_routing_corpus,
)
from evals.pollinate_inbox.synthetic_cases import synthetic_routing_cases

__all__ = [
    "CaseRoutingScore",
    "CorpusRoutingScore",
    "MaterializedRoutingCase",
    "RecipientLabel",
    "RoutingCase",
    "RoutingPrediction",
    "SyntheticEntry",
    "SyntheticUserState",
    "ThreadCandidate",
    "complete_roster_predictions",
    "materialize_case",
    "score_routing_corpus",
    "synthetic_routing_cases",
]

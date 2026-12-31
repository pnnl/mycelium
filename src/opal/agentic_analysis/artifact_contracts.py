"""Artifact-contract enforcement (issue #74).

Purpose: a durable floor so a typed scientific artifact is not stored
under-specified, and a turn whose objective was to produce one does not return
polished prose with nothing persisted.

Strategy: two independent layers, deliberately kept narrow.
  1. Store side — `missing_experiment_proposal_fields` is a pure validator the
     chat-facing `_exec_store_write` calls before writing an `experiment_proposal`.
     It rejects a write that does not name all six required fields (in metadata
     or as labeled content), naming exactly what is missing. It lives here, not
     in `KnowledgeStore.write_entry`, because that method has many direct callers
     (seed fixtures, intent review, run_python stamping, tests) that must stay
     unvalidated until audited — see ADR / issue #74 blast-radius note.
  2. Controller side — `artifact_completion_corrective` is the task-class-aware
     turn-completion check the agent loop runs at end-of-turn (opt-in, supplied
     only by the science-agent caller, never the greeter/investigator). It fires
     ONLY when (a) this turn persisted no matching typed artifact AND (b) the
     latest user objective classifies as experiment-design or novelty/
     prioritization. Ordinary recommendation/analysis turns are never forced to
     persist. One corrective retry, then the loop fails loudly.

Entry points: `missing_experiment_proposal_fields` (store side),
`artifact_completion_corrective` (controller side). The objective classifier
`classify_artifact_objective` makes one LLM call and is only reached when a turn
ended without a typed artifact.
"""

from __future__ import annotations

import logging
from typing import Any

from opal.core_utils import llm_call

log = logging.getLogger(__name__)


# --- Store side: experiment_proposal field validation ----------------------

# The six fields a validation experiment proposal must name (issue #73/#74).
EXPERIMENT_PROPOSAL_FIELDS = (
    "perturbation",
    "condition",
    "timepoint",
    "measurement",
    "quantitative_prediction",
    "decision_criterion",
)

# A field counts as present if any of its cues appears as a metadata key or in
# the content text. Cues are the field label plus the close synonyms the #73
# prompt and real proposals actually use — lenient enough not to reject a
# well-formed proposal that says "readout" for measurement or "decision rule"
# for the decision criterion, strict enough that an omitted field is caught.
_FIELD_CUES: dict[str, tuple[str, ...]] = {
    "perturbation": ("perturbation", "knockdown", "knockout", "overexpression", "crispri"),
    "condition": ("condition", "medium", "media"),
    "timepoint": ("timepoint", "time point", "time-point"),
    "measurement": ("measurement", "readout", "assay"),
    "quantitative_prediction": ("quantitative_prediction", "prediction", "predict"),
    "decision_criterion": ("decision_criterion", "decision criterion", "decision rule", "criterion"),
}


def _field_present(field: str, content_lower: str, metadata_keys: set[str]) -> bool:
    cues = _FIELD_CUES[field]
    if any(cue.replace(" ", "_") in metadata_keys or cue in metadata_keys for cue in cues):
        return True
    return any(cue in content_lower for cue in cues)


def missing_experiment_proposal_fields(content: str, metadata: dict[str, Any] | None) -> list[str]:
    """Return the required experiment_proposal fields that are absent from both
    the metadata keys and the content text. Empty list means the proposal names
    all six. Field order is preserved so the error message reads naturally."""
    content_lower = (content or "").lower()
    metadata_keys = {str(k).lower() for k in (metadata or {})}
    return [
        field for field in EXPERIMENT_PROPOSAL_FIELDS
        if not _field_present(field, content_lower, metadata_keys)
    ]


# --- Controller side: task-class-aware turn-completion check ----------------

_OBJECTIVE_CLASSES = ("experiment_design", "novelty_curation", "none")

_CLASSIFY_SYSTEM = (
    "You classify a researcher's request to OPAL into exactly one objective "
    "class. Answer with ONE token only, no punctuation.\n\n"
    "experiment_design — the request is to DESIGN or WRITE a concrete validation "
    "experiment / falsifiable test (a perturbation + readout the team would run).\n"
    "novelty_curation — the request is to JUDGE which pathways/targets are novel "
    "or to PRIORITIZE a shortlist of candidates for the project objective.\n"
    "none — anything else: running an analysis, answering a question, a routine "
    "recommendation, retrieval, synthesis that is not a prioritized novelty "
    "shortlist, or small talk.\n\n"
    "Default to 'none' unless the request clearly asks for a validation "
    "experiment design or a prioritized novelty judgment. Be conservative."
)


def classify_artifact_objective(user_objective: str) -> str:
    """Classify the latest user objective into one of _OBJECTIVE_CLASSES via one
    LLM call. Returns 'none' for anything that is not clearly an experiment-design
    or novelty/prioritization request, on any unexpected model output, AND on any
    classifier failure — this is an optional guard that runs on ordinary turns,
    so a transient classifier error must never fail the turn. The floor only
    fails loudly AFTER it has positively classified an artifact objective."""
    try:
        raw = llm_call(
            task_prompt=f"Classify this request:\n\n{user_objective}",
            sys_prompt=_CLASSIFY_SYSTEM,
            reasoning_effort="low",
        )
    except Exception as exc:  # noqa: BLE001 — classifier is best-effort, never fatal
        log.warning("artifact-objective classifier failed; not enforcing this turn: %s", exc)
        return "none"
    token = (raw or "").strip().split()[0].strip().lower() if raw and raw.strip() else "none"
    return token if token in _OBJECTIVE_CLASSES else "none"


def _persisted_experiment_proposal(this_turn_store_writes: list[dict]) -> bool:
    return any(w.get("entry_type") == "experiment_proposal" for w in this_turn_store_writes)


def _persisted_provenanced_recommendation(this_turn_store_writes: list[dict]) -> bool:
    return any(
        w.get("entry_type") in ("recommendation", "finding") and w.get("derived_from")
        for w in this_turn_store_writes
    )


_EXPERIMENT_DESIGN_CORRECTIVE = (
    "Your objective this turn was to design a validation experiment, but you "
    "have not persisted an experiment_proposal in THIS turn. Either call "
    "store_write(entry_type='experiment_proposal', ...) now with all six fields "
    "(perturbation, condition, timepoint, measurement, quantitative prediction, "
    "decision criterion) and derived_from the supporting evidence, OR — if the "
    "workspace lacks a grounded perturbation handle or measurement basis — give a "
    "substantive answer naming exactly what is missing and persist nothing. Do "
    "not promise a future write."
)

_NOVELTY_CORRECTIVE = (
    "Your objective this turn was a novelty judgment / prioritization, but you "
    "have not persisted a prioritized recommendation in THIS turn. Either call "
    "store_write now to persist a recommendation that ranks the candidates for "
    "the project objective, with non-empty derived_from provenance and "
    "human-gated novelty language (a candidate worth a human/literature check, "
    "not a settled fact), OR state plainly that the evidence supports no "
    "candidate. Do not promise a future write."
)


def artifact_completion_corrective(
    final_text: str,
    user_objective: str,
    this_turn_store_writes: list[dict],
) -> str | None:
    """Return a one-shot corrective instruction when the turn's objective was to
    produce a durable artifact but none was persisted in THIS turn; else None.

    Narrow by construction: if this turn persisted EITHER an experiment_proposal
    or a provenanced recommendation/finding, the turn already produced a durable
    artifact — return None without classifying (no LLM call, no nagging). Only a
    turn that persisted neither is classified, and enforcement fires solely for
    the experiment_design and novelty_curation classes — every other class,
    including ordinary recommendations and analyses, returns None.
    """
    if _persisted_experiment_proposal(this_turn_store_writes):
        return None
    if _persisted_provenanced_recommendation(this_turn_store_writes):
        return None

    objective_class = classify_artifact_objective(user_objective)
    if objective_class == "experiment_design":
        return _EXPERIMENT_DESIGN_CORRECTIVE
    if objective_class == "novelty_curation":
        return _NOVELTY_CORRECTIVE
    return None

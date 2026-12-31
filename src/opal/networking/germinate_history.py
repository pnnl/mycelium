"""Read identifiers and review state from historical step journals.

Historical entries stay addressable by their original publication operations.
historical_job identifies retired execution records. unfinished_historical_job
keeps them out of active work while preserving completed results and failures.
person_step_open interprets the review timestamp recorded against a step.
"""

from datetime import datetime


JOURNAL_OPERATION = "germinate-decision:"
AGENT_TASK_OPERATION = "germinate-step:"


def historical_job(metadata: dict) -> bool:
    """Recognize old job identities, including trials from before per-request planning grants."""
    operation = str(metadata.get("publication_operation", ""))
    return (metadata.get("origin") == "germinate"
            or operation.startswith((AGENT_TASK_OPERATION, "imported-trial:" + AGENT_TASK_OPERATION))
            or (bool(metadata.get("germinate_trial")) and "planning_request" not in metadata))


def unfinished_historical_job(metadata: dict) -> bool:
    """Unclaimed jobs may have no status. Neither they nor interrupted jobs can still make progress."""
    status = metadata.get("investigation_status") or "pending"
    return status in ("pending", "executing") and historical_job(metadata)


def person_step_open(store, journal: dict, step: dict, latest_entry_id: str) -> bool:
    """A review ends when its cited source is reviewed. Other requests end on a new thread version."""
    if len(step["record_ids"]) == 1:
        metadata = store.get_entry(step["record_ids"][0]).metadata or {}
        if metadata.get("pending_review"):
            return True
        reviewed_at = metadata.get("reviewed_at")
        if reviewed_at and datetime.fromisoformat(reviewed_at) > datetime.fromisoformat(journal["timestamp"]):
            return False
    return step["thread_entry_id"] == latest_entry_id

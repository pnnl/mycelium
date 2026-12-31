"""Publish synthetic thread versions for planner and trial selection tests."""

from dataclasses import replace

from opal.networking.pollinate_batch import ThreadState, ThreadUpdate, material_version, publish_thread_updates


NOW = "2026-11-16T12:00:00+00:00"


def _thread(store, number: int, *, priority: float, open_question: str, remaining_gap: str,
            previous_version: str | None = None, evidence_ids: tuple[str, ...] | None = None):
    """One thread version as Pollinate would publish it, cited to a finding of its own or to `evidence_ids`.

    With `previous_version` it is a later version of the same thread number.
    """
    if evidence_ids is None:
        evidence_ids = (store.write_entry("finding", f"Finding behind thread {number}.", "jeff"),)
    provisional = ThreadState(
        thread_id=f"thread-{number:02d}", title=f"Thread {number}", synthesis=f"Synthesis {number}.",
        open_question=open_question, material_evidence_ids=evidence_ids, objective_ids=("yield",),
        version="", updated_at=NOW, observed_entry_ids=evidence_ids, remaining_gap=remaining_gap)
    version = material_version(provisional)
    state = replace(provisional, version=version)
    update = ThreadUpdate(
        thread_id=state.thread_id, previous_version=previous_version, material_version=version, title=state.title,
        synthesis=state.synthesis, open_question=open_question, change_type="support",
        update_summary=f"Thread {number} gained support.", material_evidence_ids=evidence_ids,
        objective_ids=("yield",), novelty=0.5, scientific_importance=0.5, actionability=0.5,
        priority=priority, remaining_gap=remaining_gap, created_at=NOW)
    return update, state


def _publish_threads(store, threads, progress=()):
    updates = tuple(update for update, _ in threads)
    states = tuple(state for _, state in threads)
    publish_thread_updates(store, updates, states, tuple(progress))

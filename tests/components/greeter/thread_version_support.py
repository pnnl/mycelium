"""Publish thread versions for the greeter's gate tests, so the inbox rows they enqueue name a real version of their thread.

Strategy: each version cites one new finding by lummy and goes through Pollinate's own publication,
publish_thread_updates, so its record carries the thread ID and change type the session-start pull reads.
Successive versions of one thread differ in their synthesis, which gives each its own material version.
Entry points: publish_thread_version.
"""

from __future__ import annotations

from dataclasses import replace

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import ThreadState, ThreadUpdate, material_version, publish_thread_updates

NOW = "2026-08-16T12:00:00+00:00"


def publish_thread_version(store: KnowledgeStore, thread_id: str, change_type: str = "new_connection",
                           previous: str | None = None) -> tuple[str, str]:
    """Publish one version of the thread; `previous` is the material version it follows.

    Returns the version's entry ID and its material version.
    """
    finding = store.write_entry("finding", f"Evidence for {thread_id}: {change_type}.", "lummy")
    provisional = ThreadState(
        thread_id=thread_id, title=thread_id, synthesis=f"{thread_id} after {change_type}.",
        open_question="Does oxygen set the redox state?", material_evidence_ids=(finding,),
        objective_ids=("redox",), version="", updated_at=NOW, observed_entry_ids=(finding,))
    state = replace(provisional, version=material_version(provisional))
    update = ThreadUpdate(
        thread_id=thread_id, previous_version=previous, material_version=state.version, title=state.title,
        synthesis=state.synthesis, open_question=state.open_question, change_type=change_type,
        update_summary=state.synthesis, material_evidence_ids=(finding,), objective_ids=state.objective_ids,
        novelty=0.5, scientific_importance=0.5, actionability=0.5, priority=0.5, remaining_gap="",
        created_at=NOW)
    return publish_thread_updates(store, (update,), (state,), ())[0], state.version

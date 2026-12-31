"""Shared setup for scientific-model tests: real stores, real project configs, real thread versions.

Thread versions are produced by Pollinate's production validation and publication path
with a scripted organization response, so the model reads exactly what Pollinate writes.
ScriptedReconciler stands in for the reconciliation model call; tests that use it prove
deterministic mechanics only, never reconciliation judgment.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import yaml

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.networking.pollinate_batch import BatchPollinateContext, ProjectObjective, ThreadState, run_batch_pollination
from opal.project_config import ProjectConfig


OBJECTIVES = [{"id": "yield", "outcome": "Explain what limits product yield under each feed condition."}]


def make_workspace(tmp_path: Path) -> tuple[Path, KnowledgeStore]:
    root = tmp_path / "workspace"
    root.mkdir()
    return root, KnowledgeStore(str(root / "knowledge_store.jsonl"))


def make_project_config(tmp_path: Path, *, enabled: bool = True, max_threads: int = 8,
                        max_bytes: int = 200_000, objectives: list | None = None,
                        pollinate: dict | None = None) -> ProjectConfig:
    """Write a real project.yaml so reload() and mycelium_model behave as in production."""
    directory = tmp_path / "distro"
    directory.mkdir(exist_ok=True)
    document = {
        "project": {"name": "pilot", "description": "Feed-condition study.",
                    "objectives": OBJECTIVES if objectives is None else objectives},
        "paths": {"data": "./data", "schemas": "./schemas", "data_root": "./store"},
        "mycelium_model": {"enabled": enabled, "max_threads_per_run": max_threads, "max_prompt_bytes": max_bytes},
        "pollinate": pollinate or {"enabled": False},
        "background_worker": {"pollinate_enabled": bool(pollinate and pollinate.get("enabled"))},
    }
    (directory / "project.yaml").write_text(yaml.safe_dump(document))
    return ProjectConfig(str(directory))


def publish_thread(store: KnowledgeStore, root: Path, *, evidence_ids: list[str], question: str,
                   key: str = "", previous: ThreadState | None = None, title: str = "",
                   synthesis: str = "", observed_ids: list[str] | None = None) -> ThreadState:
    """Publish one new thread (key) or a material update of `previous` through Pollinate's real path."""
    result = publish_thread_result(store, root, evidence_ids=evidence_ids, question=question, key=key,
                                   previous=previous, title=title, synthesis=synthesis, observed_ids=observed_ids)
    if not result.thread_states:
        return previous
    return next(state for state in result.thread_states
                if previous is None or state.thread_id == previous.thread_id)


def publish_thread_result(store: KnowledgeStore, root: Path, *, evidence_ids: list[str], question: str,
                          key: str = "", previous: ThreadState | None = None, title: str = "",
                          synthesis: str = "", observed_ids: list[str] | None = None,
                          progress_objective: str | None = None):
    """The full Pollinate batch result for one scripted organization decision.

    progress_objective, when given, configures that objective and records progress on it, so the
    published version carries non-empty objective progress.
    """
    decisions = [dict(entry_id=entry_id, action="material_update",
                      thread_id=previous.thread_id if previous else None,
                      new_thread_key=None if previous else key, reason="Bears on the thread question.")
                 for entry_id in evidence_ids]
    decisions += [dict(entry_id=entry_id, action="attach_non_material",
                       thread_id=previous.thread_id if previous else None,
                       new_thread_key=None if previous else key, reason="Related context.")
                  for entry_id in observed_ids or []]
    update = dict(thread_id=previous.thread_id if previous else None, new_thread_key=None if previous else key,
                  title=title or question, synthesis=synthesis or f"Evidence so far on: {question}",
                  open_question=question, change_type="new_evidence", update_summary=f"Updated: {question}",
                  material_evidence_ids=evidence_ids, objective_ids=[], novelty=0.5,
                  scientific_importance=0.5, actionability=0.5, remaining_gap="Mechanism unresolved.")
    progress = [dict(objective_id=progress_objective, status="active", summary=f"Progress on: {question}",
                     unresolved_gaps=["Mechanism unresolved."], evidence_entry_ids=evidence_ids)
                ] if progress_objective else []
    response = dict(entry_decisions=decisions, thread_updates=[update] if evidence_ids else [],
                    objective_progress=progress)
    entries = [store.get_entry(entry_id) for entry_id in [*evidence_ids, *(observed_ids or [])]]
    objectives = (ProjectObjective(progress_objective, "Explain yield."),) if progress_objective else ()
    context = BatchPollinateContext("pilot", "Feed-condition study.", objectives, (previous,) if previous else (), ())
    return run_batch_pollination(entries=entries, context=context, complete=lambda *_: response,
                                 store=store, workspace_root=root)


def attach_observed(store: KnowledgeStore, root: Path, thread: ThreadState, entry_id: str) -> None:
    """Attach non-material evidence: Pollinate records membership but publishes no new version."""
    publish_thread(store, root, evidence_ids=[], question=thread.open_question, previous=thread,
                   observed_ids=[entry_id])


class ScriptedReconciler:
    """Return queued reconciliation responses in order and record each prompt it receives."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts: list[str] = []

    def __call__(self, prompt: str, schema: dict) -> dict:
        self.prompts.append(prompt)
        response = self.responses.pop(0) if self.responses else {"operations": []}
        if isinstance(response, BaseException):
            raise response
        return response(prompt) if callable(response) else response


def operation(op: str, **fields) -> dict:
    """A complete reconciliation operation with every schema field present."""
    base = dict(op=op, ref=None, target_id=None, content=None, source=None, target=None, predicate=None,
                edge_dispositions=None, provenance_ids=[], reason="Justified by the cited records.")
    return {**base, **fields}


def thread_version_id(store: KnowledgeStore, thread: ThreadState) -> str:
    return store.get_publication("thread-version:" + thread.version, "thread").entry_id


__all__ = ["OBJECTIVES", "ScriptedReconciler", "attach_observed", "make_project_config", "make_workspace",
           "operation", "publish_thread", "publish_thread_result", "replace", "thread_version_id"]

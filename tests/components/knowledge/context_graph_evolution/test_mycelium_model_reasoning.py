"""Test contract: the production reconciliation prompt makes the decision-table choices with a real model.

How: each data-only fixture under fixtures/mycelium_model builds a real store with records,
edges and Pollinate thread versions; run_model_batch then calls the production model once.
The raw decisions are graded deterministically against the fixture's `expected` block, which
is never part of the prompt, and the proposal must also pass validation and apply.
Out of scope: deterministic selection, approval and recovery mechanics (test_mycelium_model).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from opal import core_utils
from opal.knowledge import mycelium_model as model
from opal.knowledge import mycelium_model_runtime as runtime
from tests.components.knowledge.context_graph_evolution.mycelium_model_support import (
    make_project_config, make_workspace, publish_thread, thread_version_id,
)

pytestmark = [pytest.mark.regression, pytest.mark.eval_core,
              pytest.mark.skipif("AWS_BEARER_TOKEN_BEDROCK" not in os.environ,
                                 reason="Bedrock credentials required")]

FIXTURES = Path(__file__).parent / "fixtures" / "mycelium_model"
CASES = sorted(path.stem for path in FIXTURES.glob("*.json"))


@pytest.mark.parametrize("case_name", CASES)
def test_reconciliation_follows_the_decision_table(case_name, tmp_path, monkeypatch):
    """Build the fixture's workspace, reconcile its changed thread with the real model, and require that the
    raw decisions satisfy every expectation in the fixture (required or forbidden operations, edges and
    connections) and that the proposal validates and applies. The run must wait for approval exactly when the
    decisions include a rename or a drop, and when it applies, the relationship rows it published must
    themselves carry the required edges and connections, so a proposal that validates but persists a different
    graph, or holds back decisions that need no approval, fails."""
    case = json.loads((FIXTURES / f"{case_name}.json").read_text())
    root, store = make_workspace(tmp_path)
    refs = _build_case(store, root, case)
    responses = _capture_model_responses(monkeypatch)

    outcome = runtime.run_model_batch(store, root, make_project_config(tmp_path), "pilot")

    problems = _decision_problems(responses[0]["operations"], case["expected"], refs, store)
    print(json.dumps(dict(case=case_name, outcome=outcome, operations=responses[0]["operations"]), indent=2))
    expected_status = "awaiting_approval" if _needs_approval(responses[0]["operations"]) else "applied"
    assert outcome["status"] == expected_status, outcome
    assert not problems, _format_problems(case_name, problems)
    if outcome["status"] == "applied":
        required = dict(require_edges=case["expected"].get("require_edges", []),
                        require_connection=case["expected"].get("require_connection"))
        persisted_problems = _decision_problems(_published_edges(store), required, refs, store)
        assert not persisted_problems, _format_problems(f"{case_name} (published graph)", persisted_problems)


def _build_case(store, root, case: dict) -> dict:
    """Write the fixture's records, publish its threads, and add its pre-existing edges; returns ref → node."""
    refs = {}
    for record in case["records"]:
        refs[record["ref"]] = store.write_entry(record["entry_type"], record["content"], record["author"])
    versions = {}
    for thread in case["threads"]:
        state = publish_thread(store, root, evidence_ids=[refs[ref] for ref in thread["evidence"]],
                               question=thread["question"], key=thread["key"], synthesis=thread["synthesis"])
        versions[f"{thread['ref']}@1"] = thread_version_id(store, state)
        update = thread.get("update")
        if update:
            state = publish_thread(store, root, evidence_ids=[refs[ref] for ref in update["evidence"]],
                                   question=thread["question"], previous=state, synthesis=update["synthesis"])
        refs[thread["ref"]] = f"thread:{state.thread_id}"
    for edge in case["edges"]:
        source = versions.get(edge["source"]) or refs[edge["source"]]
        store.write_entry("relationship", edge["content"], "alice", metadata=dict(
            source_id=source, target_id=versions.get(edge["target"]) or refs[edge["target"]],
            predicate=edge["predicate"]))
    return refs


def _capture_model_responses(monkeypatch) -> list[dict]:
    responses = []
    real = core_utils.complete_structured

    def recording(prompt, schema, **kwargs):
        response = real(prompt, schema, **kwargs)
        responses.append(response)
        return response

    monkeypatch.setattr(core_utils, "complete_structured", recording)
    return responses


def _decision_problems(operations: list[dict], expected: dict, refs: dict, store) -> list[str]:
    """Compare raw model decisions with the fixture expectations, resolving IDs to fixture refs."""
    ops = {operation["op"] for operation in operations}
    edges = [(_ref_for(operation["source"], refs, store), operation["predicate"],
              _ref_for(operation["target"], refs, store)) for operation in operations
             if operation["op"] == "add_relationship"]
    problems = [f"forbidden operation {op}" for op in expected.get("forbid_ops", []) if op in ops]
    problems += [f"missing operation {op}" for op in expected.get("require_ops", []) if op not in ops]
    for rule in expected.get("require_edges", []):
        if not any(_edge_matches(edge, rule) for edge in edges):
            problems.append(f"missing edge {rule}")
    for rule in expected.get("forbid_edges", []):
        if any(_edge_matches(edge, dict(rule, either_direction=False)) for edge in edges):
            problems.append(f"forbidden edge {rule}")
    connection = expected.get("require_connection")
    if connection and not _connected([edge for edge in edges if edge[1] in connection["predicates"]],
                                     *connection["between"], _concept_refs(refs, store)):
        problems.append(f"no connection between {connection['between']} directly or through one concept")
    return problems


def _needs_approval(operations: list[dict]) -> bool:
    """Renames and drops, and decisions that depend on them, wait for approval; every other decision applies."""
    for operation in operations:
        if operation["op"] in ("rename_concept", "drop_relationship"):
            return True
    return False


def _published_edges(store) -> list[dict]:
    """Read the relationship rows the model run published, shaped like raw add_relationship operations."""
    edges = []
    for entry in store.read_entries(entry_type="relationship"):
        if entry.metadata.get("origin") != model.ORIGIN:
            continue
        edges.append(dict(op="add_relationship", source=entry.metadata["source_id"],
                          target=entry.metadata["target_id"], predicate=entry.metadata["predicate"]))
    return edges


def _ref_for(value, refs: dict, store) -> str:
    """Name an operation endpoint by its fixture ref; thread versions resolve to their thread's ref, and a concept
    the model run published counts as a concept added by the response."""
    by_node = {node: ref for ref, node in refs.items()}
    if value in by_node:
        return by_node[value]
    try:
        entry = store.get_entry(value)
    except (KeyError, TypeError):
        return f"new:{value}"
    if entry.entry_type == "concept" and (entry.metadata or {}).get("origin") == model.ORIGIN:
        return f"new:{value}"
    thread_id = (entry.metadata or {}).get("thread_id")
    return by_node.get(f"thread:{thread_id}", by_node.get(value, f"other:{value}"))


def _edge_matches(edge: tuple, rule: dict) -> bool:
    """Match an edge to a rule; a rule endpoint of "new:*" matches any concept added in the same response."""
    source, predicate, target = edge
    if predicate not in rule["predicates"]:
        return False
    if _endpoint_matches(source, rule["source"]) and _endpoint_matches(target, rule["target"]):
        return True
    return rule.get("either_direction", False) and (target, source) == (rule["source"], rule["target"])


def _endpoint_matches(actual: str, expected: str) -> bool:
    return actual.startswith("new:") if expected == "new:*" else actual == expected


def _concept_refs(refs: dict, store) -> set[str]:
    """Name the fixture refs whose records are concepts."""
    concepts = set()
    for ref, node in refs.items():
        if not node.startswith("thread:") and store.get_entry(node).entry_type == "concept":
            concepts.add(ref)
    return concepts


def _connected(edges: list[tuple], first: str, second: str, concepts: set[str]) -> bool:
    """Accept a direct edge, or outgoing edges from both endpoints to one shared fixture or newly added concept."""
    direct = {(source, target) for source, _, target in edges}
    if (first, second) in direct or (second, first) in direct:
        return True
    neighbours = {}
    for source, _, target in edges:
        neighbours.setdefault(source, set()).add(target)
    shared = neighbours.get(first, set()) & neighbours.get(second, set())
    return any(node in concepts or node.startswith("new:") for node in shared)


def _format_problems(case_name: str, problems: list[str]) -> str:
    return f"{case_name}: " + "; ".join(problems)

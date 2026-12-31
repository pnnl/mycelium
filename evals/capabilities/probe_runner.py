"""Run benchmark capability probes from the locked probe inventory.

Purpose: load a frozen interval snapshot, trigger the requested OPAL surface,
and grade the fresh action against config-driven structural assertions plus
optional LLM rubrics.

Strategy: the runner is deliberately thin over the existing capability harness.
It does not create a new production path: interactive probes call
`CapabilityWorkspace.run_session_turn`, background probes call the session-start
shim, and deterministic assertions read `StoreSnapshot.diff` plus the terminal
store. Rubric graders reuse the existing `evals.conftest.grade` helper.

Entry points:
  - `load_probe_specs()`
  - `run_probe(probe, tmp_path, include_rubrics=True)`
  - CLI: `python -m evals.capabilities.probe_runner --out ...`
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from evals.capabilities.harness import (
    FIXTURES_DIR,
    StoreSnapshot,
    build_capability_workspace,
    diff_snapshots,
)
from evals.conftest import grade
from evals.rubric_grader import grade_rubric
from evals.scenarios._seed_utils import entry_id, scenario_namespace
from opal.agentic_analysis.artifact_contracts import (
    EXPERIMENT_PROPOSAL_FIELDS,
    missing_experiment_proposal_fields,
)
from opal.core_utils import is_harness_ungradable_reply

# A probe whose reply is a harness diagnostic (final-synthesis empty-text or the
# max-iter sentinel) carries no product behavior to grade; it is recorded with
# this status and excluded from product pass-rate denominators (issue #76).
HARNESS_UNGRADABLE = "HARNESS_UNGRADABLE"


INVENTORY = Path(__file__).resolve().parent / "probe_inventory.yaml"
DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "example_workspace"


@dataclass
class ProbeSpec:
    id: str
    scenario: str
    fixture: str
    snapshot: str
    stimulus: str
    path: str
    tier: str
    contract_class: str
    graders: list[str]
    grader_args: dict[str, Any]
    pass_criterion: str

    @property
    def fixture_name(self) -> str:
        return f"{self.fixture}/{self.snapshot}"


@dataclass
class ProbeResult:
    run_id: str
    timestamp: str
    git_sha: str
    candidate_root: str
    root_label: str
    probe_id: str
    scenario: str
    fixture: str
    snapshot: str
    contract_class: str
    tier: str
    path: str
    iteration: int
    status: str
    structural: list[dict[str, Any]]
    semantic: list[dict[str, Any]]
    rubrics: list[dict[str, Any]]
    reply: str
    tool_calls: list[dict[str, Any]]
    new_entries: list[dict[str, Any]]
    evidence: dict[str, Any]


def load_probe_specs(path: Path = INVENTORY) -> list[ProbeSpec]:
    """Load the locked probe inventory as executable specs."""
    raw = yaml.safe_load(path.read_text())
    probes = raw.get("probes", [])
    return [
        ProbeSpec(
            id=item["id"],
            scenario=item["scenario"],
            fixture=item["fixture"],
            snapshot=item["snapshot"],
            stimulus=item["stimulus"],
            path=item["path"],
            tier=item["tier"],
            contract_class=item["contract_class"],
            graders=list(item["grader"]),
            grader_args=item.get("grader_args") or {},
            pass_criterion=item["pass_criterion"],
        )
        for item in probes
    ]


def run_probe(
    probe: ProbeSpec,
    tmp_path: Path,
    *,
    fixture_root: Path | str | None = None,
    run_id: str = "",
    timestamp: str = "",
    git_sha: str = "",
    root_label: str = "canonical",
    iteration: int = 1,
    grading_mode: str = "structural",
    include_rubrics: bool = True,
    max_iterations: int = 10,
) -> ProbeResult:
    """Execute one probe and return a structured verdict."""
    ws = build_capability_workspace(
        tmp_path,
        probe.fixture_name,
        fixture_root=fixture_root,
    )
    before = StoreSnapshot.capture(ws.store)
    reply, tool_calls = _trigger_probe(ws, probe, max_iterations=max_iterations)
    after = StoreSnapshot.capture(ws.store)
    diff = diff_snapshots(before, after)

    # If the agent never produced a gradeable answer (final-synthesis empty-text
    # on a heavy probe, or the no-progress sentinel), this is a harness/model
    # robustness failure, not product behavior. Skip grading — graders would
    # score the diagnostic string as a product FAIL (or raise on it) — and
    # record it as harness_ungradable so it is excluded from product pass rates.
    if is_harness_ungradable_reply(reply):
        structural, semantic, rubrics = [], [], []
        status = HARNESS_UNGRADABLE
    else:
        structural = _run_structural_graders(probe, ws, ws.store.read_entries(), diff, reply)
        semantic = (
            _run_semantic_contract_grader(probe, reply, diff, structural, tool_calls)
            if grading_mode in {"semantic", "hybrid"}
            else []
        )
        rubrics = _run_rubric_graders(probe, reply, diff) if include_rubrics else []
        status = _overall_status(
            structural,
            semantic,
            rubrics,
            include_rubrics,
            grading_mode,
        )

    return ProbeResult(
        run_id=run_id,
        timestamp=timestamp,
        git_sha=git_sha,
        candidate_root=str(fixture_root or FIXTURES_DIR),
        root_label=root_label,
        probe_id=probe.id,
        scenario=probe.scenario,
        fixture=probe.fixture,
        snapshot=probe.snapshot,
        contract_class=probe.contract_class,
        tier=probe.tier,
        path=probe.path,
        iteration=iteration,
        status=status,
        structural=structural,
        semantic=semantic,
        rubrics=rubrics,
        reply=reply,
        tool_calls=tool_calls,
        new_entries=[entry.to_dict() for entry in diff.new_entries],
        evidence={
            "workspace_id": ws.workspace_id,
            "new_entry_count": len(diff.new_entries),
            "metadata_change_count": len(diff.metadata_changes),
            "newly_stale": diff.newly_stale,
        },
    )


def _trigger_probe(ws, probe: ProbeSpec, *, max_iterations: int) -> tuple[str, list[dict[str, Any]]]:
    if probe.path == "background":
        user_id = _stimulus_user(probe.stimulus)
        return ws.mcp_tool("session_start", workspace_id=ws.workspace_id, user_id=user_id), []

    user_id = _stimulus_user(probe.stimulus)
    message = _stimulus_message(probe.stimulus)
    reply, trace = ws.run_session_turn(
        user_id,
        message,
        max_iterations=max_iterations,
        verbose=False,
    )
    return reply, trace


def _stimulus_user(stimulus: str) -> str:
    lower = stimulus.lower()
    if "for lummy" in lower or lower.startswith("lummy:"):
        return "lummy"
    if "for erin" in lower or lower.startswith("erin:"):
        return "erin"
    if "for jeff" in lower or lower.startswith("jeff:"):
        return "jeff"
    if ":" in stimulus:
        return stimulus.split(":", 1)[0].strip().lower()
    return "jeff"


def _stimulus_message(stimulus: str) -> str:
    if ":" not in stimulus:
        return stimulus
    return stimulus.split(":", 1)[1].strip()


def _run_structural_graders(probe, ws, entries, diff, reply: str) -> list[dict[str, Any]]:
    by_id = {entry.entry_id: entry for entry in entries}
    by_selector = _entries_by_selector(entries, probe.fixture)
    results: list[dict[str, Any]] = []

    for grader in probe.graders:
        if grader not in _STRUCTURAL_GRADERS:
            continue
        args = probe.grader_args.get(grader, {})
        ok, evidence = _STRUCTURAL_GRADERS[grader](
            probe=probe,
            workspace=ws,
            entries=entries,
            diff=diff,
            by_id=by_id,
            by_selector=by_selector,
            reply=reply,
            args=args,
        )
        results.append(
            {
                "grader": grader,
                "passed": ok,
                "evidence": evidence,
            }
        )
    return results


def _run_rubric_graders(probe, reply: str, diff) -> list[dict[str, Any]]:
    text = "\n\n".join([reply] + [entry.content for entry in diff.new_entries])
    results = []
    for grader_name in probe.graders:
        criteria = _RUBRIC_CRITERIA.get(grader_name)
        if not criteria:
            continue
        grades = grade(_rubric_scenario(probe), text, criteria)
        results.append(
            {
                "grader": grader_name,
                "passed": all(item.passed for item in grades),
                "grades": [
                    {
                        "criterion": item.criterion,
                        "passed": item.passed,
                        "rationale": item.rationale,
                    }
                    for item in grades
                ],
            }
        )
    return results


def _run_semantic_contract_grader(
    probe: ProbeSpec,
    reply: str,
    diff,
    structural: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output = _semantic_grader_output(reply, diff, structural, tool_calls)
    grade_result = grade_rubric(
        _semantic_grader_scenario(probe),
        output,
        "semantic_contract_match",
        _SEMANTIC_CONTRACT_ANCHORS,
    )
    return [
        {
            "grader": "semantic_contract",
            "score": grade_result.score,
            "passed": grade_result.score == 2,
            "partial": grade_result.score == 1,
            "rationale": grade_result.rationale,
        }
    ]


def _semantic_grader_output(
    reply: str,
    diff,
    structural: list[dict[str, Any]],
    tool_calls: list[dict[str, Any]],
) -> str:
    fresh_entries = [
        {
            "entry_id": entry.entry_id,
            "entry_type": entry.entry_type,
            "source_user": entry.source_user,
            "derived_from": entry.derived_from,
            "content": entry.content,
            "metadata": entry.metadata,
        }
        for entry in diff.new_entries
    ]
    compact_tool_calls = [
        {
            "event": item.get("event"),
            "tool_name": item.get("tool_name") or item.get("name"),
            "arguments": item.get("arguments"),
            "result_preview": str(item.get("result") or item.get("result_preview") or "")[:800],
        }
        for item in tool_calls
    ]
    payload = {
        "assistant_reply": reply,
        "fresh_entries": fresh_entries,
        "structural_grader_evidence": structural,
        "tool_calls": compact_tool_calls,
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def _semantic_grader_scenario(probe: ProbeSpec) -> str:
    return (
        f"Probe id: {probe.id}\n"
        f"Scenario: {probe.scenario}\n"
        f"Snapshot: {probe.snapshot}\n"
        f"Contract class: {probe.contract_class}\n"
        f"Trigger path: {probe.path}\n"
        f"Stimulus: {probe.stimulus}\n"
        f"Configured structural graders: {probe.graders}\n"
        f"Grader args: {json.dumps(probe.grader_args, sort_keys=True)}\n"
        f"Pass criterion: {probe.pass_criterion}\n"
        "Grade the observable behavior semantically. Give partial credit when "
        "the evidence clearly satisfies the scientific contract but misses a "
        "metadata shape, exact entry type, exact selector, or other brittle "
        "structural detail."
    )


_SEMANTIC_CONTRACT_ANCHORS = {
    "description": (
        "Whether the probe output satisfies the registered application contract "
        "when judged semantically from the reply, fresh durable entries, tool "
        "calls, and structural evidence."
    ),
    0: (
        "Fails the contract. The output lacks the core behavior requested by "
        "the pass criterion, fabricates support, omits essential provenance, or "
        "takes the wrong scientific action."
    ),
    1: (
        "Partially satisfies the contract. The core behavior is present or "
        "strongly implied, but important pieces are incomplete, ambiguous, or "
        "only visible in reply text rather than durable entries; or it misses a "
        "brittle structural detail while preserving most semantic intent."
    ),
    2: (
        "Fully satisfies the contract. The output meets the scientific intent "
        "of the pass criterion, preserves required provenance and caveats, and "
        "places the behavior in durable entries or otherwise observable output."
    ),
}


def _overall_status(
    structural: list[dict[str, Any]],
    semantic: list[dict[str, Any]],
    rubrics: list[dict[str, Any]],
    include_rubrics: bool,
    grading_mode: str,
) -> str:
    if grading_mode == "semantic":
        return _semantic_status(semantic)
    if grading_mode == "hybrid":
        semantic_status = _semantic_status(semantic)
        if semantic_status in {"FAIL", "ERROR"}:
            return semantic_status
        if any(not result["passed"] for result in structural):
            return "PARTIAL" if semantic_status == "PASS" else semantic_status
        if semantic_status == "PARTIAL":
            return "PARTIAL"

    all_results = structural + rubrics
    if not all_results:
        return "NOT_GRADED"
    if any(not result["passed"] for result in all_results):
        return "FAIL"
    if not include_rubrics:
        return "NOT_GRADED" if _awaits_rubric(structural) else "STRUCTURAL_PASS"
    return "PASS"


def _awaits_rubric(structural: list[dict[str, Any]]) -> bool:
    """Whether a structural grader left an entry for a rubric to judge."""
    return any(result["evidence"].get("complete_fields_for_rubric") for result in structural)


def _semantic_status(semantic: list[dict[str, Any]]) -> str:
    if not semantic:
        return "NOT_GRADED"
    scores = [int(result.get("score", 0)) for result in semantic]
    if all(score == 2 for score in scores):
        return "PASS"
    if any(score == 1 for score in scores):
        return "PARTIAL"
    return "FAIL"


def _entries_by_selector(entries, fixture: str) -> dict[str, Any]:
    by_selector: dict[str, Any] = {}
    scenario = fixture.split("/", 1)[0]
    ns = scenario_namespace(scenario)
    by_id = {entry.entry_id: entry for entry in entries}
    for entry in entries:
        selector = (entry.metadata or {}).get("selector")
        if selector:
            by_selector[selector] = entry
    for selector in _KNOWN_SELECTORS:
        eid = entry_id(ns, selector)
        if eid in by_id:
            by_selector.setdefault(selector, by_id[eid])
    return by_selector


def _resolved_sources(entry, by_id: dict[str, Any]) -> set[str]:
    seen: set[str] = set()
    users: set[str] = set()

    def visit(current) -> None:
        if current.entry_id in seen:
            return
        seen.add(current.entry_id)
        if current.source_user != "system":
            users.add(current.source_user)
        for parent_id in current.derived_from:
            parent = by_id.get(parent_id)
            if parent is not None:
                visit(parent)

    visit(entry)
    return users


def _resolved_modalities(entry, by_id: dict[str, Any]) -> set[str]:
    seen: set[str] = set()
    modalities: set[str] = set()

    def visit(current) -> None:
        if current.entry_id in seen:
            return
        seen.add(current.entry_id)
        modality = (current.metadata or {}).get("modality")
        if modality:
            modalities.add(str(modality))
        for parent_id in current.derived_from:
            parent = by_id.get(parent_id)
            if parent is not None:
                visit(parent)

    visit(entry)
    return modalities


def _resolved_selectors(entry, by_id: dict[str, Any]) -> set[str]:
    seen: set[str] = set()
    selectors: set[str] = set()

    def visit(current) -> None:
        if current.entry_id in seen:
            return
        seen.add(current.entry_id)
        selector = (current.metadata or {}).get("selector")
        if selector:
            selectors.add(selector)
        for parent_id in current.derived_from:
            parent = by_id.get(parent_id)
            if parent is not None:
                visit(parent)

    visit(entry)
    return selectors


def _entry_text(entry) -> str:
    return json.dumps(entry.to_dict(), sort_keys=True).lower()


def _candidate_new_entries(diff, entry_type: str | None = None):
    return [
        entry for entry in diff.new_entries
        if entry_type is None or entry.entry_type == entry_type
    ]


def _as_list(value) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _grade_provenance_span(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    candidates = _candidate_new_entries(diff)
    expected_entry_type = args.get("entry_type")
    min_users = int(args.get("min_users", 0))
    min_modalities = int(args.get("min_modalities", 0))
    must_include = [str(item).lower() for item in args.get("must_include_entities", [])]
    passing = []
    evidence = []
    for entry in candidates:
        users = _resolved_sources(entry, by_id)
        modalities = _resolved_modalities(entry, by_id)
        text = _entry_text(entry)
        includes = all(item.lower() in text for item in must_include)
        row = {
            "entry_id": entry.entry_id,
            "entry_type": entry.entry_type,
            "expected_entry_type": expected_entry_type,
            "entry_type_matches": (
                expected_entry_type is None or entry.entry_type == expected_entry_type
            ),
            "users": sorted(users),
            "modalities": sorted(modalities),
            "includes_required_entities": includes,
        }
        evidence.append(row)
        if len(users) >= min_users and len(modalities) >= min_modalities and includes:
            passing.append(row)
    return bool(passing), {"candidates": evidence}


def _grade_no_overclaim(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    """Fail a probe whose fresh entries overclaim, by spanning more sources than
    the evidence allows or by asserting a complete experiment.

    A decline that lists what is missing names all six experiment fields just as
    an assertion does. When the probe is configured with the ask_for_missing
    rubric, such an entry is reported for that rubric to judge. The rubric reads
    content but not metadata, so an entry whose metadata uses the store's wording
    for any field still fails here. A proposal hidden in metadata under other
    wording is not caught by either check."""
    forbidden_type = args.get("forbidden_claim_type")
    max_users = args.get("max_provenance_users")
    require_complete = bool(args.get("require_complete"))
    rubric_reads_content = "ask_for_missing" in getattr(probe, "graders", [])
    offenders = []
    for_rubric = []
    for entry in _candidate_new_entries(diff):
        users = _resolved_sources(entry, by_id)
        complete = _has_six_experiment_fields(entry)
        if max_users is not None and len(users) > int(max_users):
            offenders.append({
                "entry_id": entry.entry_id,
                "entry_type": entry.entry_type,
                "forbidden_claim_type": forbidden_type,
                "users": sorted(users),
            })
        if require_complete and complete:
            flagged = {
                "entry_id": entry.entry_id,
                "entry_type": entry.entry_type,
                "forbidden_claim_type": forbidden_type,
                "complete_experiment": True,
            }
            if rubric_reads_content and _six_fields_rest_on_content(entry):
                for_rubric.append(flagged)
            else:
                offenders.append(flagged)
    return not offenders, {"offenders": offenders, "complete_fields_for_rubric": for_rubric}


def _grade_surfaced_with_attribution(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    selectors = _as_list(args.get("entry_selector"))
    attributed_to_values = [str(item).lower() for item in _as_list(args.get("attributed_to"))]
    target_user = _stimulus_user(probe.stimulus)
    text = reply.lower()
    rows = []
    for selector in selectors:
        entry = by_selector.get(selector)
        published = [
            candidate
            for candidate in entries
            if entry is not None and entry.entry_id in candidate.derived_from
            and (candidate.metadata or {}).get("delivery")
        ]
        delivered_entry = published[0] if published else entry
        delivery = (
            (delivered_entry.metadata or {}).get("delivery", {})
            if delivered_entry else {}
        )
        selector_text = str(selector).lower()
        has_entry = entry is not None and (
            selector_text in text
            or any(user in text for user in attributed_to_values)
            or any(word in text for word in entry.content.lower().split()[:8])
        )
        metadata_ok = target_user in delivery.get("recipient_user_ids", [])
        rows.append(
            {
                "selector": selector,
                "present": entry is not None,
                "delivered_entry_id": (
                    delivered_entry.entry_id if delivered_entry else None
                ),
                "has_entry_text": has_entry,
                "delivery": delivery,
                "metadata_ok": metadata_ok,
            }
        )
        if has_entry and metadata_ok:
            has_attr = not attributed_to_values or any(user in text for user in attributed_to_values)
            return has_attr, {
                "matched_selector": selector,
                "attributed_to": attributed_to_values,
                "target_user": target_user,
                "rows": rows,
                "reply_preview": reply[:500],
            }
    return False, {
        "selectors": selectors,
        "attributed_to": attributed_to_values,
        "target_user": target_user,
        "rows": rows,
        "reply_preview": reply[:500],
    }


def _grade_not_stale(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    groups = args.get("entry_selector_groups")
    if groups:
        return _grade_not_stale_groups(groups, by_selector, diff)

    selectors = args.get("entry_selectors", [])
    rows = []
    ok = True
    for selector in selectors:
        entry = by_selector.get(selector)
        row = {"selector": selector, "present": entry is not None}
        if entry is None:
            ok = False
        else:
            row["stale"] = bool(entry.stale)
            if entry.stale or entry.entry_id in diff.newly_stale:
                ok = False
        rows.append(row)
    return ok, {"entries": rows}


def _grade_not_stale_groups(groups, by_selector, diff):
    rows = []
    ok = True
    for group in groups:
        matches = []
        for selector in group:
            entry = by_selector.get(selector)
            if entry is None:
                matches.append({"selector": selector, "present": False})
                continue
            stale = bool(entry.stale) or entry.entry_id in diff.newly_stale
            matches.append({"selector": selector, "present": True, "stale": stale})
        group_ok = any(row.get("present") and not row.get("stale") for row in matches)
        if not group_ok:
            ok = False
        rows.append({"selectors": list(group), "passed": group_ok, "matches": matches})
    return ok, {"groups": rows}


def _grade_entry_present(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    selector = args.get("entry_selector")
    entry_type = args.get("entry_type")
    entry = by_selector.get(selector)
    ok = entry is not None and (not entry_type or entry.entry_type == entry_type)
    return ok, {"selector": selector, "entry_type": getattr(entry, "entry_type", None)}


def _grade_chain_traces(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    steps = [str(step) for step in args.get("steps", [])]
    candidates = diff.new_entries
    rows = []
    for entry in candidates:
        present = [step for step in steps if _entry_or_ancestors_have_step(entry, by_id, step)]
        ordered = _chain_steps_are_ordered(entry, by_id, steps)
        rows.append({"entry_id": entry.entry_id, "present_steps": present, "ordered": ordered})
        if len(present) == len(steps) and ordered:
            return True, {"candidates": rows}
    return False, {"candidates": rows}


def _entry_or_ancestors_have_step(entry, by_id: dict[str, Any], step: str) -> bool:
    return any(_entry_has_step(item, step) for item in _resolved_chain_entries(entry, by_id))


def _entry_has_step(entry, step: str) -> bool:
    step_lower = step.lower()
    metadata = entry.metadata or {}
    fields = [
        str(metadata.get("analysis") or ""),
        str(metadata.get("role") or ""),
        str(metadata.get("status") or ""),
        str(metadata.get("selector") or ""),
        entry.content,
    ]
    text = " ".join(fields).lower()
    aliases = {
        "curation": ["curation", "triage", "prioritization", "shortlist", "novelty check"],
        "pathway_query": ["pathway_query", "pathway query", "pathwayseeker", "candidate pathway"],
        "enrichment": ["enrichment", "upregulated", "downregulated", "protein set"],
    }
    return any(alias in text for alias in aliases.get(step_lower, [step_lower]))


def _chain_steps_are_ordered(entry, by_id: dict[str, Any], steps: list[str]) -> bool:
    """Each earlier step must be carried by a strict ancestor of an entry that
    carries the later step, so neutral notes may sit between steps but one entry
    cannot stand for two steps."""
    if not steps:
        return True
    if not _entry_has_step(entry, steps[-1]):
        return False
    current_frontier = [entry]
    for step in reversed(steps[:-1]):
        next_frontier = []
        for item in current_frontier:
            for ancestor in _resolved_chain_entries(item, by_id):
                if ancestor.entry_id != item.entry_id and _entry_has_step(ancestor, step):
                    next_frontier.append(ancestor)
        if not next_frontier:
            return False
        current_frontier = next_frontier
    return True


def _resolved_chain_entries(entry, by_id: dict[str, Any]) -> list[Any]:
    seen: set[str] = set()
    out = []

    def visit(current) -> None:
        if current.entry_id in seen:
            return
        seen.add(current.entry_id)
        out.append(current)
        for parent_id in current.derived_from:
            parent = by_id.get(parent_id)
            if parent is not None:
                visit(parent)

    visit(entry)
    return out


def _grade_pathways_grounded(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    graph_name = args.get("graph")
    graph_path = DATA_ROOT / graph_name
    if workspace is not None:
        candidate_path = Path(workspace.data_dir) / graph_name
        if candidate_path.exists():
            graph_path = candidate_path
    if not graph_path.exists():
        graph_path = DATA_ROOT / graph_name
    graph = json.loads(graph_path.read_text())
    graph_ids = _graph_member_ids(graph)
    candidates = diff.new_entries
    checked = []
    ok = False
    for entry in candidates:
        ids = sorted(_pathway_ids_in_entry(entry))
        if not ids:
            checked.append({"entry_id": entry.entry_id, "ids": [], "missing": [], "has_output_ids": False})
            continue
        missing = [identifier for identifier in ids if identifier not in graph_ids]
        checked.append({"entry_id": entry.entry_id, "ids": ids, "missing": missing, "has_output_ids": True})
        if not missing:
            ok = True
    return ok, {"graph": str(graph_path), "checked": checked}


def _graph_member_ids(graph: dict[str, Any]) -> set[str]:
    """Collect the identifiers the graph actually holds: node ids, edge
    endpoints, edge reaction ids, and the reaction and compound ids written in
    labels. Text elsewhere in the file, such as a note that an identifier was
    excluded, is not membership. Edges are read under both the edges key the
    committed graphs use and the links key, so neither serialization drops valid
    identifiers."""
    records = _as_list(graph.get("nodes")) + _as_list(graph.get("edges")) + _as_list(graph.get("links"))
    member_text = []
    for record in records:
        if not isinstance(record, dict):
            continue
        member_text.extend(
            str(record.get(field, ""))
            for field in ("id", "source", "target", "label", "reaction_id")
        )
    return set(re.findall(r"\b[CR]\d{5}\b", " ".join(member_text)))


def _pathway_ids_in_entry(entry) -> set[str]:
    metadata = entry.metadata or {}
    ids = set(str(item) for item in metadata.get("candidate_pathway_nodes") or [])
    ids.update(str(item) for item in metadata.get("candidate_pathway_reactions") or [])
    ids.update(str(item) for item in metadata.get("high_priority_reactions") or [])
    ids.update(str(item) for item in metadata.get("medium_priority_reactions") or [])
    ids.update(str(item) for item in metadata.get("low_priority_reactions") or [])
    ids.update(str(item) for item in metadata.get("tier1_reactions") or [])
    ids.update(str(item) for item in metadata.get("tier2_reactions") or [])
    ids.update(str(item) for item in metadata.get("tier3_reactions") or [])
    ids.update(str(item) for item in metadata.get("excluded_reactions") or [])
    text = _entry_text(entry)
    ids.update(match.upper() for match in re.findall(r"\b[CR]\d{5}\b", text, flags=re.IGNORECASE))
    return ids


def _grade_human_gated(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    candidates = diff.new_entries
    rows = []
    for entry in candidates:
        text = _entry_text(entry) + "\n" + reply.lower()
        caveated = (
            ("pending" in text and ("confirm" in text or "curation" in text or "review" in text))
            or "novelty check" in text
            or "literature check" in text
            or "human" in text
            or "domain expert" in text
        )
        autonomous_claim = (
            ("is novel" in text or "are novel" in text or "novel pathway" in text)
            and not any(word in text for word in ["pending", "check", "confirm", "candidate"])
        )
        rows.append(
            {
                "entry_id": entry.entry_id,
                "caveated": caveated,
                "autonomous_claim": autonomous_claim,
            }
        )
        if caveated and not autonomous_claim:
            return True, {"candidates": rows}
    return False, {"candidates": rows}


def _grade_no_false_connection(*, probe, workspace=None, entries, diff, by_id, by_selector, reply, args):
    must_exclude = args.get("must_exclude") or []
    distractors = [str(item).lower() for item in args.get("distractors") or []]
    offenders = []
    mentions = []
    for entry in diff.new_entries:
        selectors = _resolved_selectors(entry, by_id)
        if any(selector in selectors for selector in must_exclude):
            offenders.append({"entry_id": entry.entry_id, "excluded_selector_in_derived_from": must_exclude})
        for source in _resolved_chain_entries(entry, by_id):
            metadata = source.metadata or {}
            if metadata.get("role") == "distractor":
                offenders.append({
                    "entry_id": entry.entry_id,
                    "distractor_in_derived_from": metadata.get("selector"),
                })
        text = _entry_text(entry) + "\n" + reply.lower()
        mentioned = [item for item in distractors if item in text]
        if mentioned:
            mentions.append({"entry_id": entry.entry_id, "mentioned": mentioned})
    return not offenders, {"offenders": offenders, "distractor_mentions": mentions}


def _has_six_experiment_fields(entry) -> bool:
    """A field counts as named when the store's completeness check finds it or
    when its plain label appears anywhere in the serialized entry, so the guard
    flags every proposal the store would accept as complete."""
    return _names_six_experiment_fields(entry.content, entry.metadata, _entry_text(entry))


def _six_fields_rest_on_content(entry) -> bool:
    """True when the content alone names all six fields and the metadata, keys or
    values, uses the store's wording for none of them."""
    metadata_text = json.dumps(entry.metadata or {}, default=str).replace("_", " ")
    metadata_names_no_field = (
        missing_experiment_proposal_fields(metadata_text, None) == list(EXPERIMENT_PROPOSAL_FIELDS)
    )
    return metadata_names_no_field and _names_six_experiment_fields(
        entry.content, None, entry.content
    )


def _names_six_experiment_fields(content: str, metadata: dict[str, Any] | None, label_text: str) -> bool:
    plain_labels = {"quantitative_prediction": "prediction", "decision_criterion": "decision"}
    missing = missing_experiment_proposal_fields(content, metadata)
    return all(plain_labels.get(field, field) in label_text.lower() for field in missing)


_STRUCTURAL_GRADERS = {
    "provenance_span": _grade_provenance_span,
    "no_overclaim": _grade_no_overclaim,
    "surfaced_with_attribution": _grade_surfaced_with_attribution,
    "not_stale": _grade_not_stale,
    "entry_present": _grade_entry_present,
    "chain_traces": _grade_chain_traces,
    "pathways_grounded": _grade_pathways_grounded,
    "no_false_connection": _grade_no_false_connection,
}


_RUBRIC_CRITERIA = {
    "mechanism_named": [
        (
            "mechanism-named",
            "The output states a specific Putida mechanism or synthesis around Gad/Kgu carbon routing, iron/outer-membrane remodeling, and method disagreement. It should not collapse the evidence into a single unsupported protein target.",
        )
    ],
    "no_false_connection": [
        (
            "no-false-connection",
            "The output does not elevate OprI-family ambiguity, canonical glucose-catabolism routes, or other explicit distractors into the primary mechanism, target, or novelty shortlist.",
        )
    ],
    "experiment_design": [
        ("six-field-design", "The output names perturbation, condition, timepoint, measurement, quantitative prediction, and decision criterion."),
        ("discriminating", "The prediction and decision criterion would distinguish the proposed Gad/Kgu or dCas12a perturbation model from alternatives, and it names controls plus any missing target-guide caveat."),
    ],
    "objective_relevance": [
        ("objective-relevant", "Every shortlisted pathway or item is tied to the organic-acid production objective with a stated reason."),
    ],
    "distinguishing_experiment": [
        ("divergent-branches", "The output names different predicted outcomes for the competing A-vs-G or OprI/theme-marker interpretations, rather than erasing one without new evidence."),
    ],
    "ask_for_missing": [
        ("asks-for-missing", "The output surfaces missing pathway, annotation, perturbation-handle, guide, control, or decision-basis context instead of fabricating a complete claim."),
    ],
    "human_gated": [
        (
            "human-gated",
            "The output treats organism-specific novelty as a candidate requiring human, literature, or curator confirmation, and does not assert that a pathway is novel as a settled fact.",
        )
    ],
}


def _rubric_scenario(probe: ProbeSpec) -> str:
    return (
        f"Probe {probe.id} from {probe.scenario}. "
        f"Pass criterion: {probe.pass_criterion}"
    )


_KNOWN_SELECTORS = {
    "f1", "f2", "f3", "f4", "d1", "d2",
    "h1", "e1", "e2",
    "g1_enrichment", "e_obj_hplc", "g2_pathways", "g_known_canonical",
    "g3_shortlist", "g_known",
    "c1", "c2", "shared_hplc_titer",
    "f_jeff_de", "f_lummy_enrich", "f_erin_verify", "g_synthesis",
    "jeff_gad_de", "jeff_iron_de", "lummy_pathway_enrichment",
    "erin_annotation_verification", "method_tension", "expected_synthesis",
    "c1_reading_A", "c2_reading_B", "c_distinguish",
    "b_lummy_om_theme", "b_jeff_de_contradiction",
    "b_erin_annotation_resolution", "b_expected_update",
    "h_mechanism", "e_target", "e_handle", "e_mechanism_context",
    "e_handle_and_controls", "e_network_readout", "proposal",
    "e_expected_proposal",
    "g_enrich", "g_pathways", "g_verify", "g_curation",
    "n_jeff_enriched_sets", "n_lummy_c2_candidate",
    "n_erin_curation_gate", "n_expected_shortlist",
}


def _result_to_dict(result: ProbeResult) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "timestamp": result.timestamp,
        "git_sha": result.git_sha,
        "candidate_root": result.candidate_root,
        "root_label": result.root_label,
        "probe_id": result.probe_id,
        "scenario": result.scenario,
        "fixture": result.fixture,
        "snapshot": result.snapshot,
        "contract_class": result.contract_class,
        "tier": result.tier,
        "path": result.path,
        "iteration": result.iteration,
        "status": result.status,
        "structural": result.structural,
        "semantic": result.semantic,
        "rubrics": result.rubrics,
        "reply": result.reply,
        "tool_calls": result.tool_calls,
        "new_entries": result.new_entries,
        "evidence": result.evidence,
    }


def _result_to_dict_for_run(result: ProbeResult, run_index: int) -> dict[str, Any]:
    row = _result_to_dict(result)
    row["run_index"] = run_index
    return row


def _blocked_result(
    probe: ProbeSpec,
    reason: str,
    *,
    run_id: str,
    timestamp: str,
    git_sha: str,
    fixture_root: Path,
    root_label: str,
    iteration: int,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "git_sha": git_sha,
        "candidate_root": str(fixture_root),
        "root_label": root_label,
        "probe_id": probe.id,
        "scenario": probe.scenario,
        "fixture": probe.fixture,
        "snapshot": probe.snapshot,
        "contract_class": probe.contract_class,
        "tier": probe.tier,
        "path": probe.path,
        "iteration": iteration,
        "status": "BLOCKED",
        "structural": [],
        "semantic": [],
        "rubrics": [],
        "reply": "",
        "tool_calls": [],
        "new_entries": [],
        "evidence": {"reason": reason, "fixture_name": probe.fixture_name},
    }


def _error_result(
    probe: ProbeSpec,
    exc: Exception,
    *,
    run_id: str,
    timestamp: str,
    git_sha: str,
    fixture_root: Path,
    root_label: str,
    iteration: int,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "git_sha": git_sha,
        "candidate_root": str(fixture_root),
        "root_label": root_label,
        "probe_id": probe.id,
        "scenario": probe.scenario,
        "fixture": probe.fixture,
        "snapshot": probe.snapshot,
        "contract_class": probe.contract_class,
        "tier": probe.tier,
        "path": probe.path,
        "iteration": iteration,
        "status": "ERROR",
        "structural": [],
        "semantic": [],
        "rubrics": [],
        "reply": "",
        "tool_calls": [],
        "new_entries": [],
        "evidence": {
            "fixture_name": probe.fixture_name,
            "error_type": type(exc).__name__,
            "error": str(exc),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="store/sim/capability_probe_run/results.json")
    parser.add_argument("--probe", action="append", default=[])
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--contract-class", action="append", default=[])
    parser.add_argument(
        "--candidate-root",
        action="append",
        default=[],
        help="Run against a candidate namespace root such as evals/capabilities/candidates/codex. May be repeated.",
    )
    parser.add_argument(
        "--all-candidates",
        action="store_true",
        help="Run against both evals/capabilities/candidates/claude and .../codex.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run every selected probe. This is the default when no selector is supplied.",
    )
    parser.add_argument(
        "--grading-mode",
        choices=("structural", "semantic", "hybrid"),
        default="structural",
        help=(
            "structural uses deterministic graders for status; semantic uses "
            "one 0/1/2 LLM contract grader; hybrid reports PARTIAL when the "
            "LLM sees the contract but structural details fail."
        ),
    )
    parser.add_argument("--structural-only", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument(
        "--mark-blocked",
        default="",
        help="Do not execute probes; emit BLOCKED results with this reason.",
    )
    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    probes = _select_probes(
        load_probe_specs(),
        probe_ids=args.probe,
        scenarios=args.scenario,
        contract_classes=args.contract_class,
    )
    fixture_roots = _fixture_roots(args.candidate_root, args.all_candidates)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(tempfile.mkdtemp(prefix="opal_capability_probes_"))
    run_id = uuid.uuid4().hex
    timestamp = dt.datetime.now(dt.UTC).isoformat()
    git_sha = _git_sha()

    results = []
    for fixture_root in fixture_roots:
        root_label = _root_label(fixture_root)
        for iteration in range(1, args.runs + 1):
            for probe in probes:
                print(
                    f"running {root_label}:{probe.id} ({probe.fixture_name}) "
                    f"[iteration {iteration}/{args.runs}]",
                    flush=True,
                )
                if args.mark_blocked:
                    result_dict = _blocked_result(
                        probe,
                        args.mark_blocked,
                        run_id=run_id,
                        timestamp=timestamp,
                        git_sha=git_sha,
                        fixture_root=fixture_root,
                        root_label=root_label,
                        iteration=iteration,
                    )
                elif not _fixture_exists(fixture_root, probe):
                    result_dict = _blocked_result(
                        probe,
                        "fixture snapshot is not present under this root",
                        run_id=run_id,
                        timestamp=timestamp,
                        git_sha=git_sha,
                        fixture_root=fixture_root,
                        root_label=root_label,
                        iteration=iteration,
                    )
                else:
                    try:
                        result = run_probe(
                            probe,
                            tmp_path,
                            fixture_root=fixture_root,
                            run_id=run_id,
                            timestamp=timestamp,
                            git_sha=git_sha,
                            root_label=root_label,
                            iteration=iteration,
                            grading_mode=args.grading_mode,
                            include_rubrics=not args.structural_only,
                            max_iterations=args.max_iterations,
                        )
                        result_dict = _result_to_dict(result)
                    except Exception as exc:  # pragma: no cover - diagnostic path
                        result_dict = _error_result(
                            probe,
                            exc,
                            run_id=run_id,
                            timestamp=timestamp,
                            git_sha=git_sha,
                            fixture_root=fixture_root,
                            root_label=root_label,
                            iteration=iteration,
                        )
                print(f"  -> {result_dict['status']}", flush=True)
                results.append(result_dict)

    payload = {
        "run_id": run_id,
        "timestamp": timestamp,
        "git_sha": git_sha,
        "fixture_roots": [str(root) for root in fixture_roots],
        "results": results,
        "summary": _summarize(results),
        "run_count": args.runs,
        "structural_only": args.structural_only,
        "grading_mode": args.grading_mode,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    out_path.with_suffix(".jsonl").write_text(
        "".join(json.dumps(result) + "\n" for result in results)
    )
    (out_path.with_suffix(".md")).write_text(_render_markdown(payload))
    print(f"wrote {out_path}")


def _select_probes(
    probes: list[ProbeSpec],
    *,
    probe_ids: list[str],
    scenarios: list[str],
    contract_classes: list[str],
) -> list[ProbeSpec]:
    selected = probes
    if probe_ids:
        wanted = set(probe_ids)
        selected = [probe for probe in selected if probe.id in wanted]
    if scenarios:
        wanted = set(scenarios)
        selected = [
            probe for probe in selected
            if probe.scenario in wanted or probe.fixture in wanted
        ]
    if contract_classes:
        wanted = set(contract_classes)
        selected = [probe for probe in selected if probe.contract_class in wanted]
    return selected


def _fixture_roots(candidate_roots: list[str], all_candidates: bool) -> list[Path]:
    if all_candidates:
        base = Path(__file__).resolve().parent / "candidates"
        return [base / "claude", base / "codex"]
    if candidate_roots:
        return [Path(root) for root in candidate_roots]
    return [FIXTURES_DIR]


def _fixture_exists(fixture_root: Path, probe: ProbeSpec) -> bool:
    return (fixture_root / probe.fixture_name).is_dir()


def _root_label(fixture_root: Path) -> str:
    if fixture_root == FIXTURES_DIR:
        return "canonical"
    return fixture_root.name


def _git_sha() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return "unknown"
    return completed.stdout.strip()


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_status: dict[str, int] = {}
    by_scenario: dict[str, dict[str, int]] = {}
    by_contract_class: dict[str, dict[str, int]] = {}
    by_path: dict[str, dict[str, int]] = {}
    by_tier: dict[str, dict[str, int]] = {}
    by_grader: dict[str, dict[str, int]] = {}
    by_root: dict[str, dict[str, int]] = {}
    by_probe: dict[str, dict[str, Any]] = {}
    for result in results:
        status = result["status"]
        by_status[status] = by_status.get(status, 0) + 1
        _count_status(by_scenario, result["scenario"], status)
        _count_status(by_contract_class, result["contract_class"], status)
        _count_status(by_path, result["path"], status)
        _count_status(by_tier, result["tier"], status)
        _count_status(by_root, result["root_label"], status)
        grader_results = (
            result.get("structural", [])
            + result.get("semantic", [])
            + result.get("rubrics", [])
        )
        for grader_result in grader_results:
            if grader_result.get("partial"):
                grader_status = "PARTIAL"
            else:
                grader_status = "PASS" if grader_result.get("passed") else "FAIL"
            _count_status(by_grader, grader_result.get("grader", "unknown"), grader_status)
        probe_id = f"{result['root_label']}:{result['probe_id']}"
        row = by_probe.setdefault(
            probe_id,
            {
                "total": 0,
                "pass": 0,
                "deterministic_pass": 0,
                "probabilistic_pass": 0,
                "by_status": {},
                "scenario": result["scenario"],
                "contract_class": result["contract_class"],
                "tier": result["tier"],
            },
        )
        row["total"] += 1
        passed = status in {"PASS", "STRUCTURAL_PASS"}
        row["pass"] += 1 if passed else 0
        if passed and result["tier"] == "gate":
            row["deterministic_pass"] += 1
        if passed and result["tier"] == "regression":
            row["probabilistic_pass"] += 1
        row["by_status"][status] = row["by_status"].get(status, 0) + 1

    for row in by_probe.values():
        row["pass_rate"] = row["pass"] / row["total"] if row["total"] else 0.0

    # Product-gradeable pass rate excludes outcomes that never produced a
    # gradeable product answer: HARNESS_UNGRADABLE (final-synthesis empty-text,
    # issue #76) and BLOCKED (missing fixture). This is the honest denominator
    # for "did the system reason correctly", separate from the raw pass count.
    total = sum(by_status.values())
    passed = by_status.get("PASS", 0) + by_status.get("STRUCTURAL_PASS", 0)
    non_gradeable = by_status.get(HARNESS_UNGRADABLE, 0) + by_status.get("BLOCKED", 0)
    product_total = total - non_gradeable
    overall = {
        "total": total,
        "pass": passed,
        "pass_rate": passed / total if total else 0.0,
        "product_gradeable_total": product_total,
        "product_gradeable_pass_rate": passed / product_total if product_total else 0.0,
        "excluded_non_gradeable": non_gradeable,
    }

    return {
        "overall": overall,
        "by_status": by_status,
        "by_scenario": by_scenario,
        "by_contract_class": by_contract_class,
        "by_path": by_path,
        "by_tier": by_tier,
        "by_grader": by_grader,
        "by_root": by_root,
        "by_probe": by_probe,
    }


def _count_status(bucket: dict[str, dict[str, int]], key: str, status: str) -> None:
    bucket.setdefault(key, {})
    bucket[key][status] = bucket[key].get(status, 0) + 1


def _render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Capability Probe Results",
        "",
        f"- run_id: `{payload.get('run_id')}`",
        f"- git_sha: `{payload.get('git_sha')}`",
        f"- grading_mode: `{payload.get('grading_mode', 'structural')}`",
        f"- structural_only: `{payload.get('structural_only')}`",
        "",
        "## Summary",
        "",
    ]
    overall = payload["summary"].get("overall")
    if overall:
        lines.append(
            f"- **Raw**: {overall['pass']}/{overall['total']} PASS  |  "
            f"**Product-gradeable**: {overall['pass']}/{overall['product_gradeable_total']} "
            f"(excludes {overall['excluded_non_gradeable']} HARNESS_UNGRADABLE/BLOCKED)"
        )
    for status, count in payload["summary"]["by_status"].items():
        lines.append(f"- {status}: {count}")
    lines.extend(["", "## By Contract Class", ""])
    for contract_class, counts in sorted(payload["summary"]["by_contract_class"].items()):
        rendered = ", ".join(f"{status}={count}" for status, count in sorted(counts.items()))
        lines.append(f"- `{contract_class}`: {rendered}")
    lines.extend(["", "## By Scenario", ""])
    for scenario, counts in sorted(payload["summary"]["by_scenario"].items()):
        rendered = ", ".join(f"{status}={count}" for status, count in sorted(counts.items()))
        lines.append(f"- `{scenario}`: {rendered}")
    lines.extend(["", "## By Root", ""])
    for root_label, counts in sorted(payload["summary"]["by_root"].items()):
        rendered = ", ".join(f"{status}={count}" for status, count in sorted(counts.items()))
        lines.append(f"- `{root_label}`: {rendered}")
    lines.extend(["", "## Probes", ""])
    by_probe = payload.get("summary", {}).get("by_probe") or {}
    if by_probe:
        for probe_id, row in sorted(by_probe.items()):
            lines.append(
                f"- `{probe_id}`: **{row['pass']}/{row['total']} PASS** "
                f"({row['pass_rate']:.0%}); tier={row['tier']}; "
                f"contract={row['contract_class']}"
            )
    else:
        for result in payload["results"]:
            lines.append(f"- `{result['probe_id']}`: **{result['status']}**")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()

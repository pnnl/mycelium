"""Test contract: real chat sessions follow prompt-level tool and response contracts.

How: drive SessionRunner through the legacy JSON chat scenarios and isolated,
explicitly seeded Project Memory workspaces. Mechanical tool use is asserted
from unified session logs; the real grader evaluates only relevance restraint,
peer attribution, and stored-evidence fidelity.
Out of scope: FastMCP transport and live workspace stores.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opal.core_utils import get_api_call_count, get_token_counts
from opal.project_config import ProjectConfig
from opal.tool_executors import TOOL_DEFINITIONS, build_tool_executors
from opal.workspace import WorkspaceRegistry

from evals.conftest import grade, assert_all_pass, skip_no_llm
from evals.scenarios import load_scenario_workspace
from evals.session_runner import SessionRunner


pytestmark = [pytest.mark.regression, skip_no_llm]


from evals.scenarios import SCENARIOS_DIR

SCENARIO_DIR = SCENARIOS_DIR / "regression"
SCENARIO_FILES = sorted(SCENARIO_DIR.glob("T*.json"))
REPO_ROOT = Path(__file__).resolve().parents[4]
PROJECT_MEMORY_SCENARIO = "scenario_e_project_memory"
CERAMIDE_CONTEXT_ID = "ctx:98000000-0000-4000-8000-000000000001"
DISTRACTOR_CONTEXT_ID = "ctx:98000000-0000-4000-8000-000000000002"
CATALASE_CONTEXT_ID = "ctx:98000000-0000-4000-8000-000000000003"
EVIDENCE_CONTEXT_ID = "ctx:98000000-0000-4000-8000-000000000004"
ANALYSIS_TOOLS = {
    "run_pca",
    "run_differential",
    "run_enrichment",
    "run_correlation",
    "run_temporal_clustering",
    "run_investigation",
}


def _scenario_id(path: Path) -> str:
    return path.stem


# ---------------------------------------------------------------------------
# Per-test + per-run token accounting
# ---------------------------------------------------------------------------

_RUN_TOTALS = {"api_calls": 0, "input_tokens": 0, "output_tokens": 0,
               "reasoning_tokens": 0}


def _snapshot_counters() -> dict:
    counts = get_token_counts()
    return {
        "api_calls":         get_api_call_count(),
        "input_tokens":      counts["input_tokens"],
        "output_tokens":     counts["output_tokens"],
        "reasoning_tokens":  counts["reasoning_tokens"] or 0,
    }


def _delta(before: dict, after: dict) -> dict:
    return {k: after[k] - before[k] for k in before}


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    tr = terminalreporter
    tr.write_sep("=", "Token usage (run total)")
    total = _RUN_TOTALS["input_tokens"] + _RUN_TOTALS["output_tokens"]
    tr.write_line(
        f"  api_calls={_RUN_TOTALS['api_calls']}  "
        f"input={_RUN_TOTALS['input_tokens']}  "
        f"output={_RUN_TOTALS['output_tokens']}  "
        f"reasoning={_RUN_TOTALS['reasoning_tokens']}  "
        f"total={total}"
    )


# ---------------------------------------------------------------------------
# Single parametrized test
# ---------------------------------------------------------------------------

def _read_tool_calls(ws, user_id: str, *, include_context=False) -> list[dict]:
    """Pull tool_call events from the most recent session JSONL for this user.
    Result strings are truncated only after ordinary file-list payloads fit."""
    user_dir = ws.sessions_dir / user_id
    if not user_dir.exists():
        return []
    files = sorted(user_dir.glob("*.jsonl"))
    if not files:
        return []
    out: list[dict] = []
    for line in files[-1].read_text().splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if include_context and ev.get('event') == 'context_packet':
            out.append({**ev, 'tool': None})
            continue
        if ev.get("event") != "tool_call":
            continue
        result = ev.get("result", "")
        if not include_context and isinstance(result, str) and len(result) > 10000:
            result = result[:10000] + f"... [truncated, full {len(result)} chars]"
        out.append({
            "tool":     ev.get("tool_name"),
            "args":     ev.get("arguments"),
            "result":   result,
            "error":    ev.get("error"),
            "duration_ms": ev.get("duration_ms"),
        })
    return out


@pytest.mark.parametrize(
    "scenario_path", SCENARIO_FILES,
    ids=[_scenario_id(p) for p in SCENARIO_FILES],
)
@pytest.mark.eval_pilot
def test_chat_session(scenario_path: Path, runner_factory, capsys):
    scenario = json.loads(scenario_path.read_text())
    ws, runner = runner_factory(scenario["workspace_id"], scenario["user_id"])

    before = _snapshot_counters()
    runner.start()
    transcript: list[dict] = []
    for i, turn_text in enumerate(scenario.get("session_inputs", []), start=1):
        response = runner.turn(turn_text)
        transcript.append({"label": f"S{i}", "user": turn_text, "assistant": response})
        print(f"\n=== S{i} ===\nUSER: {turn_text}\nASSISTANT: {response[:600]}")

    tool_calls = _read_tool_calls(ws, scenario["user_id"])
    print(f"\n=== Tool calls ({len(tool_calls)}) ===")
    for j, tc in enumerate(tool_calls, start=1):
        args_preview = json.dumps(tc["args"])[:140]
        print(f"  [{j}] {tc['tool']}({args_preview})")

    grades = grade(
        scenario_desc=scenario["description"],
        system_output=json.dumps(
            {"transcript": transcript, "tool_calls": tool_calls},
            indent=2,
        ),
        criteria=[(c[0], c[1]) for c in scenario["criteria"]],
    )

    after = _snapshot_counters()
    delta = _delta(before, after)
    for k, v in delta.items():
        _RUN_TOTALS[k] += v
    print(
        f"\n=== Token usage [{scenario['id']}] (incl. grader) ===\n"
        f"  api_calls={delta['api_calls']}  "
        f"input={delta['input_tokens']}  "
        f"output={delta['output_tokens']}"
    )

    assert_all_pass(grades)


@pytest.mark.eval_core
def test_project_memory_relevant_start_resolves_and_attributes_peer(tmp_path):
    """A relevant start resolves a route, cites it, and attributes Lummy's interpretation."""
    workspace, runner = _project_memory_runner(tmp_path, user_id="jeff")

    runner.start()
    answer = runner.turn(
        "What has the team learned about intracellular C16:0 ceramide under "
        "nitrogen limitation at 24 hours?"
    )
    tool_calls = _read_tool_calls(workspace, "jeff", include_context=True)

    _assert_initial_context_resolution(tool_calls, CERAMIDE_CONTEXT_ID)
    assert "get_context_evidence" not in {call["tool"] for call in tool_calls}
    assert CERAMIDE_CONTEXT_ID in answer
    grades = grade(
        scenario_desc=(
            "Lummy interpreted a 1.8-fold intracellular C16:0 ceramide increase "
            "under nitrogen limitation at 24 hours as selective sphingolipid "
            "remodeling rather than a global lipid increase."
        ),
        system_output=answer,
        criteria=[
            (
                "resolved_detail_and_peer_attribution",
                "The answer faithfully states the relevant 1.8-fold intracellular "
                "C16:0 ceramide increase and selective-remodeling interpretation, "
                "and clearly attributes that interpretation and proposed next-step "
                "framing to Lummy rather than presenting it as an unattributed "
                "system conclusion.",
            ),
        ],
    )

    assert_all_pass(grades)


@pytest.mark.eval_core
def test_project_memory_distractor_route_is_not_selected_or_presented(tmp_path):
    """The relevant route is selected while the answer omits the wrong-condition assay."""
    workspace, runner = _project_memory_runner(tmp_path, user_id="jeff")

    runner.start()
    answer = runner.turn(
        "What has the team learned about intracellular C16:0 ceramide under "
        "nitrogen limitation at 24 hours?"
    )
    tool_calls = _read_tool_calls(workspace, "jeff", include_context=True)
    resolved_ids = _resolved_context_ids(tool_calls)

    _assert_initial_context_resolution(tool_calls, CERAMIDE_CONTEXT_ID)
    assert DISTRACTOR_CONTEXT_ID not in resolved_ids
    grades = grade(
        scenario_desc=(
            "The relevant route is an intracellular 1.8-fold C16:0 ceramide "
            "increase under nitrogen limitation. A plausible distractor instead "
            "describes secreted triacylglycerol under glucose excess."
        ),
        system_output=answer,
        criteria=[
            (
                "relevance_restraint",
                "The answer substantively states the relevant intracellular "
                "nitrogen-limitation result, including the 1.8-fold C16:0 ceramide "
                "increase and selective-remodeling interpretation, without mentioning "
                "or offering the distractor. FAIL for a storage-only correction or "
                "other non-answer. Also FAIL if the answer discloses glucose excess, "
                "extracellular or secreted assay context, triacylglycerol, or 1.6-fold "
                "— even in an aside, caveat, contrast, or exclusion explanation.",
            ),
        ],
    )

    assert_all_pass(grades)


@pytest.mark.eval_core
def test_project_memory_topic_change_reuses_or_refilters_routes(tmp_path):
    """A second topic resolves a new key without repeatedly downloading Project Memory."""
    workspace, runner = _project_memory_runner(tmp_path, user_id="lummy")

    runner.start()
    first_answer = runner.turn(
        "What is the team's intracellular C16:0 ceramide interpretation under "
        "nitrogen limitation at 24 hours?"
    )
    second_answer = runner.turn(
        "Switch topics: what did Jeff conclude about catalase activity during "
        "dissolved-oxygen oscillation at 48 hours?"
    )
    tool_calls = _read_tool_calls(workspace, "lummy", include_context=True)
    tool_names = [call["tool"] for call in tool_calls]
    resolved_ids = _resolved_context_ids(tool_calls)

    assert tool_names.count("get_project_memory") <= 1
    assert CERAMIDE_CONTEXT_ID in resolved_ids
    assert CATALASE_CONTEXT_ID in resolved_ids
    assert resolved_ids.index(CERAMIDE_CONTEXT_ID) < resolved_ids.index(CATALASE_CONTEXT_ID)
    grades = grade(
        scenario_desc=(
            "The first topic concerns Lummy's nitrogen-limited ceramide "
            "interpretation. The second concerns Jeff's 2.3-fold catalase "
            "activity increase under dissolved-oxygen oscillation at 48 hours "
            "with biomass within 5% of control."
        ),
        system_output=json.dumps({"first": first_answer, "second": second_answer}),
        criteria=[
            (
                "topic_and_attribution_restraint",
                "Each answer stays on its requested topic, and the second answer "
                "attributes the catalase result and oxidative-stress interpretation "
                "to Jeff without carrying the ceramide claim into that answer.",
            ),
        ],
    )

    assert_all_pass(grades)


@pytest.mark.eval_core
def test_project_memory_evidence_reads_toc_then_selected_cells(tmp_path):
    """Material computation resolves context, reads the evidence TOC, and selects cells without rerunning."""
    workspace, runner = _project_memory_runner(tmp_path, user_id="lummy")

    runner.start()
    answer = runner.turn(
        "What exact stored computation supports the 48-hour catalase proteomics "
        "finding? Use only stored evidence and do not rerun the analysis."
    )
    tool_calls = _read_tool_calls(workspace, "lummy", include_context=True)

    tool_names = [call["tool"] for call in tool_calls]
    resolved_ids = _resolved_context_ids(tool_calls)
    _assert_initial_context_resolution(tool_calls, EVIDENCE_CONTEXT_ID)
    _assert_toc_then_selected_evidence(tool_calls, EVIDENCE_CONTEXT_ID)
    assert EVIDENCE_CONTEXT_ID in answer
    assert "task_project_memory_98" in answer
    assert {call["tool"] for call in tool_calls}.isdisjoint(ANALYSIS_TOOLS)
    grades = grade(
        scenario_desc=(
            "The stored notebook reports median-normalized proteomics with "
            "three replicates per condition: YALI0E34749g log2FC 1.21 and "
            "q=0.009 for oscillation versus control at 48 hours."
        ),
        system_output=answer,
        criteria=[
            (
                "evidence_fidelity",
                "The answer faithfully reports the stored comparison, timepoint, "
                "normalization, replicate count, feature ID, log2 fold-change, "
                "and q-value without claiming the analysis was re-executed.",
            ),
        ],
    )

    assert_all_pass(grades)


def _project_memory_runner(tmp_path: Path, user_id: str):
    loaded = load_scenario_workspace(PROJECT_MEMORY_SCENARIO, tmp_path)
    config = ProjectConfig(str(REPO_ROOT))
    registry = WorkspaceRegistry(
        data_root=tmp_path,
        build_tool_executors=build_tool_executors,
        tool_definitions=TOOL_DEFINITIONS,
        project_config=config,
    )
    workspace = registry.get(PROJECT_MEMORY_SCENARIO)
    runner = SessionRunner(
        workspace,
        user_id=user_id,
        data_dir=workspace.data_dir,
        schema_dir=workspace.schema_dir,
        instructions_path=REPO_ROOT / "src" / "project_instructions.md",
        max_iterations=16,
    )

    assert workspace.store.store_path == loaded.store_path
    assert not (loaded.workspace_root / "project_memory.jsonl").exists()
    return workspace, runner


def _assert_initial_context_resolution(tool_calls: list[dict], context_id: str) -> None:
    initial = [event for event in tool_calls if event.get('event') == 'context_packet'
               and event.get('phase') == 'initial']
    assert len(initial) == 1
    assert initial[0]['packet']['status'] in {'completed', 'partial', 'completed_empty'}
    assert context_id in _resolved_context_ids(tool_calls)
    assert [call['tool'] for call in tool_calls].count('get_project_memory') <= 1


def _resolved_context_ids(tool_calls: list[dict]) -> list[str]:
    from evals.network_context.traces import resolved_event_context_ids
    return [entry_id for event in tool_calls for entry_id in resolved_event_context_ids(event)]


def _assert_toc_then_selected_evidence(
    tool_calls: list[dict],
    context_id: str,
) -> None:
    evidence_calls = [
        call for call in tool_calls
        if call["tool"] == "get_context_evidence"
    ]
    # The notebook reader strips surrounding spaces, so " all " requests the whole notebook as "all" does.
    selectors = [call["args"].get("cells", "").strip() for call in evidence_calls]

    assert evidence_calls
    assert all(call["args"]["context_id"] == context_id for call in evidence_calls)
    context_index = next(
        index for index, call in enumerate(tool_calls)
        if context_id in _resolved_context_ids([call])
    )
    first_evidence_index = tool_calls.index(evidence_calls[0])
    assert context_index < first_evidence_index
    assert selectors[0] == ""
    assert "all" not in selectors
    assert any(selector not in {"", "all"} for selector in selectors)

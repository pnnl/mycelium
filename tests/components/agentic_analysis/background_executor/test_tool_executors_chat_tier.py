"""Test contract: chat-tier retrieval tools return the right workspace data.

The search, full-finding, context, and notebook tools return the right shapes against
a real KnowledgeStore, with the right filtering and recency-sorting
behavior. Also covers the notebook builder that the background investigator
uses to write the audit-only .ipynb file alongside each finding: cell
layout, tool-call rendering rules, run_python source-embedding, stream-vs-
JSON output handling, and end-to-end notebook write + finding-metadata
stamping in the investigator path.

How: build a small workspace under tmp_path with one finding + matching
notebook on disk. Drive each tool through build_tool_executors and assert
on the parsed JSON result. For notebook-builder tests, hand-craft message
trails with the tool_calls shape the agent produces and call _build_notebook
directly. The investigator end-to-end test stubs agent_loop to skip the
LLM while letting the post-call notebook write + metadata stamping run.

Out of scope: the LLM-driven investigation chain itself (regression-tier
test_investigator_chain.py), and the chat agent's search-first calling
discipline (sprint-level runs).
"""

import ast
import json
import re
import pytest

pytestmark = pytest.mark.gate
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.tool_executors import CHAT_TOOL_DEFS, TOOL_DEFINITIONS, build_tool_executors


# ---------------------------------------------------------------------------
# Fixture: minimal workspace with one finding + one notebook
# ---------------------------------------------------------------------------

# About 3,000 characters, so a shortened preview cannot pass for the full text.
_CERAMIDE_TLDR = (
    "Ceramides accumulate under nitrogen limitation (mean log2FC "
    "+1.275). Top candidate driver: protein 5543 (acetyl-CoA "
    "acyltransferase, r = -0.94 with Cer 44:0;4O). Species that rise: "
    + ", ".join(f"Cer {carbons}:0;4O" for carbons in range(100, 300))
)


def _make_workspace(tmp_path: Path) -> tuple[KnowledgeStore, str, str]:
    """Build a workspace with one finding + matching notebook on disk.

    The task-scope and run_differential cells run past the first line and the
    first 120 characters, so a one-line summary cannot hold their full source.
    Returns (store, finding_entry_id, task_id).
    """
    store_path = tmp_path / "knowledge_store.jsonl"
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir()

    store = KnowledgeStore(str(store_path))
    task_id = "task_20260504T100000Z_abcd"

    entry_id = store.write_entry(
        entry_type="finding",
        content=(
            "## Full finding\n\nDetailed analysis of ceramide accumulation "
            "under Low_nitrogen. Top driver protein: jgi|YarliW29_1|5543 "
            "(acetyl-CoA acyltransferase, r = -0.94 vs Cer 44:0;4O)."
        ),
        source_user="system",
        derived_from=[],
        metadata={
            "tldr":          _CERAMIDE_TLDR,
            "task_id":       task_id,
            "notebook_path": f"notebooks/{task_id}.ipynb",
            "tool_chain":    ["get_schema", "run_differential", "store_write"],
        },
    )

    nb_path = nb_dir / f"{task_id}.ipynb"
    nb_path.write_text(json.dumps({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "opal": {
                "task_id":          task_id,
                "tool_chain":       ["get_schema", "run_differential", "store_write"],
                "finding_entry_id": entry_id,
            },
        },
        "cells": [
            {
                "cell_type": "markdown",
                "id":        "task_scope",
                "source":    [
                    "## Investigation goal\n\nCeramide analysis\n",
                    "\n## Why this matters\n\nNitrogen limitation redirects carbon into "
                    "storage lipids, so this decides the strains in the scale-up comparison.\n",
                ],
                "metadata":  {"opal": {"role": "task_scope"}},
            },
            {
                "cell_type":       "code",
                "id":              "step_001",
                "execution_count": 1,
                "source":          ['get_schema(file_path="data/lipidomics.csv")'],
                "outputs": [{
                    "output_type":     "execute_result",
                    "execution_count": 1,
                    "metadata":        {},
                    "data": {
                        "text/plain":       ["{n_features: 419, ...}"],
                        "application/json": {"n_features": 419},
                    },
                }],
                "metadata": {"opal": {"tool": "get_schema", "step": 1}},
            },
            {
                "cell_type":       "code",
                "id":              "step_002",
                "execution_count": 2,
                "source":          [
                    "run_differential(\n",
                    '    file_path="data/lipidomics/normalized_intensity_matrix.csv",\n',
                    '    condition_a="Low_nitrogen",\n',
                    '    condition_b="Control",\n',
                    '    timepoint="48hr",\n',
                    "    fdr_threshold=0.05,\n",
                    ")\n",
                ],
                "outputs": [{
                    "output_type": "stream",
                    "name":        "stdout",
                    "text":        ["Cer 34:0;2O log2FC=+2.77 ..."],
                }],
                "metadata": {"opal": {"tool": "run_differential", "step": 2}},
            },
        ],
    }))

    return store, entry_id, task_id


# ---------------------------------------------------------------------------
# search_findings
# ---------------------------------------------------------------------------

def test_search_findings_returns_candidates_with_full_tldr(tmp_path):
    """Seed one finding in the workspace and call search_findings(contains=...)
    that matches it. The result must be a single candidate carrying the full
    untruncated TLDR plus metadata.notebook_path and metadata.tool_chain so
    the calling agent has enough to either cite the finding or drill into
    its notebook. There must be no `score` field — the server is a
    structured-filter primitive, not a ranker.
    """
    store, entry_id, task_id = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["search_findings"](contains="ceramide"))
    assert len(result) == 1
    assert result[0]["entry_id"] == entry_id
    # Full TLDR untruncated (the ranking signal for the calling LLM)
    assert result[0]["tldr"] == _CERAMIDE_TLDR
    # Notebook path + tool_chain surfaced for drill-down
    assert result[0]["metadata"]["notebook_path"] == f"notebooks/{task_id}.ipynb"
    assert result[0]["metadata"]["tool_chain"] == ["get_schema", "run_differential", "store_write"]
    # No "score" field — server doesn't rank
    assert "score" not in result[0]


def test_search_findings_contains_filter_is_binary(tmp_path):
    """Seed one finding and search it with five `contains` values. The filter
    must be a binary substring test over content and TLDR. "xyznothing" occurs
    nowhere. "accumulation ceramide" has both words but not that phrase, so a
    word-overlap score would wrongly admit it. The finding must match the word
    "ceramide", a word fragment found only in its content ("cumulation") and one
    found only in its TLDR ("imitatio").
    """
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    for absent in ("xyznothing", "accumulation ceramide"):
        assert json.loads(executors["search_findings"](contains=absent)) == []
    for present in ("ceramide", "cumulation", "imitatio"):
        rows = json.loads(executors["search_findings"](contains=present))
        assert [row["entry_id"] for row in rows] == [entry_id], present


def test_search_findings_empty_contains_returns_all_candidates(tmp_path):
    """Write two findings in order (e1 first, e2 second). Call search_findings
    with no `contains` argument and confirm both findings come back, with
    the more recently written one (e2) listed first. Recency-DESC sort must
    apply even when no filter is supplied.
    """
    store_path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(store_path))
    e1 = store.write_entry(
        entry_type="finding", content="first", source_user="system",
        derived_from=[], metadata={"tldr": "First finding."})
    e2 = store.write_entry(
        entry_type="finding", content="second", source_user="system",
        derived_from=[], metadata={"tldr": "Second finding."})
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["search_findings"]())
    assert len(result) == 2
    # Sorted by timestamp DESC (most recent first)
    assert result[0]["entry_id"] == e2
    assert result[1]["entry_id"] == e1


def test_search_findings_recency_sort(tmp_path):
    """Write two findings that both match the term "ceramide": an older one
    whose content also contains "nitrogen" (which would score higher under
    any term-count ranker), then a newer one with just "ceramide". Call
    search_findings(contains="ceramide") and confirm the newer entry comes
    first — sort is recency-DESC, not relevance-by-term-count.
    """
    store_path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(store_path))
    e_old = store.write_entry(
        entry_type="finding", content="ceramide nitrogen",
        source_user="system", derived_from=[],
        metadata={"tldr": "older ceramide+nitrogen finding"})
    e_new = store.write_entry(
        entry_type="finding", content="ceramide",
        source_user="system", derived_from=[],
        metadata={"tldr": "newer single-term finding"})
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["search_findings"](contains="ceramide"))
    # Both match; the newer entry comes first (recency, NOT term-count score).
    assert result[0]["entry_id"] == e_new
    assert result[1]["entry_id"] == e_old


def test_search_findings_filters_stale(tmp_path):
    store_path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(store_path))
    eid = store.write_entry(
        entry_type="finding", content="ceramide work", source_user="system",
        derived_from=[], metadata={"tldr": "Ceramide finding."})
    trigger = store.write_entry(
        entry_type="finding", content="superseding finding", source_user="system",
        derived_from=[], metadata={"tldr": "Newer ceramide work."})
    store.flag_stale(eid, reason="superseded", triggering_entry_id=trigger)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["search_findings"](contains="ceramide"))
    assert len(result) == 1
    assert result[0]["entry_id"] == trigger


def test_search_findings_runtime_seconds_surfaced(tmp_path):
    """Write a finding whose metadata carries runtime_seconds=188.0, then
    call search_findings and confirm the returned candidate's
    metadata.runtime_seconds equals 188.0. This field is one of the cost-
    aware signals the calling agent uses to rank candidates.
    """
    store_path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(store_path))
    eid = store.write_entry(
        entry_type="finding", content="...", source_user="system",
        derived_from=[],
        metadata={"tldr": "x", "runtime_seconds": 188.0})
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["search_findings"]())
    assert result[0]["metadata"]["runtime_seconds"] == 188.0


def test_search_findings_surfaces_review_provenance_metadata(tmp_path):
    """Candidate rows include pending-review and capture provenance so the
    chat-tier ranker can de-emphasize inferred entries before citing them."""
    store_path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(store_path))
    store.write_entry(
        entry_type="hypothesis",
        content="DO oscillation drives oxidative stress.",
        source_user="jeff",
        metadata={
            "tldr": "Potential oxidative stress mechanism.",
            "pending_review": True,
            "capture": "inferred",
            "source_excerpt": "Could this be oxidative stress?",
            "tag": "idea",
        },
    )
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["search_findings"](entry_type="hypothesis"))
    metadata = result[0]["metadata"]
    assert metadata["pending_review"] is True
    assert metadata["capture"] == "inferred"
    assert metadata["source_excerpt"] == "Could this be oxidative stress?"
    assert metadata["tag"] == "idea"


# ---------------------------------------------------------------------------
# get_finding
# ---------------------------------------------------------------------------

def test_get_finding(tmp_path):
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_finding"](entry_id=entry_id))
    assert result["entry_id"] == entry_id
    assert result["entry_type"] == "finding"
    assert "tldr" in result["metadata"]
    assert "Detailed analysis" in result["content"]


def test_get_context_is_available_to_chat_with_viewer_scoped_executor(tmp_path):
    """The chat definition includes ``get_context`` and its raw executor resolves for a viewer."""
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_context"](context_id=entry_id, user_id="jeff"))
    chat_tool_names = {tool["function"]["name"] for tool in CHAT_TOOL_DEFS}

    assert result["entry"]["entry_id"] == entry_id
    assert "get_context" in chat_tool_names


def test_get_context_raw_executor_requires_viewer_identity(tmp_path):
    """A raw context call without ``user_id`` fails instead of degrading silently."""
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    with pytest.raises(TypeError, match="user_id"):
        executors["get_context"](context_id=entry_id)


def test_ask_chat_executor_injects_owner_identity_for_private_context(tmp_path):
    """The standalone chat path injects its viewer and resolves owner-private context."""
    from scripts.ask import _execute_chat_tool

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    entry_id = store.write_entry(
        "finding",
        "Jeff's private finding.",
        "jeff",
        share_scope="private",
    )
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(_execute_chat_tool(
        executors,
        "get_context",
        {"context_id": entry_id},
        "jeff",
    ))

    assert result["entry"]["entry_id"] == entry_id


def test_ask_chat_executor_hides_peer_private_findings(tmp_path):
    """The standalone chat path also scopes search and full-finding reads."""
    from scripts.ask import _execute_chat_tool

    store = KnowledgeStore(str(tmp_path / "knowledge_store.jsonl"))
    entry_id = store.write_entry(
        "finding",
        "Lummy private marker.",
        "lummy",
        metadata={"tldr": "private routing marker"},
        share_scope="private",
    )
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    search = _execute_chat_tool(executors, "search_findings", {}, "jeff")
    finding = _execute_chat_tool(
        executors,
        "get_finding",
        {"entry_id": entry_id},
        "jeff",
    )

    assert json.loads(search) == []
    assert json.loads(finding)["error"]["code"] == "not_found"


def test_ask_exposes_scoped_evidence_while_legacy_reader_stays_internal(tmp_path):
    """Public chat surfaces omit the unscoped legacy reader while raw callers retain it."""
    from scripts.ask import _chat_executors, _execute_chat_tool

    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    evidence = json.loads(_execute_chat_tool(
        executors,
        "get_context_evidence",
        {"context_id": entry_id},
        "jeff",
    ))
    legacy = json.loads(executors["get_investigation_notebook"](entry_id=entry_id))
    chat_tool_names = {tool["function"]["name"] for tool in CHAT_TOOL_DEFS}
    public_tool_names = {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
    ask_executors = _chat_executors(executors)

    assert evidence["evidence"] == legacy
    assert "get_context_evidence" in chat_tool_names
    assert "get_context_evidence" in public_tool_names
    assert "get_investigation_notebook" not in chat_tool_names
    assert "get_investigation_notebook" not in public_tool_names
    assert "get_investigation_notebook" not in ask_executors


# ---------------------------------------------------------------------------
# get_investigation_notebook
# ---------------------------------------------------------------------------

def test_get_investigation_notebook_toc(tmp_path):
    """Call get_investigation_notebook(entry_id=...) without a `cells`
    argument. The result is a table of contents: task_id, n_cells, the
    full tool_chain, and one row per cell ordered by cell_index, with each
    row carrying the tool name (extracted from cell metadata). This is the
    cheap navigation surface — full source and outputs come only when the
    agent asks for specific cells, so no field may carry the end of either
    long source or anything from the two stored outputs.
    """
    store, entry_id, task_id = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](entry_id=entry_id))
    assert result["task_id"] == task_id
    assert result["n_cells"] == 3
    assert result["tool_chain"] == ["get_schema", "run_differential", "store_write"]
    # Cells ordered by index
    assert [c["cell_index"] for c in result["cells"]] == [0, 1, 2]
    # Tool extracted from metadata
    assert result["cells"][1]["tool"] == "get_schema"
    assert result["cells"][2]["tool"] == "run_differential"
    # Full source and outputs stay out, whatever field might carry them
    contents = json.dumps(result)
    assert "scale-up comparison" not in contents
    assert "fdr_threshold" not in contents
    assert "n_features" not in contents
    assert "log2FC" not in contents


def test_get_investigation_notebook_specific_cells(tmp_path):
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](entry_id=entry_id, cells="1"))
    assert len(result["cells"]) == 1
    assert result["cells"][0]["cell_index"] == 1
    # Full source + outputs returned at the cell level
    assert "get_schema" in "".join(result["cells"][0]["source"])
    assert result["cells"][0]["outputs"][0]["data"]["application/json"]["n_features"] == 419


def test_get_investigation_notebook_all(tmp_path):
    """Selecting "all" returns the stored three-cell notebook complete and unchanged."""
    store, entry_id, task_id = _make_workspace(tmp_path)
    stored = json.loads((tmp_path / "notebooks" / f"{task_id}.ipynb").read_text())
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](entry_id=entry_id, cells="all"))
    assert result["nbformat"] == 4
    assert len(result["cells"]) == 3
    assert result == stored


def test_get_investigation_notebook_by_task_id(tmp_path):
    """With two notebooks on disk, each task_id returns its own stored notebook,
    and the table of contents describes the requested task."""
    store, _, task_id = _make_workspace(tmp_path)
    stored = json.loads((tmp_path / "notebooks" / f"{task_id}.ipynb").read_text())
    other_task_id = "task_20260504T110000Z_ef01"
    other = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"opal": {"task_id": other_task_id, "tool_chain": ["literature_search"]}},
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["Unrelated literature task"]}],
    }
    (tmp_path / "notebooks" / f"{other_task_id}.ipynb").write_text(json.dumps(other))
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    contents = json.loads(executors["get_investigation_notebook"](task_id=task_id))
    assert contents["task_id"] == task_id
    assert contents["tool_chain"] == ["get_schema", "run_differential", "store_write"]
    assert json.loads(executors["get_investigation_notebook"](task_id=task_id, cells="all")) == stored
    assert json.loads(executors["get_investigation_notebook"](task_id=other_task_id, cells="all")) == other


def test_get_investigation_notebook_missing_path(tmp_path):
    """Write a finding with no metadata.notebook_path, then call
    get_investigation_notebook on it. The result must be a JSON object
    with an "error" field that mentions "no notebook_path" — not a
    KeyError, not a silent empty result.
    """
    store_path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(store_path))
    eid = store.write_entry(
        entry_type="finding", content="...", source_user="system",
        derived_from=[], metadata={"tldr": "..."})
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](entry_id=eid))
    assert "error" in result
    assert "no notebook_path" in result["error"]


def test_get_investigation_notebook_invalid_cells_spec(tmp_path):
    """A non-numeric selector on a readable notebook is reported as a selector error."""
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](
        entry_id=entry_id, cells="not_a_number"))
    assert result["error"]["code"] == "invalid_cells"


def test_get_investigation_notebook_out_of_range(tmp_path):
    """The shared reader rejects an out-of-range selector as one global error."""
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](
        entry_id=entry_id, cells="999"))

    assert result["error"]["code"] == "invalid_cells"


# ---------------------------------------------------------------------------
# Notebook builder (in background_investigator)
# ---------------------------------------------------------------------------

@dataclass
class _FakeScope:
    description: str = "Test investigation"
    consumer: str = "jeff"
    benefit: str = "Testing the builder"
    required_data: list = None
    estimated_cost: str = "light"
    source: str = "explicit"

    def __post_init__(self):
        if self.required_data is None:
            self.required_data = []


def _rendered_outputs(cell: dict) -> list[tuple]:
    """List every output of a cell as (output type, stream name, complete text)."""
    return [
        (output["output_type"], output.get("name"), "".join(output.get("text", [])))
        for output in cell["outputs"]
    ]


def test_build_notebook_basic_shape():
    from opal.agentic_analysis.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "user", "content": "..."},
        {"role": "assistant", "tool_calls": [{
            "name": "get_schema",
            "arguments": {"file_path": "x.csv"},
            "result": json.dumps({"n_features": 100}),
        }]},
        {"role": "assistant", "tool_calls": [{
            "name": "store_write",
            "arguments": {"entry_type": "finding", "content": "..."},
            "result": json.dumps({"entry_id": "e-001"}),
        }]},
    ]
    tool_calls = _extract_tool_calls_from_messages(messages)
    nb = _build_notebook("task_test_001", scope, tool_calls, "e-001")

    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert nb["metadata"]["opal"]["task_id"] == "task_test_001"
    assert nb["metadata"]["opal"]["tool_chain"] == ["get_schema", "store_write"]
    assert nb["metadata"]["opal"]["finding_entry_id"] == "e-001"
    # Notebook-level audit-only flag
    assert nb["metadata"]["opal"]["executable"] is False
    assert nb["metadata"]["opal"]["kind"] == "audit_transcript"

    # Layout: disclaimer (md) + task_scope (md) + 2 code + finding_link (md)
    assert len(nb["cells"]) == 5
    assert nb["cells"][0]["cell_type"] == "markdown"
    assert nb["cells"][0]["metadata"]["opal"]["role"] == "disclaimer"
    assert nb["cells"][1]["cell_type"] == "markdown"
    assert nb["cells"][1]["metadata"]["opal"]["role"] == "task_scope"
    assert nb["cells"][2]["cell_type"] == "code"
    assert nb["cells"][2]["metadata"]["opal"]["tool"] == "get_schema"
    assert nb["cells"][3]["cell_type"] == "code"
    assert nb["cells"][3]["metadata"]["opal"]["tool"] == "store_write"
    assert nb["cells"][4]["cell_type"] == "markdown"
    assert nb["cells"][4]["metadata"]["opal"]["role"] == "finding_link"

    # Disclaimer text is unambiguous about non-executability
    disclaimer_src = "".join(nb["cells"][0]["source"]).lower()
    assert "do not run" in disclaimer_src
    assert "audit" in disclaimer_src


def test_build_notebook_renders_args_as_pseudo_call():
    """Render a three-argument call and a two-argument call, which use the
    multi-line and the one-line layout. Each cell must name its tool in a comment
    header and read as a Python call to that tool in which every argument the
    agent passed keeps its own value.
    """
    from opal.agentic_analysis.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    calls = [
        ("run_differential", {"file_path": "x.csv", "condition_a": "Low", "condition_b": "Control"}),
        ("get_schema", {"file_path": "x.csv", "sheet_name": "Lipids"}),
    ]
    messages = [
        {"role": "assistant", "tool_calls": [{"name": name, "arguments": arguments, "result": "[]"}]}
        for name, arguments in calls
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    # Cell 0 = disclaimer, cell 1 = task_scope, then one cell per tool call
    for cell, (name, arguments) in zip(nb["cells"][2:], calls, strict=True):
        code_src = "".join(cell["source"])
        # Tool name surfaces as a comment header for human/agent readability
        assert f"# tool: {name}" in code_src
        call = ast.parse(code_src).body[0].value
        rendered_arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in call.keywords}
        assert call.func.id == name
        assert rendered_arguments == arguments


def test_build_notebook_run_python_embeds_source_verbatim():
    """Build a message trail with one run_python tool call whose `code`
    argument is real multi-line Python with a blank line and an indented
    block. _build_notebook must embed that code verbatim as the cell source —
    every line in order, not wrapped in a pseudo run_python(code="...") call,
    and not JSON-escaped. Only comments sit above it, and they carry the
    other args (e.g. timeout_s).
    """
    from opal.agentic_analysis.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    code = "import pandas as pd\n\ndf = pd.read_csv('x.csv')\nif len(df):\n    print(df.shape)"
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name":      "run_python",
            "arguments": {"code": code, "timeout_s": 60},
            "result":    json.dumps({"stdout": "(100, 5)\n", "stderr": ""}),
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    cell = nb["cells"][2]    # disclaimer + task_scope precede tool cells
    src = "".join(cell["source"]).rstrip("\n")
    # Python source embedded verbatim — NOT wrapped in run_python(code="...")
    assert src.endswith("\n" + code)
    # Comment header with non-code args, and nothing else above the code
    header = src.removesuffix(code)
    assert "# tool: run_python" in header
    assert "timeout_s=60" in header
    assert all(line.startswith("#") for line in header.splitlines() if line)
    # Make sure the code is NOT JSON-wrapped
    assert 'run_python(code=' not in src
    assert '\\n' not in src   # literal backslash-n shouldn't appear


def test_build_notebook_run_python_outputs_stream_not_json():
    """Build a run_python tool call whose result is `{"stdout": "hello\\n",
    "stderr": ""}`. _build_notebook must render that stdout as a Jupyter
    `stream` output (name='stdout', text='hello\\n') so notebook viewers
    show it as plain console text — not as a `execute_result` JSON blob.
    """
    from opal.agentic_analysis.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name":      "run_python",
            "arguments": {"code": "print('hello')"},
            "result":    json.dumps({"stdout": "hello\n", "stderr": ""}),
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    assert _rendered_outputs(nb["cells"][2]) == [("stream", "stdout", "hello\n")]


def test_build_notebook_run_python_renders_stderr_separately():
    """Build one run_python call that wrote only to stderr and one that wrote to
    both streams. The first cell must show just the stderr text; the second must
    show each stream's own text under its own name, in either order.
    """
    from opal.agentic_analysis.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name":      "run_python",
            "arguments": {"code": "import x"},
            "result":    json.dumps({"stdout": "", "stderr": "Traceback...\n"}),
        }, {
            "name":      "run_python",
            "arguments": {"code": "print('loaded'); import x"},
            "result":    json.dumps({"stdout": "loaded\n", "stderr": "Traceback...\n"}),
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    assert _rendered_outputs(nb["cells"][2]) == [("stream", "stderr", "Traceback...\n")]
    assert sorted(_rendered_outputs(nb["cells"][3])) == [
        ("stream", "stderr", "Traceback...\n"),
        ("stream", "stdout", "loaded\n"),
    ]


def test_build_notebook_attaches_json_when_parseable():
    from opal.agentic_analysis.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name": "get_schema",
            "arguments": {"file_path": "x.csv"},
            "result": json.dumps({"n_features": 419, "n_samples": 54}),
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    out = nb["cells"][2]["outputs"][0]
    assert out["output_type"] == "execute_result"
    assert "application/json" in out["data"]
    assert out["data"]["application/json"]["n_features"] == 419


def test_build_notebook_falls_back_to_stream_for_non_json_result():
    """Build three tool calls whose results are not valid JSON: 2,800 characters
    of multi-line text, a JSON object cut off midway, and the same text from
    run_python. _build_notebook must render each result, complete and unchanged,
    as one stdout `stream` output rather than throwing or attaching it as
    malformed JSON.
    """
    from opal.agentic_analysis.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    plain_text = "plain text result, not JSON\n" * 100
    cut_off_json = '{"n_features": 419, "n_sam'
    messages = [
        {"role": "assistant", "tool_calls": [
            {"name": "get_schema", "arguments": {"file_path": "x.csv"}, "result": plain_text},
            {"name": "get_schema", "arguments": {"file_path": "x.csv"}, "result": cut_off_json},
            {"name": "run_python", "arguments": {"code": "print(1)"}, "result": plain_text},
        ]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    assert _rendered_outputs(nb["cells"][2]) == [("stream", "stdout", plain_text)]
    assert _rendered_outputs(nb["cells"][3]) == [("stream", "stdout", cut_off_json)]
    assert _rendered_outputs(nb["cells"][4]) == [("stream", "stdout", plain_text)]


def test_build_notebook_no_finding_omits_link_cell():
    from opal.agentic_analysis.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name": "get_schema", "arguments": {}, "result": "{}",
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    # Without a finding entry_id, no finding_link cell.
    roles = [c.get("metadata", {}).get("opal", {}).get("role") for c in nb["cells"]]
    assert "finding_link" not in roles


def test_mint_task_id_format():
    """A minted ID is task_<time>_<suffix>: the middle part is the UTC time of
    minting in ISO 8601 form, and the suffix is eight hexadecimal digits.
    """
    from opal.agentic_analysis.background_investigator import _mint_task_id
    before = datetime.now(timezone.utc).replace(microsecond=0)
    tid = _mint_task_id()
    after = datetime.now(timezone.utc)

    assert tid.startswith("task_")
    parts = tid.split("_")
    assert len(parts) == 3                    # task_<ts>_<hex>
    assert re.fullmatch(r"\d{8}T\d{6}(\.\d+)?Z", parts[1])
    assert before <= datetime.fromisoformat(parts[1]) <= after
    assert re.fullmatch(r"[0-9a-fA-F]{8}", parts[2])


def test_mint_task_id_uniqueness():
    """Mint 1,000 IDs in a tight loop, where timestamps repeat and only the
    32-bit random suffix keeps IDs apart. A fair suffix repeats in about one
    such sample in 8,600, so two repeats are allowed; three have odds below one
    in a trillion. Each suffix digit must take all 16 values, because a counter
    is unique here but would repeat in a second process.
    """
    from opal.agentic_analysis.background_investigator import _mint_task_id
    ids = {_mint_task_id() for _ in range(1000)}
    suffixes = [tid.split("_")[2].lower() for tid in ids]

    assert len(ids) >= 998
    for position in range(8):
        assert len({suffix[position] for suffix in suffixes}) == 16


# ---------------------------------------------------------------------------
# Investigator end-to-end: notebook is written, finding metadata stamped
# ---------------------------------------------------------------------------

def test_investigator_writes_notebook_and_stamps_finding(tmp_path, monkeypatch):
    """Pre-write two finding entries to the store, stub agent_loop with a fake
    that records one store_write tool call returning the next finding's
    entry_id, then run one investigator to completion on each. The test
    passes when every run leaves its own .ipynb file under tmp_path/notebooks
    and each finding's stamp leads back to its own run: notebook_path is an
    existing file named for the stamped task_id (task_ prefix), that notebook's
    metadata names the same task and finding, and tool_chain includes
    'store_write'.
    """
    from opal.agentic_analysis import background_investigator as bi
    from opal.agentic_analysis.background_investigator import BackgroundInvestigator, TaskScope

    store_path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(store_path))

    # The "findings" the investigator's tool calls will write, one per run.
    finding_ids = [
        store.write_entry(
            entry_type="finding",
            content=content,
            source_user="system",
            derived_from=[],
            metadata={"tldr": "stub tldr"},
        )
        for content in ("first stub finding", "second stub finding")
    ]
    unwritten_ids = iter(finding_ids)

    def _stub_agent_loop(*, messages, **kwargs):
        # Simulate a single store_write tool call that the agent made.
        finding_id = next(unwritten_ids)
        messages.append({
            "role": "assistant",
            "tool_calls": [{
                "name":      "store_write",
                "arguments": {"entry_type": "finding", "content": "..."},
                "result":    json.dumps({"entry_id": finding_id, "status": "stored"}),
            }],
        })

    monkeypatch.setattr(bi, "agent_loop", _stub_agent_loop)

    scope = TaskScope(
        description="stub", consumer="jeff", benefit="testing",
        required_data=[], estimated_cost="light", source="explicit",
    )
    inv = BackgroundInvestigator(
        tool_executors={}, tool_definitions=[], knowledge_store=store,
    )
    returned_ids = [inv.investigate(scope), inv.investigate(scope)]

    assert returned_ids == finding_ids

    # One notebook was written per run.
    nb_dir = tmp_path / "notebooks"
    assert nb_dir.exists()
    notebooks = list(nb_dir.glob("task_*.ipynb"))
    assert len(notebooks) == 2

    # Each finding is stamped with its own run.
    for finding_id in finding_ids:
        stamp = store.get_entry(finding_id).metadata
        assert stamp.get("task_id", "").startswith("task_")
        assert stamp.get("notebook_path") == f"notebooks/{stamp['task_id']}.ipynb"
        assert "store_write" in stamp.get("tool_chain", [])

        assert tmp_path / stamp["notebook_path"] in notebooks
        nb = json.loads((tmp_path / stamp["notebook_path"]).read_text())
        assert nb["metadata"]["opal"]["task_id"] == stamp["task_id"]
        assert nb["metadata"]["opal"]["finding_entry_id"] == finding_id


@pytest.fixture(autouse=True)
def _isolate_optional_context_model(monkeypatch):
    """These helper tests isolate investigator behavior; real preflight selection is covered by retrieval regressions."""
    import opal.agentic_analysis.context_execution as context_execution
    monkeypatch.setattr(context_execution, 'get_network_context', lambda *args, **kwargs: dict(
        status='completed_empty', entries=[], routes=[], trace=dict(retrieved=[], injected=[], used=[], model_calls=0)))

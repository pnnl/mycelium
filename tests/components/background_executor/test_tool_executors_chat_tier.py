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

import json
import pytest

pytestmark = pytest.mark.gate
from dataclasses import dataclass
from pathlib import Path

from opal.knowledge_store import KnowledgeStore
from opal.tool_executors import CHAT_TOOL_DEFS, TOOL_DEFINITIONS, build_tool_executors


# ---------------------------------------------------------------------------
# Fixture: minimal workspace with one finding + one notebook
# ---------------------------------------------------------------------------

def _make_workspace(tmp_path: Path) -> tuple[KnowledgeStore, str, str]:
    """Build a workspace with one finding + matching notebook on disk.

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
            "tldr": (
                "Ceramides accumulate under nitrogen limitation (mean log2FC "
                "+1.275). Top candidate driver: protein 5543 (acetyl-CoA "
                "acyltransferase, r = -0.94 with Cer 44:0;4O)."
            ),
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
                "source":    ["## Investigation goal\n\nCeramide analysis"],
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
                "source":          ['run_differential(condition_a="Low", condition_b="Control")'],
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
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["search_findings"](contains="ceramide"))
    assert len(result) == 1
    assert result[0]["entry_id"] == entry_id
    # Full TLDR untruncated (the ranking signal for the calling LLM)
    assert "Ceramides accumulate" in result[0]["tldr"]
    assert "5543" in result[0]["tldr"]
    # Notebook path + tool_chain surfaced for drill-down
    assert result[0]["metadata"]["notebook_path"].endswith(".ipynb")
    assert result[0]["metadata"]["tool_chain"] == ["get_schema", "run_differential", "store_write"]
    # No "score" field — server doesn't rank
    assert "score" not in result[0]


def test_search_findings_contains_filter_is_binary(tmp_path):
    """Seed one finding whose content includes the word "ceramide". Call
    search_findings(contains="xyznothing") and confirm an empty result;
    then call search_findings(contains="ceramide") and confirm exactly one
    match. The `contains` filter must be a binary substring test — an entry
    either matches or it does not, with no partial scoring.
    """
    store, _, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    # Misses
    assert json.loads(executors["search_findings"](contains="xyznothing")) == []
    # Hits
    assert len(json.loads(executors["search_findings"](contains="ceramide"))) == 1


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
    agent asks for specific cells.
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
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](entry_id=entry_id, cells="all"))
    assert result["nbformat"] == 4
    assert len(result["cells"]) == 3


def test_get_investigation_notebook_by_task_id(tmp_path):
    store, _, task_id = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](task_id=task_id))
    assert result["task_id"] == task_id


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
    store, entry_id, _ = _make_workspace(tmp_path)
    executors = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(executors["get_investigation_notebook"](
        entry_id=entry_id, cells="not_a_number"))
    assert "error" in result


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


def test_build_notebook_basic_shape():
    from opal.background_investigator import _build_notebook, _extract_tool_calls_from_messages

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
    from opal.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name": "run_differential",
            "arguments": {"file_path": "x.csv", "condition_a": "Low", "condition_b": "Control"},
            "result": "[]",
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    # Cell 0 = disclaimer, cell 1 = task_scope, cell 2 = first tool call
    code_src = "".join(nb["cells"][2]["source"])
    # Tool name surfaces as a comment header for human/agent readability
    assert "# tool: run_differential" in code_src
    assert "run_differential(" in code_src
    assert '"Low"' in code_src
    assert '"Control"' in code_src


def test_build_notebook_run_python_embeds_source_verbatim():
    """Build a message trail with one run_python tool call whose `code`
    argument is real multi-line Python. _build_notebook must embed that
    code verbatim as the cell source — not wrap it in a pseudo
    run_python(code="...") call, and not JSON-escape the newlines. The
    other args (e.g. timeout_s) appear as a comment header above the code.
    """
    from opal.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    code = "import pandas as pd\ndf = pd.read_csv('x.csv')\nprint(df.shape)"
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name":      "run_python",
            "arguments": {"code": code, "timeout_s": 60},
            "result":    json.dumps({"stdout": "(100, 5)\n", "stderr": ""}),
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    cell = nb["cells"][2]    # disclaimer + task_scope precede tool cells
    src = "".join(cell["source"])
    # Comment header with non-code args
    assert "# tool: run_python" in src
    assert "timeout_s=60" in src
    # Python source embedded verbatim — NOT wrapped in run_python(code="...")
    assert "import pandas as pd" in src
    assert "df = pd.read_csv('x.csv')" in src
    assert "print(df.shape)" in src
    # Make sure the code is NOT JSON-wrapped
    assert 'run_python(code=' not in src
    assert '\\n' not in src   # literal backslash-n shouldn't appear


def test_build_notebook_run_python_outputs_stream_not_json():
    """Build a run_python tool call whose result is `{"stdout": "hello\\n",
    "stderr": ""}`. _build_notebook must render that stdout as a Jupyter
    `stream` output (name='stdout', text='hello\\n') so notebook viewers
    show it as plain console text — not as a `execute_result` JSON blob.
    """
    from opal.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name":      "run_python",
            "arguments": {"code": "print('hello')"},
            "result":    json.dumps({"stdout": "hello\n", "stderr": ""}),
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    outs = nb["cells"][2]["outputs"]
    assert len(outs) == 1
    assert outs[0]["output_type"] == "stream"
    assert outs[0]["name"] == "stdout"
    assert "hello" in "".join(outs[0]["text"])


def test_build_notebook_run_python_renders_stderr_separately():
    from opal.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name":      "run_python",
            "arguments": {"code": "import x"},
            "result":    json.dumps({"stdout": "", "stderr": "Traceback...\n"}),
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    outs = nb["cells"][2]["outputs"]
    names = [o.get("name") for o in outs if o["output_type"] == "stream"]
    assert "stderr" in names


def test_build_notebook_attaches_json_when_parseable():
    from opal.background_investigator import _build_notebook, _extract_tool_calls_from_messages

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
    """Build a tool call whose result string is not valid JSON ("plain text
    result, not JSON"). _build_notebook must render that result as a
    `stream` output rather than throwing or attaching it as malformed JSON.
    """
    from opal.background_investigator import _build_notebook, _extract_tool_calls_from_messages

    scope = _FakeScope()
    messages = [
        {"role": "assistant", "tool_calls": [{
            "name": "get_schema",
            "arguments": {"file_path": "x.csv"},
            "result": "plain text result, not JSON",
        }]},
    ]
    nb = _build_notebook("task_test", scope, _extract_tool_calls_from_messages(messages), None)
    out = nb["cells"][2]["outputs"][0]
    assert out["output_type"] == "stream"
    assert out["name"] == "stdout"


def test_build_notebook_no_finding_omits_link_cell():
    from opal.background_investigator import _build_notebook, _extract_tool_calls_from_messages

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
    from opal.background_investigator import _mint_task_id
    tid = _mint_task_id()
    assert tid.startswith("task_")
    parts = tid.split("_")
    assert len(parts) == 3                    # task_<ts>_<hex>
    assert parts[1].endswith("Z")             # ISO8601 UTC marker
    assert len(parts[2]) == 8                 # 8 hex chars (32-bit suffix)


def test_mint_task_id_uniqueness():
    """Call _mint_task_id() 1000 times in a tight loop and confirm every
    returned ID is distinct. The minted IDs include a 32-bit random suffix,
    so even when the ISO8601 timestamp portion collides within the same
    second, the suffix must keep them unique.
    """
    from opal.background_investigator import _mint_task_id
    ids = {_mint_task_id() for _ in range(1000)}
    assert len(ids) == 1000


# ---------------------------------------------------------------------------
# Investigator end-to-end: notebook is written, finding metadata stamped
# ---------------------------------------------------------------------------

def test_investigator_writes_notebook_and_stamps_finding(tmp_path, monkeypatch):
    """Pre-write a finding entry to the store, stub agent_loop with a fake
    that records one store_write tool call returning that finding's
    entry_id, then run investigate() to completion. The test passes when
    a single .ipynb file exists under tmp_path/notebooks with the right
    finding_entry_id in its metadata, AND the finding entry's metadata
    has been stamped with task_id (task_ prefix), notebook_path (ending
    in .ipynb), and tool_chain (including 'store_write').
    """
    from opal import background_investigator as bi
    from opal.background_investigator import BackgroundInvestigator, TaskScope

    store_path = tmp_path / "knowledge_store.jsonl"
    store = KnowledgeStore(str(store_path))

    # The "finding" the investigator's tool call will write.
    finding_id = store.write_entry(
        entry_type="finding",
        content="stub finding",
        source_user="system",
        derived_from=[],
        metadata={"tldr": "stub tldr"},
    )

    def _stub_agent_loop(*, messages, **kwargs):
        # Simulate a single store_write tool call that the agent made.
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
    returned_id = inv.investigate(scope)

    assert returned_id == finding_id

    # Notebook was written.
    nb_dir = tmp_path / "notebooks"
    assert nb_dir.exists()
    notebooks = list(nb_dir.glob("task_*.ipynb"))
    assert len(notebooks) == 1
    nb = json.loads(notebooks[0].read_text())
    assert nb["metadata"]["opal"]["finding_entry_id"] == finding_id

    # Finding stamped.
    entry = store.get_entry(finding_id)
    assert entry.metadata.get("task_id", "").startswith("task_")
    assert entry.metadata.get("notebook_path", "").startswith("notebooks/")
    assert entry.metadata.get("notebook_path", "").endswith(".ipynb")
    assert "store_write" in entry.metadata.get("tool_chain", [])


@pytest.fixture(autouse=True)
def _isolate_optional_context_model(monkeypatch):
    """These helper tests isolate investigator behavior; real preflight selection is covered by retrieval regressions."""
    import opal.context_execution as context_execution
    monkeypatch.setattr(context_execution, 'get_network_context', lambda *args, **kwargs: dict(
        status='completed_empty', entries=[], routes=[], trace=dict(retrieved=[], injected=[], used=[], model_calls=0)))

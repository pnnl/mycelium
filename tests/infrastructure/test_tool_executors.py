"""Test contract: raw executors and session wrappers preserve production behavior.

How: bind tools to temporary stores, wrap them with a recording or file-backed session
manager, and assert result, capture, privacy, routing, and logging behavior without an LLM.
Out of scope: Bedrock calls and live network or MCP transport behavior.
"""

import hashlib
import io
import json
import urllib.request
import urllib.response
import zipfile
from email.message import Message
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gate

from opal.knowledge.knowledge_store import KnowledgeStore
from opal.capability_registry import (
    AFM_PFM,
    BACKGROUND,
    BIOCYC,
    CHAT,
    GENOME_SCALE_MODELING,
    MCP_PUBLIC,
    PATHWAY_GRAPH,
    TABULAR_ANALYSIS,
    background_capabilities,
    capabilities_for,
)
from opal.session_integration import SessionManager
from opal.tool_executors import (
    SESSION_LIFECYCLE_TOOL_NAMES,
    TOOL_DEFINITIONS,
    background_finding_normalizer,
    background_tool_definitions,
    build_tool_executors,
    _resolve_data_path,
    wrap_for_session,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeSessionManager:
    """Records every log_tool_call invocation in order."""

    def __init__(self):
        self.calls: list[dict] = []

    def log_tool_call(self, **kwargs):
        self.calls.append(kwargs)

    def active_session_id(self, user_id: str) -> str:
        return f"{user_id}-session"


def _store(tmp_path) -> KnowledgeStore:
    return KnowledgeStore(str(tmp_path / "store.jsonl"))


def _store_state(store) -> tuple[bytes, int]:
    """Return the store file's bytes and modification time, so a rewrite with identical content also shows."""
    return store.store_path.read_bytes(), store.store_path.stat().st_mtime_ns


def _wrap(executors, store, session_mgr, user_id="jeff"):
    return wrap_for_session(
        executors,
        store=store,
        session_mgr=session_mgr,
        user_id=user_id,
    )


# ---------------------------------------------------------------------------
# log_tool_call routing
# ---------------------------------------------------------------------------

def test_log_fires_on_success(tmp_path):
    sm = FakeSessionManager()
    raw = {"store_summary": lambda **kw: '{"total": 0}'}
    wrapped = _wrap(raw, _store(tmp_path), sm)

    wrapped["store_summary"]()

    assert len(sm.calls) == 1
    call = sm.calls[0]
    assert call["tool_name"] == "store_summary"
    assert call["user_id"] == "jeff"
    assert call["arguments"] == {"user_id": "jeff"}
    assert call["result"] == '{"total": 0}'
    assert call["error"] is None
    assert call["duration_ms"] >= 0


def test_error_returned_as_tool_result_not_raised(tmp_path):
    """When a tool raises, the wrapper returns the error as a JSON string
    (matching MCP server behavior) so the agent loop can let the LLM
    react and recover. The error is still captured in the session log."""
    sm = FakeSessionManager()

    def boom(**kw):
        raise ValueError("bad input")

    wrapped = _wrap({"run_pca": boom}, _store(tmp_path), sm)

    # Does NOT raise. Returns the error envelope to the caller.
    result = wrapped["run_pca"](file_path="x.csv")
    assert json.loads(result) == {"error": "ValueError: bad input"}

    # And the failure is still recorded in the session log with error=.
    assert len(sm.calls) == 1
    call = sm.calls[0]
    assert call["tool_name"] == "run_pca"
    assert call["arguments"] == {"file_path": "x.csv"}
    assert call["error"] == "ValueError: bad input"
    assert json.loads(call["result"]) == {"error": "ValueError: bad input"}
    assert call["duration_ms"] >= 0


def test_args_passed_through(tmp_path):
    """Wrapper must pass kwargs through unchanged to the inner executor."""
    sm = FakeSessionManager()
    seen = {}

    def echo(**kw):
        seen.update(kw)
        return "{}"

    wrapped = _wrap({"run_pca": echo}, _store(tmp_path), sm)
    wrapped["run_pca"](file_path="p.csv", n_components=3)
    assert seen == {"file_path": "p.csv", "n_components": 3}


# ---------------------------------------------------------------------------
# Auto-capture: writes an observation for analysis tools
# ---------------------------------------------------------------------------

def test_auto_capture_writes_observation_for_analysis_tool(tmp_path):
    sm = FakeSessionManager()
    store = _store(tmp_path)
    raw = {"run_pca": lambda **kw: '{"explained_variance": 0.6}'}
    wrapped = _wrap(raw, store, sm)

    wrapped["run_pca"](file_path="/data/prot.csv", n_components=2)

    obs = store.read_entries(entry_type="observation")
    assert len(obs) == 1
    e = obs[0]
    assert e.source_user == "jeff"
    assert e.metadata["analysis_type"] == "pca"
    assert e.metadata["input_params"]["file_path"] == "/data/prot.csv"
    assert e.metadata["input_params"]["n_components"] == 2
    assert e.metadata["auto_captured"] is True
    assert e.metadata["result_preview"].startswith('{"explained_variance"')
    assert sm.calls[0]["arguments"]["_captured_observation_id"] == e.entry_id


def test_auto_capture_skipped_for_non_analysis_tool(tmp_path):
    """store_write is not an analysis tool — no observation should be written."""
    sm = FakeSessionManager()
    store = _store(tmp_path)
    raw = {"store_write": lambda **kw: '{"entry_id": "e-1"}'}
    wrapped = _wrap(raw, store, sm)

    wrapped["store_write"](entry_type="finding", content="x", source_user="jeff")

    assert store.read_entries(entry_type="observation") == []
    # The log call still fires.
    assert len(sm.calls) == 1


def test_auto_capture_skipped_on_error(tmp_path):
    """No observation should be written when the executor raises.
    The error is returned to the caller (not raised) so the LLM can
    react — see test_error_returned_as_tool_result_not_raised."""
    sm = FakeSessionManager()
    store = _store(tmp_path)

    def boom(**kw):
        raise RuntimeError("oops")

    wrapped = _wrap({"run_pca": boom}, store, sm)
    result = wrapped["run_pca"](file_path="/data/prot.csv", n_components=2)

    assert json.loads(result) == {"error": "RuntimeError: oops"}
    assert store.read_entries(entry_type="observation") == []


# ---------------------------------------------------------------------------
# Auto-capture dedup
# ---------------------------------------------------------------------------

def test_dedup_skips_identical_repeat(tmp_path):
    """Second call with identical args must not produce a second observation."""
    sm = FakeSessionManager()
    store = _store(tmp_path)
    raw = {"run_pca": lambda **kw: "{}"}
    wrapped = _wrap(raw, store, sm)

    wrapped["run_pca"](file_path="/data/prot.csv", n_components=2)
    wrapped["run_pca"](file_path="/data/prot.csv", n_components=2)

    assert len(store.read_entries(entry_type="observation")) == 1
    # But both calls were logged — dedup is for the store, not the log.
    assert len(sm.calls) == 2


def test_dedup_different_args_writes_new_observation(tmp_path):
    sm = FakeSessionManager()
    store = _store(tmp_path)
    raw = {"run_pca": lambda **kw: "{}"}
    wrapped = _wrap(raw, store, sm)

    wrapped["run_pca"](file_path="/data/a.csv", n_components=2)
    wrapped["run_pca"](file_path="/data/b.csv", n_components=2)
    wrapped["run_pca"](file_path="/data/a.csv", n_components=3)

    assert len(store.read_entries(entry_type="observation")) == 3


def test_dedup_per_analysis_type(tmp_path):
    """Same file but different analysis type — both observations are kept."""
    sm = FakeSessionManager()
    store = _store(tmp_path)
    raw = {
        "run_pca":          lambda **kw: "{}",
        "run_differential": lambda **kw: "[]",
    }
    wrapped = _wrap(raw, store, sm)

    wrapped["run_pca"](file_path="/data/p.csv", n_components=2)
    wrapped["run_differential"](
        file_path="/data/p.csv", condition_a="Control", condition_b="Oscillation",
    )

    obs = store.read_entries(entry_type="observation")
    types = {e.metadata["analysis_type"] for e in obs}
    assert types == {"pca", "differential_abundance"}


# ---------------------------------------------------------------------------
# user_id propagation
# ---------------------------------------------------------------------------

def test_observation_attributed_to_session_user(tmp_path):
    sm = FakeSessionManager()
    store = _store(tmp_path)
    raw = {"run_pca": lambda **kw: "{}"}
    wrapped = wrap_for_session(raw, store=store, session_mgr=sm, user_id="lummy")

    wrapped["run_pca"](file_path="/data/prot.csv", n_components=2)

    obs = store.read_entries(entry_type="observation")
    assert obs[0].source_user == "lummy"
    assert sm.calls[0]["user_id"] == "lummy"


def test_get_finding_logs_peer_read_without_mutating_scientific_entry(tmp_path):
    """Reading a peer's shared finding returns it with its author, writes one complete
    tool call to the reader's session file, and leaves the store unchanged."""
    store = _store(tmp_path)
    sessions_dir = tmp_path / "sessions"
    manager = SessionManager(
        store, tool_executors={}, tool_definitions=[], sessions_dir=sessions_dir,
    )
    peer_id = store.write_entry(
        entry_type="finding",
        content="Lummy found amino-acid recycling in Oscillation.",
        source_user="lummy",
    )
    raw = build_tool_executors(
        store, data_dir=str(tmp_path / "data"), schema_dir=str(tmp_path / "schemas"),
    )
    wrapped = _wrap(raw, store, manager, user_id="jeff")
    before = _store_state(store)

    result = wrapped["get_finding"](entry_id=peer_id)

    finding = json.loads(result)
    session_files = list((sessions_dir / "jeff").glob("*.jsonl"))
    assert len(session_files) == 1
    events = [json.loads(line) for line in session_files[0].read_text().splitlines()]
    tool_calls = [event for event in events if event["event"] == "tool_call"]
    assert "error" not in finding
    assert finding["entry_id"] == peer_id
    assert finding["content"] == "Lummy found amino-acid recycling in Oscillation."
    assert finding["source_user"] == "lummy"
    assert _store_state(store) == before
    assert len(tool_calls) == 1
    assert tool_calls[0]["tool_name"] == "get_finding"
    assert tool_calls[0]["arguments"] == {"entry_id": peer_id, "user_id": "jeff"}
    assert tool_calls[0]["result"] == result
    assert tool_calls[0]["error"] is None


def test_get_finding_keeps_own_entry_unchanged(tmp_path):
    """Reading one's own private entry returns its content, logs one call with that
    result, and leaves the store unchanged."""
    sm = FakeSessionManager()
    store = _store(tmp_path)
    own_id = store.write_entry(
        entry_type="finding", content="Jeff's own note.", source_user="jeff",
        share_scope="private",
    )
    raw = build_tool_executors(
        store, data_dir=str(tmp_path / "data"), schema_dir=str(tmp_path / "schemas"),
    )
    wrapped = _wrap(raw, store, sm, user_id="jeff")
    before = _store_state(store)

    result = wrapped["get_finding"](entry_id=own_id)

    finding = json.loads(result)
    assert "error" not in finding
    assert finding["entry_id"] == own_id
    assert finding["content"] == "Jeff's own note."
    assert _store_state(store) == before
    assert len(sm.calls) == 1
    assert sm.calls[0]["tool_name"] == "get_finding"
    assert sm.calls[0]["arguments"] == {"entry_id": own_id, "user_id": "jeff"}
    assert sm.calls[0]["result"] == result


def test_get_context_uses_session_viewer_logs_call_and_stays_read_only(tmp_path):
    """A caller claiming to be lummy still reads as the session's jeff: lummy's private
    entry is withheld, while lummy's shared finding and jeff's own private one are
    returned. Each call is logged once, and neither the refused read nor the permitted
    peer and own reads touch the store."""
    sm = FakeSessionManager()
    store = _store(tmp_path)
    private_id = store.write_entry(
        "finding",
        "Lummy's private result.",
        "lummy",
        share_scope="private",
    )
    peer_id = store.write_entry("finding", "Lummy's shared result.", "lummy")
    own_id = store.write_entry(
        "finding",
        "Jeff's private result.",
        "jeff",
        share_scope="private",
    )
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")
    wrapped = _wrap(raw, store, sm, user_id="jeff")
    before = _store_state(store)

    refused = json.loads(wrapped["get_context"](context_id=private_id, user_id="lummy"))
    peer = json.loads(wrapped["get_context"](context_id=peer_id, user_id="lummy"))
    own = json.loads(wrapped["get_context"](
        context_id=own_id, include_provenance=True, user_id="lummy",
    ))

    assert refused["error"]["code"] == "not_found"
    assert "error" not in peer
    assert peer["entry"]["content"] == "Lummy's shared result."
    assert "error" not in own
    assert own["entry"]["content"] == "Jeff's private result."
    assert _store_state(store) == before
    assert [call["tool_name"] for call in sm.calls] == ["get_context"] * 3
    assert sm.calls[0]["arguments"] == {"context_id": private_id, "user_id": "jeff"}
    assert sm.calls[1]["arguments"] == {"context_id": peer_id, "user_id": "jeff"}
    assert sm.calls[2]["arguments"] == {
        "context_id": own_id,
        "include_provenance": True,
        "user_id": "jeff",
    }


def test_get_context_evidence_uses_session_viewer_and_logs_read_only(tmp_path):
    """The session wrapper forces evidence viewer identity, logs once, and stays read-only."""
    sm = FakeSessionManager()
    store = _store(tmp_path)
    private_id = store.write_entry(
        "finding",
        "Lummy's private evidence marker.",
        "lummy",
        metadata={"notebook_path": "notebooks/private.ipynb"},
        share_scope="private",
    )
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")
    wrapped = _wrap(raw, store, sm, user_id="jeff")
    store_before = store.store_path.read_bytes()

    result = json.loads(wrapped["get_context_evidence"](
        context_id=private_id,
        cells="",
        user_id="lummy",
    ))

    assert result["error"]["code"] == "not_found"
    assert store.store_path.read_bytes() == store_before
    assert len(sm.calls) == 1
    assert sm.calls[0]["tool_name"] == "get_context_evidence"
    assert sm.calls[0]["arguments"] == {
        "context_id": private_id,
        "cells": "",
        "user_id": "jeff",
    }


def test_every_retrieval_tool_hides_peer_private_entries(tmp_path):
    """All session retrieval paths treat a peer-private entry as unavailable."""
    sm = FakeSessionManager()
    store = _store(tmp_path)
    private_id = store.write_entry(
        "finding",
        "peer-private-marker",
        "lummy",
        metadata={"tldr": "private-tldr-marker"},
        share_scope="private",
    )
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")
    wrapped = _wrap(raw, store, sm, user_id="jeff")

    results = {
        "store_get": wrapped["store_get"](entry_id=private_id),
        "get_finding": wrapped["get_finding"](entry_id=private_id),
        "store_read": wrapped["store_read"](entry_type="finding"),
        "search_findings": wrapped["search_findings"](),
        "store_summary": wrapped["store_summary"](),
        "get_project_memory": wrapped["get_project_memory"](),
    }

    serialized = json.dumps(results)
    summary = json.loads(results["store_summary"])
    assert "peer-private-marker" not in serialized
    assert "private-tldr-marker" not in serialized
    assert summary["total_entries"] == 0
    assert summary["by_user"] == {}
    assert json.loads(results["store_get"])["error"]["code"] == "not_found"
    assert json.loads(results["get_finding"])["error"]["code"] == "not_found"


def test_fastmcp_retrieval_handlers_hide_peer_private_entries(monkeypatch, tmp_path):
    """Each public retrieval handler answers for the user_id it is given.

    Jeff finds ana's shared entry on all five surfaces and lummy's private entry on none.
    Lummy, asking the same handlers, gets that private entry back.
    """
    import server

    store = _store(tmp_path)
    private_id = store.write_entry(
        "finding",
        "mcp-private-marker",
        "lummy",
        metadata={"tldr": "mcp-private-tldr"},
        share_scope="private",
    )
    shared_id = store.write_entry(
        "finding", "mcp-shared-marker", "ana", metadata={"tldr": "mcp-shared-tldr"},
    )
    context = SimpleNamespace(
        store=store,
        data_dir=tmp_path / "data",
        schema_dir=tmp_path / "schemas",
        project_config=None,
    )
    monkeypatch.setattr(server, "workspaces", SimpleNamespace(get=lambda _workspace: context))
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)

    results = {
        "store_read": server.store_read("pilot", "jeff", entry_type="finding"),
        "store_summary": server.store_summary("pilot", "jeff"),
        "search_findings": server.search_findings("pilot", "jeff"),
        "get_finding": server.get_finding("pilot", "jeff", private_id),
        "get_project_memory": server.get_project_memory("pilot", "jeff"),
    }
    shared_finding = server.get_finding("pilot", "jeff", shared_id)
    owner_results = {
        "store_read": server.store_read("pilot", "lummy", entry_type="finding"),
        "store_summary": server.store_summary("pilot", "lummy"),
        "search_findings": server.search_findings("pilot", "lummy"),
        "get_finding": server.get_finding("pilot", "lummy", private_id),
    }

    serialized = json.dumps(results)
    assert "mcp-private-marker" not in serialized
    assert "mcp-private-tldr" not in serialized
    assert "lummy" not in results["store_summary"]
    assert json.loads(results["get_finding"])["error"]["code"] == "not_found"

    assert "mcp-shared-marker" in results["store_read"]
    assert "mcp-shared-tldr" in results["search_findings"]
    assert "mcp-shared-tldr" in results["get_project_memory"]
    assert json.loads(results["store_summary"])["by_user"] == {"ana": 1}
    assert "mcp-shared-marker" in shared_finding

    assert "mcp-private-marker" in owner_results["store_read"]
    assert "mcp-private-tldr" in owner_results["search_findings"]
    assert json.loads(owner_results["store_summary"])["by_user"] == {"ana": 1, "lummy": 1}
    assert "mcp-private-marker" in owner_results["get_finding"]


def test_store_read_is_newest_first_and_clamped_to_500_entries(tmp_path):
    """Asking for 10,000 of 501 findings returns the 500 newest, each once, newest first."""
    store = _store(tmp_path)
    for index in range(501):
        store.write_entry("finding", f"finding {index}", "jeff")
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    rows = json.loads(raw["store_read"](user_id="jeff", limit=10_000))

    assert [row["content"] for row in rows] == [
        f"finding {index}" for index in range(500, 0, -1)
    ]


def test_store_write_accepts_ctx_prefixed_derived_from(tmp_path):
    """derived_from citing a ctx:<id> key, as get_context/get_project_memory hand
    back to callers, persists as the bare UUID instead of failing to write."""
    store = _store(tmp_path)
    source_id = store.write_entry("dataset", "raw data", "jeff")
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(raw["store_write"](
        entry_type="finding",
        content="derived finding",
        source_user="jeff",
        derived_from=f"ctx:{source_id}",
    ))

    assert result["status"] == "stored"
    assert result["derived_from"] == [source_id]
    written = store.get_entry(result["entry_id"])
    assert written.derived_from == [source_id]


def test_store_write_derived_from_normalizes_mixed_ctx_and_bare_ids(tmp_path):
    """A comma-separated derived_from mixing ctx:-prefixed and bare UUIDs
    normalizes every element, not just the first."""
    store = _store(tmp_path)
    first_id = store.write_entry("dataset", "raw data one", "jeff")
    second_id = store.write_entry("dataset", "raw data two", "jeff")
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    result = json.loads(raw["store_write"](
        entry_type="finding",
        content="derived finding",
        source_user="jeff",
        derived_from=f"ctx:{first_id}, {second_id}",
    ))

    assert sorted(result["derived_from"]) == sorted([first_id, second_id])


def test_store_write_still_rejects_genuinely_invalid_derived_from(tmp_path):
    """A ref that is neither a real UUID nor a ctx: key still raises — the
    ctx: fix only widens accepted input format, it does not weaken the
    existence check."""
    store = _store(tmp_path)
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    with pytest.raises(ValueError, match="non-existent entry"):
        raw["store_write"](
            entry_type="finding",
            content="derived finding",
            source_user="jeff",
            derived_from="not-a-real-id",
        )


def test_get_project_memory_session_read_logs_without_mutation(tmp_path):
    """A wrapped routing read logs once while leaving authoritative bytes untouched."""
    sm = FakeSessionManager()
    store = _store(tmp_path)
    entry_id = store.write_entry("finding", "peer result", "lummy")
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")
    wrapped = _wrap(raw, store, sm, user_id="jeff")
    store_before = store.store_path.read_bytes()
    result = wrapped["get_project_memory"]()
    payload = json.loads(result)

    assert payload["records"][0]["context_id"] == f"ctx:{entry_id}"
    assert store.store_path.read_bytes() == store_before
    assert not (store.store_path.parent / "project_memory.jsonl").exists()
    assert sm.calls[0]["tool_name"] == "get_project_memory"
    assert sm.calls[0]["arguments"] == {"user_id": "jeff"}
    assert sm.calls[0]["result"] == result


def test_get_project_memory_raw_fastmcp_parity_and_workspace_isolation(monkeypatch, tmp_path):
    """One user reading two workspaces gets each workspace's own snapshot: the first holds
    exactly its one finding and the second stays empty. Raw and FastMCP reads agree on both."""
    import server

    first_store = KnowledgeStore(str(tmp_path / "first" / "knowledge_store.jsonl"))
    second_store = KnowledgeStore(str(tmp_path / "second" / "knowledge_store.jsonl"))
    first_id = first_store.write_entry("finding", "first workspace only", "jeff")
    raw_first = build_tool_executors(first_store, data_dir="data", schema_dir="schemas")
    raw_second = build_tool_executors(second_store, data_dir="data", schema_dir="schemas")
    contexts = {
        "first": SimpleNamespace(
            store=first_store,
            data_dir=tmp_path / "data",
            schema_dir=tmp_path / "schemas",
            project_config=None,
        ),
        "second": SimpleNamespace(
            store=second_store,
            data_dir=tmp_path / "data",
            schema_dir=tmp_path / "schemas",
            project_config=None,
        ),
    }
    logged_calls = []
    monkeypatch.setattr(
        server,
        "workspaces",
        SimpleNamespace(get=lambda workspace_id: contexts[workspace_id]),
    )
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: logged_calls.append(args))

    raw_text = raw_first["get_project_memory"](user_id="jeff")
    fastmcp_text = server.get_project_memory("first", "jeff")
    raw_empty = raw_second["get_project_memory"](user_id="jeff")
    fastmcp_empty = server.get_project_memory("second", "jeff")

    tool_names = {tool["function"]["name"] for tool in TOOL_DEFINITIONS}
    first_view = json.loads(fastmcp_text)
    assert fastmcp_text == raw_text
    assert first_view["total_records"] == first_view["returned_records"] == 1
    assert len(first_view["records"]) == 1
    assert first_view["records"][0]["context_id"] == f"ctx:{first_id}"
    assert first_view["records"][0]["entry_type"] == "finding"
    assert first_view["records"][0]["summary"] == "first workspace only"
    assert first_view["records"][0]["pending_review"] is False
    assert json.loads(fastmcp_empty) == json.loads(raw_empty) == {
        "records": [],
        "total_records": 0,
        "returned_records": 0,
        "truncated": False,
        "thread_frontier": {
            "threads": [],
            "total_threads": 0,
            "returned_threads": 0,
            "truncated": False,
        },
    }
    assert [call[:3] for call in logged_calls] == [
        ("first", "jeff", "get_project_memory"),
        ("second", "jeff", "get_project_memory"),
    ]
    assert "get_project_memory" in tool_names


def test_get_project_memory_ignores_obsolete_sidecar_bytes(tmp_path):
    """An obsolete sidecar cannot alter the view computed from authoritative entries."""
    store = KnowledgeStore(str(tmp_path / "pilot" / "knowledge_store.jsonl"))
    sidecar = store.store_path.parent / "project_memory.jsonl"
    sidecar.write_bytes(b"\xff fabricated route\n")
    raw = build_tool_executors(store, data_dir="data", schema_dir="schemas")

    payload = json.loads(raw["get_project_memory"](user_id="jeff"))

    assert payload["records"] == []
    assert "fabricated route" not in json.dumps(payload)


def test_public_tool_definitions_have_raw_session_runner_executors(tmp_path):
    """Every definition is implemented by a raw closure or SessionRunner lifecycle dispatch."""
    raw = build_tool_executors(
        _store(tmp_path),
        data_dir=str(tmp_path / "data"),
        schema_dir=str(tmp_path / "schemas"),
    )
    definition_names = {
        definition["function"]["name"] for definition in TOOL_DEFINITIONS
    }

    assert SESSION_LIFECYCLE_TOOL_NAMES.isdisjoint(raw)
    assert definition_names <= set(raw) | SESSION_LIFECYCLE_TOOL_NAMES


def test_runtime_tool_surfaces_follow_capability_registry():
    """MCP, investigator, and read-only chat memberships match one registry."""
    import server
    from opal.tool_executors import BACKGROUND_TOOL_DEFS, CHAT_TOOL_DEFS

    background = {tool["function"]["name"] for tool in BACKGROUND_TOOL_DEFS}
    chat = {tool["function"]["name"] for tool in CHAT_TOOL_DEFS}

    assert frozenset(server.PUBLIC_CAPABILITY_HANDLERS) == capabilities_for(MCP_PUBLIC)
    assert frozenset(background) == background_capabilities()
    assert capabilities_for(BACKGROUND) - frozenset(background) == {
        "genome_scale_modeling",
        "afm_pfm",
    }
    assert frozenset(chat) == capabilities_for(CHAT)


def test_public_surface_keeps_routine_analysis_direct_and_hides_domain_tools():
    """Routine analysis stays direct while domain-specific workflows delegate."""
    public = capabilities_for(MCP_PUBLIC)
    hidden = {
        "run_enrichment",
        "find_features_by_annotation",
        "pathway_summary",
        "pathway_neighbors",
        "pathway_path",
        "biocyc_query",
        "genome_scale_modeling",
        "afm_pfm",
    }
    direct_analysis = {
        "analyze_schema",
        "run_pca",
        "run_differential",
        "run_correlation",
        "run_temporal_clustering",
    }

    assert len(public) == 34
    assert {'discover', 'read_entries', 'get_network_context'} <= public
    assert direct_analysis <= public
    assert hidden.isdisjoint(public)
    assert hidden <= capabilities_for(BACKGROUND)
    assert "literature_search" in public
    assert "literature_search" in capabilities_for(BACKGROUND)
    assert "inspect_image" in public
    assert "inspect_image" in capabilities_for(BACKGROUND)
    assert "inspect_document" in public
    assert "inspect_document" in capabilities_for(BACKGROUND)
    assert "run_investigation" in public


SPECIALIST_TOOLS_BY_PACK = {
    TABULAR_ANALYSIS: {
        "analyze_schema",
        "run_pca",
        "run_differential",
        "run_enrichment",
        "find_features_by_annotation",
        "run_correlation",
        "run_temporal_clustering",
    },
    PATHWAY_GRAPH: {"pathway_summary", "pathway_neighbors", "pathway_path"},
    BIOCYC: {"biocyc_query"},
    GENOME_SCALE_MODELING: {"genome_scale_modeling"},
    AFM_PFM: {"afm_pfm"},
}


@pytest.mark.parametrize("pack", sorted(SPECIALIST_TOOLS_BY_PACK))
def test_workspace_specialist_pack_filters_investigator_surface(pack):
    """An explicit workspace pack selects all of its own tools, none of any other
    pack's, and the shared primitives."""
    config = SimpleNamespace(specialist_capability_packs=(pack,))
    all_specialist_tools = set().union(*SPECIALIST_TOOLS_BY_PACK.values())

    names = {
        definition["function"]["name"]
        for definition in background_tool_definitions(config)
    }

    assert names & all_specialist_tools == SPECIALIST_TOOLS_BY_PACK[pack]
    assert {"get_schema", "run_python", "store_write"} <= names


def test_legacy_default_does_not_enable_opt_in_genome_modeling():
    """A workspace without a capability list retains old packs but neither opt-in provider."""
    names = {
        definition["function"]["name"]
        for definition in background_tool_definitions()
    }

    assert "biocyc_query" in names
    assert "genome_scale_modeling" not in names
    assert "afm_pfm" not in names


def test_unknown_specialist_pack_fails_when_workspace_executors_are_built(tmp_path):
    """A misspelled specialist pack prevents workspace construction."""
    config = SimpleNamespace(specialist_capability_packs=("typo_pack",))

    with pytest.raises(ValueError, match="Unknown specialist capability pack"):
        build_tool_executors(
            _store(tmp_path),
            data_dir=str(tmp_path / "data"),
            schema_dir=str(tmp_path / "schemas"),
            project_config=config,
        )


def test_enrichment_accepts_large_feature_set_from_json_file(tmp_path):
    """Every ID in a 2,000-protein file reaches the enrichment calculation.

    Of 3,000 annotated proteins, 1,600 carry ribosome and 1,400 carry transport. The
    file selects 1,500 of the first and 500 of the second, so ribosome is enriched
    (1500/2000) / (1600/3000) = 1.41-fold and transport (500/2000) / (1400/3000) =
    0.54-fold. The pathway column is a decoy: only the default goName column counts.
    """
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    terms = ["ribosome"] * 1500 + ["transport"] * 1400 + ["ribosome"] * 100
    rows = [f"p{index},{term},decoy" for index, term in enumerate(terms)]
    (data_dir / "annotations.csv").write_text("\n".join(["id,goName,pathway", *rows]))
    (schema_dir / "schema__annotations.json").write_text(json.dumps({
        "file": "annotations.csv",
        "sheets": [{
            "sheet": "default",
            "status": "no_recognizable_samples",
            "feature_index_name": "id",
            "annotation_columns": ["goName", "pathway"],
        }],
    }))
    selected_ids = [f"p{index}" for index in range(2000)]
    (data_dir / "selected_ids.json").write_text(json.dumps(selected_ids))
    executors = build_tool_executors(
        _store(tmp_path),
        data_dir=str(data_dir),
        schema_dir=str(schema_dir),
    )

    result = json.loads(executors["run_enrichment"](
        annotation_file="annotations.csv",
        protein_ids_file="selected_ids.json",
    ))

    by_term = {row["term"]: row for row in result}
    assert set(by_term) == {"ribosome", "transport"}
    assert by_term["ribosome"]["input_size"] == 2000
    assert by_term["ribosome"]["count_in_hits"] == 1500
    assert by_term["ribosome"]["count_in_background"] == 1600
    assert by_term["ribosome"]["fold_enrichment"] == pytest.approx(1.41, abs=0.01)
    assert by_term["transport"]["count_in_hits"] == 500
    assert by_term["transport"]["count_in_background"] == 1400
    assert by_term["transport"]["fold_enrichment"] == pytest.approx(0.54, abs=0.01)


def test_tabular_pack_spells_out_gene_ontology_before_persistence():
    """The specialist pack expands ambiguous GO evidence terminology."""
    normalize = background_finding_normalizer(
        SimpleNamespace(specialist_capability_packs=(TABULAR_ANALYSIS,))
    )

    content = normalize("Top GO terms under Oscillation were ribosome-related.")

    assert content == (
        "Top Gene Ontology (GO) terms under Oscillation were ribosome-related."
    )


def test_fastmcp_search_and_finding_wrappers_preserve_raw_shapes(monkeypatch, tmp_path):
    """FastMCP discovery wrappers return the shared executors' candidate and entry payloads."""
    import server

    store = KnowledgeStore(str(tmp_path / "pilot" / "knowledge_store.jsonl"))
    entry_id = store.write_entry(
        "finding",
        "Ceramide abundance increased under nitrogen limitation.",
        "lummy",
        metadata={"tldr": "Ceramide increased under nitrogen limitation."},
    )
    workspace = SimpleNamespace(
        store=store,
        data_dir=tmp_path / "data",
        schema_dir=tmp_path / "schemas",
        project_config=None,
    )
    monkeypatch.setattr(server, "workspaces", SimpleNamespace(get=lambda _workspace: workspace))
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: None)
    raw = build_tool_executors(
        store,
        data_dir=str(workspace.data_dir),
        schema_dir=str(workspace.schema_dir),
    )

    candidates = server.search_findings("pilot", "jeff", contains="ceramide")
    finding = server.get_finding("pilot", "jeff", entry_id)

    assert candidates == raw["search_findings"](contains="ceramide")
    assert finding == raw["get_finding"](entry_id=entry_id)


def test_fastmcp_correlation_wrapper_delegates_and_logs(monkeypatch, tmp_path):
    """The public correlation tool resolves only the named workspace, delegates its exact
    parameters to shared analysis logic, and logs that call once for the caller."""
    import server

    workspace = SimpleNamespace(store=_store(tmp_path), data_dir=tmp_path / "data")
    resolved_workspaces = []
    delegated = {}
    logged = []

    def get_workspace(workspace_id):
        resolved_workspaces.append(workspace_id)
        return workspace

    def fake_execute(workspace_id, tool_name, **arguments):
        delegated.update({
            "workspace_id": workspace_id,
            "tool_name": tool_name,
            "arguments": arguments,
        })
        return '{"pairs": 3}'

    monkeypatch.setattr(server, "workspaces", SimpleNamespace(get=get_workspace))
    monkeypatch.setattr(server, "_execute_workspace_tool", fake_execute)
    monkeypatch.setattr(server, "_auto_capture", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "_log_tool", lambda *args, **kwargs: logged.append(args))

    result = server.run_correlation(
        "pilot",
        "jeff",
        "proteomics.csv",
        "lipidomics.csv",
        "sample_links.csv",
        sheet_a="proteins",
    )

    assert result == '{"pairs": 3}'
    assert set(resolved_workspaces) == {"pilot"}
    assert delegated == {
        "workspace_id": "pilot",
        "tool_name": "run_correlation",
        "arguments": {
            "file_a": "proteomics.csv",
            "file_b": "lipidomics.csv",
            "sample_links_file": "sample_links.csv",
            "col_a": "prot_redox_id",
            "col_b": "lipidomics_id",
            "sheet_a": "proteins",
            "sheet_b": "",
        },
    }
    assert len(logged) == 1
    assert logged[0][:5] == (
        "pilot", "jeff", "run_correlation", delegated["arguments"], '{"pairs": 3}',
    )


def test_fastmcp_memory_descriptions_and_parameters_are_distinct():
    """FastMCP exposes index, context, and evidence with non-overlapping drill-down schemas."""
    import server

    tools = server.mcp._tool_manager._tools

    assert set(tools["get_project_memory"].parameters["properties"]) == {
        "workspace_id",
        "user_id",
        "limit",
    }
    assert set(tools["get_context"].parameters["properties"]) == {
        "workspace_id",
        "user_id",
        "context_id",
        "include_provenance",
    }
    assert set(tools["get_context_evidence"].parameters["properties"]) == {
        "workspace_id",
        "user_id",
        "context_id",
        "cells",
    }
    assert "routing" in tools["get_project_memory"].description
    assert "visible entry context" in tools["get_context"].description
    assert "notebook evidence" in tools["get_context_evidence"].description


# ---------------------------------------------------------------------------
# _resolve_data_path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("requested", "stored"),
    [
        ("foo.csv", "foo.csv"),
        ("data/foo.csv", "foo.csv"),
        ("data/proteomics/foo.csv", "proteomics/foo.csv"),
    ],
)
def test_resolve_data_path_accepts_name_with_or_without_data_prefix(tmp_path, requested, stored):
    """Legacy layout, where the data directory is itself named 'data': a bare filename and
    the same name written with that leading 'data/', nested or not, resolve to the exact
    stored file."""
    data_dir = tmp_path / "data"
    f = data_dir / stored
    f.parent.mkdir(parents=True)
    f.write_text("x")
    assert _resolve_data_path(requested, str(data_dir)) == str(f)


def test_resolve_data_path_strips_data_prefix_under_workspace_layout(tmp_path):
    """Per-workspace layout: data_dir basename is the workspace_id (not 'data'),
    but the LLM still prepends 'data/' (per project_instructions.md examples).
    This is the regression — the resolver must strip 'data/' and retry."""
    data_dir = tmp_path / "example_workspace"
    data_dir.mkdir()
    f = data_dir / "OPAL_Pp64.xlsx"
    f.write_text("x")
    assert _resolve_data_path("data/OPAL_Pp64.xlsx", str(data_dir)) == str(f)


def test_resolve_data_path_missing_raises(tmp_path):
    """Non-existent path raises FileNotFoundError with the looked-for path."""
    with pytest.raises(FileNotFoundError, match="ghost.csv"):
        _resolve_data_path("ghost.csv", str(tmp_path))


def test_resolve_data_path_data_prefix_with_no_match_still_raises(tmp_path):
    """If 'data/' is stripped but the file still doesn't exist, fail loudly."""
    data_dir = tmp_path / "ws"
    data_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        _resolve_data_path("data/missing.csv", str(data_dir))


def test_review_entry_clears_pending_flag(tmp_path):
    """ADR-008: review_entry flips pending_review False, stamps reviewer
    + timestamp, optionally records a note."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"; data_dir.mkdir()
    schema_dir = tmp_path / "schemas"; schema_dir.mkdir()
    store = _store(tmp_path)
    execs = build_tool_executors(store, data_dir=str(data_dir), schema_dir=str(schema_dir))

    eid = store.write_entry(
        entry_type="dataset", content="agent-generated thing",
        source_user="system",
        metadata={"pending_review": True, "origin": "agent_generated"},
    )

    result = json.loads(execs["review_entry"](
        entry_id=eid, user_id="jeff", note="looks fine",
    ))
    assert result == {"status": "reviewed", "entry_id": eid, "reviewed_by": "jeff"}

    entry = store.get_entry(eid)
    assert entry.metadata["pending_review"] is False
    assert entry.metadata["reviewed_by"] == "jeff"
    assert "reviewed_at" in entry.metadata
    assert entry.metadata["review_note"] == "looks fine"


def test_review_entry_noop_on_already_reviewed(tmp_path):
    """Calling review_entry on an entry whose pending_review is already
    False (or missing) is a no-op, not an error. The first review stands:
    neither its reviewer nor anyone else rewrites the store by asking again."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"; data_dir.mkdir()
    schema_dir = tmp_path / "schemas"; schema_dir.mkdir()
    store = _store(tmp_path)
    execs = build_tool_executors(store, data_dir=str(data_dir), schema_dir=str(schema_dir))

    eid = store.write_entry(
        entry_type="finding", content="already-trusted finding",
        source_user="jeff",
    )
    before = _store_state(store)
    result = json.loads(execs["review_entry"](entry_id=eid, user_id="jeff"))
    assert result["status"] == "no-op"
    assert "not pending review" in result["reason"]
    assert _store_state(store) == before

    # Idempotent on an already-reviewed entry too.
    eid2 = store.write_entry(
        entry_type="dataset", content="thing",
        source_user="system",
        metadata={"pending_review": True},
    )
    execs["review_entry"](entry_id=eid2, user_id="jeff")
    reviewed = _store_state(store)
    repeated = json.loads(execs["review_entry"](entry_id=eid2, user_id="jeff"))
    by_peer = json.loads(execs["review_entry"](entry_id=eid2, user_id="lummy", note="late"))
    assert repeated["status"] == by_peer["status"] == "no-op"
    assert _store_state(store) == reviewed


def test_review_entry_missing_entry_returns_error(tmp_path):
    """Reviewing a non-existent entry must fail loudly (not silently 200)."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"; data_dir.mkdir()
    schema_dir = tmp_path / "schemas"; schema_dir.mkdir()
    store = _store(tmp_path)
    execs = build_tool_executors(store, data_dir=str(data_dir), schema_dir=str(schema_dir))

    result = json.loads(execs["review_entry"](entry_id="does-not-exist", user_id="jeff"))
    assert result["status"] == "error"
    assert "does-not-exist" in result["reason"]


def test_run_python_stamps_pending_review_for_new_files(tmp_path):
    """ADR-008: a run_python snippet that creates a new file under the
    workspace data dir gets a `dataset` entry stamped pending_review=True
    so the user sees an agent-generated artifact before downstream agents
    consume it."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    schema_dir = tmp_path / "schemas"
    schema_dir.mkdir()
    store = _store(tmp_path)
    execs = build_tool_executors(store, data_dir=str(data_dir), schema_dir=str(schema_dir))

    res = json.loads(execs["run_python"](
        code="open('out.txt','w').write('hi'); print('done')",
    ))
    assert "done" in res["stdout"]
    assert res.get("pending_review_artifacts") == ["out.txt"]

    datasets = [e for e in store.read_entries(entry_type="dataset")]
    assert len(datasets) == 1
    e = datasets[0]
    assert e.source_user == "system"
    assert e.metadata["origin"] == "agent_generated"
    assert e.metadata["artifact_path"] == "out.txt"
    assert e.metadata["pending_review"] is True


def test_run_python_no_stamp_when_no_writes(tmp_path):
    """A read-only snippet (no FS writes) must NOT spawn a dataset entry.
    Pre/post snapshots diff cleanly — false positives would flood the
    store with noise."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "existing.txt").write_text("untouched")
    schema_dir = tmp_path / "schemas"
    schema_dir.mkdir()
    store = _store(tmp_path)
    execs = build_tool_executors(store, data_dir=str(data_dir), schema_dir=str(schema_dir))

    res = json.loads(execs["run_python"](code="print(open('existing.txt').read())"))
    assert "untouched" in res["stdout"]
    assert "pending_review_artifacts" not in res

    datasets = list(store.read_entries(entry_type="dataset"))
    assert datasets == []


def test_run_python_stamps_modified_files(tmp_path):
    """Mutating an existing file (not just creating) still triggers a
    pending_review stamp. The threat model includes silent overwrites,
    not only new files."""
    from opal.tool_executors import build_tool_executors
    import time as _t

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    target = data_dir / "graph.json"
    target.write_text('{"old": true}')
    schema_dir = tmp_path / "schemas"
    schema_dir.mkdir()
    store = _store(tmp_path)
    execs = build_tool_executors(store, data_dir=str(data_dir), schema_dir=str(schema_dir))

    _t.sleep(0.01)   # ensure mtime would tick if write happens
    json.loads(execs["run_python"](
        code='open("graph.json","w").write(\'{"new": true}\'); print("ok")',
    ))
    datasets = list(store.read_entries(entry_type="dataset"))
    assert len(datasets) == 1
    assert datasets[0].metadata["artifact_path"] == "graph.json"
    assert datasets[0].metadata["pending_review"] is True


def test_workspace_files_list_surfaces_json_graphs(tmp_path):
    """workspace_files(op='list') must return both tabular (csv/xlsx) and
    graph (json) files with a `kind` discriminator. Schema sidecars
    (schema__*.json) and Excel lock files (~$foo.xlsx) are still excluded."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    (data_dir / "proteomics.csv").write_text("x")
    (data_dir / "abundance.xlsx").write_text("x")
    (data_dir / "putida_proteins_graph.json").write_text('{"nodes":[],"edges":[]}')
    (data_dir / "schema__proteomics.json").write_text("{}")  # must be skipped
    (data_dir / "~$abundance.xlsx").write_text("x")          # must be skipped
    (schema_dir / "schema__proteomics.json").write_text("{}")  # gives proteomics has_schema=True

    executors = build_tool_executors(
        _store(tmp_path), data_dir=str(data_dir), schema_dir=str(schema_dir),
    )
    listing = json.loads(executors["workspace_files"](op="list"))
    by_file = {e["file"]: e for e in listing}

    assert set(by_file) == {"proteomics.csv", "abundance.xlsx", "putida_proteins_graph.json"}
    assert by_file["proteomics.csv"]["kind"] == "tabular"
    assert by_file["proteomics.csv"]["has_schema"] is True
    assert "modified_at" in by_file["proteomics.csv"]
    assert by_file["abundance.xlsx"]["kind"] == "tabular"
    assert by_file["abundance.xlsx"]["has_schema"] is False
    assert by_file["putida_proteins_graph.json"]["kind"] == "graph"
    assert by_file["putida_proteins_graph.json"]["has_schema"] is False


def test_workspace_files_list_surfaces_uploaded_artifact_metadata(tmp_path):
    """Uploaded markdown and docx artifacts are discoverable with size and hash metadata."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    md_bytes = b"# Coverage  \n"
    docx_bytes = _minimal_docx_bytes()
    (data_dir / "eval_coverage.md").write_bytes(md_bytes)
    (data_dir / "tags.docx").write_bytes(docx_bytes)
    executors = build_tool_executors(
        _store(tmp_path), data_dir=str(data_dir), schema_dir=str(schema_dir),
    )

    listing = json.loads(executors["workspace_files"](op="list"))
    by_file = {e["file"]: e for e in listing}

    assert by_file["eval_coverage.md"]["kind"] == "document"
    assert by_file["eval_coverage.md"]["size_bytes"] == len(md_bytes)
    assert "modified_at" in by_file["eval_coverage.md"]
    assert by_file["eval_coverage.md"]["sha256"] == _sha256(md_bytes)
    assert by_file["tags.docx"]["kind"] == "document"
    assert by_file["tags.docx"]["size_bytes"] == len(docx_bytes)
    assert by_file["tags.docx"]["sha256"] == _sha256(docx_bytes)


# ---------------------------------------------------------------------------
# workspace_files op='write' / op='fetch_url' / op='delete' — issue #20 spec, test IDs WFW-* / WFD-*.
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _minimal_docx_bytes() -> bytes:
    """Build a valid, deterministic docx-like zip payload large enough to catch slow binary-upload paths."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("[Content_Types].xml", (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>"
        ))
        zf.writestr("_rels/.rels", (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="word/document.xml"/>'
            "</Relationships>"
        ))
        zf.writestr("word/document.xml", (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>"
            + ("fixture text " * 1400)
            + "</w:t></w:r></w:p></w:body></w:document>"
        ))
    return buffer.getvalue()


def _minimal_pdf_bytes() -> bytes:
    """Build a valid, minimal single-page PDF for upload-path fixtures."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class _FakeUrlResponse:
    def __init__(self, data: bytes, content_type: str = "application/octet-stream"):
        self._data = data
        self._offset = 0
        self.headers = {
            "Content-Length": str(len(data)),
            "Content-Type": content_type,
        }

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        return False

    def read(self, size: int) -> bytes:
        chunk = self._data[self._offset:self._offset + size]
        self._offset += len(chunk)
        return chunk


def _wf_executor(tmp_path):
    from opal.tool_executors import build_tool_executors
    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    execs = build_tool_executors(
        _store(tmp_path), data_dir=str(data_dir), schema_dir=str(schema_dir),
    )
    return execs["workspace_files"], data_dir


def test_get_download_link_returns_browser_url(tmp_path, monkeypatch):
    """Download links are generated from workspace config without carrying file bytes in chat."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    monkeypatch.setenv("OPAL_PUBLIC_BASE_URL", "https://opal.example")
    monkeypatch.setenv("OPAL_UPLOAD_TOKEN_SECRET", "secret")
    project_config = SimpleNamespace(raw={"project": {"workspace_id": "ws"}})
    executors = build_tool_executors(
        _store(tmp_path),
        data_dir=str(data_dir),
        schema_dir=str(schema_dir),
        project_config=project_config,
    )

    result = json.loads(executors["get_download_link"](
        filename="table.csv",
        user_id="lummy",
    ))

    assert result["download_url"].startswith("https://opal.example/download?t=")
    assert result["workspace_id"] == "ws"
    assert result["user_id"] == "lummy"
    assert result["filename"] == "table.csv"
    assert "download the file directly" in result["message"]


def test_get_file_explorer_link_returns_browser_url(tmp_path, monkeypatch):
    """Explorer links come from workspace config and cover browser-side file operations."""
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    monkeypatch.setenv("OPAL_PUBLIC_BASE_URL", "https://opal.example")
    monkeypatch.setenv("OPAL_UPLOAD_TOKEN_SECRET", "secret")
    project_config = SimpleNamespace(raw={"project": {"workspace_id": "ws"}})
    executors = build_tool_executors(
        _store(tmp_path),
        data_dir=str(data_dir),
        schema_dir=str(schema_dir),
        project_config=project_config,
    )

    result = json.loads(executors["get_file_explorer_link"](user_id="lummy"))

    assert result["file_explorer_url"].startswith("https://opal.example/files?t=")
    assert result["markdown_link"].startswith(
        "[Open Mycelium file explorer](https://opal.example/files?t="
    )
    assert result["workspace_id"] == "ws"
    assert result["user_id"] == "lummy"
    assert "upload, browse, download, rename, and delete" in result["message"]
    assert "Do not shorten" in result["message"]


def test_wfw1_utf8_write_within_limit(tmp_path):
    wf, data_dir = _wf_executor(tmp_path)
    result = json.loads(wf(
        op="write", filename="hello.csv", content="a,b\n1,2\n",
        encoding="utf8", user_id="jeff",
    ))
    assert result["size_bytes"] == len("a,b\n1,2\n")
    assert result["sha256"] == _sha256(b"a,b\n1,2\n")
    assert result["owner"] == "jeff"
    assert result["encoding"] == "utf8"
    assert (data_dir / "hello.csv").read_text() == "a,b\n1,2\n"


def test_wfw1b_utf8_write_preserves_markdown_bytes(tmp_path):
    """Writing an uploaded markdown fixture keeps trailing spaces, CRLFs, and the final newline byte-for-byte."""
    wf, data_dir = _wf_executor(tmp_path)
    raw = b"# Coverage  \r\nline with trailing spaces  \r\nfinal newline\n"
    result = json.loads(wf(
        op="write", filename="eval_coverage.md", content=raw.decode("utf-8"),
        encoding="utf8", user_id="lummy",
    ))
    saved = (data_dir / "eval_coverage.md").read_bytes()
    assert saved == raw
    assert result["size_bytes"] == len(raw)
    assert result["sha256"] == _sha256(raw)


def test_wfw2_fetch_url_writes_google_docs_exported_docx(tmp_path, monkeypatch):
    """A public Google Docs link is normalized to a docx export URL, fetched server-side, validated, and written byte-for-byte."""
    import opal.tool_executors as tool_executors

    wf, data_dir = _wf_executor(tmp_path)
    raw = _minimal_docx_bytes()
    seen_urls: list[str] = []

    def fake_open(request, timeout):
        seen_urls.append(request.full_url)
        return _FakeUrlResponse(
            raw,
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )

    monkeypatch.setattr(tool_executors, "_validate_public_hostname", lambda _host, _port: None)
    monkeypatch.setattr(tool_executors, "_open_url_no_redirect", fake_open)

    result = json.loads(wf(
        op="fetch_url",
        filename="tags.docx",
        url="https://docs.google.com/document/d/doc123/edit?usp=sharing",
        expected_sha256=_sha256(raw),
        user_id="lummy",
    ))

    assert seen_urls == ["https://docs.google.com/document/d/doc123/export?format=docx"]
    assert result["transfer"] == "url"
    assert result["encoding"] == "url"
    assert result["sha256"] == _sha256(raw)
    assert (data_dir / "tags.docx").read_bytes() == raw


def test_wfw2g_browser_upload_writes_valid_pdf_byte_for_byte(tmp_path):
    """A real PDF is accepted by the browser upload path, written byte-for-byte, and classified as a document."""
    from opal.tool_executors import write_browser_uploaded_workspace_file, _list_workspace_files

    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    raw = _minimal_pdf_bytes()

    result = json.loads(write_browser_uploaded_workspace_file(
        data_dir=str(data_dir),
        filename="report.pdf",
        data=raw,
        user_id="lummy",
        content_type="application/pdf",
    ))

    assert result["transfer"] == "browser"
    assert result["sha256"] == _sha256(raw)
    assert (data_dir / "report.pdf").read_bytes() == raw
    listing = {entry["file"]: entry for entry in _list_workspace_files(str(data_dir), str(schema_dir))}
    assert listing["report.pdf"]["kind"] == "document"
    assert listing["report.pdf"]["sha256"] == _sha256(raw)


def test_wfw2h_browser_upload_rejects_invalid_pdf_bytes(tmp_path):
    """Bytes with an unsupported extension for PDF-shaped garbage are rejected before writing."""
    from opal.tool_executors import write_browser_uploaded_workspace_file

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    with pytest.raises(ValueError, match="PDF"):
        write_browser_uploaded_workspace_file(
            data_dir=str(data_dir),
            filename="report.pdf",
            data=b"not actually a pdf",
            user_id="lummy",
        )
    assert not (data_dir / "report.pdf").exists()


@pytest.mark.parametrize(
    ("addresses_by_host", "expected_requests"),
    [
        ({"docs.google.com": ["127.0.0.1"]}, []),
        ({"docs.google.com": ["8.8.8.8", "10.0.0.5", "8.8.4.4"]}, []),
        (
            {"files.googleusercontent.com": ["169.254.169.254"]},
            ["https://docs.google.com/spreadsheets/d/sheet123/export?format=csv"],
        ),
    ],
    ids=["loopback", "private-among-public", "redirect-to-link-local"],
)
def test_wfw2b_fetch_url_rejects_private_network_destinations(
    tmp_path, monkeypatch, addresses_by_host, expected_requests,
):
    """URL uploads reject non-public destinations before any HTTP request reaches them.

    Hosts missing from addresses_by_host resolve to a public address. One private address
    among public ones is enough to refuse a host, and a redirect target is checked like
    the original link, so only the request to the public host is ever sent.
    """
    import socket
    import opal.tool_executors as tool_executors

    wf, data_dir = _wf_executor(tmp_path)
    requests = []

    def resolve(host, port, **_kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))
            for address in addresses_by_host.get(host, ["8.8.8.8"])
        ]

    def redirect_every_request(_handler, request):
        requests.append(request.full_url)
        headers = Message()
        headers["Location"] = "https://files.googleusercontent.com/export.csv"
        response = urllib.response.addinfourl(io.BytesIO(), headers, request.full_url, 302)
        response.msg = "Found"
        return response

    monkeypatch.setattr(tool_executors.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", redirect_every_request)
    with pytest.raises(ValueError, match="non-public address"):
        wf(
            op="fetch_url",
            filename="table.csv",
            url="https://docs.google.com/spreadsheets/d/sheet123/edit",
            user_id="lummy",
        )
    assert requests == expected_requests
    assert list(data_dir.iterdir()) == []


def test_wfw2c_fetch_url_rejects_non_google_hosts(tmp_path):
    """The fetcher only accepts Google-hosted public links to keep the upload surface narrow."""
    wf, data_dir = _wf_executor(tmp_path)
    with pytest.raises(ValueError, match="only accepts public Google"):
        wf(
            op="fetch_url",
            filename="table.csv",
            url="https://example.com/file.csv",
            user_id="lummy",
        )
    assert list(data_dir.iterdir()) == []


def test_wfw2d_fetch_url_rejects_html_login_page(tmp_path, monkeypatch):
    """A public-link fetch that returns HTML is treated as an auth/share failure, not a saved dataset."""
    import opal.tool_executors as tool_executors

    wf, data_dir = _wf_executor(tmp_path)
    monkeypatch.setattr(tool_executors, "_validate_public_hostname", lambda _host, _port: None)
    monkeypatch.setattr(
        tool_executors,
        "_open_url_no_redirect",
        lambda _request, timeout: _FakeUrlResponse(
            b"<!doctype html><html>Sign in</html>",
            "text/html; charset=utf-8",
        ),
    )
    with pytest.raises(ValueError, match="returned HTML"):
        wf(
            op="fetch_url",
            filename="table.csv",
            url="https://drive.google.com/file/d/table-csv/view?usp=sharing",
            user_id="lummy",
        )
    assert list(data_dir.iterdir()) == []


def test_wfw2e_fetch_url_rejects_zip_uploads(tmp_path, monkeypatch):
    """Zip uploads stay out of the feature because OPAL does not inspect or extract archives."""
    import opal.tool_executors as tool_executors

    wf, data_dir = _wf_executor(tmp_path)
    monkeypatch.setattr(tool_executors, "_validate_public_hostname", lambda _host, _port: None)
    monkeypatch.setattr(
        tool_executors,
        "_open_url_no_redirect",
        lambda _request, timeout: _FakeUrlResponse(b"PK\x03\x04payload"),
    )
    with pytest.raises(ValueError, match="unsupported upload extension"):
        wf(
            op="fetch_url",
            filename="archive.zip",
            url="https://drive.google.com/file/d/archive-zip/view?usp=sharing",
            user_id="lummy",
        )
    assert list(data_dir.iterdir()) == []


def test_wfw2f_docx_extracted_text_preview_rejected(tmp_path):
    """A binary-looking docx cannot be written from Claude's extracted text preview as UTF-8."""
    wf, data_dir = _wf_executor(tmp_path)
    with pytest.raises(ValueError, match="not an inline text file type"):
        wf(
            op="write", filename="tags.docx",
            content="Heading\nParagraph extracted from preview\n",
            encoding="utf8", user_id="lummy",
        )
    assert list(data_dir.iterdir()) == []


def test_wfw2d_session_log_records_upload_metadata_not_content(tmp_path):
    """The SessionRunner wrapper logs upload metadata and never the file body.

    The body stays out of every logged field, and out of what the caller gets back, for an
    accepted write and for writes refused as a duplicate, for their encoding, for a binary
    file type, and for a path in the filename.
    """
    from opal.tool_executors import build_tool_executors

    data_dir = tmp_path / "data"
    schema_dir = tmp_path / "schemas"
    data_dir.mkdir()
    schema_dir.mkdir()
    session_mgr = FakeSessionManager()
    store = _store(tmp_path)
    executors = build_tool_executors(
        store, data_dir=str(data_dir), schema_dir=str(schema_dir),
    )
    wrapped = _wrap(executors, store, session_mgr, user_id="lummy")
    raw = b"unpublished-titer  \n"

    accepted = wrapped["workspace_files"](
        op="write", filename="eval_coverage.md", content=raw.decode("utf-8"),
        encoding="utf8",
    )
    for filename, encoding in [
        ("eval_coverage.md", "utf8"),
        ("other.md", "base64"),
        ("other.docx", "utf8"),
        ("nested/other.md", "utf8"),
    ]:
        refused = wrapped["workspace_files"](
            op="write", filename=filename, content=raw.decode("utf-8"), encoding=encoding,
        )
        assert "error" in json.loads(refused)
        assert "unpublished-titer" not in refused
    call = session_mgr.calls[0]

    assert json.loads(accepted)["sha256"] == _sha256(raw)
    assert "unpublished-titer" not in accepted
    assert len(session_mgr.calls) == 5
    assert "unpublished-titer" not in json.dumps(session_mgr.calls)
    assert "content" not in call["arguments"]
    assert call["arguments"]["filename"] == "eval_coverage.md"
    assert call["arguments"]["size_bytes"] == len(raw)
    assert call["arguments"]["sha256"] == _sha256(raw)


@pytest.mark.parametrize("bad", ["a/b.csv", "..\\evil.csv", "../escape.csv", "a/../b.csv"])
def test_wfw3_path_separators_rejected(tmp_path, bad):
    wf, data_dir = _wf_executor(tmp_path)
    with pytest.raises(ValueError, match="must not contain"):
        wf(op="write", filename=bad, content="x", encoding="utf8", user_id="jeff")
    assert list(data_dir.iterdir()) == []


def test_wfw4_null_byte_rejected(tmp_path):
    wf, data_dir = _wf_executor(tmp_path)
    with pytest.raises(ValueError, match="null bytes"):
        wf(op="write", filename="bad\x00.csv", content="x",
           encoding="utf8", user_id="jeff")
    assert list(data_dir.iterdir()) == []


def test_wfw5_base64_inline_upload_rejected(tmp_path):
    wf, data_dir = _wf_executor(tmp_path)
    with pytest.raises(ValueError, match="only accepts encoding='utf8'"):
        wf(op="write", filename="x.bin", content="not!!base64!!",
           encoding="base64", user_id="jeff")
    assert list(data_dir.iterdir()) == []


def test_wfw6_oversize_rejected(tmp_path):
    wf, data_dir = _wf_executor(tmp_path)
    too_big = "a" * (26_214_400 + 1)
    with pytest.raises(ValueError, match="25 MB limit"):
        wf(op="write", filename="big.csv", content=too_big,
           encoding="utf8", user_id="jeff")
    assert list(data_dir.iterdir()) == []


def test_wfw7_write_existing_file_raises(tmp_path):
    wf, data_dir = _wf_executor(tmp_path)
    wf(op="write", filename="dup.csv", content="first",
       encoding="utf8", user_id="jeff")
    with pytest.raises(FileExistsError, match="already exists"):
        wf(op="write", filename="dup.csv", content="second",
           encoding="utf8", user_id="jeff")
    assert (data_dir / "dup.csv").read_text() == "first"


def test_wfr1_rename_existing_file(tmp_path):
    """Rename moves one workspace file and returns metadata for the new path."""
    wf, data_dir = _wf_executor(tmp_path)
    (data_dir / "old.csv").write_text("a,b\n1,2\n")

    result = json.loads(wf(
        op="rename",
        filename="old.csv",
        new_filename="new.csv",
        user_id="jeff",
    ))

    assert result["old_path"].endswith("old.csv")
    assert result["new_path"].endswith("new.csv")
    assert result["size_bytes"] == len("a,b\n1,2\n")
    assert result["sha256"] == _sha256(b"a,b\n1,2\n")
    assert not (data_dir / "old.csv").exists()
    assert (data_dir / "new.csv").read_text() == "a,b\n1,2\n"


def test_wfr2_rename_missing_file_raises(tmp_path):
    """Rename refuses to invent a source file when the requested name is absent."""
    wf, data_dir = _wf_executor(tmp_path)

    with pytest.raises(FileNotFoundError, match="does not exist"):
        wf(
            op="rename",
            filename="ghost.csv",
            new_filename="new.csv",
            user_id="jeff",
        )

    assert list(data_dir.iterdir()) == []


def test_wfr3_rename_existing_destination_raises(tmp_path):
    """Rename refuses destination overwrite so confirmed file changes stay explicit."""
    wf, data_dir = _wf_executor(tmp_path)
    (data_dir / "old.csv").write_text("old")
    (data_dir / "new.csv").write_text("new")

    with pytest.raises(FileExistsError, match="already exists"):
        wf(
            op="rename",
            filename="old.csv",
            new_filename="new.csv",
            user_id="jeff",
        )

    assert (data_dir / "old.csv").read_text() == "old"
    assert (data_dir / "new.csv").read_text() == "new"


def test_wfr4_rename_with_traversal_rejected(tmp_path):
    """Rename destination validation keeps the operation inside the workspace data dir."""
    wf, data_dir = _wf_executor(tmp_path)
    (data_dir / "old.csv").write_text("safe")
    outside = tmp_path / "outside.csv"
    outside.write_text("outside")

    with pytest.raises(ValueError, match="must not contain"):
        wf(
            op="rename",
            filename="old.csv",
            new_filename="../outside.csv",
            user_id="jeff",
        )

    assert (data_dir / "old.csv").read_text() == "safe"
    assert outside.read_text() == "outside"


def test_wfd1_delete_existing_file(tmp_path):
    wf, data_dir = _wf_executor(tmp_path)
    (data_dir / "victim.csv").write_text("bye")
    result = json.loads(wf(op="delete", filename="victim.csv", user_id="jeff"))
    assert result["size_bytes"] == 3
    assert result["sha256"] == _sha256(b"bye")
    assert not (data_dir / "victim.csv").exists()


def test_wfd2_delete_missing_file_raises(tmp_path):
    wf, _ = _wf_executor(tmp_path)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        wf(op="delete", filename="ghost.csv", user_id="jeff")


def test_wfd3_delete_with_traversal_rejected(tmp_path):
    wf, data_dir = _wf_executor(tmp_path)
    outside = tmp_path / "outside.csv"
    outside.write_text("safe")
    with pytest.raises(ValueError, match="must not contain"):
        wf(op="delete", filename="../outside.csv", user_id="jeff")
    assert outside.read_text() == "safe"


def test_wf_bad_op_raises(tmp_path):
    wf, _ = _wf_executor(tmp_path)
    with pytest.raises(ValueError, match="op must be"):
        wf(op="frobnicate", user_id="jeff")

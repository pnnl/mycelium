"""
Tests for the session_view parser — the bit that groups raw JSONL events
into turns. Pure logic, no LLM. We import the script as a module by path
since it lives under scripts/ (intended as an executable, not a package).
"""

import importlib.util
import json
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

import pytest

pytestmark = pytest.mark.gate

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "session_view"


@pytest.fixture(scope="module")
def sv():
    """Import scripts/session_view as a module. Explicit SourceFileLoader
    is required because the script has no .py extension, and we must
    register the module in sys.modules *before* exec so Python 3.14's
    dataclass annotation resolver can find it."""
    loader = SourceFileLoader("session_view", str(SCRIPT))
    spec = importlib.util.spec_from_loader("session_view", loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["session_view"] = mod
    loader.exec_module(mod)
    return mod


def _write_session(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")


def test_parse_complete_turn(sv, tmp_path):
    path = tmp_path / "jeff" / "2026-04-20T18_00_00Z.jsonl"
    _write_session(path, [
        {"event": "session_start", "user_id": "jeff", "session_id": "2026-04-20T18_00_00Z", "timestamp": "t0"},
        {"event": "turn", "index": 0, "role": "user", "content": "hi", "tool_calls": []},
        {"event": "tool_call", "tool_name": "store_read", "arguments": {}, "result": "[]", "duration_ms": 5, "error": None},
        {"event": "turn", "index": 1, "role": "assistant", "content": "hello back", "tool_calls": [{"name": "store_read"}]},
        {"event": "session_end", "summary_entry_id": "e-1", "turn_count": 2},
    ])

    session = sv.parse_session(path)
    assert session.user_id == "jeff"
    assert session.session_id == "2026-04-20T18_00_00Z"
    assert len(session.turns) == 1
    t = session.turns[0]
    assert t.user_message == "hi"
    assert t.assistant_message == "hello back"
    assert len(t.tool_calls) == 1
    assert t.tool_calls[0]["tool_name"] == "store_read"
    assert t.notes == []


def test_flags_missing_assistant_response(sv, tmp_path):
    """A user turn followed by another user turn without an assistant in
    between = Claude forgot to record its response."""
    path = tmp_path / "jeff" / "s.jsonl"
    _write_session(path, [
        {"event": "session_start", "user_id": "jeff", "session_id": "s", "timestamp": "t0"},
        {"event": "turn", "index": 0, "role": "user", "content": "first"},
        {"event": "tool_call", "tool_name": "run_pca", "arguments": {}, "result": "{}", "duration_ms": 5},
        {"event": "turn", "index": 2, "role": "user", "content": "second"},
    ])
    session = sv.parse_session(path)
    assert len(session.turns) == 2
    assert "missing_assistant_response" in session.turns[0].notes
    assert session.turns[0].user_message == "first"
    assert session.turns[1].user_message == "second"


def test_tool_calls_attach_to_surrounding_user_turn(sv, tmp_path):
    """Multiple tool calls between user and assistant turn all land in
    the same bucket, in order."""
    path = tmp_path / "jeff" / "s.jsonl"
    _write_session(path, [
        {"event": "session_start", "user_id": "jeff", "session_id": "s", "timestamp": "t0"},
        {"event": "turn", "index": 0, "role": "user", "content": "run a pipeline"},
        {"event": "tool_call", "tool_name": "workspace_files", "arguments": {"op": "list"}, "result": "[]", "duration_ms": 1},
        {"event": "tool_call", "tool_name": "analyze_schema", "arguments": {"file_path": "p.csv"}, "result": "{}", "duration_ms": 2},
        {"event": "tool_call", "tool_name": "run_pca", "arguments": {"file_path": "p.csv"}, "result": "{}", "duration_ms": 3},
        {"event": "turn", "index": 1, "role": "assistant", "content": "done"},
    ])
    session = sv.parse_session(path)
    assert len(session.turns) == 1
    names = [tc["tool_name"] for tc in session.turns[0].tool_calls]
    assert names == ["workspace_files", "analyze_schema", "run_pca"]


def test_renders_md_without_crashing(sv, tmp_path):
    path = tmp_path / "jeff" / "s.jsonl"
    _write_session(path, [
        {"event": "session_start", "user_id": "jeff", "session_id": "s", "timestamp": "t0"},
        {"event": "turn", "index": 0, "role": "user", "content": "hi"},
        {"event": "tool_call", "tool_name": "store_summary", "arguments": {}, "result": '{"total":0}', "duration_ms": 1},
        {"event": "turn", "index": 1, "role": "assistant", "content": "nothing yet"},
    ])
    out = sv.render_md(sv.parse_session(path))
    assert "Turn 1" in out
    assert "store_summary" in out
    assert "nothing yet" in out
